#!/usr/bin/env python3
"""
Unified 2D Symbolic Music Models (parameter-matched ~127M to Amadeus):
  1. DID2DARModel: 2D Autoregressive Decoder-in-Decoder baseline (DID, ICLR 2027)
     - Outer Causal RoPE Time Decoder
     - Dynamic Harmonic Plan + Micro-Header (bar_delta, ts, beat, chord_plan, k_count)
     - Inner Causal AR Note Decoder over (inst, pitch, dur) × K_t
  2. HPDiDModel: Harmonic-Plan Diffusion-in-Decoder (Our Fusion SOTA Architecture)
     - Same Outer Causal RoPE Time Decoder + Set-Attention Slice Encoder
     - Same Dynamic Harmonic Plan + Micro-Header
     - Dynamic Plan & Voice-Leading CIEM: attends to [h_t, p_t, h_bar_start, prev_slice_notes]
     - Inner 2D Polyphonic Slice Masked Discrete Diffusion Decoder over K_t × 3 grid
     - Properly locked iterative unmasking, confidence/margin scheduling, optional remask corrector
     - Optional Plan-Aligned Local Contrastive Regularization (PA-MLSDES) + Future Plan Aux Loss
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from shikuang.representation import CHORD_SCALES, CHORD_TONES, K_MAX, MAX_BAR_DELTA


# ---------------------------------------------------------------------------
# Modern Transformer primitives (RMSNorm, RoPE, SwiGLU, Flash SDPA + KV Cache)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply_rotary(self, x, offset: int = 0):
        # x: (B, H, T, D)
        T = x.shape[2]
        cos = self.cos_cached[:, :, offset : offset + T, :].to(x.dtype)
        sin = self.sin_cached[:, :, offset : offset + T, :].to(x.dtype)
        x1, x2 = x[..., ::2], x[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class CausalSelfAttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, ff_dim, dropout)
        self.attn_drop = dropout

    def forward(self, x, rope: RotaryEmbedding, kv_cache=None, use_cache: bool = False):
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None and len(kv_cache) == 3:
            # Zero-copy pre-allocated static KV-cache: (k_buf, v_buf, pos)
            k_buf, v_buf, pos = kv_cache
            q = rope.apply_rotary(q, offset=pos)
            k = rope.apply_rotary(k, offset=pos)
            k_buf[:, :, pos : pos + T, :] = k
            v_buf[:, :, pos : pos + T, :] = v
            new_pos = pos + T
            k = k_buf[:, :, :new_pos, :]
            v = v_buf[:, :, :new_pos, :]
            new_cache = (k_buf, v_buf, new_pos)
            is_causal = False if T == 1 else True
        elif kv_cache is not None:
            offset = kv_cache[0].shape[2]
            q = rope.apply_rotary(q, offset=offset)
            k = rope.apply_rotary(k, offset=offset)
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
            new_cache = (k, v)
            is_causal = False if T == 1 else True
        else:
            q = rope.apply_rotary(q, offset=0)
            k = rope.apply_rotary(k, offset=0)
            new_cache = (k, v) if use_cache else None
            is_causal = True

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x, new_cache


class InnerTransformerBlock(nn.Module):
    """Self-Attention (causal, bidirectional, or disabled for NAR-Indep) + Cross-Attention + SwiGLU."""

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float = 0.1, causal_sa: bool = False, use_self_attn: bool = True):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.causal_sa = causal_sa
        self.use_self_attn = use_self_attn
        self.attn_drop = dropout

        if use_self_attn:
            self.norm1 = RMSNorm(dim)
            self.sa_qkv = nn.Linear(dim, dim * 3, bias=False)
            self.sa_proj = nn.Linear(dim, dim, bias=False)
        else:
            self.norm1 = None
            self.sa_qkv = None
            self.sa_proj = None

        self.norm2 = RMSNorm(dim)
        self.ca_q = nn.Linear(dim, dim, bias=False)
        self.ca_kv = nn.Linear(dim, dim * 2, bias=False)
        self.ca_proj = nn.Linear(dim, dim, bias=False)

        self.norm3 = RMSNorm(dim)
        self.ff = SwiGLU(dim, ff_dim, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, self_key_pad_mask=None, mem_key_pad_mask=None):
        """
        x: (N, L, D)
        memory: (N, M, D)
        self_key_pad_mask: (N, L) bool, True = VALID token, False = PAD
        mem_key_pad_mask:  (N, M) bool, True = VALID memory token, False = PAD
        """
        N, L, D = x.shape
        M = memory.shape[1]

        # 1. Self-Attention (omitted in Parallel Independent Prediction baseline)
        if self.use_self_attn:
            h = self.norm1(x)
            q, k, v = self.sa_qkv(h).chunk(3, dim=-1)
            q = q.view(N, L, self.heads, self.head_dim).transpose(1, 2)
            k = k.view(N, L, self.heads, self.head_dim).transpose(1, 2)
            v = v.view(N, L, self.heads, self.head_dim).transpose(1, 2)

            if self_key_pad_mask is not None:
                sa_mask = self_key_pad_mask[:, None, None, :].expand(N, 1, L, L)
                if self.causal_sa:
                    causal = torch.tril(torch.ones((L, L), device=x.device, dtype=torch.bool))
                    sa_mask = sa_mask & causal[None, None, :, :]
                eye = torch.eye(L, device=x.device, dtype=torch.bool)[None, None, :, :]
                sa_mask = sa_mask | eye
                sa_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=sa_mask, dropout_p=self.attn_drop if self.training else 0.0
                )
            else:
                sa_out = F.scaled_dot_product_attention(
                    q, k, v, is_causal=self.causal_sa, dropout_p=self.attn_drop if self.training else 0.0
                )
            x = x + self.drop(self.sa_proj(sa_out.transpose(1, 2).contiguous().view(N, L, D)))

        # 2. Cross-Attention to Memory
        h2 = self.norm2(x)
        cq = self.ca_q(h2).view(N, L, self.heads, self.head_dim).transpose(1, 2)
        ck, cv = self.ca_kv(memory).chunk(2, dim=-1)
        ck = ck.view(N, M, self.heads, self.head_dim).transpose(1, 2)
        cv = cv.view(N, M, self.heads, self.head_dim).transpose(1, 2)

        if mem_key_pad_mask is not None:
            ca_mask = mem_key_pad_mask[:, None, None, :].expand(N, 1, L, M)
            ca_out = F.scaled_dot_product_attention(
                cq, ck, cv, attn_mask=ca_mask, dropout_p=self.attn_drop if self.training else 0.0
            )
        else:
            ca_out = F.scaled_dot_product_attention(
                cq, ck, cv, dropout_p=self.attn_drop if self.training else 0.0
            )
        x = x + self.drop(self.ca_proj(ca_out.transpose(1, 2).contiguous().view(N, L, D)))

        # 3. FFN
        x = x + self.ff(self.norm3(x))
        return x


# ---------------------------------------------------------------------------
# Shared 2D Slice Encoder + Outer Time Decoder + Dynamic Harmonic Plan Header
# ---------------------------------------------------------------------------
class SliceEncoder(nn.Module):
    """
    Encodes a completed 2D slice (header + K_t notes) into:
      - slice_vec: (B, S, D) compact summary for the outer Time Decoder
      - note_vecs: (B, S, K_MAX, D) per-note vectors for Voice-Leading Cross-Attention
    """

    def __init__(self, vocab_cfg: dict, dim: int, pitch_id_to_pc: torch.Tensor, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.register_buffer("pitch_id_to_pc", pitch_id_to_pc, persistent=False)

        # Header embeddings
        self.bar_emb = nn.Embedding(MAX_BAR_DELTA + 2, dim)  # 0..8 + EOS(9)
        self.ts_emb = nn.Embedding(vocab_cfg["num_ts"], dim)
        self.beat_emb = nn.Embedding(vocab_cfg["num_beat"], dim)
        self.chord_emb = nn.Embedding(vocab_cfg["num_chord"], dim)
        self.k_emb = nn.Embedding(K_MAX + 1, dim)

        # Note attribute embeddings (shared with inner decoder!)
        self.inst_emb = nn.Embedding(vocab_cfg["num_inst"], dim)
        self.pitch_emb = nn.Embedding(vocab_cfg["num_pitch"], dim)
        self.pc_emb = nn.Embedding(13, dim)  # 0=pad, 1..12=pitch class
        self.dur_emb = nn.Embedding(vocab_cfg["num_dur"], dim)

        # Attention pooling over simultaneous notes in the slice (richer than summation!)
        self.pool_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool_k = nn.Linear(dim, dim, bias=False)
        self.pool_v = nn.Linear(dim, dim, bias=False)
        self.fuse = nn.Sequential(RMSNorm(dim * 2), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def encode_notes(self, notes: torch.Tensor):
        # notes: (..., K, 3) -> [inst, pitch, dur]
        inst = notes[..., 0]
        pitch = notes[..., 1]
        dur = notes[..., 2]
        pc = self.pitch_id_to_pc[pitch]
        return self.inst_emb(inst) + self.pitch_emb(pitch) + self.pc_emb(pc) + self.dur_emb(dur)

    def encode_header(self, headers: torch.Tensor):
        # headers: (..., 5) -> [bar_delta, ts, beat, chord, k_count]
        return (
            self.bar_emb(headers[..., 0].clamp(0, MAX_BAR_DELTA + 1))
            + self.ts_emb(headers[..., 1])
            + self.beat_emb(headers[..., 2])
            + self.chord_emb(headers[..., 3])
            + self.k_emb(headers[..., 4].clamp(0, K_MAX))
        )

    def forward(self, headers: torch.Tensor, notes: torch.Tensor):
        """
        headers: (B, S, 5)
        notes:   (B, S, K_MAX, 3)
        Returns: slice_vec (B, S, D), note_vecs (B, S, K_MAX, D), note_valid (B, S, K_MAX)
        """
        B, S, K, _ = notes.shape
        note_vecs = self.encode_notes(notes)  # (B, S, K, D)
        k_cnt = headers[..., 4].unsqueeze(-1)  # (B, S, 1)
        slot_idx = torch.arange(K, device=notes.device).view(1, 1, K)
        valid = slot_idx < k_cnt  # (B, S, K)

        # Attention pool over valid notes per slice
        nv_flat = note_vecs.view(B * S, K, self.dim)
        val_flat = valid.view(B * S, K)
        q = self.pool_q.expand(B * S, 1, self.dim)
        k_proj = self.pool_k(nv_flat)
        v_proj = self.pool_v(nv_flat)
        scores = torch.bmm(q, k_proj.transpose(1, 2)) / math.sqrt(self.dim)  # (B*S, 1, K)
        scores = scores.masked_fill(~val_flat.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1)
        # If k_cnt == 0 (empty), zero out pooled vector
        has_any = val_flat.any(dim=-1, keepdim=True).unsqueeze(-1).to(attn.dtype)
        pooled = torch.bmm(attn, v_proj).squeeze(1) * has_any.squeeze(-1)  # (B*S, D)
        pooled = pooled.view(B, S, self.dim)

        hdr_vec = self.encode_header(headers)
        slice_vec = self.fuse(torch.cat([hdr_vec, pooled], dim=-1))
        return slice_vec, note_vecs, valid


class MicroHeaderPlanHead(nn.Module):
    """
    Lightweight 5-step causal micro-header predicting slice t's structural & harmonic plan:
      bar_delta -> ts_id -> beat_id -> chord_id (Harmonic Plan) -> k_count (polyphony 1..16)
    Outputs: logits dict + plan_vec p_t (B, S, D).
    """

    def __init__(self, vocab_cfg: dict, dim: int, slice_enc: SliceEncoder):
        super().__init__()
        self.slice_enc = slice_enc  # share header embeddings!
        self.default_bar_steps = 4 * int(vocab_cfg.get("in_beat_resolution", 12))
        self.bar_head = nn.Linear(dim, MAX_BAR_DELTA + 2)  # 0..8 + EOS(9)
        self.ts_head = nn.Linear(dim, vocab_cfg["num_ts"])
        self.beat_head = nn.Linear(dim, vocab_cfg["num_beat"])
        self.chord_head = nn.Linear(dim, vocab_cfg["num_chord"])
        self.k_head = nn.Linear(dim, K_MAX)  # predicts k_count - 1 in 0..15

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.norm3 = RMSNorm(dim)
        self.norm4 = RMSNorm(dim)
        self.plan_out = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim))

    def forward(self, h_t: torch.Tensor, target_headers: torch.Tensor):
        """
        Teacher-forced forward over (B, S, D) and target_headers (B, S, 5).
        """
        s0 = h_t
        bar_logits = self.bar_head(s0)

        s1 = self.norm1(s0 + self.slice_enc.bar_emb(target_headers[..., 0].clamp(0, MAX_BAR_DELTA + 1)))
        ts_logits = self.ts_head(s1)

        s2 = self.norm2(s1 + self.slice_enc.ts_emb(target_headers[..., 1]))
        beat_logits = self.beat_head(s2)

        s3 = self.norm3(s2 + self.slice_enc.beat_emb(target_headers[..., 2]))
        chord_logits = self.chord_head(s3)

        s4 = self.norm4(s3 + self.slice_enc.chord_emb(target_headers[..., 3]))
        k_logits = self.k_head(s4)

        p_t = self.plan_out(s4 + self.slice_enc.k_emb(target_headers[..., 4].clamp(0, K_MAX)))
        return {
            "bar": bar_logits,
            "ts": ts_logits,
            "beat": beat_logits,
            "chord": chord_logits,
            "k": k_logits,
        }, p_t

    @torch.inference_mode()
    def sample(
        self,
        h_t: torch.Tensor,
        temperature: float = 1.0,
        top_p: float = 0.95,
        clamp_bar: Optional[torch.Tensor] = None,
        clamp_ts: Optional[torch.Tensor] = None,
        clamp_beat: Optional[torch.Tensor] = None,
        clamp_chord: Optional[torch.Tensor] = None,
        min_k: Optional[torch.Tensor] = None,
        clamp_k: Optional[torch.Tensor] = None,
        forbid_eos: bool = False,
        prev_beat_pos: Optional[torch.Tensor] = None,
        cur_bar_steps: Optional[torch.Tensor] = None,
        beat_id_to_pos: Optional[torch.Tensor] = None,
        ts_id_to_bar_steps: Optional[torch.Tensor] = None,
        is_first_step: bool = False,
        use_active_ts: bool = False,
        prev_ts: Optional[torch.Tensor] = None,
        chord_bias_mask: Optional[torch.Tensor] = None,
    ):
        """
        Sample header tokens for a single time slice: h_t shape (B, D).
        Enforces exact 2D active-onset metric syntax when (prev_beat_pos, cur_bar_steps,
        beat_id_to_pos, ts_id_to_bar_steps) are supplied:
          - Strict forward progression within a bar (beat_pos > prev_beat_pos when bar_delta == 0)
          - Automatic bar advance when prev_beat_pos reaches end of bar
          - Time signature changes allowed only on new bar (and required at t=0)
        """
        def _sample(logits, temp=temperature, tp=top_p):
            logits = logits.float() / max(temp, 1e-4)
            if tp < 1.0:
                sorted_l, sorted_i = torch.sort(logits, dim=-1, descending=True)
                cum_p = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                rm = cum_p > tp
                rm[..., 1:] = rm[..., :-1].clone()
                rm[..., 0] = False
                mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, sorted_i, rm)
                logits = logits.masked_fill(mask, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            return torch.multinomial(probs, 1).squeeze(-1)

        B = h_t.shape[0]
        device = h_t.device
        s0 = h_t

        # 1. bar_delta
        if clamp_bar is not None:
            bar = clamp_bar
        elif is_first_step:
            bar = torch.ones(B, dtype=torch.long, device=device)
        else:
            bl = self.bar_head(s0).clone()
            if forbid_eos:
                bl[:, MAX_BAR_DELTA + 1] = float("-inf")
            if prev_beat_pos is not None and cur_bar_steps is not None and beat_id_to_pos is not None:
                # Check if ANY valid beat_id exists strictly > prev_beat_pos and < cur_bar_steps
                valid_same_bar = (beat_id_to_pos[1:][None, :] > prev_beat_pos[:, None]) & (
                    beat_id_to_pos[1:][None, :] < cur_bar_steps[:, None]
                )
                must_advance = ~valid_same_bar.any(dim=-1)
                if must_advance.any():
                    bl[must_advance, 0] = float("-inf")
            bar = _sample(bl)

        # 2. ts_id (only allowed on new bar; required > 0 on first step)
        s1 = self.norm1(s0 + self.slice_enc.bar_emb(bar.clamp(0, MAX_BAR_DELTA + 1)))
        if clamp_ts is not None:
            ts = clamp_ts
        else:
            tl = self.ts_head(s1).clone()
            if use_active_ts:
                tl[:, 0] = float("-inf")
                if is_first_step or prev_ts is None:
                    ts = _sample(tl)
                else:
                    same_bar = bar == 0
                    ts_samp = _sample(tl)
                    ts = torch.where(same_bar, prev_ts, ts_samp)
            elif is_first_step:
                tl[:, 0] = float("-inf")
                ts = _sample(tl)
            else:
                # On same bar (bar == 0), force ts = 0
                same_bar = bar == 0
                ts_samp = _sample(tl)
                ts = torch.where(same_bar, torch.zeros_like(ts_samp), ts_samp)

        # Update cur_bar_steps if TS changed
        eff_bar_steps = cur_bar_steps
        if ts_id_to_bar_steps is not None:
            new_steps = ts_id_to_bar_steps[ts]
            if eff_bar_steps is None:
                eff_bar_steps = torch.where(new_steps > 0, new_steps, torch.full((B,), self.default_bar_steps, dtype=torch.long, device=device))
            else:
                eff_bar_steps = torch.where(new_steps > 0, new_steps, eff_bar_steps)

        # 3. beat_id (strictly forward when bar == 0, within [0, eff_bar_steps) always)
        s2 = self.norm2(s1 + self.slice_enc.ts_emb(ts))
        if clamp_beat is not None:
            beat = clamp_beat
        else:
            bl2 = self.beat_head(s2).clone()
            bl2[:, 0] = float("-inf")  # never pad beat 0
            if beat_id_to_pos is not None and eff_bar_steps is not None:
                bpos = beat_id_to_pos[None, :]  # (1, num_beat)
                valid_b = (torch.arange(bl2.shape[1], device=device)[None, :] > 0) & (bpos < eff_bar_steps[:, None])
                if prev_beat_pos is not None and not is_first_step:
                    same_bar = (bar == 0)[:, None]
                    valid_b = valid_b & ((~same_bar) | (bpos > prev_beat_pos[:, None]))
                # Safety fallback if mask empties a row: allow Beat_0 (id=1)
                empty_row = ~valid_b.any(dim=-1)
                if empty_row.any():
                    valid_b[empty_row, 1] = True
                bl2 = bl2.masked_fill(~valid_b, float("-inf"))
            beat = _sample(bl2)

        # 4. chord_id (Dynamic Harmonic Plan)
        s3 = self.norm3(s2 + self.slice_enc.beat_emb(beat))
        if clamp_chord is not None:
            chord = clamp_chord
        else:
            cl = self.chord_head(s3).clone()
            cl[:, 0] = float("-inf")
            if chord_bias_mask is not None:
                cl = cl + chord_bias_mask.to(cl.dtype)
            chord = _sample(cl)

        # 5. k_count
        s4 = self.norm4(s3 + self.slice_enc.chord_emb(chord))
        if clamp_k is not None:
            k_cnt = clamp_k
        else:
            kl = self.k_head(s4).clone()
            if min_k is not None:
                idx = torch.arange(K_MAX, device=device).unsqueeze(0) + 1
                kl = kl.masked_fill(idx < min_k.unsqueeze(1), float("-inf"))
            k_cnt = _sample(kl) + 1

        p_t = self.plan_out(s4 + self.slice_enc.k_emb(k_cnt.clamp(0, K_MAX)))
        header = torch.stack([bar, ts, beat, chord, k_cnt], dim=-1)  # (B, 5)
        return header, p_t, eff_bar_steps


def compute_bar_start_hiddens(h_all: torch.Tensor, bar_deltas: torch.Tensor):
    """
    For each position t, gather h_t at the most recent bar-start (where bar_delta > 0, or t=0).
    Vectorized, zero Python loops over batch!
    h_all: (B, S, D), bar_deltas: (B, S)
    """
    B, S, D = h_all.shape
    is_bar_start = bar_deltas > 0
    is_bar_start[:, 0] = True
    pos = torch.arange(S, device=h_all.device).unsqueeze(0).expand(B, S)
    bar_idx = torch.where(is_bar_start, pos, torch.zeros_like(pos))
    bar_idx, _ = torch.cummax(bar_idx, dim=1)
    return torch.gather(h_all, 1, bar_idx.unsqueeze(-1).expand(B, S, D))


def top_p_filter_2d(logits: torch.Tensor, top_p: float = 0.95):
    """logits: (..., V) -> top-p filtered logits."""
    if top_p >= 1.0:
        return logits
    sorted_l, sorted_i = torch.sort(logits, dim=-1, descending=True)
    cum_p = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
    rm = cum_p > top_p
    rm[..., 1:] = rm[..., :-1].clone()
    rm[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter(-1, sorted_i, rm)
    return logits.masked_fill(mask, float("-inf"))


# ---------------------------------------------------------------------------
# Model 1: DID-2D-AR (Strong ICLR 2027 2D Autoregressive Baseline)
# ---------------------------------------------------------------------------
class DID2DARModel(nn.Module):
    def __init__(
        self,
        vocab_cfg: dict,
        pitch_id_to_pc: torch.Tensor,
        dim: int = 768,
        time_depth: int = 12,
        note_depth: int = 4,
        heads: int = 12,
        ff_dim: int = 2048,
        max_slices: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_cfg = vocab_cfg
        self.dim = dim
        self.max_slices = max_slices

        self.slice_enc = SliceEncoder(vocab_cfg, dim, pitch_id_to_pc, dropout)
        self.sos_slice = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.rope = RotaryEmbedding(dim // heads, max_seq_len=max(2048, max_slices + 64))
        self.time_layers = nn.ModuleList(
            [CausalSelfAttnBlock(dim, heads, ff_dim, dropout) for _ in range(time_depth)]
        )
        self.time_norm = RMSNorm(dim)
        self.header_head = MicroHeaderPlanHead(vocab_cfg, dim, self.slice_enc)

        # Inner Causal Note Decoder: generates [BOS, inst_0, pitch_0, dur_0, inst_1, ...]
        self.note_bos = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.slot_emb = nn.Embedding(K_MAX, dim)
        self.attr_emb = nn.Embedding(3, dim)
        self.note_layers = nn.ModuleList(
            [InnerTransformerBlock(dim, heads, ff_dim, dropout, causal_sa=True) for _ in range(note_depth)]
        )
        self.note_norm = RMSNorm(dim)
        self.inst_out = nn.Linear(dim, vocab_cfg["num_inst"])
        self.pitch_out = nn.Linear(dim, vocab_cfg["num_pitch"])
        self.dur_out = nn.Linear(dim, vocab_cfg["num_dur"])

    def _run_inner_bucket(self, notes_b, k_b, mem_b, K_cap: int):
        """
        notes_b: (N, K_cap, 3), k_b: (N,), mem_b: (N, 2, D)
        Causal inner sequence of length 3*K_cap:
          input[0] = BOS -> predicts inst_0
          input[1] = inst_0 -> predicts pitch_0
          input[2] = pitch_0 -> predicts dur_0
          input[3] = dur_0 -> predicts inst_1 ...
        """
        N = notes_b.shape[0]
        L = 3 * K_cap
        device = notes_b.device

        e_inst = self.slice_enc.inst_emb(notes_b[:, :, 0])
        e_pitch = self.slice_enc.pitch_emb(notes_b[:, :, 1]) + self.slice_enc.pc_emb(
            self.slice_enc.pitch_id_to_pc[notes_b[:, :, 1]]
        )
        e_dur = self.slice_enc.dur_emb(notes_b[:, :, 2])
        # Interleave: (N, K_cap, 3, D) -> (N, 3*K_cap, D)
        seq_emb = torch.stack([e_inst, e_pitch, e_dur], dim=2).reshape(N, L, self.dim)
        # Shift right with BOS
        bos = self.note_bos.expand(N, 1, self.dim)
        inp = torch.cat([bos, seq_emb[:, :-1, :]], dim=1)

        # Add 2D (slot, attr) position embedding of the TARGET token being predicted at each pos
        slots = torch.arange(K_cap, device=device).repeat_interleave(3)  # [0,0,0, 1,1,1, ...]
        attrs = torch.arange(3, device=device).repeat(K_cap)             # [0,1,2, 0,1,2, ...]
        inp = inp + self.slot_emb(slots)[None, :, :] + self.attr_emb(attrs)[None, :, :]

        valid_tok = slots[None, :] < k_b[:, None]  # (N, L)
        x = inp
        for layer in self.note_layers:
            x = layer(x, mem_b, self_key_pad_mask=valid_tok, mem_key_pad_mask=None)
        x = self.note_norm(x)

        # Split by attribute positions
        x_3 = x.view(N, K_cap, 3, self.dim)
        valid_slot = (torch.arange(K_cap, device=device)[None, :] < k_b[:, None])  # (N, K_cap)

        li = self.inst_out(x_3[:, :, 0, :])
        lp = self.pitch_out(x_3[:, :, 1, :])
        ld = self.dur_out(x_3[:, :, 2, :])

        loss_i = F.cross_entropy(li[valid_slot], notes_b[:, :, 0][valid_slot])
        loss_p = F.cross_entropy(lp[valid_slot], notes_b[:, :, 1][valid_slot])
        loss_d = F.cross_entropy(ld[valid_slot], notes_b[:, :, 2][valid_slot])
        return (loss_i + loss_p + loss_d) / 3.0, valid_slot.sum()

    def forward(self, headers: torch.Tensor, notes: torch.Tensor, slice_mask: torch.Tensor):
        """
        headers:    (B, S, 5)
        notes:      (B, S, K_MAX, 3)
        slice_mask: (B, S) bool, True = valid slice
        """
        B, S, _ = headers.shape
        slice_vec, _, _ = self.slice_enc(headers, notes)
        # Shift right for causal Time Decoder: input[0] = SOS, input[t] = slice_vec[t-1]
        sos = self.sos_slice.expand(B, 1, self.dim)
        t_in = torch.cat([sos, slice_vec[:, :-1, :]], dim=1)

        x = t_in
        for layer in self.time_layers:
            x, _ = layer(x, self.rope, kv_cache=None)
        h_all = self.time_norm(x)  # (B, S, D)

        # Header & Harmonic Plan losses
        hdr_logits, p_all = self.header_head(h_all, headers)
        m_flat = slice_mask.reshape(-1)
        loss_bar = F.cross_entropy(hdr_logits["bar"].reshape(-1, MAX_BAR_DELTA + 2)[m_flat], headers[..., 0].reshape(-1)[m_flat].clamp(0, MAX_BAR_DELTA + 1))
        loss_ts = F.cross_entropy(hdr_logits["ts"].reshape(-1, self.vocab_cfg["num_ts"])[m_flat], headers[..., 1].reshape(-1)[m_flat])
        loss_beat = F.cross_entropy(hdr_logits["beat"].reshape(-1, self.vocab_cfg["num_beat"])[m_flat], headers[..., 2].reshape(-1)[m_flat])
        loss_chord = F.cross_entropy(hdr_logits["chord"].reshape(-1, self.vocab_cfg["num_chord"])[m_flat], headers[..., 3].reshape(-1)[m_flat])
        loss_k = F.cross_entropy(hdr_logits["k"].reshape(-1, K_MAX)[m_flat], (headers[..., 4].reshape(-1)[m_flat] - 1).clamp(0, K_MAX - 1))
        loss_hdr = (loss_bar + loss_ts + loss_beat + loss_chord + loss_k) / 5.0

        # Inner causal note decoder (2-bucket speed optimization: K<=8 vs K>8)
        mem_all = torch.stack([h_all, p_all], dim=2).reshape(B * S, 2, self.dim)[m_flat]
        notes_valid = notes.reshape(B * S, K_MAX, 3)[m_flat]
        k_valid = headers[..., 4].reshape(-1)[m_flat].clamp(1, K_MAX)

        small_idx = k_valid <= 8
        large_idx = ~small_idx
        total_note_loss = h_all.new_tensor(0.0)
        total_slots = h_all.new_tensor(0.0)

        if small_idx.any():
            l_s, cnt_s = self._run_inner_bucket(notes_valid[small_idx, :8, :], k_valid[small_idx], mem_all[small_idx], K_cap=8)
            total_note_loss = total_note_loss + l_s * cnt_s
            total_slots = total_slots + cnt_s
        if large_idx.any():
            l_l, cnt_l = self._run_inner_bucket(notes_valid[large_idx], k_valid[large_idx], mem_all[large_idx], K_cap=K_MAX)
            total_note_loss = total_note_loss + l_l * cnt_l
            total_slots = total_slots + cnt_l

        loss_note = total_note_loss / total_slots.clamp(min=1.0)
        total_loss = loss_note + 0.5 * loss_hdr
        return total_loss, {
            "loss": total_loss.detach().item(),
            "note_ce": loss_note.detach().item(),
            "hdr_ce": loss_hdr.detach().item(),
            "chord_ce": loss_chord.detach().item(),
        }

    @torch.inference_mode()
    def generate(
        self,
        batch_size: int = 1,
        max_slices: int = 384,
        target_notes: int = 1024,
        temperature: float = 1.0,
        top_p: float = 0.98,
        seed: int = 42,
        clamp_chords: Optional[torch.Tensor] = None,
        beat_id_to_pos: Optional[torch.Tensor] = None,
        ts_id_to_bar_steps: Optional[torch.Tensor] = None,
        use_active_ts: bool = False,
    ):
        torch.manual_seed(seed)
        device = next(self.parameters()).device
        b2p = beat_id_to_pos.to(device) if beat_id_to_pos is not None else None
        ts2bs = ts_id_to_bar_steps.to(device) if ts_id_to_bar_steps is not None else None
        prev_beat_pos = None
        cur_bar_steps = None
        prev_ts = None

        cur_in = self.sos_slice.expand(batch_size, 1, self.dim)
        # Pre-allocate zero-copy static KV-cache buffers
        cache_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else cur_in.dtype
        n_heads = self.time_layers[0].heads
        h_dim = self.time_layers[0].head_dim
        kv_caches = [
            (
                torch.empty((batch_size, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                torch.empty((batch_size, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                0,
            )
            for _ in self.time_layers
        ]

        gen_headers = []
        gen_notes = []
        note_counts = torch.zeros(batch_size, dtype=torch.long, device=device)

        def _samp(logits):
            l = top_p_filter_2d(logits.float() / max(temperature, 1e-4), top_p)
            return torch.multinomial(F.softmax(l, dim=-1), 1).squeeze(-1)

        for t in range(max_slices):
            # 1. Outer Time Decoder step (with KV cache)
            x = cur_in
            new_caches = []
            for li, layer in enumerate(self.time_layers):
                x, nc = layer(x, self.rope, kv_cache=kv_caches[li], use_cache=True)
                new_caches.append(nc)
            kv_caches = new_caches
            h_t = self.time_norm(x[:, -1, :])  # (B, D)

            # 2. Sample header & harmonic plan with exact metric syntax
            cc = clamp_chords[:, t].to(device) if (clamp_chords is not None and t < clamp_chords.shape[1]) else None
            hdr_t, p_t, cur_bar_steps = self.header_head.sample(
                h_t, temperature=temperature, top_p=top_p, clamp_chord=cc, forbid_eos=True,
                prev_beat_pos=prev_beat_pos, cur_bar_steps=cur_bar_steps,
                beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs, is_first_step=(t == 0),
                use_active_ts=use_active_ts, prev_ts=prev_ts,
            )
            prev_ts = hdr_t[:, 1]
            if b2p is not None:
                prev_beat_pos = b2p[hdr_t[:, 2]]
            k_t = hdr_t[:, 4]  # (B,)
            k_max_step = int(k_t.max().item())

            # 3. Inner Causal Note Decoder (3 * k_max_step sequential passes!)
            mem_t = torch.stack([h_t, p_t], dim=1)  # (B, 2, D)
            notes_t = torch.zeros((batch_size, K_MAX, 3), dtype=torch.long, device=device)
            seq_embs = [self.note_bos.expand(batch_size, 1, self.dim)]

            for k in range(k_max_step):
                for a in range(3):
                    pos_idx = k * 3 + a
                    inp_seq = torch.cat(seq_embs, dim=1)  # (B, pos_idx+1, D)
                    slots = torch.arange(pos_idx + 1, device=device) // 3
                    attrs = torch.arange(pos_idx + 1, device=device) % 3
                    inp_pos = inp_seq + self.slot_emb(slots)[None, :, :] + self.attr_emb(attrs)[None, :, :]
                    z = inp_pos
                    for layer in self.note_layers:
                        z = layer(z, mem_t, self_key_pad_mask=None, mem_key_pad_mask=None)
                    z_last = self.note_norm(z[:, -1, :])
                    if a == 0:
                        lg = self.inst_out(z_last).clone()
                        lg[:, 0] = float("-inf")
                        tok = _samp(lg)
                        notes_t[:, k, 0] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        seq_embs.append(self.slice_enc.inst_emb(notes_t[:, k, 0]).unsqueeze(1))
                    elif a == 1:
                        lg = self.pitch_out(z_last).clone()
                        lg[:, 0] = float("-inf")
                        tok = _samp(lg)
                        notes_t[:, k, 1] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        ep = self.slice_enc.pitch_emb(notes_t[:, k, 1]) + self.slice_enc.pc_emb(
                            self.slice_enc.pitch_id_to_pc[notes_t[:, k, 1]]
                        )
                        seq_embs.append(ep.unsqueeze(1))
                    else:
                        lg = self.dur_out(z_last).clone()
                        lg[:, 0] = float("-inf")
                        tok = _samp(lg)
                        notes_t[:, k, 2] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        seq_embs.append(self.slice_enc.dur_emb(notes_t[:, k, 2]).unsqueeze(1))

            gen_headers.append(hdr_t.cpu())
            gen_notes.append(notes_t.cpu())
            note_counts += k_t
            if (note_counts >= target_notes).all():
                break

            # Encode generated slice to feed next Time Decoder step
            cur_in, _, _ = self.slice_enc(hdr_t.unsqueeze(1), notes_t.unsqueeze(1))

        return torch.stack(gen_headers, dim=1), torch.stack(gen_notes, dim=1)


# ---------------------------------------------------------------------------
# Model 2: HP-DiD (Harmonic-Plan Diffusion-in-Decoder — Our Fusion SOTA)
# ---------------------------------------------------------------------------
class HPDiDModel(nn.Module):
    def __init__(
        self,
        vocab_cfg: dict,
        pitch_id_to_pc: torch.Tensor,
        dim: int = 768,
        time_depth: int = 12,
        diff_depth: int = 4,
        heads: int = 12,
        ff_dim: int = 2048,
        max_slices: int = 512,
        dropout: float = 0.1,
        use_voice_leading: bool = True,
        use_bar_anchor: bool = True,
        use_global_memory: bool = False,
        use_active_ts: bool = False,
        use_harmonic_plan: bool = True,
        inner_paradigm: str = "diffusion",  # "diffusion", "nar_indep", "nar_trans", "maskgit"
        pa_mlsdes_weight: float = 0.0,
        future_plan_weight: float = 0.0,
        pc_loss_weight: float = 0.0,
        chord_cons_weight: float = 0.0,
        full_mask_prob: float = 0.15,
        min_mask_prob: float = 0.10,
    ):
        super().__init__()
        self.vocab_cfg = vocab_cfg
        self.dim = dim
        self.max_slices = max_slices
        self.use_voice_leading = use_voice_leading
        self.use_bar_anchor = use_bar_anchor
        self.use_global_memory = use_global_memory
        self.use_active_ts = use_active_ts
        self.use_harmonic_plan = use_harmonic_plan
        self.inner_paradigm = inner_paradigm
        self.pa_mlsdes_weight = pa_mlsdes_weight
        self.future_plan_weight = future_plan_weight
        self.pc_loss_weight = pc_loss_weight
        self.chord_cons_weight = chord_cons_weight
        self.full_mask_prob = full_mask_prob
        self.min_mask_prob = min_mask_prob
        self.mlsdes_layer_idx = max(0, round(time_depth / 3) - 1)  # 1/3 depth (layer 3 of 12)

        # Fixed non-persistent harmonic lookup matrices (compatible with v1 checkpoints!)
        p2pc_mat = torch.zeros(vocab_cfg["num_pitch"], 12, dtype=torch.float32)
        for pid in range(1, vocab_cfg["num_pitch"]):
            pc = int(pitch_id_to_pc[pid].item())
            if 1 <= pc <= 12:
                p2pc_mat[pid, pc - 1] = 1.0
        self.register_buffer("pitch_to_pc_mat", p2pc_mat, persistent=False)

        cs_mat = torch.zeros(vocab_cfg["num_chord"], 12, dtype=torch.float32)
        ct_mat = torch.zeros(vocab_cfg["num_chord"], 12, dtype=torch.float32)
        for cid in range(vocab_cfg["num_chord"]):
            for pc in CHORD_SCALES.get(cid, range(12)):
                cs_mat[cid, pc] = 1.0
            for pc in CHORD_TONES.get(cid, range(12)):
                ct_mat[cid, pc] = 1.0
        self.register_buffer("chord_scale_mat", cs_mat, persistent=False)
        self.register_buffer("chord_tone_mat", ct_mat, persistent=False)

        # Level 1: Shared Slice Set-Encoder + Causal RoPE Time Decoder
        self.slice_enc = SliceEncoder(vocab_cfg, dim, pitch_id_to_pc, dropout)
        self.sos_slice = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.rope = RotaryEmbedding(dim // heads, max_seq_len=max(2048, max_slices + 64))
        self.time_layers = nn.ModuleList(
            [CausalSelfAttnBlock(dim, heads, ff_dim, dropout) for _ in range(time_depth)]
        )
        self.time_norm = RMSNorm(dim)

        # Optional Causal Global Orchestration Roster & Running Tonality Memory
        if use_global_memory:
            g_in_dim = 2 * vocab_cfg["num_inst"] + 12
            self.global_mem_net = nn.Sequential(
                nn.Linear(g_in_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
                RMSNorm(dim),
            )
            self.global_time_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.global_mem_net = None
            self.global_time_gate = None

        # Level 2: Dynamic Harmonic Plan & Micro-Header
        self.header_head = MicroHeaderPlanHead(vocab_cfg, dim, self.slice_enc)

        # Optional Future Harmonic Plan auxiliary heads (predict chord_{t+1}, chord_{t+4}, chord_{t+8} from h^{(L/3)})
        if future_plan_weight > 0:
            self.future_chord_heads = nn.ModuleList(
                [nn.Linear(dim, vocab_cfg["num_chord"]) for _ in range(3)]
            )
        else:
            self.future_chord_heads = None

        # Dynamic Plan & Voice-Leading CIEM memory role embeddings
        # 0=h_t, 1=p_t, 2=h_bar, 3=prev_slice_note, (4=m_glob when use_global_memory)
        self.mem_role_emb = nn.Embedding(5 if use_global_memory else 4, dim)
        self.prev_slot_emb = nn.Embedding(K_MAX, dim)

        # Level 3: Inner Polyphonic Slice Decoder (parameter-matched across all 5 paradigms!)
        if inner_paradigm == "serial_ar":
            self.note_bos = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            self.mask_embs = None
        else:
            self.note_bos = None
            self.mask_embs = nn.Parameter(torch.randn(3, dim) * 0.02)  # distinct [MASK] per attribute
        self.slot_emb = nn.Embedding(K_MAX, dim)
        self.attr_emb = nn.Embedding(3, dim)
        # Continuous timestep / mask-ratio conditioning (used by Discrete Diffusion only)
        if inner_paradigm == "diffusion":
            self.t_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
        else:
            self.t_embed = None

        use_sa = (inner_paradigm != "nar_indep")
        causal_sa = (inner_paradigm == "serial_ar")
        # For NAR-Indep (no inner self-attention), widen inner SwiGLU FFN to match exact 127.1M params!
        inner_ff_dim = int(ff_dim + round(4 * dim / 3.0)) if not use_sa else ff_dim
        self.diff_layers = nn.ModuleList(
            [InnerTransformerBlock(dim, heads, inner_ff_dim, dropout, causal_sa=causal_sa, use_self_attn=use_sa) for _ in range(diff_depth)]
        )
        self.diff_norm = RMSNorm(dim)
        self.inst_out = nn.Linear(dim, vocab_cfg["num_inst"])
        self.pitch_out = nn.Linear(dim, vocab_cfg["num_pitch"])
        self.dur_out = nn.Linear(dim, vocab_cfg["num_dur"])

    def _compute_causal_global_memory(self, headers: torch.Tensor, notes: torch.Tensor, dtype: torch.dtype):
        """
        Strictly causal running Global Orchestration Roster & Tonality Memory over slices 0..t-1:
          - inst_prop:   (B, S, num_inst) normalized cumulative instrument distribution
          - inst_active: (B, S, num_inst) binary indicator of active instruments in piece so far
          - pc_prop:     (B, S, 12) normalized cumulative pitch-class profile (home key anchor)
        Strictly shifted right by 1 (all zeros at t=0 -> zero future leakage, bit-exact with online gen).
        """
        B, S, K, _ = notes.shape
        device = notes.device
        num_inst = self.vocab_cfg["num_inst"]
        k_cnt = headers[..., 4].unsqueeze(-1)
        valid = torch.arange(K, device=device).view(1, 1, K) < k_cnt

        inst_ids = torch.where(valid, notes[..., 0], torch.zeros_like(notes[..., 0]))
        inst_oh = F.one_hot(inst_ids.clamp(0, num_inst - 1), num_classes=num_inst).to(torch.float32)
        inst_oh[..., 0] = 0.0
        slice_inst_cnt = inst_oh.sum(dim=2)  # (B, S, num_inst)
        cum_inst = torch.cumsum(slice_inst_cnt, dim=1)
        cum_inst = torch.cat([torch.zeros_like(cum_inst[:, :1, :]), cum_inst[:, :-1, :]], dim=1)
        inst_prop = cum_inst / cum_inst.sum(dim=-1, keepdim=True).clamp(min=1.0)
        inst_active = (cum_inst > 0).to(torch.float32)

        pc_ids = self.slice_enc.pitch_id_to_pc[notes[..., 1]]
        pc_ids = torch.where(valid, pc_ids, torch.zeros_like(pc_ids))
        pc_oh = F.one_hot(pc_ids.clamp(0, 12), num_classes=13).to(torch.float32)[..., 1:]
        slice_pc_cnt = pc_oh.sum(dim=2)  # (B, S, 12)
        cum_pc = torch.cumsum(slice_pc_cnt, dim=1)
        cum_pc = torch.cat([torch.zeros_like(cum_pc[:, :1, :]), cum_pc[:, :-1, :]], dim=1)
        pc_prop = cum_pc / cum_pc.sum(dim=-1, keepdim=True).clamp(min=1.0)

        g_feat = torch.cat([inst_prop, inst_active, pc_prop], dim=-1).to(dtype)
        return self.global_mem_net(g_feat)

    def _encode_online_global_memory(self, cum_inst: torch.Tensor, cum_pc: torch.Tensor, dtype: torch.dtype):
        inst_prop = cum_inst / cum_inst.sum(dim=-1, keepdim=True).clamp(min=1.0)
        inst_active = (cum_inst > 0).to(torch.float32)
        pc_prop = cum_pc / cum_pc.sum(dim=-1, keepdim=True).clamp(min=1.0)
        g_feat = torch.cat([inst_prop, inst_active, pc_prop], dim=-1).to(dtype)
        return self.global_mem_net(g_feat)

    def _build_memory(self, h_t, p_t, h_bar, prev_note_vecs, prev_note_valid, m_glob=None):
        """
        Build Dynamic Plan & Voice-Leading CIEM memory M_t:
          - Always includes [h_t, p_t]
          - If use_bar_anchor: appends [h_bar]
          - If use_global_memory and m_glob is not None: appends [m_glob]
          - If use_voice_leading: appends [prev_note_vecs + prev_slot_emb] with validity mask
        All inputs flattened to leading dim N.
        """
        N = h_t.shape[0]
        device = h_t.device
        mems = [
            (h_t + self.mem_role_emb.weight[0]).unsqueeze(1),
            (p_t + self.mem_role_emb.weight[1]).unsqueeze(1),
        ]
        masks = [torch.ones((N, 2), dtype=torch.bool, device=device)]

        if self.use_bar_anchor:
            mems.append((h_bar + self.mem_role_emb.weight[2]).unsqueeze(1))
            masks.append(torch.ones((N, 1), dtype=torch.bool, device=device))

        if self.use_global_memory and m_glob is not None:
            mems.append((m_glob + self.mem_role_emb.weight[4]).unsqueeze(1))
            masks.append(torch.ones((N, 1), dtype=torch.bool, device=device))

        if self.use_voice_leading:
            K = prev_note_vecs.shape[1]
            vl = prev_note_vecs + self.mem_role_emb.weight[3] + self.prev_slot_emb(torch.arange(K, device=device))[None, :, :]
            mems.append(vl)
            masks.append(prev_note_valid)

        return torch.cat(mems, dim=1), torch.cat(masks, dim=1)

    def _run_diff_forward(self, notes_b, k_b, mask_cell_b, u_b, mem_b, mem_mask_b, K_cap: int):
        """
        notes_b:     (N, K_cap, 3) ground-truth or current token IDs
        k_b:         (N,) active slot counts
        mask_cell_b: (N, K_cap, 3) bool, True = MASKED position
        u_b:         (N,) float mask ratio in (0, 1]
        Returns: (li, lp, ld) logits over (N, K_cap, V_a)
        """
        N = notes_b.shape[0]
        L = 3 * K_cap
        device = notes_b.device

        e_inst = self.slice_enc.inst_emb(notes_b[:, :, 0])
        e_pitch = self.slice_enc.pitch_emb(notes_b[:, :, 1]) + self.slice_enc.pc_emb(
            self.slice_enc.pitch_id_to_pc[notes_b[:, :, 1]]
        )
        e_dur = self.slice_enc.dur_emb(notes_b[:, :, 2])
        tok_emb = torch.stack([e_inst, e_pitch, e_dur], dim=2)  # (N, K_cap, 3, D)

        # Replace masked cells with attribute-specific [MASK] embedding
        m_emb = self.mask_embs.view(1, 1, 3, self.dim).expand(N, K_cap, 3, self.dim)
        x_grid = torch.where(mask_cell_b.unsqueeze(-1), m_emb, tok_emb)

        # Add 2D structural embeddings + continuous mask-ratio embedding (diffusion only)
        slots = torch.arange(K_cap, device=device)
        attrs = torch.arange(3, device=device)
        x_grid = (
            x_grid
            + self.slot_emb(slots)[None, :, None, :]
            + self.attr_emb(attrs)[None, None, :, :]
        )
        if self.inner_paradigm == "diffusion" and self.t_embed is not None:
            x_grid = x_grid + self.t_embed(u_b.view(N, 1).to(x_grid.dtype)).view(N, 1, 1, self.dim)
        x = x_grid.reshape(N, L, self.dim)

        slot_valid = slots[None, :] < k_b[:, None]  # (N, K_cap)
        tok_valid = slot_valid.repeat_interleave(3, dim=1)  # (N, 3*K_cap)

        for layer in self.diff_layers:
            x = layer(x, mem_b, self_key_pad_mask=tok_valid, mem_key_pad_mask=mem_mask_b)
        x = self.diff_norm(x).view(N, K_cap, 3, self.dim)

        return self.inst_out(x[:, :, 0, :]), self.pitch_out(x[:, :, 1, :]), self.dur_out(x[:, :, 2, :])

    def _compute_pa_mlsdes(self, h_mid: torch.Tensor, chords: torch.Tensor, slice_mask: torch.Tensor, tau: float = 0.25):
        """
        Plan-Aligned Local Contrastive Regularization (PA-MLSDES):
        Fixes Amadeus's inverted-sign whole-song dispersive loss!
        Samples M=256 valid slices across the batch at 1/3 depth:
          - Slices sharing the SAME non-N chord attract (positive pairs)
          - Slices with DIFFERENT chords disperse (negative pairs, InfoNCE / SupCon!)
        """
        flat_h = h_mid.reshape(-1, self.dim)
        flat_c = chords.reshape(-1)
        valid_idx = torch.where(slice_mask.reshape(-1) & (flat_c > 0))[0]
        if len(valid_idx) < 16:
            return h_mid.new_tensor(0.0)
        # Subsample up to 256 slices for O(1) memory & fast contrast across different pieces
        perm = torch.randperm(len(valid_idx), device=h_mid.device)[:256]
        idx = valid_idx[perm]
        z = F.normalize(flat_h[idx].float(), dim=-1)
        c = flat_c[idx]
        M = z.shape[0]

        sim = torch.matmul(z, z.transpose(0, 1)) / tau  # (M, M)
        eye = torch.eye(M, device=z.device, dtype=torch.bool)
        pos_mask = (c[:, None] == c[None, :]) & (~eye)
        has_pos = pos_mask.any(dim=1)
        if not has_pos.any():
            return h_mid.new_tensor(0.0)

        sim = sim.masked_fill(eye, -1e4)
        log_prob = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
        # Mean log-prob over positive (same-chord) pairs
        pos_cnt = pos_mask.sum(dim=1).clamp(min=1)
        mean_pos_logp = (log_prob * pos_mask.float()).sum(dim=1) / pos_cnt
        return -mean_pos_logp[has_pos].mean()

    def forward(self, headers: torch.Tensor, notes: torch.Tensor, slice_mask: torch.Tensor):
        B, S, _ = headers.shape
        device = headers.device
        if not self.use_harmonic_plan:
            headers_eff = headers.clone()
            headers_eff[..., 3] = 0
        else:
            headers_eff = headers
        slice_vec, note_vecs, note_valid = self.slice_enc(headers_eff, notes)

        # Shift right for causal Time Decoder AND for previous-slice Voice-Leading memory
        sos = self.sos_slice.expand(B, 1, self.dim)
        t_in = torch.cat([sos, slice_vec[:, :-1, :]], dim=1)

        m_glob_all = None
        if self.use_global_memory and self.global_mem_net is not None:
            m_glob_all = self._compute_causal_global_memory(headers, notes, t_in.dtype)
            t_in = t_in + self.global_time_gate * m_glob_all

        prev_nv = torch.cat([torch.zeros_like(note_vecs[:, :1]), note_vecs[:, :-1]], dim=1)
        prev_valid = torch.cat([torch.zeros_like(note_valid[:, :1]), note_valid[:, :-1]], dim=1)

        x = t_in
        h_mid = None
        for li, layer in enumerate(self.time_layers):
            x, _ = layer(x, self.rope, kv_cache=None)
            if li == self.mlsdes_layer_idx:
                h_mid = x
        h_all = self.time_norm(x)

        # Bar-start anchor h_bar(t) using previous bar_deltas (strictly causal: uses bar_delta[t] which is predicted before notes!)
        h_bar_all = compute_bar_start_hiddens(h_all, headers[..., 0])

        # Level 2: Header & Harmonic Plan losses
        hdr_logits, p_all = self.header_head(h_all, headers_eff)
        m_flat = slice_mask.reshape(-1)
        loss_bar = F.cross_entropy(hdr_logits["bar"].reshape(-1, MAX_BAR_DELTA + 2)[m_flat], headers_eff[..., 0].reshape(-1)[m_flat].clamp(0, MAX_BAR_DELTA + 1))
        loss_ts = F.cross_entropy(hdr_logits["ts"].reshape(-1, self.vocab_cfg["num_ts"])[m_flat], headers_eff[..., 1].reshape(-1)[m_flat])
        loss_beat = F.cross_entropy(hdr_logits["beat"].reshape(-1, self.vocab_cfg["num_beat"])[m_flat], headers_eff[..., 2].reshape(-1)[m_flat])
        loss_k = F.cross_entropy(hdr_logits["k"].reshape(-1, K_MAX)[m_flat], (headers_eff[..., 4].reshape(-1)[m_flat] - 1).clamp(0, K_MAX - 1))
        if self.use_harmonic_plan:
            loss_chord = F.cross_entropy(hdr_logits["chord"].reshape(-1, self.vocab_cfg["num_chord"])[m_flat], headers_eff[..., 3].reshape(-1)[m_flat])
            loss_hdr = (loss_bar + loss_ts + loss_beat + loss_chord + loss_k) / 5.0
        else:
            loss_chord = h_all.new_tensor(0.0)
            loss_hdr = (loss_bar + loss_ts + loss_beat + loss_k) / 4.0

        # Level 3: 2D Polyphonic Slice Masked Diffusion (2-bucket exact speedup)
        h_v = h_all.reshape(B * S, self.dim)[m_flat]
        p_v = p_all.reshape(B * S, self.dim)[m_flat]
        hb_v = h_bar_all.reshape(B * S, self.dim)[m_flat]
        mg_v = m_glob_all.reshape(B * S, self.dim)[m_flat] if m_glob_all is not None else None
        pnv_v = prev_nv.reshape(B * S, K_MAX, self.dim)[m_flat]
        pval_v = prev_valid.reshape(B * S, K_MAX)[m_flat]
        notes_v = notes.reshape(B * S, K_MAX, 3)[m_flat]
        k_v = headers[..., 4].reshape(-1)[m_flat].clamp(1, K_MAX)
        chord_v = headers[..., 3].reshape(-1)[m_flat]

        N_v = h_v.shape[0]
        if self.inner_paradigm == "serial_ar":
            u = torch.ones(N_v, device=device)
        elif self.inner_paradigm in ("nar_indep", "nar_trans"):
            # Pure one-shot Non-Autoregressive training: 100% masked queries, unweighted CE
            u = torch.ones(N_v, device=device)
        elif self.inner_paradigm == "maskgit":
            # MaskGIT (Chang et al., CVPR 2022): cosine masking schedule u = cos(pi/2 * r), unweighted CE
            r = torch.empty(N_v, device=device).uniform_(0.0, 1.0)
            u = torch.cos(0.5 * math.pi * r).clamp(min=0.05, max=1.0)
        else:
            # Discrete Diffusion (ShiKuang): Uniform(min_mask_prob, 1.0) + p_full=0.15 + 1/u ELBO weighting
            u = torch.empty(N_v, device=device).uniform_(self.min_mask_prob, 1.0)
            if self.full_mask_prob > 0:
                is_full = torch.rand(N_v, device=device) < self.full_mask_prob
                u = torch.where(is_full, torch.ones_like(u), u)

        def _bucket_diff_loss(sel, K_cap):
            nb = notes_v[sel, :K_cap, :]
            kb = k_v[sel]
            ub = u[sel]
            cb = chord_v[sel]
            mg_b = mg_v[sel] if mg_v is not None else None
            mem_b, mem_mask_b = self._build_memory(h_v[sel], p_v[sel], hb_v[sel], pnv_v[sel], pval_v[sel], m_glob=mg_b)
            Nb = nb.shape[0]
            slot_valid = torch.arange(K_cap, device=device)[None, :] < kb[:, None]  # (Nb, K_cap)

            if self.inner_paradigm == "serial_ar":
                L = 3 * K_cap
                e_inst = self.slice_enc.inst_emb(nb[:, :, 0])
                e_pitch = self.slice_enc.pitch_emb(nb[:, :, 1]) + self.slice_enc.pc_emb(
                    self.slice_enc.pitch_id_to_pc[nb[:, :, 1]]
                )
                e_dur = self.slice_enc.dur_emb(nb[:, :, 2])
                seq_emb = torch.stack([e_inst, e_pitch, e_dur], dim=2).reshape(Nb, L, self.dim)
                bos = self.note_bos.expand(Nb, 1, self.dim)
                inp = torch.cat([bos, seq_emb[:, :-1, :]], dim=1)
                slots_l = torch.arange(K_cap, device=device).repeat_interleave(3)
                attrs_l = torch.arange(3, device=device).repeat(K_cap)
                inp = inp + self.slot_emb(slots_l)[None, :, :] + self.attr_emb(attrs_l)[None, :, :]
                tok_valid = slots_l[None, :] < kb[:, None]
                x_ar = inp
                for layer in self.diff_layers:
                    x_ar = layer(x_ar, mem_b, self_key_pad_mask=tok_valid, mem_key_pad_mask=mem_mask_b)
                x_ar = self.diff_norm(x_ar).view(Nb, K_cap, 3, self.dim)
                li = self.inst_out(x_ar[:, :, 0, :])
                lp = self.pitch_out(x_ar[:, :, 1, :])
                ld = self.dur_out(x_ar[:, :, 2, :])
                ce_i = F.cross_entropy(li[slot_valid], nb[:, :, 0][slot_valid], reduction="sum")
                ce_p = F.cross_entropy(lp[slot_valid], nb[:, :, 1][slot_valid], reduction="sum")
                ce_d = F.cross_entropy(ld[slot_valid], nb[:, :, 2][slot_valid], reduction="sum")
                n_tok = (slot_valid.sum() * 3).to(h_all.dtype)
                z = h_all.new_tensor(0.0)
                return ce_i + ce_p + ce_d, n_tok, z, z, z, z

            if self.inner_paradigm in ("nar_indep", "nar_trans"):
                mask_cell = slot_valid.unsqueeze(-1).expand(Nb, K_cap, 3).clone()
            else:
                # Independent Bernoulli mask per active cell (k, a)
                rand_m = torch.rand((Nb, K_cap, 3), device=device) < ub.view(Nb, 1, 1)
                mask_cell = rand_m & slot_valid.unsqueeze(-1)
                # Ensure at least 1 masked cell per slice (mask slot 0 pitch if none masked)
                none_masked = ~mask_cell.view(Nb, -1).any(dim=-1)
                if none_masked.any():
                    mask_cell[none_masked, 0, 1] = True

            li, lp, ld = self._run_diff_forward(nb, kb, mask_cell, ub, mem_b, mem_mask_b, K_cap)
            # ELBO 1/u weighting for Discrete Diffusion; unweighted standard CE for NAR / MaskGIT
            if self.inner_paradigm == "diffusion":
                inv_u = (1.0 / ub).view(Nb, 1).expand(Nb, K_cap)
            else:
                inv_u = torch.ones((Nb, K_cap), device=device, dtype=torch.float32)
            losses = []
            weights = []
            for a_idx, lg in enumerate((li, lp, ld)):
                ma = mask_cell[:, :, a_idx]
                if ma.any():
                    ce = F.cross_entropy(lg[ma], nb[:, :, a_idx][ma], reduction="none")
                    w = inv_u[ma]
                    losses.append((ce * w).sum())
                    weights.append(w.sum())

            # Harmony-Aware Pitch-Class Marginal NLL & Unbiased Soft Chord-Scale Consistency
            pc_num = h_all.new_tensor(0.0)
            pc_den = h_all.new_tensor(0.0)
            cc_num = h_all.new_tensor(0.0)
            cc_den = h_all.new_tensor(0.0)
            mp = mask_cell[:, :, 1]
            if (self.pc_loss_weight > 0 or self.chord_cons_weight > 0) and mp.any():
                lp_m = lp[mp].float()
                tgt_p = nb[:, :, 1][mp]
                w_m = inv_u[mp].float()
                p_probs = F.softmax(lp_m, dim=-1)
                pc_probs = torch.matmul(p_probs, self.pitch_to_pc_mat).clamp(min=1e-7)
                tgt_pc = (self.slice_enc.pitch_id_to_pc[tgt_p] - 1).clamp(0, 11)
                if self.pc_loss_weight > 0:
                    pc_nll = -torch.log(pc_probs.gather(-1, tgt_pc.unsqueeze(-1)).squeeze(-1))
                    pc_num = (pc_nll * w_m).sum()
                    pc_den = w_m.sum()
                if self.chord_cons_weight > 0:
                    c_m = cb[:, None].expand(Nb, K_cap)[mp]
                    sc_mask = self.chord_scale_mat[c_m]
                    gt_in_sc = (sc_mask.gather(-1, tgt_pc.unsqueeze(-1)).squeeze(-1) > 0.5) & (c_m > 0)
                    if gt_in_sc.any():
                        in_p = (pc_probs * sc_mask).sum(dim=-1).clamp(min=1e-7)
                        cc_nll = -torch.log(in_p)
                        cc_num = (cc_nll[gt_in_sc] * w_m[gt_in_sc]).sum()
                        cc_den = w_m[gt_in_sc].sum()

            if not losses:
                z = h_all.new_tensor(0.0)
                return z, z, z, z, z, z
            return sum(losses), sum(weights), pc_num, pc_den, cc_num, cc_den

        small_sel = k_v <= 8
        large_sel = ~small_sel
        num_loss = h_all.new_tensor(0.0)
        den_w = h_all.new_tensor(0.0)
        pc_num_tot = h_all.new_tensor(0.0)
        pc_den_tot = h_all.new_tensor(0.0)
        cc_num_tot = h_all.new_tensor(0.0)
        cc_den_tot = h_all.new_tensor(0.0)
        if small_sel.any():
            l_s, w_s, pn_s, pd_s, cn_s, cd_s = _bucket_diff_loss(small_sel, 8)
            num_loss = num_loss + l_s
            den_w = den_w + w_s
            pc_num_tot = pc_num_tot + pn_s
            pc_den_tot = pc_den_tot + pd_s
            cc_num_tot = cc_num_tot + cn_s
            cc_den_tot = cc_den_tot + cd_s
        if large_sel.any():
            l_l, w_l, pn_l, pd_l, cn_l, cd_l = _bucket_diff_loss(large_sel, K_MAX)
            num_loss = num_loss + l_l
            den_w = den_w + w_l
            pc_num_tot = pc_num_tot + pn_l
            pc_den_tot = pc_den_tot + pd_l
            cc_num_tot = cc_num_tot + cn_l
            cc_den_tot = cc_den_tot + cd_l
        loss_diff = num_loss / den_w.clamp(min=1.0)
        loss_pc = pc_num_tot / pc_den_tot.clamp(min=1.0)
        loss_cc = cc_num_tot / cc_den_tot.clamp(min=1.0)

        # Optional PA-MLSDES (local chord-aligned InfoNCE at layer L/3)
        loss_pa = h_all.new_tensor(0.0)
        if self.pa_mlsdes_weight > 0 and h_mid is not None:
            loss_pa = self._compute_pa_mlsdes(h_mid, headers[..., 3], slice_mask)

        # Optional Future Harmonic Plan Prediction (predict chord_{t+1, t+4, t+8} from h_mid)
        loss_fut = h_all.new_tensor(0.0)
        if self.future_plan_weight > 0 and self.future_chord_heads is not None and h_mid is not None:
            f_losses = []
            for head, delta in zip(self.future_chord_heads, (1, 4, 8)):
                if S > delta:
                    hm = h_mid[:, :-delta, :]
                    tc = headers[:, delta:, 3]
                    vm = slice_mask[:, delta:] & (tc > 0)
                    if vm.any():
                        f_losses.append(F.cross_entropy(head(hm)[vm], tc[vm]))
            if f_losses:
                loss_fut = sum(f_losses) / len(f_losses)

        total_loss = (
            loss_diff
            + 0.5 * loss_hdr
            + self.pc_loss_weight * loss_pc
            + self.chord_cons_weight * loss_cc
            + self.pa_mlsdes_weight * loss_pa
            + self.future_plan_weight * loss_fut
        )
        return total_loss, {
            "loss": total_loss.detach().item(),
            "diff_ce": loss_diff.detach().item(),
            "hdr_ce": loss_hdr.detach().item(),
            "chord_ce": loss_chord.detach().item(),
            "pc_ce": loss_pc.detach().item(),
            "cc_loss": loss_cc.detach().item(),
            "pa_loss": loss_pa.detach().item(),
            "fut_loss": loss_fut.detach().item(),
        }

    @torch.inference_mode()
    def diffuse_slice(
        self,
        h_t: torch.Tensor,
        p_t: torch.Tensor,
        h_bar: torch.Tensor,
        prev_nv: torch.Tensor,
        prev_valid: torch.Tensor,
        k_t: torch.Tensor,
        steps: int = 4,
        temperature: float = 1.0,
        top_p: float = 0.95,
        schedule: str = "margin",  # "confidence", "margin", "gumbel_margin", "random"
        corrector_steps: int = 0,
        corrector_ratio: float = 0.20,
        lock_unmasked: bool = True,
        init_notes: Optional[torch.Tensor] = None,
        locked_mask: Optional[torch.Tensor] = None,
        m_glob: Optional[torch.Tensor] = None,
    ):
        """
        Iterative 2D Polyphonic Slice Masked Discrete Diffusion with:
          - Permanent locking of unmasked cells (fixing Amadeus's overwrite bug!)
          - Margin-based or confidence-based parallel unmasking
          - Optional remask self-correction passes
          - Native zero-shot clamping via (init_notes, locked_mask):
            * locked_mask: (B, K_cap, 3) bool, True = FIXED/UNMASKED condition (never touched!)
        """
        B = h_t.shape[0]
        device = h_t.device
        K_cap = int(k_t.max().item())
        mem, mem_mask = self._build_memory(h_t, p_t, h_bar, prev_nv, prev_valid, m_glob=m_glob)

        slot_valid = torch.arange(K_cap, device=device)[None, :] < k_t[:, None]  # (B, K_cap)
        active_cell = slot_valid.unsqueeze(-1).expand(B, K_cap, 3)

        if init_notes is not None:
            cur_notes = init_notes[:, :K_cap, :].clone().to(device)
        else:
            cur_notes = torch.zeros((B, K_cap, 3), dtype=torch.long, device=device)

        if locked_mask is not None:
            user_locked = locked_mask[:, :K_cap, :].clone().to(device) & active_cell
        else:
            user_locked = torch.zeros((B, K_cap, 3), dtype=torch.bool, device=device)

        # Serial Inner AR decoding: 3*K_cap sequential causal passes (matches DID-2D-AR with shared CIEM!)
        if self.inner_paradigm == "serial_ar":
            notes_t = torch.zeros((B, K_cap, 3), dtype=torch.long, device=device)
            seq_embs = [self.note_bos.expand(B, 1, self.dim)]
            for k in range(K_cap):
                for a in range(3):
                    pos_idx = k * 3 + a
                    inp_seq = torch.cat(seq_embs, dim=1)
                    slots_p = torch.arange(pos_idx + 1, device=device) // 3
                    attrs_p = torch.arange(pos_idx + 1, device=device) % 3
                    z = inp_seq + self.slot_emb(slots_p)[None, :, :] + self.attr_emb(attrs_p)[None, :, :]
                    for layer in self.diff_layers:
                        z = layer(z, mem, self_key_pad_mask=None, mem_key_pad_mask=mem_mask)
                    z_last = self.diff_norm(z[:, -1, :])
                    if a == 0:
                        lg = self.inst_out(z_last).float() / max(temperature, 1e-4)
                        lg[:, 0] = float("-inf")
                        tok = torch.multinomial(F.softmax(top_p_filter_2d(lg, top_p), dim=-1), 1).squeeze(-1)
                        tok = torch.where(user_locked[:, k, 0], cur_notes[:, k, 0], tok)
                        notes_t[:, k, 0] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        seq_embs.append(self.slice_enc.inst_emb(notes_t[:, k, 0]).unsqueeze(1))
                    elif a == 1:
                        lg = self.pitch_out(z_last).float() / max(temperature, 1e-4)
                        lg[:, 0] = float("-inf")
                        tok = torch.multinomial(F.softmax(top_p_filter_2d(lg, top_p), dim=-1), 1).squeeze(-1)
                        tok = torch.where(user_locked[:, k, 1], cur_notes[:, k, 1], tok)
                        notes_t[:, k, 1] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        ep = self.slice_enc.pitch_emb(notes_t[:, k, 1]) + self.slice_enc.pc_emb(
                            self.slice_enc.pitch_id_to_pc[notes_t[:, k, 1]]
                        )
                        seq_embs.append(ep.unsqueeze(1))
                    else:
                        lg = self.dur_out(z_last).float() / max(temperature, 1e-4)
                        lg[:, 0] = float("-inf")
                        tok = torch.multinomial(F.softmax(top_p_filter_2d(lg, top_p), dim=-1), 1).squeeze(-1)
                        tok = torch.where(user_locked[:, k, 2], cur_notes[:, k, 2], tok)
                        notes_t[:, k, 2] = torch.where(k < k_t, tok, torch.zeros_like(tok))
                        seq_embs.append(self.slice_enc.dur_emb(notes_t[:, k, 2]).unsqueeze(1))
            out = torch.zeros((B, K_MAX, 3), dtype=torch.long, device=device)
            out[:, :K_cap, :] = notes_t
            return out

        # masked_cell: True = still masked and needs to be decoded
        masked_cell = active_cell & (~user_locked)
        total_to_decode = masked_cell.reshape(B, -1).sum(dim=-1)  # (B,)
        active_total = active_cell.reshape(B, -1).sum(dim=-1).clamp(min=1).float()

        # For pure one-shot NAR baselines, force single forward pass & no corrector
        if self.inner_paradigm in ("nar_indep", "nar_trans"):
            steps = 1
            corrector_steps = 0

        last_scores = torch.ones((B, K_cap, 3), device=device)

        for s in range(steps):
            rem_cnt = masked_cell.reshape(B, -1).sum(dim=-1)  # (B,)
            if (rem_cnt == 0).all():
                break
            u_cur = (rem_cnt.float() / active_total).clamp(self.min_mask_prob, 1.0)
            li, lp, ld = self._run_diff_forward(cur_notes, k_t, masked_cell, u_cur, mem, mem_mask, K_cap)

            # Sample candidate token & compute unmasking score for every cell
            cand = torch.zeros_like(cur_notes)
            scores = torch.full((B, K_cap, 3), -1e9, device=device)
            step_temp = temperature

            for a_idx, lg in enumerate((li, lp, ld)):
                lg = lg.float() / max(step_temp, 1e-4)
                lg[..., 0] = float("-inf")  # never sample pad token 0
                lg_f = top_p_filter_2d(lg, top_p)
                probs = F.softmax(lg_f, dim=-1)
                tok = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(B, K_cap)
                cand[:, :, a_idx] = tok

                if schedule == "maskgit_cosine":
                    # Standard MaskGIT (Chang et al. CVPR 2022): log-prob confidence + annealed Gumbel noise
                    p_sel = probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1).clamp(min=1e-7)
                    anneal = 0.5 * (1.0 - s / max(steps, 1))
                    u_rand = torch.rand_like(p_sel).clamp(1e-6, 1.0 - 1e-6)
                    sc = torch.log(p_sel) + anneal * (-torch.log(-torch.log(u_rand)))
                elif schedule in ("margin", "gumbel_margin"):
                    # Margin = p_top1 - p_top2 (less greedy / avoids high-prior mode traps!)
                    top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values
                    sc = top2[..., 0] - (top2[..., 1] if top2.shape[-1] > 1 else 0.0)
                    if schedule == "gumbel_margin" and steps > 1:
                        anneal = 0.15 * (1.0 - s / max(steps - 1, 1))
                        u_rand = torch.rand_like(sc).clamp(1e-6, 1.0 - 1e-6)
                        sc = sc + anneal * (-torch.log(-torch.log(u_rand)))
                elif schedule == "random":
                    sc = torch.rand((B, K_cap), device=device)
                else:
                    sc = probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
                scores[:, :, a_idx] = sc

            last_scores = torch.where(masked_cell, scores, last_scores)

            if s == steps - 1:
                # Final step: finalize remaining (or all editable if non-locking!)
                if lock_unmasked:
                    cur_notes = torch.where(masked_cell, cand, cur_notes)
                else:
                    editable_all = active_cell & (~user_locked)
                    cur_notes = torch.where(editable_all, cand, cur_notes)
                masked_cell = torch.zeros_like(masked_cell)
            else:
                # Transfer schedule: MaskGIT cosine mask fraction vs. linear diffusion transfer
                rem_steps = steps - s
                if lock_unmasked:
                    scores_m = scores.masked_fill(~masked_cell, -1e9).reshape(B, -1)
                    order = torch.argsort(scores_m, dim=-1, descending=True)
                    ranks = torch.empty_like(order)
                    ranks.scatter_(1, order, torch.arange(K_cap * 3, device=device)[None, :].expand(B, -1))
                    if schedule == "maskgit_cosine":
                        target_rem_frac = math.cos(0.5 * math.pi * (s + 1) / float(steps))
                        target_rem = (total_to_decode.float() * target_rem_frac).floor().long()
                        n_take = (rem_cnt - target_rem).clamp(min=1)
                    else:
                        n_take = ((rem_cnt + rem_steps - 1) // rem_steps).clamp(min=1)  # ceiling div
                    take_flat = (ranks < n_take[:, None]) & masked_cell.reshape(B, -1)
                    take = take_flat.reshape(B, K_cap, 3)

                    # PERMANENTLY LOCK unmasked tokens (never overwritten on future steps!)
                    cur_notes = torch.where(take, cand, cur_notes)
                    masked_cell = masked_cell & (~take)
                else:
                    # Non-locking ablation (mirrors Amadeus overwrite bug): re-rank & overwrite all non-user-locked cells
                    editable_all = active_cell & (~user_locked)
                    n_edit_all = editable_all.reshape(B, -1).sum(dim=-1)
                    n_keep_unmasked = ((n_edit_all * (s + 1) + steps - 1) // steps).clamp(min=1)
                    scores_e = scores.masked_fill(~editable_all, -1e9).reshape(B, -1)
                    order = torch.argsort(scores_e, dim=-1, descending=True)
                    ranks = torch.empty_like(order)
                    ranks.scatter_(1, order, torch.arange(K_cap * 3, device=device)[None, :].expand(B, -1))
                    keep_unmasked = ((ranks < n_keep_unmasked[:, None]) & editable_all.reshape(B, -1)).reshape(B, K_cap, 3)
                    cur_notes = torch.where(editable_all, cand, cur_notes)
                    masked_cell = editable_all & (~keep_unmasked)

        # Optional 1-step Remask Self-Correction (remask lowest-confidence non-locked cells & re-diffuse!)
        for _ in range(corrector_steps):
            editable = active_cell & (~user_locked)
            n_edit = editable.reshape(B, -1).sum(dim=-1)
            if (n_edit < 3).all():
                break
            sc_edit = last_scores.masked_fill(~editable, 1e9).reshape(B, -1)
            order_asc = torch.argsort(sc_edit, dim=-1, descending=False)
            ranks_asc = torch.empty_like(order_asc)
            ranks_asc.scatter_(1, order_asc, torch.arange(K_cap * 3, device=device)[None, :].expand(B, -1))
            n_remask = (n_edit.float() * corrector_ratio).long().clamp(min=1)
            rm_mask = (ranks_asc < n_remask[:, None]).reshape(B, K_cap, 3) & editable
            u_corr = (n_remask.float() / active_total).clamp(self.min_mask_prob, 1.0)
            li, lp, ld = self._run_diff_forward(cur_notes, k_t, rm_mask, u_corr, mem, mem_mask, K_cap)
            cand = torch.zeros_like(cur_notes)
            for a_idx, lg in enumerate((li, lp, ld)):
                lg = lg.float() / max(temperature * 0.85, 1e-4)
                lg[..., 0] = float("-inf")
                lg_f = top_p_filter_2d(lg, min(top_p, 0.90))
                probs = F.softmax(lg_f, dim=-1)
                cand[:, :, a_idx] = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(B, K_cap)
            cur_notes = torch.where(rm_mask, cand, cur_notes)

        # Zero out inactive slots & pad back to K_MAX
        cur_notes = torch.where(active_cell, cur_notes, torch.zeros_like(cur_notes))
        out = torch.zeros((B, K_MAX, 3), dtype=torch.long, device=device)
        out[:, :K_cap, :] = cur_notes
        return out

    @torch.inference_mode()
    def generate(
        self,
        batch_size: int = 1,
        max_slices: int = 384,
        target_notes: int = 1024,
        steps: int = 4,
        temperature: float = 1.0,
        top_p: float = 0.98,
        schedule: str = "margin",
        corrector_steps: int = 0,
        corrector_ratio: float = 0.20,
        lock_unmasked: bool = True,
        seed: int = 42,
        clamp_headers: Optional[torch.Tensor] = None,
        clamp_chords: Optional[torch.Tensor] = None,
        clamp_notes: Optional[torch.Tensor] = None,
        clamp_notes_mask: Optional[torch.Tensor] = None,
        min_k_seq: Optional[torch.Tensor] = None,
        beat_id_to_pos: Optional[torch.Tensor] = None,
        ts_id_to_bar_steps: Optional[torch.Tensor] = None,
        init_roster_ids: Optional[list] = None,
    ):
        """
        Unified fast generation supporting:
          - Unconditional 2D generation (all clamp_* = None) with exact metric grammar
          - Zero-shot Time-Varying Chord Control (pass clamp_chords: B x S)
          - Zero-shot Multi-Track Accompaniment (pass clamp_headers[:, :, 0..2], clamp_notes, clamp_notes_mask, min_k_seq)
            with exact Bayesian melody-conditioned harmonic planning!
          - Zero-shot Multi-Instrument Orchestration Control (pass clamp_notes[:, :, :, 0] & clamp_notes_mask[:, :, :, 0])
        """
        torch.manual_seed(seed)
        device = next(self.parameters()).device
        b2p = beat_id_to_pos.to(device) if beat_id_to_pos is not None else None
        ts2bs = ts_id_to_bar_steps.to(device) if ts_id_to_bar_steps is not None else None
        prev_beat_pos = None
        cur_bar_steps = None
        prev_ts = None

        cur_in = self.sos_slice.expand(batch_size, 1, self.dim)
        # Pre-allocate zero-copy static KV-cache buffers
        cache_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else cur_in.dtype
        n_heads = self.time_layers[0].heads
        h_dim = self.time_layers[0].head_dim
        kv_caches = [
            (
                torch.empty((batch_size, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                torch.empty((batch_size, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                0,
            )
            for _ in self.time_layers
        ]
        prev_nv = torch.zeros((batch_size, K_MAX, self.dim), device=device, dtype=cur_in.dtype)
        prev_valid = torch.zeros((batch_size, K_MAX), dtype=torch.bool, device=device)
        h_bar = None

        # Online strictly-causal Global Orchestration Roster & Running Tonality counters
        num_inst = self.vocab_cfg["num_inst"]
        cum_inst = torch.zeros((batch_size, num_inst), dtype=torch.float32, device=device)
        cum_pc = torch.zeros((batch_size, 12), dtype=torch.float32, device=device)
        if init_roster_ids:
            for iid in init_roster_ids:
                if 0 < iid < num_inst:
                    cum_inst[:, iid] = 1.0

        gen_headers = []
        gen_notes = []
        note_counts = torch.zeros(batch_size, dtype=torch.long, device=device)

        for t in range(max_slices):
            # 1. Outer Time Decoder step (KV-cached) with optional Causal Global Memory
            m_glob_t = None
            x = cur_in
            if self.use_global_memory and self.global_mem_net is not None:
                m_glob_t = self._encode_online_global_memory(cum_inst, cum_pc, cur_in.dtype)
                x = x + self.global_time_gate * m_glob_t.unsqueeze(1)

            new_caches = []
            for li, layer in enumerate(self.time_layers):
                x, nc = layer(x, self.rope, kv_cache=kv_caches[li], use_cache=True)
                new_caches.append(nc)
            kv_caches = new_caches
            h_t = self.time_norm(x[:, -1, :])  # (B, D)

            # 2. Sample (or clamp) Micro-Header & Dynamic Harmonic Plan
            c_bar = clamp_headers[:, t, 0].to(device) if (clamp_headers is not None and t < clamp_headers.shape[1]) else None
            c_ts = clamp_headers[:, t, 1].to(device) if (clamp_headers is not None and t < clamp_headers.shape[1]) else None
            c_beat = clamp_headers[:, t, 2].to(device) if (clamp_headers is not None and t < clamp_headers.shape[1]) else None
            c_chord = clamp_chords[:, t].to(device) if (clamp_chords is not None and t < clamp_chords.shape[1]) else None
            if not self.use_harmonic_plan and c_chord is None:
                c_chord = torch.zeros(batch_size, dtype=torch.long, device=device)
            c_min_k = min_k_seq[:, t].to(device) if (min_k_seq is not None and t < min_k_seq.shape[1]) else None
            c_k = None
            if clamp_headers is not None and clamp_headers.shape[-1] >= 5 and t < clamp_headers.shape[1]:
                if (clamp_headers[:, t, 4] > 0).all():
                    c_k = clamp_headers[:, t, 4].to(device)

            init_n = clamp_notes[:, t] if (clamp_notes is not None and t < clamp_notes.shape[1]) else None
            lock_m = clamp_notes_mask[:, t] if (clamp_notes_mask is not None and t < clamp_notes_mask.shape[1]) else None

            # Exact Bayesian melody-conditioned harmonic planning when pitch is locked (e.g. Zero-Shot Accompaniment)
            chord_bias = None
            if c_chord is None and init_n is not None and lock_m is not None:
                p_locked = lock_m[:, :, 1].to(device)  # (B, K_MAX)
                if p_locked.any():
                    chord_bias = torch.zeros((batch_size, self.vocab_cfg["num_chord"]), dtype=torch.float32, device=device)
                    p_ids = init_n[:, :, 1].to(device)
                    pc_ids = self.slice_enc.pitch_id_to_pc[p_ids]  # 0=pad, 1..12=pc
                    for bi in range(batch_size):
                        l_pcs = pc_ids[bi][p_locked[bi]]
                        l_pcs = l_pcs[l_pcs > 0] - 1
                        if len(l_pcs) > 0:
                            # Soft Bayesian log-prior: strongly favor chords containing frozen melody pc(s) in scale/triad
                            in_sc = self.chord_scale_mat[:, l_pcs].min(dim=-1).values  # (num_chord,)
                            in_tr = self.chord_tone_mat[:, l_pcs].mean(dim=-1)
                            chord_bias[bi] = -6.0 * (1.0 - in_sc) + 1.2 * in_tr

            hdr_t, p_t, cur_bar_steps = self.header_head.sample(
                h_t,
                temperature=temperature,
                top_p=top_p,
                clamp_bar=c_bar,
                clamp_ts=c_ts,
                clamp_beat=c_beat,
                clamp_chord=c_chord,
                min_k=c_min_k,
                clamp_k=c_k,
                forbid_eos=True,
                prev_beat_pos=prev_beat_pos,
                cur_bar_steps=cur_bar_steps,
                beat_id_to_pos=b2p,
                ts_id_to_bar_steps=ts2bs,
                is_first_step=(t == 0 and clamp_headers is None),
                use_active_ts=self.use_active_ts,
                prev_ts=prev_ts,
                chord_bias_mask=chord_bias,
            )
            prev_ts = hdr_t[:, 1]
            if b2p is not None:
                prev_beat_pos = b2p[hdr_t[:, 2]]
            # Update bar-start anchor h_bar
            if h_bar is None:
                h_bar = h_t
            else:
                is_new_bar = (hdr_t[:, 0] > 0).unsqueeze(-1)
                h_bar = torch.where(is_new_bar, h_t, h_bar)

            # 3. Level 3: 2D Polyphonic Slice Diffusion
            notes_t = self.diffuse_slice(
                h_t=h_t,
                p_t=p_t,
                h_bar=h_bar,
                prev_nv=prev_nv,
                prev_valid=prev_valid,
                k_t=hdr_t[:, 4],
                steps=steps,
                temperature=temperature,
                top_p=top_p,
                schedule=schedule,
                corrector_steps=corrector_steps,
                corrector_ratio=corrector_ratio,
                lock_unmasked=lock_unmasked,
                init_notes=init_n,
                locked_mask=lock_m,
                m_glob=m_glob_t,
            )

            gen_headers.append(hdr_t.cpu())
            gen_notes.append(notes_t.cpu())
            note_counts += hdr_t[:, 4]
            if (note_counts >= target_notes).all() and clamp_headers is None:
                break

            # Update strictly causal Global Orchestration Roster & Tonality counters with generated slice t
            if self.use_global_memory:
                k_cur = hdr_t[:, 4].unsqueeze(-1)  # (B, 1)
                val_cur = torch.arange(K_MAX, device=device).unsqueeze(0) < k_cur
                i_cur = torch.where(val_cur, notes_t[:, :, 0], torch.zeros_like(notes_t[:, :, 0]))
                i_oh = F.one_hot(i_cur.clamp(0, num_inst - 1), num_classes=num_inst).float()
                i_oh[..., 0] = 0.0
                cum_inst = cum_inst + i_oh.sum(dim=1)

                pc_cur = self.slice_enc.pitch_id_to_pc[notes_t[:, :, 1]]
                pc_cur = torch.where(val_cur, pc_cur, torch.zeros_like(pc_cur))
                pc_oh = F.one_hot(pc_cur.clamp(0, 12), num_classes=13).float()[..., 1:]
                cum_pc = cum_pc + pc_oh.sum(dim=1)

            # Encode slice for next Time Decoder step + Voice-Leading memory
            cur_in, nv_t, val_t = self.slice_enc(hdr_t.unsqueeze(1), notes_t.unsqueeze(1))
            prev_nv = nv_t[:, 0]
            prev_valid = val_t[:, 0]

        return torch.stack(gen_headers, dim=1), torch.stack(gen_notes, dim=1)


# Clean public alias matching paper nomenclature
ShiKuangModel = HPDiDModel
