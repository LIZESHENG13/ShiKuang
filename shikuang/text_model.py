#!/usr/bin/env python3
"""
Text-Conditioned ShiKuang v2 (Text-to-MIDI + Text-Guided Global Roster & Tonality Plan).

Architecture (~161M trainable params, STILL smaller than Amadeus-S's 170.5M):
  - Frozen Flan-T5-Base text encoder (exact same encoder as Amadeus-S)
  - TextSongPlanHead: 2-query Cross-Attention over Flan-T5 tokens predicting the song's
    Global Instrument Roster P(inst_i | text) and Global Tonality Profile P(pc | text),
    100% self-supervised directly from MIDI notes (eliminates causal m_glob copy shortcut!)
  - Level 1: 12-layer Outer Causal RoPE Time Decoder with Text Cross-Attention + m_plan
  - Level 2: Text & Plan-Conditioned 6-Token Micro-Header & Dynamic Harmonic Plan
             [bar_delta, ts_id, tempo_id, beat_id, chord_id, k_count]
             with unbiased slice-0 conditional CE (zero mid-song tempo drift!)
  - Level 3: 4-layer Bidirectional 2D Polyphonic Masked Discrete Diffusion Decoder
             over K_t x 4 grid [inst, pitch, dur, vel] with Dynamic Plan, Text & Voice-Leading CIEM
  - Clean cross-entropy objective + native Classifier-Free Guidance (10% text dropout)
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from shikuang.model import (
    InnerTransformerBlock,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    compute_bar_start_hiddens,
    top_p_filter_2d,
)
from shikuang.representation import CHORD_SCALES, CHORD_TONES, K_MAX, MAX_BAR_DELTA


class CausalSelfCrossAttnBlock(nn.Module):
    """Outer Time Decoder block: Causal RoPE Self-Attention + Text Cross-Attention + SwiGLU."""

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.attn_drop = dropout

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm_ca = RMSNorm(dim)
        self.ca_q = nn.Linear(dim, dim, bias=False)
        self.ca_kv = nn.Linear(dim, dim * 2, bias=False)
        self.ca_proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, ff_dim, dropout)
        self.drop = nn.Dropout(dropout)

    def precompute_text_kv(self, text_ctx: torch.Tensor):
        B, M, D = text_ctx.shape
        ck, cv = self.ca_kv(text_ctx).chunk(2, dim=-1)
        ck = ck.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        cv = cv.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        return ck, cv

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        text_ctx: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        text_kv: Optional[tuple] = None,
        kv_cache=None,
        use_cache: bool = False,
    ):
        B, T, D = x.shape

        # 1. Causal RoPE Self-Attention
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None and len(kv_cache) == 3:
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

        sa_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=is_causal,
        )
        x = x + self.drop(self.proj(sa_out.transpose(1, 2).contiguous().view(B, T, D)))

        # 2. Cross-Attention to Flan-T5 Text Embeddings
        cq = self.ca_q(self.norm_ca(x)).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if text_kv is not None:
            ck, cv = text_kv
        else:
            ck, cv = self.precompute_text_kv(text_ctx)
        M = ck.shape[2]
        if text_mask is not None:
            ca_mask = text_mask[:, None, None, :].expand(B, 1, T, M)
            ca_out = F.scaled_dot_product_attention(
                cq, ck, cv, attn_mask=ca_mask, dropout_p=self.attn_drop if self.training else 0.0
            )
        else:
            ca_out = F.scaled_dot_product_attention(
                cq, ck, cv, dropout_p=self.attn_drop if self.training else 0.0
            )
        x = x + self.drop(self.ca_proj(ca_out.transpose(1, 2).contiguous().view(B, T, D)))

        # 3. SwiGLU FFN
        x = x + self.ff(self.norm2(x))
        return x, new_cache


class TextSongPlanHead(nn.Module):
    """
    Lightweight 2-query Cross-Attention head extracting the song's Global Instrument Roster
    P(inst_i | caption) and Global Tonality Pitch-Class Profile P(pc | caption) directly
    from Flan-T5 token embeddings before slice t=0.
    100% self-supervised from the MIDI notes in the training window (zero external labels!).
    """

    def __init__(self, dim: int, heads: int, num_inst: int, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.queries = nn.Parameter(torch.randn(1, 2, dim) * 0.02)  # [q_roster, q_key]
        self.ca_q = nn.Linear(dim, dim, bias=False)
        self.ca_kv = nn.Linear(dim, dim * 2, bias=False)
        self.ca_proj = nn.Linear(dim, dim, bias=False)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.ff = SwiGLU(dim, dim * 2, dropout)
        self.roster_out = nn.Linear(dim, num_inst)
        self.key_pc_out = nn.Linear(dim, 12)

    def forward(self, t_ctx: torch.Tensor, t_mask: torch.Tensor):
        B, M, D = t_ctx.shape
        q = self.queries.expand(B, 2, D)
        cq = self.ca_q(self.norm1(q)).view(B, 2, self.heads, self.head_dim).transpose(1, 2)
        ck, cv = self.ca_kv(t_ctx).chunk(2, dim=-1)
        ck = ck.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        cv = cv.view(B, M, self.heads, self.head_dim).transpose(1, 2)
        ca_mask = t_mask[:, None, None, :].expand(B, 1, 2, M)
        out = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=ca_mask)
        z = q + self.ca_proj(out.transpose(1, 2).contiguous().view(B, 2, D))
        z = z + self.ff(self.norm2(z))
        roster_logits = self.roster_out(z[:, 0, :])  # (B, num_inst)
        key_pc_logits = self.key_pc_out(z[:, 1, :])  # (B, 12)
        return roster_logits, key_pc_logits


class TextSliceEncoder(nn.Module):
    """Encodes a 2D MidiCaps slice (6-token header + K_t x 4 notes [inst, pitch, dur, vel])."""

    def __init__(self, vocab_cfg: dict, dim: int, pitch_id_to_pc: torch.Tensor, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.register_buffer("pitch_id_to_pc", pitch_id_to_pc, persistent=False)

        self.bar_emb = nn.Embedding(MAX_BAR_DELTA + 2, dim)
        self.ts_emb = nn.Embedding(vocab_cfg["num_ts"], dim)
        self.tempo_emb = nn.Embedding(vocab_cfg["num_tempo"], dim)
        self.beat_emb = nn.Embedding(vocab_cfg["num_beat"], dim)
        self.chord_emb = nn.Embedding(vocab_cfg["num_chord"], dim)
        self.k_emb = nn.Embedding(K_MAX + 1, dim)

        self.inst_emb = nn.Embedding(vocab_cfg["num_inst"], dim)
        self.pitch_emb = nn.Embedding(vocab_cfg["num_pitch"], dim)
        self.pc_emb = nn.Embedding(13, dim)
        self.dur_emb = nn.Embedding(vocab_cfg["num_dur"], dim)
        self.vel_emb = nn.Embedding(vocab_cfg["num_vel"], dim)

        self.pool_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pool_k = nn.Linear(dim, dim, bias=False)
        self.pool_v = nn.Linear(dim, dim, bias=False)
        self.fuse = nn.Sequential(RMSNorm(dim * 2), nn.Linear(dim * 2, dim), nn.Dropout(dropout))

    def encode_notes(self, notes: torch.Tensor):
        inst = notes[..., 0]
        pitch = notes[..., 1]
        dur = notes[..., 2]
        vel = notes[..., 3]
        pc = self.pitch_id_to_pc[pitch]
        return self.inst_emb(inst) + self.pitch_emb(pitch) + self.pc_emb(pc) + self.dur_emb(dur) + self.vel_emb(vel)

    def encode_header(self, headers: torch.Tensor):
        return (
            self.bar_emb(headers[..., 0].clamp(0, MAX_BAR_DELTA + 1))
            + self.ts_emb(headers[..., 1])
            + self.tempo_emb(headers[..., 2])
            + self.beat_emb(headers[..., 3])
            + self.chord_emb(headers[..., 4])
            + self.k_emb(headers[..., 5].clamp(0, K_MAX))
        )

    def forward(self, headers: torch.Tensor, notes: torch.Tensor):
        B, S, K, _ = notes.shape
        note_vecs = self.encode_notes(notes)
        k_cnt = headers[..., 5].unsqueeze(-1)
        valid = torch.arange(K, device=notes.device).view(1, 1, K) < k_cnt

        nv_flat = note_vecs.view(B * S, K, self.dim)
        val_flat = valid.view(B * S, K)
        q = self.pool_q.expand(B * S, 1, self.dim)
        k_proj = self.pool_k(nv_flat)
        v_proj = self.pool_v(nv_flat)
        scores = torch.bmm(q, k_proj.transpose(1, 2)) / math.sqrt(self.dim)
        scores = scores.masked_fill(~val_flat.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1)
        has_any = val_flat.any(dim=-1, keepdim=True).to(attn.dtype)
        pooled = (torch.bmm(attn, v_proj).squeeze(1) * has_any).view(B, S, self.dim)

        hdr_vec = self.encode_header(headers)
        slice_vec = self.fuse(torch.cat([hdr_vec, pooled], dim=-1))
        return slice_vec, note_vecs, valid


class TextMicroHeaderPlanHead(nn.Module):
    """
    6-step causal micro-header predicting slice t's structural, tempo & harmonic plan:
      bar_delta -> ts_id -> tempo_id -> beat_id -> chord_id -> k_count
    Conditioned directly on (h_t + c_text + m_plan) so TS, BPM, and Key/Chord lock cleanly!
    """

    def __init__(self, vocab_cfg: dict, dim: int, slice_enc: TextSliceEncoder):
        super().__init__()
        self.slice_enc = slice_enc
        self.default_bar_steps = 4 * int(vocab_cfg.get("in_beat_resolution", 4))

        self.norm0 = RMSNorm(dim)
        self.bar_head = nn.Linear(dim, MAX_BAR_DELTA + 2)
        self.ts_head = nn.Linear(dim, vocab_cfg["num_ts"])
        self.tempo_head = nn.Linear(dim, vocab_cfg["num_tempo"])
        self.beat_head = nn.Linear(dim, vocab_cfg["num_beat"])
        self.chord_head = nn.Linear(dim, vocab_cfg["num_chord"])
        self.k_head = nn.Linear(dim, K_MAX)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.norm3 = RMSNorm(dim)
        self.norm4 = RMSNorm(dim)
        self.norm5 = RMSNorm(dim)
        self.plan_out = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim))

    def forward(self, h_t: torch.Tensor, c_text: torch.Tensor, m_plan: torch.Tensor, target_headers: torch.Tensor):
        s0 = self.norm0(h_t + c_text + m_plan)
        bar_logits = self.bar_head(s0)

        s1 = self.norm1(s0 + self.slice_enc.bar_emb(target_headers[..., 0].clamp(0, MAX_BAR_DELTA + 1)))
        ts_logits = self.ts_head(s1)

        s2 = self.norm2(s1 + self.slice_enc.ts_emb(target_headers[..., 1]))
        tempo_logits = self.tempo_head(s2)

        s3 = self.norm3(s2 + self.slice_enc.tempo_emb(target_headers[..., 2]))
        beat_logits = self.beat_head(s3)

        s4 = self.norm4(s3 + self.slice_enc.beat_emb(target_headers[..., 3]))
        chord_logits = self.chord_head(s4)

        s5 = self.norm5(s4 + self.slice_enc.chord_emb(target_headers[..., 4]))
        k_logits = self.k_head(s5)

        p_t = self.plan_out(s5 + self.slice_enc.k_emb(target_headers[..., 5].clamp(0, K_MAX)))
        return {
            "bar": bar_logits,
            "ts": ts_logits,
            "tempo": tempo_logits,
            "beat": beat_logits,
            "chord": chord_logits,
            "k": k_logits,
        }, p_t

    @torch.inference_mode()
    def sample(
        self,
        h_t: torch.Tensor,
        c_text: torch.Tensor,
        m_plan: torch.Tensor,
        h_t_uncond: Optional[torch.Tensor] = None,
        c_text_uncond: Optional[torch.Tensor] = None,
        m_plan_uncond: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 0.95,
        clamp_bar: Optional[torch.Tensor] = None,
        clamp_ts: Optional[torch.Tensor] = None,
        clamp_tempo: Optional[torch.Tensor] = None,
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
        chord_bias_mask: Optional[torch.Tensor] = None,
    ):
        use_cfg = (h_t_uncond is not None) and (c_text_uncond is not None) and (cfg_scale != 1.0)

        def _cfg_logits(head, sc, su):
            lc = head(sc).float()
            if use_cfg:
                lu = head(su).float()
                return lu + cfg_scale * (lc - lu)
            return lc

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
        s0 = self.norm0(h_t + c_text + m_plan)
        s0_u = self.norm0(h_t_uncond + c_text_uncond + m_plan_uncond) if use_cfg else None

        # 1. bar_delta
        if clamp_bar is not None:
            bar = clamp_bar
        elif is_first_step:
            bar = torch.ones(B, dtype=torch.long, device=device)
        else:
            bl = _cfg_logits(self.bar_head, s0, s0_u)
            if forbid_eos:
                bl[:, MAX_BAR_DELTA + 1] = float("-inf")
            if prev_beat_pos is not None and cur_bar_steps is not None and beat_id_to_pos is not None:
                valid_same_bar = (beat_id_to_pos[1:][None, :] > prev_beat_pos[:, None]) & (
                    beat_id_to_pos[1:][None, :] < cur_bar_steps[:, None]
                )
                must_advance = ~valid_same_bar.any(dim=-1)
                if must_advance.any():
                    bl[must_advance, 0] = float("-inf")
            bar = _sample(bl)

        # 2. ts_id (strictly locked to t=0 unless rare bar-level change)
        e_bar = self.slice_enc.bar_emb(bar.clamp(0, MAX_BAR_DELTA + 1))
        s1 = self.norm1(s0 + e_bar)
        s1_u = self.norm1(s0_u + e_bar) if use_cfg else None
        if clamp_ts is not None:
            ts = clamp_ts
        elif is_first_step:
            tl = _cfg_logits(self.ts_head, s1, s1_u)
            tl[:, 0] = float("-inf")
            ts = _sample(tl, temp=min(temperature, 0.80))
        else:
            tl = _cfg_logits(self.ts_head, s1, s1_u)
            ts_samp = _sample(tl)
            ts = torch.where(bar == 0, torch.zeros_like(ts_samp), ts_samp)

        eff_bar_steps = cur_bar_steps
        if ts_id_to_bar_steps is not None:
            new_steps = ts_id_to_bar_steps[ts]
            if eff_bar_steps is None:
                eff_bar_steps = torch.where(new_steps > 0, new_steps, torch.full((B,), self.default_bar_steps, dtype=torch.long, device=device))
            else:
                eff_bar_steps = torch.where(new_steps > 0, new_steps, eff_bar_steps)

        # 3. tempo_id (predicted cleanly at t=0, steady tempo=0 on t>0)
        e_ts = self.slice_enc.ts_emb(ts)
        s2 = self.norm2(s1 + e_ts)
        s2_u = self.norm2(s1_u + e_ts) if use_cfg else None
        if clamp_tempo is not None:
            tempo = clamp_tempo
        elif is_first_step:
            tml = _cfg_logits(self.tempo_head, s2, s2_u)
            tml[:, 0] = float("-inf")
            tempo = _sample(tml, temp=min(temperature, 0.75))
        else:
            tempo = torch.zeros(B, dtype=torch.long, device=device)

        # 4. beat_id (strictly forward metric grammar)
        e_tmp = self.slice_enc.tempo_emb(tempo)
        s3 = self.norm3(s2 + e_tmp)
        s3_u = self.norm3(s2_u + e_tmp) if use_cfg else None
        if clamp_beat is not None:
            beat = clamp_beat
        else:
            bl2 = _cfg_logits(self.beat_head, s3, s3_u)
            bl2[:, 0] = float("-inf")
            if beat_id_to_pos is not None and eff_bar_steps is not None:
                bpos = beat_id_to_pos[None, :]
                valid_b = (torch.arange(bl2.shape[1], device=device)[None, :] > 0) & (bpos < eff_bar_steps[:, None])
                if prev_beat_pos is not None and not is_first_step:
                    same_bar = (bar == 0)[:, None]
                    valid_b = valid_b & ((~same_bar) | (bpos > prev_beat_pos[:, None]))
                empty_row = ~valid_b.any(dim=-1)
                if empty_row.any():
                    valid_b[empty_row, 1] = True
                bl2 = bl2.masked_fill(~valid_b, float("-inf"))
            beat = _sample(bl2)

        # 5. chord_id (Harmonic Plan)
        e_beat = self.slice_enc.beat_emb(beat)
        s4 = self.norm4(s3 + e_beat)
        s4_u = self.norm4(s3_u + e_beat) if use_cfg else None
        if clamp_chord is not None:
            chord = clamp_chord
        else:
            cl = _cfg_logits(self.chord_head, s4, s4_u)
            cl[:, 0] = float("-inf")
            if chord_bias_mask is not None:
                cl = cl + chord_bias_mask.to(cl.dtype)
            chord = _sample(cl)

        # 6. k_count
        e_ch = self.slice_enc.chord_emb(chord)
        s5 = self.norm5(s4 + e_ch)
        s5_u = self.norm5(s4_u + e_ch) if use_cfg else None
        if clamp_k is not None:
            k_cnt = clamp_k
        else:
            kl = _cfg_logits(self.k_head, s5, s5_u)
            if min_k is not None:
                idx = torch.arange(K_MAX, device=device).unsqueeze(0) + 1
                kl = kl.masked_fill(idx < min_k.unsqueeze(1), float("-inf"))
            k_cnt = _sample(kl) + 1

        e_k = self.slice_enc.k_emb(k_cnt.clamp(0, K_MAX))
        p_t = self.plan_out(s5 + e_k)
        p_t_u = self.plan_out(s5_u + e_k) if use_cfg else None
        header = torch.stack([bar, ts, tempo, beat, chord, k_cnt], dim=-1)
        return header, p_t, p_t_u, eff_bar_steps


class TextShiKuangModel(nn.Module):
    """
    Text-Conditioned ShiKuang v2:
      - TextSongPlanHead predicting Global Instrument Roster & Tonality Profile from Flan-T5
        (replaces causal m_glob to eliminate teacher-forcing copy shortcuts!)
      - 12-layer Outer Text-Cross-Attended Causal RoPE Time Decoder
      - Text & Plan-Conditioned 6-Token Harmonic/Tempo Micro-Header
      - 4-layer Bidirectional 2D Polyphonic Masked Discrete Diffusion Decoder over K_t x 4
    """

    def __init__(
        self,
        vocab_cfg: dict,
        pitch_id_to_pc: torch.Tensor,
        text_dim: int = 768,
        dim: int = 768,
        time_depth: int = 12,
        diff_depth: int = 4,
        heads: int = 12,
        ff_dim: int = 2048,
        max_slices: int = 512,
        dropout: float = 0.1,
        future_plan_weight: float = 0.10,
        global_plan_weight: float = 0.25,
        full_mask_prob: float = 0.15,
        min_mask_prob: float = 0.10,
        cfg_drop_prob: float = 0.10,
        use_causal_mglob: bool = False,
        use_slice0_event_ce: bool = True,
    ):
        super().__init__()
        self.vocab_cfg = vocab_cfg
        self.dim = dim
        self.max_slices = max_slices
        self.future_plan_weight = future_plan_weight
        self.global_plan_weight = global_plan_weight
        self.full_mask_prob = full_mask_prob
        self.min_mask_prob = min_mask_prob
        self.cfg_drop_prob = cfg_drop_prob
        self.use_causal_mglob = use_causal_mglob
        self.use_slice0_event_ce = use_slice0_event_ce
        self.mid_layer_idx = max(0, round(time_depth / 3) - 1)
        self.drum_inst_id = int(vocab_cfg.get("drum_inst_id", 129))

        cs_mat = torch.zeros(vocab_cfg["num_chord"], 12, dtype=torch.float32)
        ct_mat = torch.zeros(vocab_cfg["num_chord"], 12, dtype=torch.float32)
        for cid in range(vocab_cfg["num_chord"]):
            for pc in CHORD_SCALES.get(cid, range(12)):
                cs_mat[cid, pc] = 1.0
            for pc in CHORD_TONES.get(cid, range(12)):
                ct_mat[cid, pc] = 1.0
        self.register_buffer("chord_scale_mat", cs_mat, persistent=False)
        self.register_buffer("chord_tone_mat", ct_mat, persistent=False)

        # Text Projection + Attention Pooling + Learned Null Text Embedding (for CFG)
        self.text_proj = nn.Sequential(RMSNorm(text_dim), nn.Linear(text_dim, dim))
        self.text_pool_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.text_pool_k = nn.Linear(dim, dim, bias=False)
        self.text_pool_v = nn.Linear(dim, dim, bias=False)
        self.text_pool_norm = RMSNorm(dim)
        self.null_text_ctx = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.null_text_pool = nn.Parameter(torch.randn(1, dim) * 0.02)

        # Text-to-Song Global Plan Head (predicts Instrument Roster + Tonality Pitch-Class Profile)
        self.song_plan_head = TextSongPlanHead(dim, heads, vocab_cfg["num_inst"], dropout)
        self.global_plan_net = nn.Sequential(
            nn.Linear(vocab_cfg["num_inst"] + 12, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            RMSNorm(dim),
        )
        self.global_plan_gate = nn.Parameter(torch.tensor(0.35))

        # Level 1: 2D Slice Encoder + Outer Text-Conditioned Causal RoPE Time Decoder
        self.slice_enc = TextSliceEncoder(vocab_cfg, dim, pitch_id_to_pc, dropout)
        self.sos_slice = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.rope = RotaryEmbedding(dim // heads, max_seq_len=max(2048, max_slices + 64))
        self.time_layers = nn.ModuleList(
            [CausalSelfCrossAttnBlock(dim, heads, ff_dim, dropout) for _ in range(time_depth)]
        )
        self.time_norm = RMSNorm(dim)

        # Level 2: Text & Plan-Conditioned 6-Token Micro-Header & Dynamic Harmonic Plan
        self.header_head = TextMicroHeaderPlanHead(vocab_cfg, dim, self.slice_enc)

        # Future Harmonic Plan Aux Heads (predict chord_{t+1}, chord_{t+4}, chord_{t+8} from h^{(L/3)})
        if future_plan_weight > 0:
            self.future_chord_heads = nn.ModuleList(
                [nn.Linear(dim, vocab_cfg["num_chord"]) for _ in range(3)]
            )
        else:
            self.future_chord_heads = None

        # Dynamic Plan, Text & Voice-Leading CIEM Memory Role Embeddings:
        # 0=h_t, 1=p_t, 2=h_bar, 3=prev_slice_note, 4=m_plan, 5=c_text
        self.mem_role_emb = nn.Embedding(6, dim)
        self.prev_slot_emb = nn.Embedding(K_MAX, dim)

        # Level 3: 4-Layer Bidirectional 2D Polyphonic Diffusion Decoder over K_t x 4
        self.mask_embs = nn.Parameter(torch.randn(4, dim) * 0.02)
        self.slot_emb = nn.Embedding(K_MAX, dim)
        self.attr_emb = nn.Embedding(4, dim)
        self.t_embed = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

        self.diff_layers = nn.ModuleList(
            [InnerTransformerBlock(dim, heads, ff_dim, dropout, causal_sa=False) for _ in range(diff_depth)]
        )
        self.diff_norm = RMSNorm(dim)
        self.inst_out = nn.Linear(dim, vocab_cfg["num_inst"])
        self.pitch_out = nn.Linear(dim, vocab_cfg["num_pitch"])
        self.dur_out = nn.Linear(dim, vocab_cfg["num_dur"])
        self.vel_out = nn.Linear(dim, vocab_cfg["num_vel"])

    def encode_text(self, raw_text_ctx: torch.Tensor, text_mask: Optional[torch.Tensor] = None, apply_cfg_drop: bool = False):
        B, L, _ = raw_text_ctx.shape
        device = raw_text_ctx.device
        t_ctx = self.text_proj(raw_text_ctx)

        if text_mask is None:
            t_mask = torch.ones((B, L), dtype=torch.bool, device=device)
        else:
            t_mask = text_mask.to(dtype=torch.bool, device=device)

        q = self.text_pool_q.expand(B, 1, self.dim)
        kp = self.text_pool_k(t_ctx)
        vp = self.text_pool_v(t_ctx)
        sc = torch.bmm(q, kp.transpose(1, 2)) / math.sqrt(self.dim)
        sc = sc.masked_fill(~t_mask.unsqueeze(1), -1e4)
        attn = F.softmax(sc, dim=-1)
        c_text = self.text_pool_norm(torch.bmm(attn, vp).squeeze(1))

        drop = torch.zeros(B, dtype=torch.bool, device=device)
        if apply_cfg_drop and self.training and self.cfg_drop_prob > 0:
            drop = torch.rand(B, device=device) < self.cfg_drop_prob
            null_ctx = self.null_text_ctx.to(t_ctx.dtype).expand(B, L, self.dim)
            null_pool = self.null_text_pool.to(c_text.dtype).expand(B, self.dim)
            t_ctx = torch.where(drop[:, None, None], null_ctx, t_ctx)
            c_text = torch.where(drop[:, None], null_pool, c_text)
            null_mask = torch.zeros_like(t_mask)
            null_mask[:, 0] = True
            t_mask = torch.where(drop[:, None], null_mask, t_mask)

        return t_ctx, t_mask, c_text, drop

    def get_null_text(self, batch_size: int, seq_len: int, device: torch.device, dtype: torch.dtype):
        t_ctx = self.null_text_ctx.to(device=device, dtype=dtype).expand(batch_size, seq_len, self.dim)
        t_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=device)
        t_mask[:, 0] = True
        c_text = self.null_text_pool.to(device=device, dtype=dtype).expand(batch_size, self.dim)
        m_plan_u = self.global_plan_net(
            torch.zeros((batch_size, self.vocab_cfg["num_inst"] + 12), device=device, dtype=dtype)
        )
        return t_ctx, t_mask, c_text, m_plan_u

    def _extract_song_plan_targets(self, headers: torch.Tensor, notes: torch.Tensor, slice_mask: torch.Tensor):
        """
        100% self-supervised song-level targets from MIDI notes in the training window:
          - gt_inst_active: (B, num_inst) binary multi-hot of active instruments in window
          - gt_pc_prop:     (B, 12) normalized melodic pitch-class distribution (excluding drums)
        """
        B, S, K, _ = notes.shape
        device = notes.device
        num_inst = self.vocab_cfg["num_inst"]
        k_cnt = headers[..., 5].unsqueeze(-1)
        valid = (torch.arange(K, device=device).view(1, 1, K) < k_cnt) & slice_mask.unsqueeze(-1)

        inst_ids = torch.where(valid, notes[..., 0], torch.zeros_like(notes[..., 0]))
        inst_oh = F.one_hot(inst_ids.clamp(0, num_inst - 1), num_classes=num_inst).to(torch.float32)
        inst_oh[..., 0] = 0.0
        gt_inst_active = (inst_oh.sum(dim=(1, 2)) > 0).to(torch.float32)  # (B, num_inst)

        not_drum = valid & (notes[..., 0] != self.drum_inst_id)
        pc_ids = self.slice_enc.pitch_id_to_pc[notes[..., 1]]
        pc_ids = torch.where(not_drum, pc_ids, torch.zeros_like(pc_ids))
        pc_oh = F.one_hot(pc_ids.clamp(0, 12), num_classes=13).to(torch.float32)[..., 1:]
        pc_sum = pc_oh.sum(dim=(1, 2))  # (B, 12)
        has_mel = pc_sum.sum(dim=-1) > 0
        gt_pc_prop = pc_sum / pc_sum.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return gt_inst_active, gt_pc_prop, has_mel

    def _build_memory(self, h_t, p_t, h_bar, m_plan, c_text, prev_note_vecs, prev_note_valid):
        N = h_t.shape[0]
        device = h_t.device
        K = prev_note_vecs.shape[1]
        vl = prev_note_vecs + self.mem_role_emb.weight[3] + self.prev_slot_emb(torch.arange(K, device=device))[None, :, :]
        mem = torch.cat(
            [
                (h_t + self.mem_role_emb.weight[0]).unsqueeze(1),
                (p_t + self.mem_role_emb.weight[1]).unsqueeze(1),
                (h_bar + self.mem_role_emb.weight[2]).unsqueeze(1),
                (m_plan + self.mem_role_emb.weight[4]).unsqueeze(1),
                (c_text + self.mem_role_emb.weight[5]).unsqueeze(1),
                vl,
            ],
            dim=1,
        )
        mask = torch.cat([torch.ones((N, 5), dtype=torch.bool, device=device), prev_note_valid], dim=1)
        return mem, mask

    def _run_diff_forward(self, notes_b, k_b, mask_cell_b, u_b, mem_b, mem_mask_b, K_cap: int):
        N = notes_b.shape[0]
        L = 4 * K_cap
        device = notes_b.device

        e_inst = self.slice_enc.inst_emb(notes_b[:, :, 0])
        e_pitch = self.slice_enc.pitch_emb(notes_b[:, :, 1]) + self.slice_enc.pc_emb(
            self.slice_enc.pitch_id_to_pc[notes_b[:, :, 1]]
        )
        e_dur = self.slice_enc.dur_emb(notes_b[:, :, 2])
        e_vel = self.slice_enc.vel_emb(notes_b[:, :, 3])
        tok_emb = torch.stack([e_inst, e_pitch, e_dur, e_vel], dim=2)

        m_emb = self.mask_embs.view(1, 1, 4, self.dim).expand(N, K_cap, 4, self.dim)
        x_grid = torch.where(mask_cell_b.unsqueeze(-1), m_emb, tok_emb)

        slots = torch.arange(K_cap, device=device)
        attrs = torch.arange(4, device=device)
        x_grid = (
            x_grid
            + self.slot_emb(slots)[None, :, None, :]
            + self.attr_emb(attrs)[None, None, :, :]
            + self.t_embed(u_b.view(N, 1).to(x_grid.dtype)).view(N, 1, 1, self.dim)
        )
        x = x_grid.reshape(N, L, self.dim)

        slot_valid = slots[None, :] < k_b[:, None]
        tok_valid = slot_valid.repeat_interleave(4, dim=1)

        for layer in self.diff_layers:
            x = layer(x, mem_b, self_key_pad_mask=tok_valid, mem_key_pad_mask=mem_mask_b)
        x = self.diff_norm(x).view(N, K_cap, 4, self.dim)

        return (
            self.inst_out(x[:, :, 0, :]),
            self.pitch_out(x[:, :, 1, :]),
            self.dur_out(x[:, :, 2, :]),
            self.vel_out(x[:, :, 3, :]),
        )

    def forward(
        self,
        headers: torch.Tensor,
        notes: torch.Tensor,
        slice_mask: torch.Tensor,
        raw_text_ctx: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ):
        B, S, _ = headers.shape
        device = headers.device

        t_ctx, t_mask, c_text, cfg_drop = self.encode_text(raw_text_ctx, text_mask, apply_cfg_drop=True)
        slice_vec, note_vecs, note_valid = self.slice_enc(headers, notes)

        if self.use_causal_mglob:
            # Ablation T0/+F: Strictly causal running m_glob over slices 0..t-1 (exposes teacher-forcing copy shortcut!)
            num_inst = self.vocab_cfg["num_inst"]
            k_cnt = headers[..., 5].unsqueeze(-1)
            val_k = torch.arange(K_MAX, device=device).view(1, 1, K_MAX) < k_cnt
            i_ids = torch.where(val_k, notes[..., 0], torch.zeros_like(notes[..., 0]))
            i_oh = F.one_hot(i_ids.clamp(0, num_inst - 1), num_classes=num_inst).to(torch.float32)
            i_oh[..., 0] = 0.0
            cum_i = torch.cumsum(i_oh.sum(dim=2), dim=1)
            cum_i = torch.cat([torch.zeros_like(cum_i[:, :1, :]), cum_i[:, :-1, :]], dim=1)
            inst_act = (cum_i > 0).to(torch.float32)

            nd = val_k & (notes[..., 0] != self.drum_inst_id)
            p_ids = torch.where(nd, self.slice_enc.pitch_id_to_pc[notes[..., 1]], torch.zeros_like(notes[..., 1]))
            p_oh = F.one_hot(p_ids.clamp(0, 12), num_classes=13).to(torch.float32)[..., 1:]
            cum_p = torch.cumsum(p_oh.sum(dim=2), dim=1)
            cum_p = torch.cat([torch.zeros_like(cum_p[:, :1, :]), cum_p[:, :-1, :]], dim=1)
            pc_prop = cum_p / cum_p.sum(dim=-1, keepdim=True).clamp(min=1.0)

            m_plan_exp = self.global_plan_net(torch.cat([inst_act, pc_prop], dim=-1).to(slice_vec.dtype))  # (B, S, D)
            loss_roster = slice_vec.new_tensor(0.0)
            loss_key = slice_vec.new_tensor(0.0)
            loss_plan = slice_vec.new_tensor(0.0)
            roster_f1 = 0.0
        else:
            # Text-Guided Global Song Plan (100% self-supervised from MIDI notes; NO causal m_glob shortcut!)
            gt_inst_active, gt_pc_prop, has_mel = self._extract_song_plan_targets(headers, notes, slice_mask)
            roster_logits, key_pc_logits = self.song_plan_head(t_ctx, t_mask)

            keep = ~cfg_drop
            if keep.any():
                loss_roster = 5.0 * F.binary_cross_entropy_with_logits(
                    roster_logits[keep, 1:].float(), gt_inst_active[keep, 1:]
                )
                keep_mel = keep & has_mel
                if keep_mel.any():
                    loss_key = -(gt_pc_prop[keep_mel] * F.log_softmax(key_pc_logits[keep_mel].float(), dim=-1)).sum(dim=-1).mean()
                else:
                    loss_key = roster_logits.new_tensor(0.0)
                with torch.no_grad():
                    pred_bin = (torch.sigmoid(roster_logits[keep, 1:]) >= 0.35).float()
                    gt_bin = gt_inst_active[keep, 1:]
                    tp = (pred_bin * gt_bin).sum()
                    roster_f1 = (2 * tp / (pred_bin.sum() + gt_bin.sum()).clamp(min=1.0)).item()
            else:
                loss_roster = roster_logits.new_tensor(0.0)
                loss_key = roster_logits.new_tensor(0.0)
                roster_f1 = 0.0
            loss_plan = loss_roster + loss_key

            # Scheduled exposure-bias-free plan conditioning: 50% detached predicted plan, 50% GT plan (0 on CFG-drop!)
            pred_inst_p = torch.sigmoid(roster_logits.float()).detach()
            pred_inst_p[:, 0] = 0.0
            pred_pc_p = F.softmax(key_pc_logits.float(), dim=-1).detach()
            if self.training:
                use_pred = (torch.rand(B, device=device) < 0.50).unsqueeze(-1)
                plan_inst = torch.where(use_pred, pred_inst_p, gt_inst_active)
                plan_pc = torch.where(use_pred, pred_pc_p, gt_pc_prop)
            else:
                plan_inst = pred_inst_p
                plan_pc = pred_pc_p
            if cfg_drop.any():
                plan_inst = torch.where(cfg_drop.unsqueeze(-1), torch.zeros_like(plan_inst), plan_inst)
                plan_pc = torch.where(cfg_drop.unsqueeze(-1), torch.zeros_like(plan_pc), plan_pc)

            m_plan = self.global_plan_net(torch.cat([plan_inst, plan_pc], dim=-1).to(slice_vec.dtype))  # (B, D)
            m_plan_exp = m_plan.unsqueeze(1).expand(B, S, self.dim)

        sos = self.sos_slice.expand(B, 1, self.dim) + c_text.unsqueeze(1)
        t_in = torch.cat([sos, slice_vec[:, :-1, :]], dim=1) + self.global_plan_gate * m_plan_exp

        prev_nv = torch.cat([torch.zeros_like(note_vecs[:, :1]), note_vecs[:, :-1]], dim=1)
        prev_valid = torch.cat([torch.zeros_like(note_valid[:, :1]), note_valid[:, :-1]], dim=1)

        x = t_in
        h_mid = None
        for li, layer in enumerate(self.time_layers):
            x, _ = layer(x, self.rope, text_ctx=t_ctx, text_mask=t_mask, kv_cache=None)
            if li == self.mid_layer_idx:
                h_mid = x
        h_all = self.time_norm(x)
        h_bar_all = compute_bar_start_hiddens(h_all, headers[..., 0])

        # Level 2: Text & Plan-Conditioned 6-Token Micro-Header & Harmonic Plan loss
        c_text_exp = c_text.unsqueeze(1).expand(B, S, self.dim)
        hdr_logits, p_all = self.header_head(h_all, c_text_exp, m_plan_exp, headers)
        m_flat = slice_mask.reshape(-1)

        loss_bar = F.cross_entropy(
            hdr_logits["bar"].reshape(-1, MAX_BAR_DELTA + 2)[m_flat],
            headers[..., 0].reshape(-1)[m_flat].clamp(0, MAX_BAR_DELTA + 1),
        )
        # Unbiased sparse-event CE: full sequence CE + slice-0 non-zero conditional CE
        ts_lg = hdr_logits["ts"]
        loss_ts_all = F.cross_entropy(ts_lg.reshape(-1, self.vocab_cfg["num_ts"])[m_flat], headers[..., 1].reshape(-1)[m_flat])
        if self.use_slice0_event_ce:
            ts_t0 = headers[:, 0, 1]
            ts_t0_valid = slice_mask[:, 0] & (ts_t0 > 0)
            loss_ts_t0 = F.cross_entropy(ts_lg[:, 0, 1:][ts_t0_valid], ts_t0[ts_t0_valid] - 1) if ts_t0_valid.any() else loss_ts_all
            loss_ts = 0.5 * loss_ts_all + 0.5 * loss_ts_t0
        else:
            loss_ts = loss_ts_all

        tmp_lg = hdr_logits["tempo"]
        loss_tmp_all = F.cross_entropy(tmp_lg.reshape(-1, self.vocab_cfg["num_tempo"])[m_flat], headers[..., 2].reshape(-1)[m_flat])
        if self.use_slice0_event_ce:
            tmp_t0 = headers[:, 0, 2]
            tmp_t0_valid = slice_mask[:, 0] & (tmp_t0 > 0)
            loss_tmp_t0 = F.cross_entropy(tmp_lg[:, 0, 1:][tmp_t0_valid], tmp_t0[tmp_t0_valid] - 1) if tmp_t0_valid.any() else loss_tmp_all
            loss_tmp = 0.5 * loss_tmp_all + 0.5 * loss_tmp_t0
        else:
            loss_tmp = loss_tmp_all

        loss_beat = F.cross_entropy(hdr_logits["beat"].reshape(-1, self.vocab_cfg["num_beat"])[m_flat], headers[..., 3].reshape(-1)[m_flat])
        loss_chord = F.cross_entropy(hdr_logits["chord"].reshape(-1, self.vocab_cfg["num_chord"])[m_flat], headers[..., 4].reshape(-1)[m_flat])
        loss_k = F.cross_entropy(hdr_logits["k"].reshape(-1, K_MAX)[m_flat], (headers[..., 5].reshape(-1)[m_flat] - 1).clamp(0, K_MAX - 1))
        loss_hdr = (loss_bar + loss_ts + loss_tmp + loss_beat + loss_chord + loss_k) / 6.0

        # Level 3: 2D Polyphonic Slice Masked Diffusion (2-bucket exact speedup)
        h_v = h_all.reshape(B * S, self.dim)[m_flat]
        p_v = p_all.reshape(B * S, self.dim)[m_flat]
        hb_v = h_bar_all.reshape(B * S, self.dim)[m_flat]
        mp_v = m_plan_exp.reshape(B * S, self.dim)[m_flat]
        ct_v = c_text_exp.reshape(B * S, self.dim)[m_flat]
        pnv_v = prev_nv.reshape(B * S, K_MAX, self.dim)[m_flat]
        pval_v = prev_valid.reshape(B * S, K_MAX)[m_flat]
        notes_v = notes.reshape(B * S, K_MAX, 4)[m_flat]
        k_v = headers[..., 5].reshape(-1)[m_flat].clamp(1, K_MAX)

        N_v = h_v.shape[0]
        u = torch.empty(N_v, device=device).uniform_(self.min_mask_prob, 1.0)
        if self.full_mask_prob > 0:
            is_full = torch.rand(N_v, device=device) < self.full_mask_prob
            u = torch.where(is_full, torch.ones_like(u), u)

        def _bucket_diff_loss(sel, K_cap):
            nb = notes_v[sel, :K_cap, :]
            kb = k_v[sel]
            ub = u[sel]
            mem_b, mem_mask_b = self._build_memory(h_v[sel], p_v[sel], hb_v[sel], mp_v[sel], ct_v[sel], pnv_v[sel], pval_v[sel])
            Nb = nb.shape[0]
            slot_valid = torch.arange(K_cap, device=device)[None, :] < kb[:, None]
            rand_m = torch.rand((Nb, K_cap, 4), device=device) < ub.view(Nb, 1, 1)
            mask_cell = rand_m & slot_valid.unsqueeze(-1)
            none_masked = ~mask_cell.view(Nb, -1).any(dim=-1)
            if none_masked.any():
                mask_cell[none_masked, 0, 1] = True

            li, lp, ld, lv = self._run_diff_forward(nb, kb, mask_cell, ub, mem_b, mem_mask_b, K_cap)
            inv_u = (1.0 / ub).view(Nb, 1).expand(Nb, K_cap)
            losses, weights = [], []
            for a_idx, lg in enumerate((li, lp, ld, lv)):
                ma = mask_cell[:, :, a_idx]
                if ma.any():
                    ce = F.cross_entropy(lg[ma], nb[:, :, a_idx][ma], reduction="none")
                    w = inv_u[ma]
                    losses.append((ce * w).sum())
                    weights.append(w.sum())
            if not losses:
                z = h_all.new_tensor(0.0)
                return z, z
            return sum(losses), sum(weights)

        small_sel = k_v <= 8
        large_sel = ~small_sel
        num_loss = h_all.new_tensor(0.0)
        den_w = h_all.new_tensor(0.0)
        if small_sel.any():
            l_s, w_s = _bucket_diff_loss(small_sel, 8)
            num_loss = num_loss + l_s
            den_w = den_w + w_s
        if large_sel.any():
            l_l, w_l = _bucket_diff_loss(large_sel, K_MAX)
            num_loss = num_loss + l_l
            den_w = den_w + w_l
        loss_diff = num_loss / den_w.clamp(min=1.0)

        # Future Harmonic Plan Aux Loss (0.1 * L_fut)
        loss_fut = h_all.new_tensor(0.0)
        if self.future_plan_weight > 0 and self.future_chord_heads is not None and h_mid is not None:
            f_losses = []
            for head, delta in zip(self.future_chord_heads, (1, 4, 8)):
                if S > delta:
                    hm = h_mid[:, :-delta, :]
                    tc = headers[:, delta:, 4]
                    vm = slice_mask[:, delta:] & (tc > 0)
                    if vm.any():
                        f_losses.append(F.cross_entropy(head(hm)[vm], tc[vm]))
            if f_losses:
                loss_fut = sum(f_losses) / len(f_losses)

        total_loss = (
            loss_diff
            + 0.5 * loss_hdr
            + self.future_plan_weight * loss_fut
            + self.global_plan_weight * loss_plan
        )
        return total_loss, {
            "loss": total_loss.detach().item(),
            "diff_ce": loss_diff.detach().item(),
            "hdr_ce": loss_hdr.detach().item(),
            "ts_ce": loss_ts.detach().item(),
            "tempo_ce": loss_tmp.detach().item(),
            "chord_ce": loss_chord.detach().item(),
            "fut_loss": loss_fut.detach().item(),
            "roster_loss": loss_roster.detach().item(),
            "key_loss": loss_key.detach().item(),
            "roster_f1": roster_f1,
        }

    @torch.inference_mode()
    def diffuse_slice(
        self,
        h_t: torch.Tensor,
        p_t: torch.Tensor,
        h_bar: torch.Tensor,
        m_plan: torch.Tensor,
        c_text: torch.Tensor,
        prev_nv: torch.Tensor,
        prev_valid: torch.Tensor,
        k_t: torch.Tensor,
        h_t_u: Optional[torch.Tensor] = None,
        p_t_u: Optional[torch.Tensor] = None,
        h_bar_u: Optional[torch.Tensor] = None,
        m_plan_u: Optional[torch.Tensor] = None,
        c_text_u: Optional[torch.Tensor] = None,
        cfg_scale: float = 1.0,
        steps: int = 4,
        temperature: float = 1.0,
        top_p: float = 0.95,
        schedule: str = "margin",
        corrector_steps: int = 0,
        init_notes: Optional[torch.Tensor] = None,
        locked_mask: Optional[torch.Tensor] = None,
    ):
        B = h_t.shape[0]
        device = h_t.device
        K_cap = int(k_t.max().item())
        use_cfg = (h_t_u is not None) and (cfg_scale != 1.0)

        mem_c, mem_mask_c = self._build_memory(h_t, p_t, h_bar, m_plan, c_text, prev_nv, prev_valid)
        if use_cfg:
            mem_u, mem_mask_u = self._build_memory(h_t_u, p_t_u, h_bar_u, m_plan_u, c_text_u, prev_nv, prev_valid)
            mem_cat = torch.cat([mem_c, mem_u], dim=0)
            mem_mask_cat = torch.cat([mem_mask_c, mem_mask_u], dim=0)
            k_cat = torch.cat([k_t, k_t], dim=0)

        slot_valid = torch.arange(K_cap, device=device)[None, :] < k_t[:, None]
        active_cell = slot_valid.unsqueeze(-1).expand(B, K_cap, 4)

        cur_notes = init_notes[:, :K_cap, :].clone().to(device) if init_notes is not None else torch.zeros((B, K_cap, 4), dtype=torch.long, device=device)
        user_locked = (locked_mask[:, :K_cap, :].clone().to(device) & active_cell) if locked_mask is not None else torch.zeros((B, K_cap, 4), dtype=torch.bool, device=device)
        masked_cell = active_cell & (~user_locked)
        active_total = active_cell.reshape(B, -1).sum(dim=-1).clamp(min=1).float()
        last_scores = torch.ones((B, K_cap, 4), device=device)

        def _forward_logits(cn, mc, u_cur):
            if use_cfg:
                out4 = self._run_diff_forward(
                    torch.cat([cn, cn], dim=0),
                    k_cat,
                    torch.cat([mc, mc], dim=0),
                    torch.cat([u_cur, u_cur], dim=0),
                    mem_cat,
                    mem_mask_cat,
                    K_cap,
                )
                return tuple(
                    lg[B:].float() + cfg_scale * (lg[:B].float() - lg[B:].float())
                    for lg in out4
                )
            return self._run_diff_forward(cn, k_t, mc, u_cur, mem_c, mem_mask_c, K_cap)

        for s in range(steps):
            rem_cnt = masked_cell.reshape(B, -1).sum(dim=-1)
            if (rem_cnt == 0).all():
                break
            u_cur = (rem_cnt.float() / active_total).clamp(self.min_mask_prob, 1.0)
            li, lp, ld, lv = _forward_logits(cur_notes, masked_cell, u_cur)

            cand = torch.zeros_like(cur_notes)
            scores = torch.full((B, K_cap, 4), -1e9, device=device)
            for a_idx, lg in enumerate((li, lp, ld, lv)):
                lg = lg.float() / max(temperature, 1e-4)
                lg[..., 0] = float("-inf")
                lg_f = top_p_filter_2d(lg, top_p)
                probs = F.softmax(lg_f, dim=-1)
                tok = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(B, K_cap)
                cand[:, :, a_idx] = tok
                if schedule == "margin":
                    top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values
                    sc = top2[..., 0] - (top2[..., 1] if top2.shape[-1] > 1 else 0.0)
                else:
                    sc = probs.gather(-1, tok.unsqueeze(-1)).squeeze(-1)
                scores[:, :, a_idx] = sc

            last_scores = torch.where(masked_cell, scores, last_scores)

            if s == steps - 1:
                cur_notes = torch.where(masked_cell, cand, cur_notes)
                masked_cell = torch.zeros_like(masked_cell)
            else:
                rem_steps = steps - s
                scores_m = scores.masked_fill(~masked_cell, -1e9).reshape(B, -1)
                order = torch.argsort(scores_m, dim=-1, descending=True)
                ranks = torch.empty_like(order)
                ranks.scatter_(1, order, torch.arange(K_cap * 4, device=device)[None, :].expand(B, -1))
                n_take = ((rem_cnt + rem_steps - 1) // rem_steps).clamp(min=1)
                take = ((ranks < n_take[:, None]) & masked_cell.reshape(B, -1)).reshape(B, K_cap, 4)
                cur_notes = torch.where(take, cand, cur_notes)
                masked_cell = masked_cell & (~take)

        for _ in range(corrector_steps):
            editable = active_cell & (~user_locked)
            n_edit = editable.reshape(B, -1).sum(dim=-1)
            if (n_edit < 4).all():
                break
            sc_edit = last_scores.masked_fill(~editable, 1e9).reshape(B, -1)
            order_asc = torch.argsort(sc_edit, dim=-1, descending=False)
            ranks_asc = torch.empty_like(order_asc)
            ranks_asc.scatter_(1, order_asc, torch.arange(K_cap * 4, device=device)[None, :].expand(B, -1))
            n_remask = (n_edit // 5).clamp(min=1)
            rm_mask = (ranks_asc < n_remask[:, None]).reshape(B, K_cap, 4) & editable
            u_corr = (n_remask.float() / active_total).clamp(self.min_mask_prob, 1.0)
            li, lp, ld, lv = _forward_logits(cur_notes, rm_mask, u_corr)
            cand = torch.zeros_like(cur_notes)
            for a_idx, lg in enumerate((li, lp, ld, lv)):
                lg = lg.float() / max(temperature * 0.85, 1e-4)
                lg[..., 0] = float("-inf")
                lg_f = top_p_filter_2d(lg, min(top_p, 0.90))
                probs = F.softmax(lg_f, dim=-1)
                cand[:, :, a_idx] = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(B, K_cap)
            cur_notes = torch.where(rm_mask, cand, cur_notes)

        cur_notes = torch.where(active_cell, cur_notes, torch.zeros_like(cur_notes))
        out = torch.zeros((B, K_MAX, 4), dtype=torch.long, device=device)
        out[:, :K_cap, :] = cur_notes
        return out

    @torch.inference_mode()
    def generate(
        self,
        raw_text_ctx: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        max_slices: int = 384,
        target_notes: int = 1024,
        steps: int = 4,
        temperature: float = 1.0,
        top_p: float = 0.96,
        cfg_scale: float = 1.5,
        schedule: str = "margin",
        corrector_steps: int = 0,
        seed: int = 42,
        beat_id_to_pos: Optional[torch.Tensor] = None,
        ts_id_to_bar_steps: Optional[torch.Tensor] = None,
        clamp_tempo_id: Optional[int] = None,
        clamp_chord_id: Optional[int] = None,
        clamp_inst_id: Optional[int] = None,
        clamp_vel_id: Optional[int] = None,
        zero_song_plan: bool = False,
    ):
        torch.manual_seed(seed)
        device = next(self.parameters()).device
        B, L_txt, _ = raw_text_ctx.shape
        use_cfg = cfg_scale != 1.0

        b2p = beat_id_to_pos.to(device) if beat_id_to_pos is not None else None
        ts2bs = ts_id_to_bar_steps.to(device) if ts_id_to_bar_steps is not None else None
        prev_beat_pos = None
        cur_bar_steps = None

        t_ctx_c, t_mask_c, c_text_c, _ = self.encode_text(raw_text_ctx.to(device), text_mask, apply_cfg_drop=False)
        num_inst = self.vocab_cfg["num_inst"]
        cum_inst = torch.zeros((B, num_inst), dtype=torch.float32, device=device)
        cum_pc = torch.zeros((B, 12), dtype=torch.float32, device=device)
        if self.use_causal_mglob or zero_song_plan:
            m_plan_c = self.global_plan_net(torch.zeros((B, num_inst + 12), device=device, dtype=t_ctx_c.dtype))
        else:
            # Predict Global Song Plan (Instrument Roster & Tonality Profile) ONCE from Flan-T5 before t=0!
            roster_logits_c, key_pc_logits_c = self.song_plan_head(t_ctx_c, t_mask_c)
            pred_inst_p = torch.sigmoid(roster_logits_c.float())
            pred_inst_p[:, 0] = 0.0
            if clamp_inst_id is not None:
                pred_inst_p.zero_()
                pred_inst_p[:, clamp_inst_id] = 1.0
            pred_pc_p = F.softmax(key_pc_logits_c.float(), dim=-1)
            m_plan_c = self.global_plan_net(torch.cat([pred_inst_p, pred_pc_p], dim=-1).to(t_ctx_c.dtype))

        if use_cfg:
            t_ctx_u, t_mask_u, c_text_u, m_plan_u = self.get_null_text(B, L_txt, device, t_ctx_c.dtype)
            t_ctx_all = torch.cat([t_ctx_c, t_ctx_u], dim=0)
            t_mask_all = torch.cat([t_mask_c, t_mask_u], dim=0)
            m_plan_all = torch.cat([m_plan_c, m_plan_u], dim=0)
            B_eff = 2 * B
        else:
            t_ctx_u, t_mask_u, c_text_u, m_plan_u = None, None, None, None
            t_ctx_all = t_ctx_c
            t_mask_all = t_mask_c
            m_plan_all = m_plan_c
            B_eff = B

        pre_text_kvs = [layer.precompute_text_kv(t_ctx_all) for layer in self.time_layers]

        cur_in_c = self.sos_slice.expand(B, 1, self.dim) + c_text_c.unsqueeze(1)
        if use_cfg:
            cur_in_u = self.sos_slice.expand(B, 1, self.dim) + c_text_u.unsqueeze(1)
            cur_in = torch.cat([cur_in_c, cur_in_u], dim=0)
        else:
            cur_in = cur_in_c

        cache_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else cur_in.dtype
        n_heads = self.time_layers[0].heads
        h_dim = self.time_layers[0].head_dim
        kv_caches = [
            (
                torch.empty((B_eff, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                torch.empty((B_eff, n_heads, max_slices, h_dim), device=device, dtype=cache_dtype),
                0,
            )
            for _ in self.time_layers
        ]

        prev_nv = torch.zeros((B, K_MAX, self.dim), device=device, dtype=cur_in.dtype)
        prev_valid = torch.zeros((B, K_MAX), dtype=torch.bool, device=device)
        h_bar_c = None
        h_bar_u = None

        gen_headers = []
        gen_notes = []
        note_counts = torch.zeros(B, dtype=torch.long, device=device)

        c_tmp_t = torch.full((B,), clamp_tempo_id, dtype=torch.long, device=device) if clamp_tempo_id is not None else None
        c_ch_t = torch.full((B,), clamp_chord_id, dtype=torch.long, device=device) if clamp_chord_id is not None else None
        init_n = None
        lock_m = None
        if clamp_inst_id is not None or clamp_vel_id is not None:
            init_n = torch.zeros((B, K_MAX, 4), dtype=torch.long, device=device)
            lock_m = torch.zeros((B, K_MAX, 4), dtype=torch.bool, device=device)
            if clamp_inst_id is not None:
                init_n[:, :, 0] = clamp_inst_id
                lock_m[:, :, 0] = True
            if clamp_vel_id is not None:
                init_n[:, :, 3] = clamp_vel_id
                lock_m[:, :, 3] = True

        for t in range(max_slices):
            if self.use_causal_mglob:
                inst_act = (cum_inst > 0).to(torch.float32)
                pc_prop = cum_pc / cum_pc.sum(dim=-1, keepdim=True).clamp(min=1.0)
                m_plan_c = self.global_plan_net(torch.cat([inst_act, pc_prop], dim=-1).to(t_ctx_c.dtype))
                m_plan_all = torch.cat([m_plan_c, m_plan_c], dim=0) if use_cfg else m_plan_c
                if use_cfg:
                    m_plan_u = m_plan_c
            x = cur_in + self.global_plan_gate * m_plan_all.unsqueeze(1)

            new_caches = []
            for li, layer in enumerate(self.time_layers):
                x, nc = layer(
                    x, self.rope, text_mask=t_mask_all, text_kv=pre_text_kvs[li],
                    kv_cache=kv_caches[li], use_cache=True,
                )
                new_caches.append(nc)
            kv_caches = new_caches
            h_all = self.time_norm(x[:, -1, :])

            if use_cfg:
                h_t_c, h_t_u = h_all[:B], h_all[B:]
            else:
                h_t_c, h_t_u = h_all, None

            ct_step = c_tmp_t if (c_tmp_t is not None and t == 0) else (torch.zeros(B, dtype=torch.long, device=device) if c_tmp_t is not None else None)
            hdr_t, p_t_c, p_t_u, cur_bar_steps = self.header_head.sample(
                h_t_c, c_text_c, m_plan_c,
                h_t_uncond=h_t_u, c_text_uncond=c_text_u, m_plan_uncond=m_plan_u, cfg_scale=cfg_scale,
                temperature=temperature, top_p=top_p,
                clamp_tempo=ct_step, clamp_chord=c_ch_t, forbid_eos=True,
                prev_beat_pos=prev_beat_pos, cur_bar_steps=cur_bar_steps,
                beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs, is_first_step=(t == 0),
            )
            if b2p is not None:
                prev_beat_pos = b2p[hdr_t[:, 3]]

            if h_bar_c is None:
                h_bar_c = h_t_c
                h_bar_u = h_t_u
            else:
                is_new_bar = (hdr_t[:, 0] > 0).unsqueeze(-1)
                h_bar_c = torch.where(is_new_bar, h_t_c, h_bar_c)
                if use_cfg:
                    h_bar_u = torch.where(is_new_bar, h_t_u, h_bar_u)

            notes_t = self.diffuse_slice(
                h_t=h_t_c, p_t=p_t_c, h_bar=h_bar_c, m_plan=m_plan_c, c_text=c_text_c,
                prev_nv=prev_nv, prev_valid=prev_valid, k_t=hdr_t[:, 5],
                h_t_u=h_t_u, p_t_u=p_t_u, h_bar_u=h_bar_u, m_plan_u=m_plan_u, c_text_u=c_text_u,
                cfg_scale=cfg_scale, steps=steps, temperature=temperature, top_p=top_p,
                schedule=schedule, corrector_steps=corrector_steps,
                init_notes=init_n, locked_mask=lock_m,
            )

            gen_headers.append(hdr_t.cpu())
            gen_notes.append(notes_t.cpu())
            note_counts += hdr_t[:, 5]
            if (note_counts >= target_notes).all():
                break

            if self.use_causal_mglob:
                k_cur = hdr_t[:, 5].unsqueeze(-1)
                val_cur = torch.arange(K_MAX, device=device).unsqueeze(0) < k_cur
                i_cur = torch.where(val_cur, notes_t[:, :, 0], torch.zeros_like(notes_t[:, :, 0]))
                i_oh = F.one_hot(i_cur.clamp(0, num_inst - 1), num_classes=num_inst).float()
                i_oh[..., 0] = 0.0
                cum_inst = cum_inst + i_oh.sum(dim=1)
                nd_cur = val_cur & (notes_t[:, :, 0] != self.drum_inst_id)
                pc_cur = torch.where(nd_cur, self.slice_enc.pitch_id_to_pc[notes_t[:, :, 1]], torch.zeros_like(notes_t[:, :, 1]))
                pc_oh = F.one_hot(pc_cur.clamp(0, 12), num_classes=13).float()[..., 1:]
                cum_pc = cum_pc + pc_oh.sum(dim=1)

            next_slice, nv_t, val_t = self.slice_enc(hdr_t.unsqueeze(1), notes_t.unsqueeze(1))
            prev_nv = nv_t[:, 0]
            prev_valid = val_t[:, 0]
            cur_in = torch.cat([next_slice, next_slice], dim=0) if use_cfg else next_slice

        return torch.stack(gen_headers, dim=1), torch.stack(gen_notes, dim=1)
