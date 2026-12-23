#!/usr/bin/env python3
"""
Train and evaluate parameter-matched (~127M) 1D symbolic music baselines on the
EXACT same SOD train/val split (4,751 / 250, seed=42) and unified eval_sod_suite.py:
  1. REMI   (Huang & Yang, ACM MM 2020): Flattened 1D event sequence AR Transformer
  2. CPWord (Hsiao et al., AAAI 2021):   Compound Word Transformer (concat embed + type-guided parallel heads)
  3. MMT    (Dong et al., ICASSP 2023):  Multitrack Music Transformer (sum embed + independent parallel heads)

All three share the exact modern RoPE + RMSNorm + SwiGLU + Flash SDPA + Zero-Copy Static KV-Cache
backbone (~127.6M params, 18 layers, dim=768) for maximum fairness and speed.
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from Amadeus.symbolic_encoding import decoding_utils
from data_representation import vocab_utils
from shikuang.metrics import evaluate_midi_dir
from shikuang.metrics import save_pianoroll_comparison
from shikuang.model import CausalSelfAttnBlock, RMSNorm, RotaryEmbedding, top_p_filter_2d


# ---------------------------------------------------------------------------
# Lossless REMI flat tokenization <-> nb5 (L, 5)
# ---------------------------------------------------------------------------
class REMIFlatCodec:
    def __init__(self, vocab: vocab_utils.MusicTokenVocabNB):
        self.vocab = vocab
        sizes = vocab.get_vocab_size()  # dict: {'type', 'beat', 'instrument', 'pitch', 'duration'}
        self.sizes = [int(sizes[f]) for f in vocab.feature_list]
        self.offsets = [0]
        for s in self.sizes[:-1]:
            self.offsets.append(self.offsets[-1] + s)
        self.vocab_size = sum(self.sizes)

        t_e2i = vocab.event2idx["type"]
        self.sos_type = int(t_e2i["SOS"])
        self.eos_type = int(t_e2i["EOS"])
        self.sss_type = int(t_e2i["SSS"])
        self.empty_bar_type = int(t_e2i["Empty_Bar"])
        self.sos_flat = self.offsets[0] + self.sos_type
        self.eos_flat = self.offsets[0] + self.eos_type

    def encode(self, arr: np.ndarray) -> np.ndarray:
        """Convert nb5 (L, 5) -> 1D flat REMI token IDs."""
        ot, ob, oi, op, od = self.offsets
        out = []
        last_inst = -1
        for row in arr:
            t, b, i, p, d = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
            if t == self.sos_type or t == self.eos_type or t == self.empty_bar_type:
                out.append(ot + t)
                continue
            if t != self.sss_type:
                out.append(ot + t)
                if b > 0:
                    out.append(ob + b)
            if i > 0 and i != last_inst:
                out.append(oi + i)
                last_inst = i
            if p > 0:
                out.append(op + p)
            if d > 0:
                out.append(od + d)
        return np.array(out, dtype=np.int32)

    def decode(self, flat_ids: np.ndarray, max_notes: int = 1024) -> np.ndarray:
        """Convert 1D flat REMI token IDs -> nb5 (N, 5) for exact MidiDecoder4NB rendering."""
        ot, ob, oi, op, od = self.offsets
        st, sb, si, sp, sd = self.sizes
        rows = [[self.sos_type, 0, 0, 0, 0]]
        cur_type = self.sss_type
        cur_beat = 1
        cur_inst = 1
        pending_pitch = 0
        notes_emitted = 0

        for tok in flat_ids:
            tok = int(tok)
            if tok < ob:
                t = tok - ot
                if t == self.sos_type:
                    continue
                if t == self.eos_type:
                    break
                if t == self.empty_bar_type:
                    rows.append([self.empty_bar_type, 0, 0, 0, 0])
                    cur_type = self.sss_type
                    pending_pitch = 0
                elif t > 0:
                    cur_type = t
                    pending_pitch = 0
            elif tok < oi:
                b = tok - ob
                if b > 0:
                    cur_beat = b
            elif tok < op:
                i = tok - oi
                if i > 0:
                    cur_inst = i
            elif tok < od:
                p = tok - op
                if p > 0:
                    pending_pitch = p
            else:
                d = tok - od
                if d > 0 and pending_pitch > 0:
                    rows.append([cur_type, cur_beat, cur_inst, pending_pitch, d])
                    cur_type = self.sss_type
                    pending_pitch = 0
                    notes_emitted += 1
                    if notes_emitted >= max_notes:
                        break
        rows.append([self.eos_type, 0, 0, 0, 0])
        return np.array(rows, dtype=np.int64)


# ---------------------------------------------------------------------------
# Datasets (Exact SOD 4,751 / 250 seed=42 split)
# ---------------------------------------------------------------------------
class CompoundSODDataset(Dataset):
    def __init__(self, tunes, eos_row, seq_len: int = 1024, is_train: bool = True):
        self.tunes = tunes
        self.eos_row = np.array(eos_row, dtype=np.int64)
        self.seq_len = seq_len
        self.is_train = is_train
        if is_train:
            self.index_map = []
            for idx, (arr, _) in enumerate(tunes):
                n_chunks = max(1, min(4, len(arr) // max(seq_len // 2, 1)))
                self.index_map.extend([idx] * n_chunks)
        else:
            self.index_map = list(range(len(tunes)))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, i):
        arr, _ = self.tunes[self.index_map[i]]
        L = len(arr)
        need = self.seq_len + 1
        if L <= need:
            seg = np.zeros((need, 5), dtype=np.int64)
            seg[:L] = arr
            seg[L:] = self.eos_row
            mask = np.zeros(need, dtype=np.bool_)
            mask[:L] = True
        else:
            if not self.is_train or random.random() < 0.35:
                start = 0
            else:
                start = random.randint(0, L - need)
            seg = arr[start : start + need].astype(np.int64)
            mask = np.ones(need, dtype=np.bool_)
        return torch.from_numpy(seg[:-1]), torch.from_numpy(seg[1:]), torch.from_numpy(mask[1:])


class REMISODDataset(Dataset):
    def __init__(self, flat_tunes, eos_flat: int, seq_len: int = 2048, is_train: bool = True):
        self.tunes = flat_tunes
        self.eos_flat = eos_flat
        self.seq_len = seq_len
        self.is_train = is_train
        if is_train:
            self.index_map = []
            for idx, arr in enumerate(flat_tunes):
                n_chunks = max(1, min(4, len(arr) // max(seq_len // 2, 1)))
                self.index_map.extend([idx] * n_chunks)
        else:
            self.index_map = list(range(len(flat_tunes)))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, i):
        arr = self.tunes[self.index_map[i]]
        L = len(arr)
        need = self.seq_len + 1
        if L <= need:
            seg = np.full(need, self.eos_flat, dtype=np.int64)
            seg[:L] = arr
            mask = np.zeros(need, dtype=np.bool_)
            mask[:L] = True
        else:
            if not self.is_train or random.random() < 0.35:
                start = 0
            else:
                start = random.randint(0, L - need)
            seg = arr[start : start + need].astype(np.int64)
            mask = np.ones(need, dtype=np.bool_)
        return torch.from_numpy(seg[:-1]), torch.from_numpy(seg[1:]), torch.from_numpy(mask[1:])


# ---------------------------------------------------------------------------
# Unified Parameter-Matched (~127.6M) 1D Models: REMI, CPWord, MMT
# ---------------------------------------------------------------------------
class REMIModel(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 768, depth: int = 18, heads: int = 12, ff_dim: int = 2048, max_len: int = 4096, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size
        self.emb = nn.Embedding(vocab_size, dim)
        self.rope = RotaryEmbedding(dim // heads, max_seq_len=max_len)
        self.layers = nn.ModuleList([CausalSelfAttnBlock(dim, heads, ff_dim, dropout) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
        h = self.emb(x)
        for layer in self.layers:
            h, _ = layer(h, self.rope, kv_cache=None, use_cache=False)
        logits = self.lm_head(self.norm(h))
        loss = F.cross_entropy(logits[mask], y[mask])
        return loss, {"loss": loss.detach().item()}

    @torch.inference_mode()
    def generate(self, codec: REMIFlatCodec, batch_size: int = 1, target_notes: int = 1024, max_tokens: int = 3800, temperature: float = 1.0, top_p: float = 0.98, seed: int = 42):
        torch.manual_seed(seed)
        device = next(self.parameters()).device
        cache_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else next(self.parameters()).dtype
        n_heads = self.layers[0].heads
        h_dim = self.layers[0].head_dim
        kv_caches = [
            (
                torch.empty((batch_size, n_heads, max_tokens, h_dim), device=device, dtype=cache_dtype),
                torch.empty((batch_size, n_heads, max_tokens, h_dim), device=device, dtype=cache_dtype),
                0,
            )
            for _ in self.layers
        ]
        cur = torch.full((batch_size, 1), codec.sos_flat, dtype=torch.long, device=device)
        out_toks = [cur.cpu()]
        dur_lo = codec.offsets[4]
        note_cnt = torch.zeros(batch_size, dtype=torch.long, device=device)

        for _ in range(max_tokens - 1):
            h = self.emb(cur)
            new_caches = []
            for li, layer in enumerate(self.layers):
                h, nc = layer(h, self.rope, kv_cache=kv_caches[li], use_cache=True)
                new_caches.append(nc)
            kv_caches = new_caches
            logits = self.lm_head(self.norm(h[:, -1, :])).float() / max(temperature, 1e-4)
            logits[:, codec.eos_flat] = float("-inf")
            logits[:, codec.sos_flat] = float("-inf")
            logits = top_p_filter_2d(logits, top_p)
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)  # (B, 1)
            out_toks.append(nxt.cpu())
            cur = nxt
            note_cnt += (nxt.squeeze(-1) >= dur_lo).long()
            if (note_cnt >= target_notes).all():
                break
        return torch.cat(out_toks, dim=1)


class Compound1DModel(nn.Module):
    """
    mode='cpword' (Hsiao et al., AAAI 2021): Concat attribute embeddings + Type-guided parallel heads.
    mode='mmt'    (Dong et al., ICASSP 2023): Summed attribute embeddings + Independent parallel heads.
    """

    def __init__(self, mode: str, vocab_sizes: list, dim: int = 768, depth: int = 18, heads: int = 12, ff_dim: int = 2048, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        assert mode in ("cpword", "mmt")
        self.mode = mode
        self.vocab_sizes = [int(v) for v in vocab_sizes]
        self.dim = dim

        if mode == "cpword":
            sub_d = 160
            self.embs = nn.ModuleList([nn.Embedding(v, sub_d) for v in self.vocab_sizes])
            self.in_proj = nn.Linear(sub_d * 5, dim)
            self.type_cond_emb = nn.Embedding(self.vocab_sizes[0], 128)
            self.type_fuse = nn.Sequential(nn.Linear(dim + 128, dim), nn.SiLU(), RMSNorm(dim))
        else:
            self.embs = nn.ModuleList([nn.Embedding(v, dim) for v in self.vocab_sizes])
            self.in_proj = None
            self.type_cond_emb = None
            self.type_fuse = None

        self.rope = RotaryEmbedding(dim // heads, max_seq_len=max_len)
        self.layers = nn.ModuleList([CausalSelfAttnBlock(dim, heads, ff_dim, dropout) for _ in range(depth)])
        self.norm = RMSNorm(dim)
        self.heads_out = nn.ModuleList([nn.Linear(dim, v) for v in self.vocab_sizes])

    def _embed(self, x: torch.Tensor):
        if self.mode == "cpword":
            parts = [self.embs[a](x[..., a]) for a in range(5)]
            return self.in_proj(torch.cat(parts, dim=-1))
        else:
            s = self.embs[0](x[..., 0])
            for a in range(1, 5):
                s = s + self.embs[a](x[..., a])
            return s

    def forward(self, x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor):
        h = self._embed(x)
        for layer in self.layers:
            h, _ = layer(h, self.rope, kv_cache=None, use_cache=False)
        h = self.norm(h)

        l_type = self.heads_out[0](h)
        loss_0 = F.cross_entropy(l_type[mask], y[..., 0][mask])
        if self.mode == "cpword":
            hc = self.type_fuse(torch.cat([h, self.type_cond_emb(y[..., 0])], dim=-1))
        else:
            hc = h
        losses = [loss_0]
        for a in range(1, 5):
            la = self.heads_out[a](hc)
            losses.append(F.cross_entropy(la[mask], y[..., a][mask]))
        loss = sum(losses) / 5.0
        return loss, {"loss": loss.detach().item(), "type_ce": loss_0.detach().item(), "pitch_ce": losses[3].detach().item()}

    @torch.inference_mode()
    def generate(self, sos_row: list, eos_type: int, batch_size: int = 1, max_steps: int = 1024, temperature: float = 1.0, top_p: float = 0.98, seed: int = 42):
        torch.manual_seed(seed)
        device = next(self.parameters()).device
        cache_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else next(self.parameters()).dtype
        n_heads = self.layers[0].heads
        h_dim = self.layers[0].head_dim
        kv_caches = [
            (
                torch.empty((batch_size, n_heads, max_steps + 2, h_dim), device=device, dtype=cache_dtype),
                torch.empty((batch_size, n_heads, max_steps + 2, h_dim), device=device, dtype=cache_dtype),
                0,
            )
            for _ in self.layers
        ]
        cur = torch.tensor(sos_row, dtype=torch.long, device=device).view(1, 1, 5).expand(batch_size, 1, 5)
        outs = [cur.cpu()]

        def _samp(lg):
            lg = top_p_filter_2d(lg.float() / max(temperature, 1e-4), top_p)
            return torch.multinomial(F.softmax(lg, dim=-1), 1).squeeze(-1)

        for _ in range(max_steps - 1):
            h = self._embed(cur)
            new_caches = []
            for li, layer in enumerate(self.layers):
                h, nc = layer(h, self.rope, kv_cache=kv_caches[li], use_cache=True)
                new_caches.append(nc)
            kv_caches = new_caches
            h_last = self.norm(h[:, -1, :])  # (B, D)

            lt = self.heads_out[0](h_last).clone()
            lt[:, eos_type] = float("-inf")
            lt[:, 0] = float("-inf")
            t_tok = _samp(lt)

            hc = self.type_fuse(torch.cat([h_last, self.type_cond_emb(t_tok)], dim=-1)) if self.mode == "cpword" else h_last
            toks = [t_tok]
            for a in range(1, 5):
                toks.append(_samp(self.heads_out[a](hc)))
            nxt = torch.stack(toks, dim=-1).unsqueeze(1)  # (B, 1, 5)
            outs.append(nxt.cpu())
            cur = nxt

        eos_t = torch.tensor([eos_type, 0, 0, 0, 0], dtype=torch.long).view(1, 1, 5).expand(batch_size, 1, 5)
        outs.append(eos_t)
        return torch.cat(outs, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=("remi", "cpword", "mmt"))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--dataset_name", type=str, default="SOD")
    parser.add_argument("--in_beat_resolution", type=int, default=12)
    parser.add_argument("--vocab_path", type=Path, default=Path("vocab/vocab_SOD/vocab_SOD_nb5.json"))
    parser.add_argument("--tuneidx_dir", type=Path, default=Path("dataset/represented_data/tuneidx/tuneidx_SOD/nb5"))
    parser.add_argument("--gt_val_dir", type=Path, default=Path("outputs/sod_amadeus_127m/gt_val_samples"))
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--ff_dim", type=int, default=2048)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=3000)
    parser.add_argument("--warmup_steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--num_gen", type=int, default=64)
    parser.add_argument("--gen_temp", type=float, default=1.0)
    parser.add_argument("--gen_top_p", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = args.vocab_path
    vocab = vocab_utils.MusicTokenVocabNB(in_vocab_file_path=vocab_path, event_data=None, encoding_scheme="nb", num_features=5)
    decoder = decoding_utils.MidiDecoder4NB(vocab=vocab, in_beat_resolution=args.in_beat_resolution, dataset_name=args.dataset_name)

    # Exact same train/val split as pack_sod_2d.py (load exact piece names from slices2d if present!)
    tuneidx_dir = args.tuneidx_dir
    slices2d_dir = Path(f"dataset/represented_data/slices2d_{args.dataset_name}")
    if (slices2d_dir / "train_slices2d.npz").exists() and (slices2d_dir / "val_slices2d.npz").exists():
        tr_names = np.load(slices2d_dir / "train_slices2d.npz", allow_pickle=True)["names"].tolist()
        va_names = np.load(slices2d_dir / "val_slices2d.npz", allow_pickle=True)["names"].tolist()
        train_tunes, val_tunes = [], []
        for nm in tr_names:
            f = tuneidx_dir / f"{nm}.npz"
            if f.exists():
                train_tunes.append((np.load(f)["arr_0"], nm))
        for nm in va_names:
            f = tuneidx_dir / f"{nm}.npz"
            if f.exists():
                val_tunes.append((np.load(f)["arr_0"], nm))
        print(f"Loaded EXACT 2D-matched {args.dataset_name} split -> train={len(train_tunes)}, val={len(val_tunes)}", flush=True)
    else:
        npz_files = sorted(tuneidx_dir.glob("*.npz"))
        tunes = []
        for f in npz_files:
            try:
                arr = np.load(f)["arr_0"]
                if arr.ndim == 2 and arr.shape[1] == 5 and len(arr) >= 64:
                    tunes.append((arr, f.stem))
            except Exception:
                continue
        rng = random.Random(42)
        rng.shuffle(tunes)
        n_val = max(100, int(0.05 * len(tunes)))
        val_tunes = tunes[:n_val]
        train_tunes = tunes[n_val:]
        print(f"Loaded {len(tunes)} {args.dataset_name} tunes -> train={len(train_tunes)}, val={len(val_tunes)}", flush=True)

    # Ensure shared GT validation reference MIDIs exist (first 64 val pieces, up to 1024 notes)
    args.gt_val_dir.mkdir(parents=True, exist_ok=True)
    if len(list(args.gt_val_dir.glob("*.mid"))) < 32:
        print(f"Rendering 64 GT val reference MIDIs to {args.gt_val_dir}...", flush=True)
        for idx, (arr, _name) in enumerate(val_tunes[:64]):
            out_mid = args.gt_val_dir / f"gt_{idx:03d}.mid"
            if not out_mid.exists():
                seq = torch.LongTensor(arr[:1024].astype(np.int64)).unsqueeze(0)
                try:
                    decoder(seq, output_path=None).dump(str(out_mid))
                except Exception:
                    continue

    codec = REMIFlatCodec(vocab)
    if args.model == "remi":
        print(f"Encoding flat REMI tokens (V={codec.vocab_size}, seq_len={args.seq_len})...", flush=True)
        tr_flat = [codec.encode(a) for a, _ in train_tunes]
        va_flat = [codec.encode(a) for a, _ in val_tunes]
        train_ds = REMISODDataset(tr_flat, codec.eos_flat, seq_len=args.seq_len, is_train=True)
        val_ds = REMISODDataset(va_flat, codec.eos_flat, seq_len=args.seq_len, is_train=False)
        model = REMIModel(codec.vocab_size, dim=args.dim, depth=args.depth, heads=args.heads, ff_dim=args.ff_dim, max_len=max(4096, args.seq_len + 2048)).to(device)
    else:
        eos_row = vocab.eos_token[0]
        train_ds = CompoundSODDataset(train_tunes, eos_row, seq_len=args.seq_len, is_train=True)
        val_ds = CompoundSODDataset(val_tunes, eos_row, seq_len=args.seq_len, is_train=False)
        vsizes = [int(vocab.get_vocab_size()[f]) for f in vocab.feature_list]
        model = Compound1DModel(args.model, vsizes, dim=args.dim, depth=args.depth, heads=args.heads, ff_dim=args.ff_dim, max_len=max(2048, args.seq_len + 64)).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Built {args.model.upper()} model: {n_params/1e6:.2f}M params", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))

    def get_lr(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(1, args.warmup_steps)
        prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return args.lr * 0.05 + args.lr * 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best_val = float("inf")
    step = 0
    micro = 0
    acc = {}
    history = []
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    model.train()

    while step < args.max_steps:
        for xb, yb, mb in train_loader:
            xb, yb, mb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), mb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, md = model(xb, yb, mb)
            (loss / args.grad_accum).backward()
            for k, v in md.items():
                acc[k] = acc.get(k, 0.0) + v / args.grad_accum
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                lr = get_lr(step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 200 == 0 or step == 1:
                    el = time.time() - t0
                    mem = torch.cuda.max_memory_allocated() / 1e9
                    mstr = " ".join([f"{k}={v:.4f}" for k, v in acc.items()])
                    print(f"step {step:5d}/{args.max_steps} | {mstr} | lr={lr:.2e} | {step/max(el,1e-6):.2f} steps/s | mem={mem:.2f}GB", flush=True)
                    history.append({"step": step, "elapsed_s": el, **acc})
                acc = {}
                if step % args.eval_every == 0 or step == args.max_steps:
                    model.eval()
                    vt, vc = {}, 0
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for vx, vy, vm in val_loader:
                            vx, vy, vm = vx.to(device), vy.to(device), vm.to(device)
                            _, vmd = model(vx, vy, vm)
                            for k, v in vmd.items():
                                vt[k] = vt.get(k, 0.0) + v
                            vc += 1
                    vavg = {k: v / max(vc, 1) for k, v in vt.items()}
                    print(f"  [VAL step {step}] " + " ".join([f"{k}={v:.4f}" for k, v in vavg.items()]), flush=True)
                    history.append({"step": step, "val": vavg})
                    if vavg["loss"] < best_val:
                        best_val = vavg["loss"]
                        torch.save({"step": step, "model": model.state_dict(), "val_loss": best_val}, args.out_dir / "best.pt")
                    model.train()
                if step >= args.max_steps:
                    break

    train_time_s = round(time.time() - t0, 2)
    ckpt = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"\nLoaded best checkpoint (step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f})", flush=True)

    # 1. Measure 5-seed B=1 single-stream speed (notes/s)
    sos_row = [int(x) for x in vocab.sos_token[0]]
    eos_type = int(vocab.event2idx["type"]["EOS"])
    print("\n=== Measuring B=1 single-stream speed (5-seed average) ===", flush=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if args.model == "remi":
            model.generate(codec, batch_size=1, target_notes=64, max_tokens=256, seed=1)
        else:
            model.generate(sos_row, eos_type, batch_size=1, max_steps=64, seed=1)
        torch.cuda.synchronize()
        tot_n, tot_el = 0, 0.0
        for sd in range(10, 15):
            ts0 = time.perf_counter()
            if args.model == "remi":
                seq = model.generate(codec, batch_size=1, target_notes=512, max_tokens=2200, temperature=args.gen_temp, top_p=args.gen_top_p, seed=sd)
                torch.cuda.synchronize()
                tot_el += time.perf_counter() - ts0
                nb5 = codec.decode(seq[0].numpy(), max_notes=512)
                tot_n += max(len(nb5) - 2, 1)
            else:
                seq = model.generate(sos_row, eos_type, batch_size=1, max_steps=512, temperature=args.gen_temp, top_p=args.gen_top_p, seed=sd)
                torch.cuda.synchronize()
                tot_el += time.perf_counter() - ts0
                tot_n += 512
    b1_nps = round(tot_n / tot_el, 2)
    print(f"  B=1 {args.model.upper()}: {b1_nps:.2f} notes/s ({tot_n} notes in {tot_el:.2f}s)", flush=True)

    # 2. Generate N=64 unconditional pieces (target 1024 notes) & evaluate on unified suite
    gen_dir = args.out_dir / f"gen_{args.model.upper()}"
    gen_dir.mkdir(parents=True, exist_ok=True)
    idx_out = 0
    bs_g = 16
    for start in range(0, args.num_gen, bs_g):
        cur_bs = min(bs_g, args.num_gen - start)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.model == "remi":
                seqs = model.generate(codec, batch_size=cur_bs, target_notes=1024, max_tokens=3800, temperature=args.gen_temp, top_p=args.gen_top_p, seed=args.seed + 1000 + start)
            else:
                seqs = model.generate(sos_row, eos_type, batch_size=cur_bs, max_steps=1024, temperature=args.gen_temp, top_p=args.gen_top_p, seed=args.seed + 1000 + start)
        for bi in range(cur_bs):
            try:
                if args.model == "remi":
                    nb5 = codec.decode(seqs[bi].numpy(), max_notes=1024)
                    t_seq = torch.from_numpy(nb5).unsqueeze(0)
                else:
                    t_seq = seqs[bi : bi + 1]
                midi_obj = decoder(t_seq, output_path=None)
                midi_obj.dump(str(gen_dir / f"sod_{idx_out:03d}.mid"))
            except Exception as e:
                print(f"  [WARN] sample {idx_out} decode failed: {e}", flush=True)
            idx_out += 1

    _, gt_dists = evaluate_midi_dir(args.gt_val_dir, gt_dists=None)
    stats, _ = evaluate_midi_dir(gen_dir, gt_dists=gt_dists)
    print(
        f"  [{args.model.upper():7s}] valid={stats.get('n_valid',0)}/{stats.get('n_total',0)} | "
        f"SC={stats['sc']:.4f} PE={stats['pe']:.4f} PCE={stats['pce']:.4f} | "
        f"GC={stats['gc']:.4f} Cons={stats['consonance']:.4f} Poly={stats['poly']:.2f} Inst={stats['insts']:.2f} PR={stats['pr']:.1f} | "
        f"OA_PC={stats['oa_pc']:.3f} OA_Pi={stats['oa_pitch']:.3f} OA_Du={stats['oa_dur']:.3f} OA_Po={stats['oa_poly']:.3f} OA_In={stats['oa_inst']:.3f} -> OA_Avg={stats['oa_avg']:.4f}",
        flush=True,
    )

    p0 = gen_dir / "sod_000.mid"
    if p0.exists():
        save_pianoroll_comparison([p0], [f"{args.model.upper()} 127M ({args.dataset_name})"], args.out_dir / "sample0_pianoroll.png")

    summary = {
        "model": args.model,
        "n_params": n_params,
        "best_step": ckpt["step"],
        "best_val_loss": ckpt["val_loss"],
        "train_time_s": train_time_s,
        "b1_speed_notes_per_sec": b1_nps,
        "uncond_eval": stats,
    }
    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved complete results to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
