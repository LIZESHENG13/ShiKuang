#!/usr/bin/env python3
"""
Train & Evaluate Text-Conditioned ShiKuang v2 on MidiCaps (151,283 train songs,
strictly zero-overlap with 16,838 held-out test_set == True prompts).

Supports both single-GPU and multi-GPU DDP (torchrun --nproc_per_node=2) for 2x speedup!
Evaluates apples-to-apples against official Amadeus-S on the EXACT same 200 held-out
MidiCaps test_set == True prompts (seed=42) via eval_text2midi.py!
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import copy
import datetime
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import T5EncoderModel, T5Tokenizer

from eval_text2midi import aggregate_metrics, eval_single_midi, normalize_key, save_pianoroll_comparison
from shikuang.text_model import TextShiKuangModel
from shikuang.midicaps_data import (
    CHORD_NAMES,
    K_MAX,
    VEL_BINS,
    load_midicaps_vocab_cfg,
    slices_to_midi_midicaps,
    tempo_to_id,
    ts_to_bar_steps,
)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9985):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())


class MidiCaps2DDataset(Dataset):
    """Mmap-backed zero-RAM-overhead dataset of 2D Sparse-Onset Slices + Captions."""

    def __init__(
        self,
        data_dir: Path,
        indices: list,
        slice_len: int = 512,
        is_train: bool = True,
        p_start0: float = 0.5,
    ):
        self.data_dir = Path(data_dir)
        self.indices = indices
        self.slice_len = slice_len
        self.is_train = is_train
        self.p_start0 = p_start0

        self.headers = np.load(self.data_dir / "headers.npy", mmap_mode="r")
        self.notes = np.load(self.data_dir / "notes.npy", mmap_mode="r")
        self.slice_offsets = np.load(self.data_dir / "slice_offsets.npy")
        self.note_offsets = np.load(self.data_dir / "note_offsets.npy")

        self.captions = []
        with open(self.data_dir / "meta.jsonl", "r") as f:
            for line in f:
                self.captions.append(json.loads(line)["caption"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        song_i = self.indices[idx]
        s0 = int(self.slice_offsets[song_i])
        s1 = int(self.slice_offsets[song_i + 1])
        L_song = s1 - s0
        S = self.slice_len

        if L_song <= S:
            a = s0
            L = L_song
        elif not self.is_train:
            a = s0
            L = S
        else:
            if random.random() < self.p_start0:
                a = s0
            else:
                max_start = s1 - S
                cand = random.randint(s0, max_start)
                hdr_slice = self.headers[cand : min(cand + 16, max_start + 1), 0]
                bar_pos = np.where(hdr_slice > 0)[0]
                a = cand + int(bar_pos[0]) if len(bar_pos) > 0 else cand
            L = S

        win_hdr = np.zeros((S, 6), dtype=np.int64)
        win_notes = np.zeros((S, K_MAX, 4), dtype=np.int64)
        win_mask = np.zeros((S,), dtype=np.bool_)

        h_seg = np.array(self.headers[a : a + L], dtype=np.int64)
        if a > s0:
            h_seg[0, 0] = 1
            if h_seg[0, 1] == 0:
                prev_ts = self.headers[s0 : a + 1, 1]
                nz = np.where(prev_ts > 0)[0]
                h_seg[0, 1] = int(prev_ts[nz[-1]]) if len(nz) > 0 else 1
            if h_seg[0, 2] == 0:
                prev_tmp = self.headers[s0 : a + 1, 2]
                nz = np.where(prev_tmp > 0)[0]
                h_seg[0, 2] = int(prev_tmp[nz[-1]]) if len(nz) > 0 else tempo_to_id(120.0)
        else:
            if h_seg[0, 1] == 0:
                h_seg[0, 1] = 1
            if h_seg[0, 2] == 0:
                h_seg[0, 2] = tempo_to_id(120.0)

        win_hdr[:L] = h_seg
        win_mask[:L] = True

        n_start = int(self.note_offsets[a])
        n_end = int(self.note_offsets[a + L])
        flat_n = np.array(self.notes[n_start:n_end], dtype=np.int64)
        rel_offs = self.note_offsets[a : a + L + 1] - n_start
        for t in range(L):
            o0, o1 = int(rel_offs[t]), int(rel_offs[t + 1])
            k = min(o1 - o0, K_MAX)
            if k > 0:
                win_notes[t, :k] = flat_n[o0 : o0 + k]
                win_hdr[t, 5] = k

        return (
            torch.from_numpy(win_hdr),
            torch.from_numpy(win_notes),
            torch.from_numpy(win_mask),
            self.captions[song_i],
        )


def collate_midicaps(batch):
    hdrs = torch.stack([b[0] for b in batch], dim=0)
    nts = torch.stack([b[1] for b in batch], dim=0)
    msk = torch.stack([b[2] for b in batch], dim=0)
    caps = [b[3] for b in batch]
    return hdrs, nts, msk, caps


def build_metric_tensors_midicaps(vcfg: dict):
    b2p = torch.zeros(vcfg["num_beat"], dtype=torch.long)
    for bid, pos in vcfg["beat_id_to_pos"].items():
        b2p[int(bid)] = int(pos)
    ts2bs = torch.zeros(vcfg["num_ts"], dtype=torch.long)
    for tid, s in vcfg["ts_i2e"].items():
        if s:
            ts2bs[int(tid)] = ts_to_bar_steps(s)
    return b2p, ts2bs


@torch.inference_mode()
def encode_captions_batch(captions, tokenizer, t5_encoder, device, max_length: int = 128):
    toks = tokenizer(
        captions, return_tensors="pt", padding=True, truncation=True, max_length=max_length
    ).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = t5_encoder(input_ids=toks.input_ids, attention_mask=toks.attention_mask).last_hidden_state
    return out, toks.attention_mask.bool()


@torch.inference_mode()
def evaluate_val_loss(model, val_loader, tokenizer, t5_encoder, device, max_batches: int = 32):
    model.eval()
    totals = {}
    n_b = 0
    for hdr, nts, msk, caps in val_loader:
        hdr, nts, msk = hdr.to(device), nts.to(device), msk.to(device)
        t_ctx, t_mask = encode_captions_batch(caps, tokenizer, t5_encoder, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, info = model(hdr, nts, msk, t_ctx, t_mask)
        for k, v in info.items():
            totals[k] = totals.get(k, 0.0) + v
        n_b += 1
        if n_b >= max_batches:
            break
    model.train()
    return {k: v / max(n_b, 1) for k, v in totals.items()}


def eval_ck_10s(mid_path: Path, gt_key: str):
    import pretty_midi
    import music21

    try:
        pm = pretty_midi.PrettyMIDI(str(mid_path))
        pm_cut = pretty_midi.PrettyMIDI()
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            ni = pretty_midi.Instrument(program=inst.program, is_drum=False)
            for n in inst.notes:
                if n.start < 10.0:
                    ni.notes.append(pretty_midi.Note(n.velocity, n.pitch, n.start, min(n.end, 10.0)))
            if ni.notes:
                pm_cut.instruments.append(ni)
        if not pm_cut.instruments:
            return 0
        tmp = mid_path.with_suffix(".10s.mid")
        pm_cut.write(str(tmp))
        k = music21.converter.parse(str(tmp)).analyze("key")
        tmp.unlink(missing_ok=True)
        return int(normalize_key(f"{k.tonic.name} {k.mode}") == normalize_key(gt_key))
    except Exception:
        return 0


def _eval_ck10_worker(args):
    return eval_ck_10s(Path(args[0]), args[1])


@torch.inference_mode()
def evaluate_midicaps_official(
    model: TextShiKuangModel,
    vcfg: dict,
    tokenizer,
    t5_encoder,
    device: torch.device,
    out_dir: Path,
    manifest_path: Path = Path("data_manifests/midicaps/train.json"),
    prog2name_path: Path = Path("outputs/midicaps_prog2name.json"),
    num_samples: int = 200,
    batch_size: int = 16,
    target_notes: int = 1024,
    temperature: float = 1.0,
    top_p: float = 0.96,
    cfg_scale: float = 1.5,
    seed: int = 42,
    run_speed: bool = True,
    run_attr_control: bool = True,
):
    model.eval()
    b2p, ts2bs = build_metric_tensors_midicaps(vcfg)
    prog2name = json.loads(prog2name_path.read_text())

    test_pool = []
    with open(manifest_path, "r") as f:
        for line in f:
            r = json.loads(line)
            if (
                r.get("test_set")
                and r.get("caption")
                and r.get("tempo") is not None
                and r.get("key")
                and r.get("time_signature")
                and r.get("instrument_summary")
            ):
                test_pool.append(r)
    rng = random.Random(seed)
    selected = rng.sample(test_pool, min(num_samples, len(test_pool)))
    prompts = [r["caption"] for r in selected]
    print(f"\n=== Official MidiCaps Held-Out Eval (N={len(selected)} exact test_set==True prompts, cfg={cfg_scale}) ===", flush=True)

    all_ctx, all_mask = [], []
    for i in range(0, len(prompts), 32):
        toks = tokenizer(
            prompts[i : i + 32], return_tensors="pt", padding="max_length", truncation=True, max_length=128
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = t5_encoder(input_ids=toks.input_ids, attention_mask=toks.attention_mask).last_hidden_state.cpu()
        all_ctx.append(h)
        all_mask.append(toks.attention_mask.bool().cpu())
    all_ctx = torch.cat(all_ctx, dim=0)
    all_mask = torch.cat(all_mask, dim=0)

    results = {"b1_speed": {}, "text2midi": {}, "attr_control": {}}

    if run_speed:
        print("--- Measuring B=1 single-sequence speed (10 prompts x 512 notes) ---", flush=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.generate(all_ctx[:1], all_mask[:1], max_slices=32, target_notes=64, steps=4, cfg_scale=1.0, seed=1, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs)
            torch.cuda.synchronize()
            for tag, st, cfg_s in [
                ("T4_cfg1", 4, 1.0),
                ("T2_cfg1", 2, 1.0),
                ("T1_cfg1", 1, 1.0),
                (f"T4_cfg{cfg_scale}", 4, cfg_scale),
                (f"T2_cfg{cfg_scale}", 2, cfg_scale),
                (f"T1_cfg{cfg_scale}", 1, cfg_scale),
            ]:
                tot_n, tot_s, tot_el = 0, 0, 0.0
                for pi in range(10):
                    t0 = time.perf_counter()
                    gh, _ = model.generate(
                        all_ctx[pi : pi + 1], all_mask[pi : pi + 1],
                        max_slices=300, target_notes=512, steps=st,
                        temperature=temperature, top_p=top_p, cfg_scale=cfg_s,
                        seed=100 + pi, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
                    )
                    torch.cuda.synchronize()
                    tot_el += time.perf_counter() - t0
                    tot_n += int(gh[0, :, 5].sum().item())
                    tot_s += int(gh.shape[1])
                nps = tot_n / max(tot_el, 1e-6)
                ms = 1000.0 * tot_el / max(tot_s, 1)
                results["b1_speed"][tag] = {
                    "notes_per_sec": round(nps, 2),
                    "ms_per_slice": round(ms, 2),
                    "avg_notes_per_slice": round(tot_n / max(tot_s, 1), 2),
                    "notes": tot_n,
                    "slices": tot_s,
                    "elapsed_s": round(tot_el, 3),
                }
                print(f"  B=1 {tag:12s}: {nps:6.2f} notes/s | {ms:5.2f} ms/slice ({tot_n/max(tot_s,1):.2f} n/sl)", flush=True)

    eval_configs = [
        (f"T4_cfg{cfg_scale}", 4, cfg_scale, 0),
        (f"T2_cfg{cfg_scale}", 2, cfg_scale, 0),
        (f"T1_cfg{cfg_scale}", 1, cfg_scale, 0),
        ("T4_cfg1.0", 4, 1.0, 0),
    ]
    for tag, st, cfg_s, corr in eval_configs:
        step_dir = out_dir / f"eval_{tag}"
        step_dir.mkdir(parents=True, exist_ok=True)
        mid_jobs = []
        tot_notes_gen = 0
        t_start = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(selected), batch_size):
                end = min(start + batch_size, len(selected))
                gh, gn = model.generate(
                    all_ctx[start:end], all_mask[start:end],
                    max_slices=384, target_notes=target_notes, steps=st,
                    temperature=temperature, top_p=top_p, cfg_scale=cfg_s,
                    corrector_steps=corr, seed=seed + start,
                    beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
                )
                gh_np, gn_np = gh.numpy(), gn.numpy()
                for off in range(end - start):
                    idx = start + off
                    out_mid = step_dir / f"sample_{idx:04d}.mid"
                    slices_to_midi_midicaps(gh_np[off], gn_np[off], out_mid)
                    tot_notes_gen += int(gh_np[off, :, 5].sum())
                    mid_jobs.append((out_mid, selected[idx], prog2name))
        gen_el = time.perf_counter() - t_start

        with ProcessPoolExecutor(max_workers=24) as pool:
            per_res = list(pool.map(eval_single_midi, mid_jobs))
            ck10_vals = list(pool.map(_eval_ck10_worker, [(str(m), g["key"]) for m, g, _ in mid_jobs]))
        agg = aggregate_metrics(per_res)
        agg["ck_10s"] = float(np.mean(ck10_vals))
        agg["batched_notes_per_sec"] = round(tot_notes_gen / max(gen_el, 1e-6), 2)
        agg["gen_time_s"] = round(gen_el, 2)
        results["text2midi"][tag] = agg
        (step_dir / "per_sample.json").write_text(json.dumps(per_res, indent=2))
        print(
            f"  [{tag:10s}] valid={agg['n_valid']}/{agg['n_total']} | "
            f"CTS={agg.get('cts',0)*100:5.2f}% | TBT={agg.get('tbt',0)*100:5.2f}% | "
            f"CK(10s/full)={agg.get('ck_10s',0)*100:5.2f}%/{agg.get('ck',0)*100:5.2f}% | "
            f"CI(full/rec/prec/F1/Jacc)={agg.get('ci_full_name',0)*100:5.2f}%/{agg.get('ci_recall_name',0)*100:5.2f}%/"
            f"{agg.get('ci_prec_name',0)*100:5.2f}%/{agg.get('ci_f1_name',0)*100:5.2f}%/{agg.get('ci_jaccard_name',0)*100:5.2f}% "
            f"(inst={agg.get('num_pred_names',0):.2f}) | SC={agg.get('sc',0):.4f} PE={agg.get('pe',0):.3f} PCE={agg.get('pce',0):.3f}",
            flush=True,
        )

    s0_paths = [out_dir / f"eval_{t}" / "sample_0000.mid" for t, _, _, _ in eval_configs[:3] if (out_dir / f"eval_{t}" / "sample_0000.mid").exists()]
    if s0_paths:
        gt0 = selected[0]
        titles = [
            f"Text-ShiKuang {t} | GT: {gt0['key']}, {gt0['time_signature']}, {gt0['tempo']} BPM, {', '.join(gt0['instrument_summary'][:4])}"
            for t, _, _, _ in eval_configs[:3]
        ]
        save_pianoroll_comparison(s0_paths, titles, out_dir / "pianoroll_steps_comparison.png")

    if run_attr_control:
        print("\n--- Evaluating Training-Free Note Attribute Control (Table 2, N=32) ---", flush=True)
        n_ctrl = min(32, len(selected))
        c7_id = CHORD_NAMES.index("C_7")
        tmp_153_id = tempo_to_id(153.0)
        vel_60_id = VEL_BINS.index(60) + 1
        ctrl_specs = [
            ("unconstrained", {}),
            ("instrument_piano", {"clamp_inst_id": 1}),
            ("tempo_153", {"clamp_tempo_id": tmp_153_id}),
            ("chord_C7", {"clamp_chord_id": c7_id}),
            ("velocity_60", {"clamp_vel_id": vel_60_id}),
        ]
        ctrl_root = out_dir / "attr_control"
        for cname, kw in ctrl_specs:
            cdir = ctrl_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            mid_jobs = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, n_ctrl, batch_size):
                    end = min(start + batch_size, n_ctrl)
                    gh, gn = model.generate(
                        all_ctx[start:end], all_mask[start:end],
                        max_slices=320, target_notes=target_notes, steps=4,
                        temperature=temperature, top_p=top_p, cfg_scale=cfg_scale,
                        seed=seed + 1000 + start, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
                        **kw,
                    )
                    gh_np, gn_np = gh.numpy(), gn.numpy()
                    for off in range(end - start):
                        idx = start + off
                        out_mid = cdir / f"ctrl_{idx:04d}.mid"
                        slices_to_midi_midicaps(gh_np[off], gn_np[off], out_mid)
                        mid_jobs.append((out_mid, None, prog2name))
            with ProcessPoolExecutor(max_workers=16) as pool:
                per_res = list(pool.map(eval_single_midi, mid_jobs))
            agg = aggregate_metrics(per_res)
            valid = [r for r in per_res if r.get("valid")]
            if cname == "tempo_153" and valid:
                agg["midi_tempo_153_match"] = float(np.mean([abs(r["pred_tempo"] - 153.0) <= 2.0 for r in valid]))
            if cname == "instrument_piano" and valid:
                agg["midi_piano_note_ratio"] = float(np.mean([r["piano_note_ratio"] for r in valid]))
            if cname == "velocity_60" and valid:
                agg["midi_vel_60_ratio"] = float(np.mean([r["vel_60_ratio"] for r in valid if r.get("vel_60_ratio") is not None]))
            results["attr_control"][cname] = agg
            print(
                f"  [Ctrl {cname:16s}] valid={agg['n_valid']}/{agg['n_total']} | "
                f"SC={agg.get('sc',0):.4f} PE={agg.get('pe',0):.3f} PCE={agg.get('pce',0):.3f} | "
                f"piano={agg.get('midi_piano_note_ratio',0)*100:.1f}% tmp={agg.get('midi_tempo_153_match',0)*100:.1f}% vel60={agg.get('midi_vel_60_ratio',0)*100:.1f}%",
                flush=True,
            )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("dataset/represented_data/slices2d_MidiCaps"))
    parser.add_argument("--t5_path", type=str, default="models/flan-t5-base")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/midicaps_text_shikuang_v2_161m"))
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--time_depth", type=int, default=12)
    parser.add_argument("--diff_depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--ff_dim", type=int, default=2048)
    parser.add_argument("--slice_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=10000)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ema_decay", type=float, default=0.9985)
    parser.add_argument("--eval_every", type=int, default=2000)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cfg_scale", type=float, default=1.5)
    parser.add_argument("--eval_samples", type=int, default=200)
    parser.add_argument("--mid_eval_step", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ddp_backend", type=str, default="gloo", choices=["gloo", "nccl"])
    parser.add_argument("--eval_only_ckpt", type=Path, default=None)
    parser.add_argument("--resume_ckpt", type=Path, default=None)
    parser.add_argument("--use_causal_mglob", action="store_true")
    parser.add_argument("--no_slice0_event_ce", action="store_true")
    parser.add_argument("--skip_attr_control", action="store_true")
    args = parser.parse_args()

    # Detect torchrun DDP vs single-GPU
    is_ddp = "LOCAL_RANK" in os.environ
    if is_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=args.ddp_backend, timeout=datetime.timedelta(minutes=45))
        device = torch.device("cuda", local_rank)
    else:
        local_rank, rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = (rank == 0)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    vcfg = load_midicaps_vocab_cfg(args.data_dir / "vocab_midicaps_2d.json")
    p2pc = torch.zeros(vcfg["num_pitch"], dtype=torch.long)
    for pid, mp in vcfg["pitch_id_to_midi"].items():
        p2pc[int(pid)] = (int(mp) % 12) + 1

    if is_main:
        print(f"Loading frozen Flan-T5-Base from {args.t5_path} (world_size={world_size})...", flush=True)
    tokenizer = T5Tokenizer.from_pretrained(args.t5_path)
    t5_encoder = T5EncoderModel.from_pretrained(args.t5_path, torch_dtype=torch.bfloat16).to(device).eval()
    for p in t5_encoder.parameters():
        p.requires_grad_(False)

    raw_model = TextShiKuangModel(
        vocab_cfg=vcfg,
        pitch_id_to_pc=p2pc,
        text_dim=768,
        dim=args.dim,
        time_depth=args.time_depth,
        diff_depth=args.diff_depth,
        heads=args.heads,
        ff_dim=args.ff_dim,
        max_slices=args.slice_len,
        dropout=args.dropout,
        future_plan_weight=0.10,
        global_plan_weight=0.25,
        full_mask_prob=0.15,
        min_mask_prob=0.10,
        cfg_drop_prob=0.10,
        use_causal_mglob=args.use_causal_mglob,
        use_slice0_event_ce=not args.no_slice0_event_ce,
    ).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(f"Built TextShiKuangModel v2: {n_params / 1e6:.2f}M trainable params (vs Amadeus-S 170.5M)", flush=True)

    if args.eval_only_ckpt is not None:
        if is_main:
            ckpt = torch.load(args.eval_only_ckpt, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt["model"])
            eval_res = evaluate_midicaps_official(
                raw_model, vcfg, tokenizer, t5_encoder, device, args.out_dir,
                num_samples=args.eval_samples, cfg_scale=args.cfg_scale, seed=args.seed,
            )
            out_json = args.out_dir / f"eval_cfg{args.cfg_scale}.json"
            out_json.write_text(json.dumps(eval_res, indent=2))
            print(f"Saved eval-only summary to {out_json}", flush=True)
        if is_ddp:
            dist.destroy_process_group()
        return

    split = json.loads((args.data_dir / "split.json").read_text())
    train_ds = MidiCaps2DDataset(args.data_dir, split["train_indices"], slice_len=args.slice_len, is_train=True, p_start0=0.5)
    val_ds = MidiCaps2DDataset(args.data_dir, split["val_indices"], slice_len=args.slice_len, is_train=False)
    if is_main:
        print(
            f"MidiCaps 2D split (test_set==False ONLY): train={len(train_ds):,}, internal_val={len(val_ds):,} | "
            f"eff_bs={args.batch_size * args.grad_accum * world_size}",
            flush=True,
        )

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_ddp else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None), sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate_midicaps, persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
        pin_memory=True, drop_last=False, collate_fn=collate_midicaps,
    ) if is_main else None

    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=args.use_causal_mglob) if is_ddp else raw_model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    ema = ModelEMA(raw_model, decay=args.ema_decay) if is_main else None

    def lr_at(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / max(args.warmup_steps, 1)
        prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    start_step = 0
    best_val = float("inf")
    best_step = 0
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        ck = torch.load(args.resume_ckpt, map_location=device, weights_only=False)
        raw_model.load_state_dict(ck["model"])
        if is_main and "ema" in ck:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        best_step = int(ck.get("best_step", 0))
        if is_main:
            print(f"Resumed from {args.resume_ckpt} at step {start_step} (best_val={best_val:.4f})", flush=True)

    model.train()
    epoch = 0
    if train_sampler is not None:
        train_sampler.set_epoch(epoch)
    data_iter = iter(train_loader)
    t_train0 = time.perf_counter()
    t_log = t_train0
    acc_info = {}
    history = []

    for step in range(start_step + 1, args.max_steps + 1):
        lr = lr_at(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        step_info = {}
        for g_idx in range(args.grad_accum):
            try:
                hdr, nts, msk, caps = next(data_iter)
            except StopIteration:
                epoch += 1
                if train_sampler is not None:
                    train_sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                hdr, nts, msk, caps = next(data_iter)
            hdr, nts, msk = hdr.to(device, non_blocking=True), nts.to(device, non_blocking=True), msk.to(device, non_blocking=True)
            t_ctx, t_mask = encode_captions_batch(caps, tokenizer, t5_encoder, device)
            sync_ctx = model.no_sync() if (is_ddp and g_idx < args.grad_accum - 1) else nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = model(hdr, nts, msk, t_ctx, t_mask)
                    (loss / args.grad_accum).backward()
            for k, v in info.items():
                step_info[k] = step_info.get(k, 0.0) + v / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if is_main:
            ema.update(raw_model)

        if is_main:
            for k, v in step_info.items():
                acc_info[k] = acc_info.get(k, 0.0) + v

            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                denom = 1 if step == 1 else (args.log_every if step % args.log_every == 0 else (step % args.log_every))
                avg = {k: v / denom for k, v in acc_info.items()}
                acc_info = {}
                dt = max(time.perf_counter() - t_log, 1e-6)
                sps = denom / dt if step > 1 else 1.0 / dt
                mem_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
                print(
                    f"step {step:5d}/{args.max_steps} | loss={avg['loss']:.4f} "
                    f"(diff={avg['diff_ce']:.4f}, hdr={avg['hdr_ce']:.4f}, ts={avg['ts_ce']:.3f}, "
                    f"tmp={avg['tempo_ce']:.3f}, ch={avg['chord_ce']:.3f}, ros={avg['roster_loss']:.3f}, "
                    f"key={avg['key_loss']:.3f}, rosF1={avg['roster_f1']*100:.1f}%) | "
                    f"lr={lr:.2e} | {sps:.2f} steps/s | mem={mem_gb:.1f}GB",
                    flush=True,
                )
                t_log = time.perf_counter()

        if step % args.eval_every == 0 or step == args.max_steps:
            if is_main:
                orig_sd = copy.deepcopy(raw_model.state_dict())
                raw_model.load_state_dict(ema.shadow)
                val_info = evaluate_val_loss(raw_model, val_loader, tokenizer, t5_encoder, device, max_batches=32)

                val_score = val_info["diff_ce"] + 0.5 * val_info["hdr_ce"] + 0.25 * (val_info["roster_loss"] + val_info["key_loss"])
                history.append({"step": step, **val_info, "val_score": val_score})
                print(
                    f"  [VAL EMA step {step}] score={val_score:.4f} | diff={val_info['diff_ce']:.4f} "
                    f"hdr={val_info['hdr_ce']:.4f} ts={val_info['ts_ce']:.3f} tmp={val_info['tempo_ce']:.3f} "
                    f"ch={val_info['chord_ce']:.3f} rosF1={val_info['roster_f1']*100:.1f}% key={val_info['key_loss']:.3f}",
                    flush=True,
                )
                if val_score < best_val:
                    best_val = val_score
                    best_step = step
                    torch.save({"model": ema.shadow, "step": step, "val_score": val_score, "args": vars(args)}, args.out_dir / "best.pt")
                    print(f"  -> Saved new best EMA checkpoint (step={step}, val_score={val_score:.4f})", flush=True)
                torch.save(
                    {"model": orig_sd, "ema": ema.shadow, "optimizer": optimizer.state_dict(), "step": step, "best_val": best_val, "best_step": best_step},
                    args.out_dir / "latest.pt",
                )
                # Fast mid-training 64-sample MidiCaps progress check
                if args.mid_eval_step > 0 and step == args.mid_eval_step:
                    print(f"\n--- Running mid-training 64-sample MidiCaps check at step {step} ---", flush=True)
                    mid_res = evaluate_midicaps_official(
                        raw_model, vcfg, tokenizer, t5_encoder, device, args.out_dir / f"mid_eval_s{step}",
                        num_samples=64, cfg_scale=args.cfg_scale, seed=args.seed,
                        run_speed=False, run_attr_control=False,
                    )
                    (args.out_dir / f"mid_eval_s{step}.json").write_text(json.dumps(mid_res, indent=2))
                raw_model.load_state_dict(orig_sd)
                raw_model.train()
            if is_ddp:
                dist.barrier()

    train_time_s = time.perf_counter() - t_train0
    if is_main:
        print(f"\nTraining complete in {train_time_s/60:.1f} min! Best EMA step={best_step} (val_score={best_val:.4f})", flush=True)
        best_ck = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
        raw_model.load_state_dict(best_ck["model"])
        eval_res = evaluate_midicaps_official(
            raw_model, vcfg, tokenizer, t5_encoder, device, args.out_dir,
            num_samples=args.eval_samples, cfg_scale=args.cfg_scale, seed=args.seed,
            run_speed=not args.skip_attr_control, run_attr_control=not args.skip_attr_control,
        )
        summary = {
            "model": "TextShiKuangModel_v2",
            "n_params": n_params,
            "best_step": best_step,
            "best_val_score": best_val,
            "train_time_s": round(train_time_s, 2),
            "val_history": history,
            **eval_res,
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\nSaved complete MidiCaps Text-ShiKuang v2 summary to {args.out_dir / 'summary.json'}", flush=True)
    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
