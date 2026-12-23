#!/usr/bin/env python3
"""
Train and evaluate 2D Symbolic Music Models on SOD:
  - DID-2D-AR (ICLR 2027 strong 2D Autoregressive baseline)
  - HP-DiD (Harmonic-Plan Diffusion-in-Decoder — iterative SOTA architecture)

Evaluates on the exact unified multi-metric SOD suite (SC, PE, PCE, GC, Consonance,
Polyphony, Instruments, Pitch Range, 5-way Overlapping Area OA_Avg, B=1 Speed) plus
Zero-Shot Time-Varying Chord Control, Zero-Shot Multi-Track Accompaniment, and
Zero-Shot Multi-Instrument Ensemble Control.
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from shikuang.metrics import CONSONANT_INTERVALS, evaluate_midi_dir
from shikuang.metrics import save_pianoroll_comparison
from shikuang.model import DID2DARModel, HPDiDModel
from shikuang.representation import (
    CHORD_SCALES,
    CHORD_TONES,
    K_MAX,
    build_vocab_maps,
    slices_to_midi,
)


def sort_slices_pitch_desc(headers: np.ndarray, notes: np.ndarray, vmaps: dict):
    """
    Canonically sort each slice's K_t active notes by (-midi_pitch, inst_id, -dur_steps)
    so Slot 0 = Soprano/Melody (highest voice) and Slot K_t-1 = Bass (lowest voice).
    Vectorized numpy implementation (~0.5s for 4.5M slices).
    """
    p2m = np.zeros(vmaps["num_pitch"], dtype=np.int32)
    for k, m in vmaps["pitch_id_to_midi"].items():
        p2m[k] = m
    d2s = np.zeros(vmaps["num_dur"], dtype=np.int32)
    for k, s in vmaps["dur_id_to_steps"].items():
        d2s[k] = s

    S, K, _ = notes.shape
    k_cnt = headers[:, 4][:, None]  # (S, 1)
    active = np.arange(K)[None, :] < k_cnt  # (S, K)

    inst = notes[:, :, 0].astype(np.int32)
    midi_p = p2m[notes[:, :, 1]]
    dur_s = d2s[notes[:, :, 2]]

    key = np.where(active, (-midi_p) * 100000 + inst * 200 - dur_s, 1_000_000_000)
    order = np.argsort(key, axis=1)
    return np.take_along_axis(notes, order[:, :, None], axis=1)


class ModelEMA:
    """Exponential Moving Average of floating-point model weights with warmup ramp."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, s in self.shadow.items():
            s.mul_(d).add_(msd[k].detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: torch.nn.Module):
        backup = {}
        msd = model.state_dict()
        for k, s in self.shadow.items():
            backup[k] = msd[k].detach().clone()
            msd[k].copy_(s.to(msd[k].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: dict):
        msd = model.state_dict()
        for k, v in backup.items():
            msd[k].copy_(v)


class SOD2DDataset(Dataset):
    def __init__(
        self,
        npz_path: Path,
        vmaps: dict,
        slice_len: int = 384,
        is_train: bool = True,
        pitch_desc: bool = True,
        use_active_ts: bool = False,
        balanced_pieces: bool = False,
        p_start0: float = 0.0,
        bar_aligned_chunks: bool = False,
    ):
        data = np.load(npz_path, allow_pickle=True)
        self.headers = data["headers"].copy()  # (Total_S, 5) uint8
        self.notes = data["notes"]             # (Total_S, K_MAX, 3) uint8
        self.offsets = data["offsets"]         # (Num_pieces + 1,) int64
        self.names = data["names"]
        self.slice_len = slice_len
        self.is_train = is_train
        self.use_active_ts = use_active_ts
        self.p_start0 = p_start0
        self.bar_aligned_chunks = bar_aligned_chunks

        if pitch_desc:
            self.notes = sort_slices_pitch_desc(self.headers, self.notes, vmaps)

        self.num_pieces = len(self.offsets) - 1

        # Forward-fill active time signature per piece so every slice knows exact meter
        if use_active_ts:
            default_ts = vmaps["ts_e2i"].get("NNN_time_signature_4/4", 14)
            for pi in range(self.num_pieces):
                s0, s1 = int(self.offsets[pi]), int(self.offsets[pi + 1])
                ts_col = self.headers[s0:s1, 1]
                nz = np.flatnonzero(ts_col > 0)
                if len(nz) == 0:
                    ts_col[:] = default_ts
                else:
                    if nz[0] > 0:
                        ts_col[: nz[0]] = ts_col[nz[0]]
                    for j in range(len(nz)):
                        a = nz[j]
                        b = nz[j + 1] if (j + 1 < len(nz)) else len(ts_col)
                        ts_col[a:b] = ts_col[a]

        # Precompute bar-aligned chunk start positions per piece for clean SOS openings
        self.bar_starts = None
        if is_train and bar_aligned_chunks:
            self.bar_starts = []
            for pi in range(self.num_pieces):
                s0, s1 = int(self.offsets[pi]), int(self.offsets[pi + 1])
                L = s1 - s0
                if L > slice_len:
                    bs = np.flatnonzero(self.headers[s0 : s0 + L - slice_len + 1, 0] > 0)
                    self.bar_starts.append(bs)
                else:
                    self.bar_starts.append(None)

        if is_train:
            self.index_map = []
            for pi in range(self.num_pieces):
                L = int(self.offsets[pi + 1] - self.offsets[pi])
                if balanced_pieces:
                    n_chunks = max(1, min(2, L // max(slice_len, 1)))
                else:
                    n_chunks = max(1, min(8, L // max(slice_len // 2, 1)))
                self.index_map.extend([pi] * n_chunks)
        else:
            self.index_map = list(range(self.num_pieces))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        pi = self.index_map[idx]
        s0, s1 = int(self.offsets[pi]), int(self.offsets[pi + 1])
        L = s1 - s0
        if L <= self.slice_len:
            h = np.zeros((self.slice_len, 5), dtype=np.int64)
            n = np.zeros((self.slice_len, K_MAX, 3), dtype=np.int64)
            m = np.zeros(self.slice_len, dtype=np.bool_)
            h[:L] = self.headers[s0:s1]
            n[:L] = self.notes[s0:s1]
            m[:L] = True
            # Pad k_count = 1 for safety on pad rows (masked out by slice_mask anyway)
            if L < self.slice_len:
                h[L:, 4] = 1
        else:
            if not self.is_train:
                start = 0
            elif self.p_start0 > 0 and random.random() < self.p_start0:
                start = 0
            elif self.bar_aligned_chunks and self.bar_starts is not None and self.bar_starts[pi] is not None and len(self.bar_starts[pi]) > 0:
                bs = self.bar_starts[pi]
                start = int(bs[random.randint(0, len(bs) - 1)])
            else:
                start = random.randint(0, L - self.slice_len)
            h = self.headers[s0 + start : s0 + start + self.slice_len].astype(np.int64)
            n = self.notes[s0 + start : s0 + start + self.slice_len].astype(np.int64)
            m = np.ones(self.slice_len, dtype=np.bool_)
        if self.bar_aligned_chunks:
            h[0, 0] = 1  # every chunk opens cleanly on bar 1 after SOS
        return torch.from_numpy(h), torch.from_numpy(n), torch.from_numpy(m)


def trim_to_target_notes(hdr_np: np.ndarray, nts_np: np.ndarray, target_notes: int = 1024):
    cum = np.cumsum(hdr_np[:, 4])
    cut = int(np.searchsorted(cum, target_notes)) + 1
    cut = min(cut, len(hdr_np))
    return hdr_np[:cut], nts_np[:cut]


def build_metric_tensors(vmaps: dict):
    b2p = torch.zeros(vmaps["num_beat"], dtype=torch.long)
    for k, pos in vmaps["beat_id_to_pos"].items():
        b2p[k] = pos
    in_beat_res = int(vmaps.get("in_beat_resolution", 12))
    ts2bs = torch.zeros(vmaps["num_ts"], dtype=torch.long)
    for k, ts_str in vmaps["ts_i2e"].items():
        if ts_str is not None:
            num, denom = map(int, ts_str.split("/"))
            ts2bs[k] = int(in_beat_res * num * (4.0 / denom))
    return b2p, ts2bs


def evaluate_zero_shot_controls(
    model: HPDiDModel,
    val_ds: SOD2DDataset,
    vmaps: dict,
    out_dir: Path,
    gt_dists,
    device,
    steps: int = 4,
    temperature: float = 1.0,
    top_p: float = 0.98,
    schedule: str = "margin",
    corrector_steps: int = 1,
):
    b2p, ts2bs = build_metric_tensors(vmaps)
    """
    Evaluate 4 Zero-Shot Controllability tasks on held-out SOD val pieces:
      C1: Zero-Shot Multi-Track Accompaniment (freeze Slot 0 lead melody, decode slots 1..K_t-1)
      C2: Zero-Shot Time-Varying Chord Progression Control (clamp slice-by-slice chord_id from GT)
      C3: Zero-Shot Multi-Instrument Ensemble Control (clamp Violin + Cello + Flute across slots)
      C4: Zero-Shot Bottom-Up Bass Harmonization (freeze lowest voice Slot K_t-1, decode upper voices 0..K_t-2)
    """
    p2m = vmaps["pitch_id_to_midi"]
    results = {}

    # Select 32 val pieces with rich polyphony (>= 32 slices, avg K >= 2.5)
    cand_pieces = []
    for pi in range(val_ds.num_pieces):
        s0, s1 = int(val_ds.offsets[pi]), int(val_ds.offsets[pi + 1])
        h = val_ds.headers[s0:s1]
        if len(h) >= 120 and h[:200, 4].mean() >= 2.2:
            cand_pieces.append(pi)
        if len(cand_pieces) >= 32:
            break

    # --- C1: Zero-Shot Multi-Track Accompaniment (freeze top voice Slot 0) ---
    c1_dir = out_dir / "zs_accompaniment"
    c1_dir.mkdir(parents=True, exist_ok=True)
    S_ctrl = 220
    B_c = len(cand_pieces)
    hdr_c = torch.zeros((B_c, S_ctrl, 5), dtype=torch.long)
    nts_c = torch.zeros((B_c, S_ctrl, K_MAX, 3), dtype=torch.long)
    mask_c = torch.zeros((B_c, S_ctrl, K_MAX, 3), dtype=torch.bool)
    min_k = torch.ones((B_c, S_ctrl), dtype=torch.long)

    for bi, pi in enumerate(cand_pieces):
        s0, s1 = int(val_ds.offsets[pi]), int(val_ds.offsets[pi + 1])
        L = min(S_ctrl, s1 - s0)
        h_gt = val_ds.headers[s0 : s0 + L]
        n_gt = val_ds.notes[s0 : s0 + L]
        # Keep timing (bar_delta, ts, beat) and freeze Slot 0 (melody) ONLY!
        # Leave chord_id (col 3) UNCLAMPED and k_count (col 4) UNCLAMPED (min_k >= 2 so it writes accompaniment!)
        hdr_c[bi, :L, 0:3] = torch.from_numpy(h_gt[:, 0:3].astype(np.int64))
        hdr_c[bi, :L, 4] = 0  # 0 signals "let model sample k_count >= min_k"
        nts_c[bi, :L, 0, :] = torch.from_numpy(n_gt[:, 0, :].astype(np.int64))
        mask_c[bi, :L, 0, :] = True
        min_k[bi, :L] = 2

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gh, gn = model.generate(
            batch_size=B_c, max_slices=S_ctrl, target_notes=2048, steps=steps,
            temperature=temperature, top_p=top_p, schedule=schedule, corrector_steps=corrector_steps, seed=101,
            clamp_headers=hdr_c, clamp_notes=nts_c, clamp_notes_mask=mask_c, min_k_seq=min_k,
        )
    gh_np, gn_np = gh.numpy(), gn.numpy()
    lead_matches, lead_total = 0, 0
    la_cons, la_tot = 0, 0
    for bi in range(B_c):
        # Verify Slot 0 exact preservation & measure Lead-Accompaniment Vertical Consonance
        L = min(S_ctrl, int(val_ds.offsets[cand_pieces[bi] + 1] - val_ds.offsets[cand_pieces[bi]]))
        gt_slot0 = nts_c[bi, :L, 0, :].numpy()
        gen_slot0 = gn_np[bi, :L, 0, :]
        lead_matches += int((gt_slot0 == gen_slot0).all(axis=-1).sum())
        lead_total += L
        for t in range(L):
            lp_id = int(gn_np[bi, t, 0, 1])
            if lp_id not in p2m:
                continue
            lp_m = p2m[lp_id]
            k_eff = int(gh_np[bi, t, 4])
            for k in range(1, min(k_eff, K_MAX)):
                ap_id = int(gn_np[bi, t, k, 1])
                if ap_id in p2m:
                    iv = abs(lp_m - p2m[ap_id]) % 12
                    la_cons += int(iv in CONSONANT_INTERVALS)
                    la_tot += 1
        slices_to_midi(gh_np[bi, :L], gn_np[bi, :L], vmaps, output_path=c1_dir / f"accomp_{bi:03d}.mid")
    c1_stats, _ = evaluate_midi_dir(c1_dir, gt_dists=gt_dists)
    c1_stats["lead_exact_preservation"] = lead_matches / max(lead_total, 1)
    c1_stats["lead_accomp_consonance"] = la_cons / max(la_tot, 1)
    results["zs_accompaniment"] = c1_stats
    print(
        f"  [ZS Accompaniment] lead_pres={c1_stats['lead_exact_preservation']*100:.1f}% | "
        f"lead-acc_cons={c1_stats['lead_accomp_consonance']*100:.2f}% | "
        f"SC={c1_stats['sc']:.4f} Cons={c1_stats['consonance']:.4f} Inst={c1_stats['insts']:.2f} OA_Avg={c1_stats['oa_avg']:.4f}",
        flush=True,
    )

    # --- C2: Zero-Shot Time-Varying Chord Progression Control ---
    c2_dir = out_dir / "zs_chord_plan"
    c2_dir.mkdir(parents=True, exist_ok=True)
    chords_c = torch.zeros((B_c, S_ctrl), dtype=torch.long)
    for bi, pi in enumerate(cand_pieces):
        s0, s1 = int(val_ds.offsets[pi]), int(val_ds.offsets[pi + 1])
        L = min(S_ctrl, s1 - s0)
        chords_c[bi, :L] = torch.from_numpy(val_ds.headers[s0 : s0 + L, 3].astype(np.int64))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gh2, gn2 = model.generate(
            batch_size=B_c, max_slices=S_ctrl, target_notes=1024, steps=steps,
            temperature=temperature, top_p=top_p, schedule=schedule, corrector_steps=corrector_steps, seed=202,
            clamp_chords=chords_c, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
        )
    gh2_np, gn2_np = gh2.numpy(), gn2.numpy()
    in_triad, in_scale, tot_n = 0, 0, 0
    for bi in range(B_c):
        S_g = gh2_np.shape[1]
        for t in range(S_g):
            c = int(chords_c[bi, t].item())
            if c == 0:
                continue
            k_eff = int(gh2_np[bi, t, 4])
            for k in range(min(k_eff, K_MAX)):
                pid = int(gn2_np[bi, t, k, 1])
                if pid in p2m:
                    pc = p2m[pid] % 12
                    in_triad += int(pc in CHORD_TONES[c])
                    in_scale += int(pc in CHORD_SCALES[c])
                    tot_n += 1
        h_tr, n_tr = trim_to_target_notes(gh2_np[bi], gn2_np[bi], 1024)
        slices_to_midi(h_tr, n_tr, vmaps, output_path=c2_dir / f"chord_{bi:03d}.mid")
    c2_stats, _ = evaluate_midi_dir(c2_dir, gt_dists=gt_dists)
    c2_stats["chord_triad_adherence"] = in_triad / max(tot_n, 1)
    c2_stats["chord_scale_adherence"] = in_scale / max(tot_n, 1)
    results["zs_chord_plan"] = c2_stats
    print(
        f"  [ZS Time-Varying Chord] triad_adh={c2_stats['chord_triad_adherence']*100:.1f}% (GT=72.5%) | "
        f"scale_adh={c2_stats['chord_scale_adherence']*100:.1f}% (GT=94.2%) | "
        f"SC={c2_stats['sc']:.4f} Cons={c2_stats['consonance']:.4f} OA_Avg={c2_stats['oa_avg']:.4f}",
        flush=True,
    )

    # --- C3: Zero-Shot Multi-Instrument Ensemble Control (Violin + Cello + Flute) ---
    c3_dir = out_dir / "zs_ensemble"
    c3_dir.mkdir(parents=True, exist_ok=True)
    # Find vocab IDs for Violin (40), Cello (42), Flute (73)
    prog2id = {prog: iid for iid, prog in vmaps["inst_id_to_prog"].items()}
    ens_progs = [p for p in (73, 40, 42) if p in prog2id]  # Flute (high), Violin (mid), Cello (low)
    ens_ids = [prog2id[p] for p in ens_progs]
    if len(ens_ids) >= 2:
        B_e = 32
        S_e = 350
        nts_e = torch.zeros((B_e, S_e, K_MAX, 3), dtype=torch.long)
        mask_e = torch.zeros((B_e, S_e, K_MAX, 3), dtype=torch.bool)
        # Assign Slot 0 = Flute (high), Slot 1 = Violin (mid), Slot 2+ = Cello (low)
        for slot in range(K_MAX):
            assigned = ens_ids[min(slot, len(ens_ids) - 1)]
            nts_e[:, :, slot, 0] = assigned
            mask_e[:, :, slot, 0] = True
        min_k_e = torch.full((B_e, S_e), len(ens_ids), dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gh3, gn3 = model.generate(
                batch_size=B_e, max_slices=S_e, target_notes=1024, steps=steps,
                temperature=temperature, top_p=top_p, schedule=schedule, corrector_steps=corrector_steps, seed=303,
                clamp_notes=nts_e, clamp_notes_mask=mask_e, min_k_seq=min_k_e,
                beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
                init_roster_ids=ens_ids if model.use_global_memory else None,
            )
        gh3_np, gn3_np = gh3.numpy(), gn3.numpy()
        ens_set = set(ens_ids)
        adh_ok, adh_tot = 0, 0
        for bi in range(B_e):
            h_tr, n_tr = trim_to_target_notes(gh3_np[bi], gn3_np[bi], 1024)
            for t in range(len(h_tr)):
                for k in range(int(h_tr[t, 4])):
                    adh_ok += int(int(n_tr[t, k, 0]) in ens_set)
                    adh_tot += 1
            slices_to_midi(h_tr, n_tr, vmaps, output_path=c3_dir / f"ens_{bi:03d}.mid")
        c3_stats, _ = evaluate_midi_dir(c3_dir, gt_dists=gt_dists)
        c3_stats["ensemble_adherence"] = adh_ok / max(adh_tot, 1)
        results["zs_ensemble_flute_violin_cello"] = c3_stats
        print(
            f"  [ZS Ensemble Flute+Violin+Cello] adh={c3_stats['ensemble_adherence']*100:.1f}% | "
            f"SC={c3_stats['sc']:.4f} PE={c3_stats['pe']:.4f} PCE={c3_stats['pce']:.4f} Cons={c3_stats['consonance']:.4f} Inst={c3_stats['insts']:.2f}",
            flush=True,
        )

    # --- C4: Zero-Shot Bottom-Up Bass Harmonization (freeze lowest voice Slot K_t-1) ---
    # Crucially tests bidirectional conditioning: causal top-down Serial AR cannot see Slot K_t-1
    # while decoding upper voices 0..K_t-2, and 1-shot NAR cannot attend to partially unmasked slots!
    c4_dir = out_dir / "zs_bass_harm"
    c4_dir.mkdir(parents=True, exist_ok=True)
    hdr_b = torch.zeros((B_c, S_ctrl, 5), dtype=torch.long)
    nts_b = torch.zeros((B_c, S_ctrl, K_MAX, 3), dtype=torch.long)
    mask_b = torch.zeros((B_c, S_ctrl, K_MAX, 3), dtype=torch.bool)
    bass_slots = np.zeros((B_c, S_ctrl), dtype=np.int64)
    for bi, pi in enumerate(cand_pieces):
        s0, s1 = int(val_ds.offsets[pi]), int(val_ds.offsets[pi + 1])
        L = min(S_ctrl, s1 - s0)
        h_gt = val_ds.headers[s0 : s0 + L]
        n_gt = val_ds.notes[s0 : s0 + L]
        hdr_b[bi, :L, 0:3] = torch.from_numpy(h_gt[:, 0:3].astype(np.int64))
        for t in range(L):
            k_gt = int(h_gt[t, 4])
            k_use = max(2, min(k_gt, K_MAX))
            b_slot = k_use - 1
            # Freeze the true lowest voice of GT slice at slot b_slot
            gt_lowest_idx = max(0, min(k_gt - 1, K_MAX - 1))
            hdr_b[bi, t, 4] = k_use
            nts_b[bi, t, b_slot, :] = torch.from_numpy(n_gt[t, gt_lowest_idx, :].astype(np.int64))
            mask_b[bi, t, b_slot, :] = True
            bass_slots[bi, t] = b_slot
        if L < S_ctrl:
            hdr_b[bi, L:, 4] = 2

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gh4, gn4 = model.generate(
            batch_size=B_c, max_slices=S_ctrl, target_notes=2048, steps=steps,
            temperature=temperature, top_p=top_p, schedule=schedule, corrector_steps=corrector_steps, seed=404,
            clamp_headers=hdr_b, clamp_notes=nts_b, clamp_notes_mask=mask_b,
        )
    gh4_np, gn4_np = gh4.numpy(), gn4.numpy()
    bass_matches, bass_total = 0, 0
    bu_cons, bu_tot, pitch_order_ok, pitch_order_tot = 0, 0, 0, 0
    for bi in range(B_c):
        L = min(S_ctrl, int(val_ds.offsets[cand_pieces[bi] + 1] - val_ds.offsets[cand_pieces[bi]]))
        for t in range(L):
            bs = int(bass_slots[bi, t])
            gt_b = nts_b[bi, t, bs, :].numpy()
            gen_b = gn4_np[bi, t, bs, :]
            bass_matches += int((gt_b == gen_b).all())
            bass_total += 1
            bp_id = int(gen_b[1])
            if bp_id not in p2m:
                continue
            bp_m = p2m[bp_id]
            for k in range(bs):
                up_id = int(gn4_np[bi, t, k, 1])
                if up_id in p2m:
                    up_m = p2m[up_id]
                    iv = abs(up_m - bp_m) % 12
                    bu_cons += int(iv in CONSONANT_INTERVALS)
                    bu_tot += 1
                    pitch_order_ok += int(up_m >= bp_m)
                    pitch_order_tot += 1
        slices_to_midi(gh4_np[bi, :L], gn4_np[bi, :L], vmaps, output_path=c4_dir / f"bass_{bi:03d}.mid")
    c4_stats, _ = evaluate_midi_dir(c4_dir, gt_dists=gt_dists)
    c4_stats["bass_exact_preservation"] = bass_matches / max(bass_total, 1)
    c4_stats["bass_upper_consonance"] = bu_cons / max(bu_tot, 1)
    c4_stats["upper_above_bass_rate"] = pitch_order_ok / max(pitch_order_tot, 1)
    results["zs_bass_harm"] = c4_stats
    print(
        f"  [ZS Bottom-Up Bass Harm] bass_pres={c4_stats['bass_exact_preservation']*100:.1f}% | "
        f"bass-upper_cons={c4_stats['bass_upper_consonance']*100:.2f}% | "
        f"above_bass={c4_stats['upper_above_bass_rate']*100:.1f}% | "
        f"SC={c4_stats['sc']:.4f} Cons={c4_stats['consonance']:.4f} OA_Avg={c4_stats['oa_avg']:.4f}",
        flush=True,
    )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=("did", "hpdid"))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--time_depth", type=int, default=12)
    parser.add_argument("--inner_depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--ff_dim", type=int, default=2048)
    parser.add_argument("--slice_len", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--no_voice_leading", action="store_true")
    parser.add_argument("--no_bar_anchor", action="store_true")
    parser.add_argument("--no_harmonic_plan", action="store_true")
    parser.add_argument("--inner_paradigm", type=str, default="diffusion", choices=("diffusion", "nar_indep", "nar_trans", "maskgit", "serial_ar"))
    parser.add_argument("--zs_corrector_steps", type=int, default=-1, help="-1=auto (1 for diffusion, 0 for others)")
    parser.add_argument("--save_raw_ckpt", action="store_true")
    parser.add_argument("--use_global_memory", action="store_true")
    parser.add_argument("--use_active_ts", action="store_true")
    parser.add_argument("--balanced_pieces", action="store_true")
    parser.add_argument("--p_start0", type=float, default=0.0)
    parser.add_argument("--bar_aligned_chunks", action="store_true")
    parser.add_argument("--pa_mlsdes_weight", type=float, default=0.0)
    parser.add_argument("--future_plan_weight", type=float, default=0.0)
    parser.add_argument("--pc_loss_weight", type=float, default=0.0)
    parser.add_argument("--chord_cons_weight", type=float, default=0.0)
    parser.add_argument("--ema_decay", type=float, default=0.0)
    parser.add_argument("--full_mask_prob", type=float, default=0.15)
    parser.add_argument("--min_mask_prob", type=float, default=0.10)
    parser.add_argument("--num_gen", type=int, default=64)
    parser.add_argument("--gen_temp", type=float, default=0.95)
    parser.add_argument("--gen_top_p", type=float, default=0.95)
    parser.add_argument("--gen_schedule", type=str, default="margin", choices=("margin", "gumbel_margin", "confidence", "random", "maskgit_cosine"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_only_ckpt", type=Path, default=None)
    parser.add_argument("--vocab_path", type=Path, default=Path("vocab/vocab_SOD/vocab_SOD_nb5.json"))
    parser.add_argument("--data_dir", type=Path, default=Path("dataset/represented_data/slices2d_SOD"))
    parser.add_argument("--gt_val_dir", type=Path, default=Path("outputs/sod_amadeus_127m/gt_val_samples"))
    parser.add_argument("--in_beat_resolution", type=int, default=12)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = args.vocab_path
    vmaps = build_vocab_maps(vocab_path, in_beat_resolution=args.in_beat_resolution)
    p2pc = torch.zeros(vmaps["num_pitch"], dtype=torch.long)
    for pid, midi_p in vmaps["pitch_id_to_midi"].items():
        p2pc[pid] = (midi_p % 12) + 1  # 1..12, 0=pad

    data_dir = args.data_dir
    print(f"Loading 2D slices from {data_dir} (res={args.in_beat_resolution}, slice_len={args.slice_len}, active_ts={args.use_active_ts}, balanced={args.balanced_pieces}, p_start0={args.p_start0})...", flush=True)
    train_ds = SOD2DDataset(
        data_dir / "train_slices2d.npz", vmaps, slice_len=args.slice_len, is_train=True, pitch_desc=True,
        use_active_ts=args.use_active_ts, balanced_pieces=args.balanced_pieces,
        p_start0=args.p_start0, bar_aligned_chunks=args.bar_aligned_chunks,
    )
    val_ds = SOD2DDataset(
        data_dir / "val_slices2d.npz", vmaps, slice_len=args.slice_len, is_train=False, pitch_desc=True,
        use_active_ts=args.use_active_ts, balanced_pieces=False,
        p_start0=0.0, bar_aligned_chunks=args.bar_aligned_chunks,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)

    if args.model == "did":
        model = DID2DARModel(
            vocab_cfg=vmaps, pitch_id_to_pc=p2pc, dim=args.dim,
            time_depth=args.time_depth, note_depth=args.inner_depth,
            heads=args.heads, ff_dim=args.ff_dim, max_slices=args.slice_len, dropout=args.dropout,
        ).to(device)
    else:
        model = HPDiDModel(
            vocab_cfg=vmaps, pitch_id_to_pc=p2pc, dim=args.dim,
            time_depth=args.time_depth, diff_depth=args.inner_depth,
            heads=args.heads, ff_dim=args.ff_dim, max_slices=args.slice_len, dropout=args.dropout,
            use_voice_leading=not args.no_voice_leading,
            use_bar_anchor=not args.no_bar_anchor,
            use_global_memory=args.use_global_memory,
            use_active_ts=args.use_active_ts,
            use_harmonic_plan=not args.no_harmonic_plan,
            inner_paradigm=args.inner_paradigm,
            pa_mlsdes_weight=args.pa_mlsdes_weight,
            future_plan_weight=args.future_plan_weight,
            pc_loss_weight=args.pc_loss_weight,
            chord_cons_weight=args.chord_cons_weight,
            full_mask_prob=args.full_mask_prob,
            min_mask_prob=args.min_mask_prob,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Built {args.model.upper()} model: {n_params/1e6:.2f}M params", flush=True)

    history = []
    t0 = time.time()
    if args.eval_only_ckpt is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

        def get_lr(step):
            if step < args.warmup_steps:
                return args.lr * (step + 1) / max(1, args.warmup_steps)
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            return args.lr * 0.05 + args.lr * 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        best_val = float("inf")
        step = 0
        micro = 0
        acc_metrics = {}
        optimizer.zero_grad(set_to_none=True)
        model.train()

        while step < args.max_steps:
            for hdr, nts, smask in train_loader:
                hdr = hdr.to(device, non_blocking=True)
                nts = nts.to(device, non_blocking=True)
                smask = smask.to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, mdict = model(hdr, nts, smask)

                (loss / args.grad_accum).backward()
                for k, v in mdict.items():
                    acc_metrics[k] = acc_metrics.get(k, 0.0) + v / args.grad_accum
                micro += 1

                if micro % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    cur_lr = get_lr(step)
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    if ema is not None:
                        ema.update(model, step)

                    if step % 100 == 0 or step == 1:
                        el = time.time() - t0
                        mem = torch.cuda.max_memory_allocated() / 1e9
                        mstr = " ".join([f"{k}={v:.4f}" for k, v in acc_metrics.items()])
                        print(f"step {step:5d}/{args.max_steps} | {mstr} | lr={cur_lr:.2e} | {step/max(el,1e-6):.2f} steps/s | mem={mem:.2f}GB", flush=True)
                        rec = {"step": step, "lr": cur_lr, "elapsed_s": el}
                        rec.update(acc_metrics)
                        history.append(rec)
                    acc_metrics = {}

                    if step % args.eval_every == 0 or step == args.max_steps:
                        model.eval()
                        ema_backup = ema.apply_to(model) if ema is not None else None
                        v_totals = {}
                        v_cnt = 0
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            for vh, vn, vm in val_loader:
                                vh, vn, vm = vh.to(device), vn.to(device), vm.to(device)
                                _, vmd = model(vh, vn, vm)
                                for k, v in vmd.items():
                                    v_totals[k] = v_totals.get(k, 0.0) + v
                                v_cnt += 1
                        v_avg = {k: v / max(v_cnt, 1) for k, v in v_totals.items()}
                        key_metric = v_avg.get("diff_ce", v_avg.get("note_ce", v_avg["loss"])) + 0.5 * v_avg["hdr_ce"]
                        vstr = " ".join([f"{k}={v:.4f}" for k, v in v_avg.items()])
                        print(f"  [VAL step {step}] {vstr} | score={key_metric:.4f}", flush=True)
                        history.append({"step": step, "val": v_avg, "val_score": key_metric})
                        if key_metric < best_val:
                            best_val = key_metric
                            torch.save({"step": step, "model": model.state_dict(), "val_score": best_val, "args": vars(args)}, args.out_dir / "best.pt")
                            if args.save_raw_ckpt and ema is not None and ema_backup is not None:
                                torch.save({"step": step, "model": ema_backup, "val_score": best_val, "args": vars(args)}, args.out_dir / "best_raw.pt")
                        if ema is not None and ema_backup is not None:
                            ema.restore(model, ema_backup)
                        model.train()

                    if step >= args.max_steps:
                        break
        ckpt_path = args.out_dir / "best.pt"
    else:
        ckpt_path = args.eval_only_ckpt

    # Load best checkpoint & run comprehensive evaluation
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"\nLoaded best checkpoint (step={ckpt['step']}, val_score={ckpt['val_score']:.4f})", flush=True)

    # Load GT Val reference distributions
    gt_dir = args.gt_val_dir
    gt_stats, gt_dists = evaluate_midi_dir(gt_dir, gt_dists=None)

    summary = {
        "model": args.model,
        "n_params": n_params,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "best_step": ckpt["step"],
        "best_val_score": ckpt["val_score"],
        "train_time_s": round(time.time() - t0, 2),
        "b1_speed": {},
        "uncond_eval": {},
        "zero_shot_ctrl": {},
    }

    # 1. Measure exact B=1 single-stream speed (5-seed average for low variance!)
    b2p, ts2bs = build_metric_tensors(vmaps)
    print("\n=== Measuring B=1 single-stream speed (5-seed average) ===", flush=True)
    if args.model == "did":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            model.generate(batch_size=1, max_slices=32, target_notes=64, seed=1, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs, use_active_ts=args.use_active_ts)
            torch.cuda.synchronize()
            tot_n, tot_s, tot_el = 0, 0, 0.0
            for sd in range(10, 15):
                ts0 = time.perf_counter()
                gh, gn = model.generate(batch_size=1, max_slices=400, target_notes=512, temperature=args.gen_temp, top_p=args.gen_top_p, seed=sd, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs, use_active_ts=args.use_active_ts)
                torch.cuda.synchronize()
                tot_el += time.perf_counter() - ts0
                tot_n += int(gh[0, :, 4].sum().item())
                tot_s += int(gh.shape[1])
            summary["b1_speed"]["DID_AR"] = {
                "notes_per_sec": round(tot_n / tot_el, 2),
                "ms_per_slice": round(1000.0 * tot_el / max(tot_s, 1), 2),
                "notes": tot_n,
                "slices": tot_s,
                "elapsed_s": round(tot_el, 3),
            }
            print(f"  B=1 DID-2D-AR: {tot_n/tot_el:.2f} notes/s | {1000.0*tot_el/max(tot_s,1):.2f} ms/slice ({tot_n} notes / {tot_s} slices in {tot_el:.2f}s)", flush=True)
    else:
        if args.inner_paradigm == "serial_ar":
            spd_cfgs = [(1, 0)]
        elif args.inner_paradigm in ("nar_indep", "nar_trans"):
            spd_cfgs = [(1, 0)]
        else:
            spd_cfgs = [(4, 0), (4, 1), (2, 0), (1, 0)]
        for st, corr in spd_cfgs:
            tag = "Serial_AR" if args.inner_paradigm == "serial_ar" else (f"T{st}" + (f"_corr{corr}" if corr > 0 else ""))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                model.generate(batch_size=1, max_slices=32, target_notes=64, steps=st, corrector_steps=corr, schedule=args.gen_schedule, seed=1, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs)
                torch.cuda.synchronize()
                tot_n, tot_s, tot_el = 0, 0, 0.0
                for sd in range(10, 15):
                    ts0 = time.perf_counter()
                    gh, gn = model.generate(batch_size=1, max_slices=400, target_notes=512, steps=st, corrector_steps=corr, schedule=args.gen_schedule, temperature=args.gen_temp, top_p=args.gen_top_p, seed=sd, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs)
                    torch.cuda.synchronize()
                    tot_el += time.perf_counter() - ts0
                    tot_n += int(gh[0, :, 4].sum().item())
                    tot_s += int(gh.shape[1])
                summary["b1_speed"][tag] = {
                    "notes_per_sec": round(tot_n / tot_el, 2),
                    "ms_per_slice": round(1000.0 * tot_el / max(tot_s, 1), 2),
                    "notes": tot_n,
                    "slices": tot_s,
                    "elapsed_s": round(tot_el, 3),
                }
                print(f"  B=1 HP-DiD {tag}: {tot_n/tot_el:.2f} notes/s | {1000.0*tot_el/max(tot_s,1):.2f} ms/slice ({tot_n} notes / {tot_s} slices in {tot_el:.2f}s)", flush=True)

    # 2. Generate N=64 unconditional samples & evaluate on full unified suite
    print(f"\n=== Generating N={args.num_gen} unconditional SOD pieces (target 1024 notes) ===", flush=True)
    if args.model == "did":
        eval_configs = [("DID_AR", 0, 0)]
    elif args.inner_paradigm == "serial_ar":
        eval_configs = [("Serial_AR", 1, 0)]
    elif args.inner_paradigm in ("nar_indep", "nar_trans"):
        eval_configs = [("T1", 1, 0)]
    elif args.inner_paradigm == "maskgit":
        eval_configs = [("T4", 4, 0), ("T8", 8, 0), ("T2", 2, 0), ("T1", 1, 0)]
    else:
        eval_configs = [("T4", 4, 0), ("T4_corr1", 4, 1), ("T2", 2, 0), ("T1", 1, 0)]
    for tag, st, corr in eval_configs:
        gen_dir = args.out_dir / f"gen_{tag}"
        gen_dir.mkdir(parents=True, exist_ok=True)
        n_gen = args.num_gen if tag in ("DID_AR", "T4", "T4_corr1") else min(64, args.num_gen)
        bs_g = 16
        idx_out = 0
        for start in range(0, n_gen, bs_g):
            cur_bs = min(bs_g, n_gen - start)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if args.model == "did":
                    gh, gn = model.generate(batch_size=cur_bs, max_slices=600, target_notes=1024, temperature=args.gen_temp, top_p=args.gen_top_p, seed=args.seed + 1000 + start, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs, use_active_ts=args.use_active_ts)
                else:
                    gh, gn = model.generate(batch_size=cur_bs, max_slices=600, target_notes=1024, steps=st, corrector_steps=corr, temperature=args.gen_temp, top_p=args.gen_top_p, schedule=args.gen_schedule, seed=args.seed + 1000 + start, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs)
            gh_np, gn_np = gh.numpy(), gn.numpy()
            for bi in range(cur_bs):
                h_tr, n_tr = trim_to_target_notes(gh_np[bi], gn_np[bi], 1024)
                slices_to_midi(h_tr, n_tr, vmaps, output_path=gen_dir / f"sod_{idx_out:03d}.mid")
                idx_out += 1
        stats, _ = evaluate_midi_dir(gen_dir, gt_dists=gt_dists)
        summary["uncond_eval"][tag] = stats
        print(
            f"  [{tag:9s}] SC={stats['sc']:.4f} PE={stats['pe']:.4f} PCE={stats['pce']:.4f} | "
            f"GC={stats['gc']:.4f} Cons={stats['consonance']:.4f} Poly={stats['poly']:.2f} Inst={stats['insts']:.2f} PR={stats['pr']:.1f} | "
            f"OA_PC={stats['oa_pc']:.3f} OA_Pi={stats['oa_pitch']:.3f} OA_Du={stats['oa_dur']:.3f} OA_Po={stats['oa_poly']:.3f} OA_In={stats['oa_inst']:.3f} -> OA_Avg={stats['oa_avg']:.4f}",
            flush=True,
        )

    # Save piano-roll of sample 0
    if args.model == "did":
        first_tag = "DID_AR"
    elif args.inner_paradigm == "serial_ar":
        first_tag = "Serial_AR"
    elif args.inner_paradigm in ("nar_indep", "nar_trans"):
        first_tag = "T1"
    else:
        first_tag = "T4"
    p0 = args.out_dir / f"gen_{first_tag}" / "sod_000.mid"
    if p0.exists():
        save_pianoroll_comparison([p0], [f"{args.out_dir.name} ({first_tag})"], args.out_dir / "sample0_pianoroll.png")

    # 3. Zero-Shot Controllability Benchmarks (All 5 paradigms via HPDiDModel!)
    if args.model == "hpdid":
        print("\n=== Running Zero-Shot Controllability Benchmarks (C1-C4) ===", flush=True)
        zs_steps = 1 if args.inner_paradigm in ("nar_indep", "nar_trans", "serial_ar") else 4
        zs_corr = (1 if args.inner_paradigm == "diffusion" else 0) if args.zs_corrector_steps < 0 else args.zs_corrector_steps
        summary["zero_shot_ctrl"] = evaluate_zero_shot_controls(
            model, val_ds, vmaps, args.out_dir, gt_dists, device,
            steps=zs_steps, temperature=args.gen_temp, top_p=args.gen_top_p,
            schedule=args.gen_schedule, corrector_steps=zs_corr,
        )

    with open(args.out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved complete results to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
