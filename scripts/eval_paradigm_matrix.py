#!/usr/bin/env python3
"""
Unified 5-Way Inner Decoding Paradigm Matrix Evaluator on SOD:
  1. Serial Inner AR       (outputs/ablation_paradigm_serial_ar/best.pt)
  2. Parallel Indep (NAR)  (outputs/ablation_paradigm_nar_indep/best.pt)
  3. Parallel Trans + CE   (outputs/ablation_paradigm_nar_trans/best.pt)
  4. Masked Trans / MaskGIT(outputs/ablation_paradigm_maskgit/best.pt)
  5. Discrete Diffusion    (outputs/sod_shikuang_final_512_127m/best.pt)

Measures on an IDLE GPU with 100% matched settings:
  - Matched C1-C4 Zero-Shot Controllability for ShiKuang (T=4 corr=0, T=4+corr1, T=1)
    so every paradigm has apples-to-apples C1 (Lead Acc), C2 (Chord), C3 (Ensemble),
    and C4 (Bottom-Up Bass Harmonization) numbers!
  - Also evaluates NAR-Trans under post-hoc clamping (in-distribution u=1.0 forward
    pass + overwriting locked cells afterward) vs. OOD in-attention clamping so we
    report both and never strawman NAR-Trans.
  - Measures 20-seed idle B=1 speed (notes/s & ms/slice) for all 5 paradigms on the
    exact same hardware for an apples-to-apples speed column in Table 4.
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
from pathlib import Path

import numpy as np
import torch

from shikuang.metrics import evaluate_midi_dir
from shikuang.model import HPDiDModel
from shikuang.representation import build_vocab_maps
from scripts.train_unconditional import (
    SOD2DDataset,
    build_metric_tensors,
    evaluate_zero_shot_controls,
)


def load_model(ckpt_path: Path, inner_paradigm: str, vmaps: dict, p2pc: torch.Tensor, device):
    model = HPDiDModel(
        vocab_cfg=vmaps,
        pitch_id_to_pc=p2pc,
        dim=768,
        time_depth=12,
        diff_depth=4,
        heads=12,
        ff_dim=2048,
        max_slices=512,
        dropout=0.1,
        use_voice_leading=True,
        use_bar_anchor=True,
        use_global_memory=True,
        use_active_ts=True,
        use_harmonic_plan=True,
        inner_paradigm=inner_paradigm,
        future_plan_weight=0.1,
        full_mask_prob=0.15,
        min_mask_prob=0.10,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, ckpt


def benchmark_speed_20seed(model, b2p, ts2bs, steps: int, schedule: str, corrector_steps: int = 0):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model.generate(
            batch_size=1, max_slices=32, target_notes=64,
            steps=steps, corrector_steps=corrector_steps, schedule=schedule,
            seed=1, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
        )
        torch.cuda.synchronize()
        tot_n, tot_s, tot_el = 0, 0, 0.0
        for sd in range(100, 120):
            ts0 = time.perf_counter()
            gh, gn = model.generate(
                batch_size=1, max_slices=400, target_notes=512,
                steps=steps, corrector_steps=corrector_steps, schedule=schedule,
                temperature=1.0, top_p=0.98, seed=sd,
                beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
            )
            torch.cuda.synchronize()
            tot_el += time.perf_counter() - ts0
            tot_n += int(gh[0, :, 4].sum().item())
            tot_s += int(gh.shape[1])
    return {
        "notes_per_sec": round(tot_n / tot_el, 2),
        "ms_per_slice": round(1000.0 * tot_el / max(tot_s, 1), 2),
        "avg_notes_per_slice": round(tot_n / max(tot_s, 1), 2),
        "notes": tot_n,
        "slices": tot_s,
        "elapsed_s": round(tot_el, 3),
    }


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    vmaps = build_vocab_maps(Path("vocab/vocab_SOD/vocab_SOD_nb5.json"), in_beat_resolution=12)
    p2pc = torch.zeros(vmaps["num_pitch"], dtype=torch.long)
    for pid, mp in vmaps["pitch_id_to_midi"].items():
        p2pc[pid] = (mp % 12) + 1
    b2p, ts2bs = build_metric_tensors(vmaps)

    val_ds = SOD2DDataset(
        Path("dataset/represented_data/slices2d_SOD/val_slices2d.npz"),
        vmaps, slice_len=512, is_train=False, pitch_desc=True,
        use_active_ts=True, balanced_pieces=False, p_start0=0.0, bar_aligned_chunks=True,
    )
    _, gt_dists = evaluate_midi_dir(Path("outputs/sod_amadeus_127m/gt_val_samples"), gt_dists=None)

    out_root = Path("outputs/ablation_paradigm_matrix")
    out_root.mkdir(parents=True, exist_ok=True)
    report = {"shikuang_zs_c1_c4": {}, "nar_trans_posthoc_zs": {}, "idle_speed_20seed": {}, "loaded_summaries": {}}

    # 1. Run full C1-C4 Zero-Shot on official ShiKuang for T=4 (corr=0), T=4+corr1, and T=1
    print("=== [1/3] Official ShiKuang C1-C4 Zero-Shot (T=4 corr=0, T=4+corr1, T=1) ===", flush=True)
    m_sk, _ = load_model(Path("outputs/sod_shikuang_final_512_127m/best.pt"), "diffusion", vmaps, p2pc, device)
    for tag, st, corr in [("T4_corr0", 4, 0), ("T4_corr1", 4, 1), ("T1_corr0", 1, 0)]:
        print(f"\n--- ShiKuang {tag} ---", flush=True)
        report["shikuang_zs_c1_c4"][tag] = evaluate_zero_shot_controls(
            m_sk, val_ds, vmaps, out_root / f"shikuang_{tag}", gt_dists, device,
            steps=st, temperature=1.0, top_p=0.98, schedule="margin", corrector_steps=corr,
        )
    report["idle_speed_20seed"]["diffusion_T1"] = benchmark_speed_20seed(m_sk, b2p, ts2bs, 1, "margin", 0)
    report["idle_speed_20seed"]["diffusion_T4"] = benchmark_speed_20seed(m_sk, b2p, ts2bs, 4, "margin", 0)
    report["idle_speed_20seed"]["diffusion_T8"] = benchmark_speed_20seed(m_sk, b2p, ts2bs, 8, "margin", 0)
    del m_sk
    torch.cuda.empty_cache()

    # 2. Evaluate NAR-Trans post-hoc clamping (in-distribution u=1.0 forward pass, then overwrite locked)
    print("\n=== [2/3] NAR-Trans Post-Hoc Clamping Check & 20-Seed Idle Speeds ===", flush=True)
    m_nt, _ = load_model(Path("outputs/ablation_paradigm_nar_trans/best.pt"), "nar_trans", vmaps, p2pc, device)
    orig_fwd = m_nt._run_diff_forward

    def in_dist_fwd(notes_b, k_b, mask_cell_b, u_b, mem_b, mem_mask_b, K_cap):
        slot_valid = torch.arange(K_cap, device=notes_b.device)[None, :] < k_b[:, None]
        all_masked = slot_valid.unsqueeze(-1).expand(notes_b.shape[0], K_cap, 3)
        return orig_fwd(notes_b, k_b, all_masked, torch.ones_like(u_b), mem_b, mem_mask_b, K_cap)

    m_nt._run_diff_forward = in_dist_fwd
    report["nar_trans_posthoc_zs"] = evaluate_zero_shot_controls(
        m_nt, val_ds, vmaps, out_root / "nar_trans_posthoc", gt_dists, device,
        steps=1, temperature=1.0, top_p=0.98, schedule="margin", corrector_steps=0,
    )
    m_nt._run_diff_forward = orig_fwd
    report["idle_speed_20seed"]["nar_trans_T1"] = benchmark_speed_20seed(m_nt, b2p, ts2bs, 1, "margin", 0)
    del m_nt
    torch.cuda.empty_cache()

    # 3. 20-seed idle B=1 speed for NAR-Indep, MaskGIT, and Serial Inner AR
    for name, ckpt_p, para, cfgs in [
        ("nar_indep", Path("outputs/ablation_paradigm_nar_indep/best.pt"), "nar_indep", [("T1", 1, "margin")]),
        ("maskgit", Path("outputs/ablation_paradigm_maskgit/best.pt"), "maskgit", [("T1", 1, "maskgit_cosine"), ("T4", 4, "maskgit_cosine"), ("T8", 8, "maskgit_cosine")]),
        ("serial_ar", Path("outputs/ablation_paradigm_serial_ar/best.pt"), "serial_ar", [("AR", 1, "margin")]),
    ]:
        if ckpt_p.exists():
            m, _ = load_model(ckpt_p, para, vmaps, p2pc, device)
            for ctag, st, sc in cfgs:
                sp = benchmark_speed_20seed(m, b2p, ts2bs, st, sc, 0)
                report["idle_speed_20seed"][f"{name}_{ctag}"] = sp
                print(f"  [20-seed idle B=1] {name}_{ctag}: {sp['notes_per_sec']:.2f} n/s ({sp['ms_per_slice']:.2f} ms/slice)", flush=True)
            del m
            torch.cuda.empty_cache()

    # Load all training summaries for unified aggregation
    for key, p in [
        ("serial_ar", Path("outputs/ablation_paradigm_serial_ar/summary.json")),
        ("nar_indep", Path("outputs/ablation_paradigm_nar_indep/summary.json")),
        ("nar_trans", Path("outputs/ablation_paradigm_nar_trans/summary.json")),
        ("maskgit_cosine", Path("outputs/ablation_paradigm_maskgit/summary.json")),
        ("maskgit_margin", Path("outputs/ablation_paradigm_maskgit_margin/summary.json")),
        ("shikuang_diffusion", Path("outputs/sod_shikuang_final_512_127m/summary.json")),
    ]:
        if p.exists():
            with open(p) as f:
                report["loaded_summaries"][key] = json.load(f)

    out_json = out_root / "paradigm_5way_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved complete 5-way paradigm matrix to {out_json}", flush=True)


if __name__ == "__main__":
    main()
