#!/usr/bin/env python3
"""
Package B (GPU 0): ICML Hardening —
  B1: Multi-Seed Statistical Robustness & Paired Bootstrap Significance (N=256 = 4 x 64 seeds)
      on SOD (ShiKuang T=4, T=1 vs Compound Word vs REMI) & LakhClean (ShiKuang T=2, T=4 vs Compound Word vs REMI).
  B2: Long-Horizon Extrapolation & Drift Benchmark (4,096 notes = ~1,200 slices = >2.3x training window)
      on SOD (N=32 pieces): ShiKuang (T=4, T=1) vs Compound Word vs REMI.
      Evaluates chronological quarters Q1 (0-1k), Q2 (1k-2k), Q3 (2k-3k), Q4 (3k-4k):
      SC, Consonance, Inst count, Polyphony, Key Drift JSD(PC_Q1, PC_Q4), Inst Drift JSD(Inst_Q1, Inst_Q4).
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import muspy
import numpy as np
import pretty_midi
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Amadeus.symbolic_encoding import decoding_utils
from data_representation import vocab_utils
from shikuang.metrics import CONSONANT_INTERVALS, collect_distributions, evaluate_midi_dir, extract_midi_features, histogram_oa
from shikuang.model import HPDiDModel
from shikuang.representation import build_vocab_maps, slices_to_midi
from scripts.train_1d_baselines import Compound1DModel, REMIModel, REMIFlatCodec
from scripts.train_unconditional import build_metric_tensors, trim_to_target_notes


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > 0, p * np.log2(np.maximum(p, 1e-15) / np.maximum(m, 1e-15)), 0.0))
    kl_qm = np.sum(np.where(q > 0, q * np.log2(np.maximum(q, 1e-15) / np.maximum(m, 1e-15)), 0.0))
    return float(0.5 * (kl_pm + kl_qm))


def _bootstrap_oa_ci(valid_recs: list, gt_dists: dict, n_boot: int = 2000, seed: int = 42):
    """Bootstrap 95% CI on OA_Avg over the N=256 pieces."""
    rng = np.random.default_rng(seed)
    N = len(valid_recs)
    # Pre-bin each piece's histograms for 100x faster exact bootstrap!
    pc_h = np.array([np.histogram(r["pcs"], bins=np.arange(13))[0] for r in valid_recs], dtype=np.float64)
    pi_h = np.array([np.histogram(r["pitches"], bins=np.arange(129))[0] for r in valid_recs], dtype=np.float64)
    du_h = np.array([np.histogram(np.log2(np.clip(r["durs"], 0.02, 8.0)), bins=np.linspace(-6, 3, 37))[0] for r in valid_recs], dtype=np.float64)
    po_h = np.array([np.histogram(r["slice_sizes"], bins=np.arange(1, 20))[0] for r in valid_recs], dtype=np.float64)
    in_h = np.array([np.histogram(r["inst_progs"], bins=np.arange(129))[0] for r in valid_recs], dtype=np.float64)

    g_pc = np.histogram(gt_dists["pcs"], bins=np.arange(13))[0].astype(np.float64)
    g_pi = np.histogram(gt_dists["pitches"], bins=np.arange(129))[0].astype(np.float64)
    g_du = np.histogram(np.log2(np.clip(gt_dists["durs"], 0.02, 8.0)), bins=np.linspace(-6, 3, 37))[0].astype(np.float64)
    g_po = np.histogram(gt_dists["slice_sizes"], bins=np.arange(1, 20))[0].astype(np.float64)
    g_in = np.histogram(gt_dists["inst_progs"], bins=np.arange(129))[0].astype(np.float64)
    for g in (g_pc, g_pi, g_du, g_po, g_in):
        g /= max(g.sum(), 1.0)

    def _oa(mat, g, idx):
        s = mat[idx].sum(axis=0)
        s /= max(s.sum(), 1.0)
        return float(np.minimum(s, g).sum())

    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        boots[b] = 0.2 * (
            _oa(pc_h, g_pc, idx) + _oa(pi_h, g_pi, idx) + _oa(du_h, g_du, idx)
            + _oa(po_h, g_po, idx) + _oa(in_h, g_in, idx)
        )
    return boots


def eval_quarter_drift_worker(mid_path_str: str):
    """Split a long-horizon 4,096-note MIDI into 4 chronological note-quarters and compute drift."""
    try:
        pm = pretty_midi.PrettyMIDI(mid_path_str)
        notes = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                notes.append((n.start, n.end, n.pitch, inst.program))
        notes.sort(key=lambda x: (x[0], -x[2]))
        if len(notes) < 2000:
            return {"valid": False, "n_notes": len(notes)}

        qs = []
        n_tot = min(len(notes), 4096)
        q_size = n_tot // 4
        q_pc_hists = []
        q_inst_hists = []
        for qi in range(4):
            seg = notes[qi * q_size : (qi + 1) * q_size]
            # Scale consistency via best major/minor scale match over 12 keys
            pcs = np.array([p % 12 for _, _, p, _ in seg])
            pc_h = np.bincount(pcs, minlength=12).astype(np.float64)
            q_pc_hists.append(pc_h)
            in_h = np.bincount([pr for _, _, _, pr in seg], minlength=128).astype(np.float64)
            q_inst_hists.append(in_h)
            # Best major/minor 7-note scale overlap (exact MusPy SC definition)
            maj = [0, 2, 4, 5, 7, 9, 11]
            mnr = [0, 2, 3, 5, 7, 8, 10]
            best_sc = 0.0
            tot_c = max(pc_h.sum(), 1.0)
            for root in range(12):
                s1 = pc_h[[(root + k) % 12 for k in maj]].sum() / tot_c
                s2 = pc_h[[(root + k) % 12 for k in mnr]].sum() / tot_c
                best_sc = max(best_sc, float(s1), float(s2))

            # Vertical consonance & polyphony
            og = {}
            for s, e, p, pr in seg:
                og.setdefault(round(s * 20), []).append(p)
            cp, tp = 0, 0
            for g in og.values():
                g = g[:16]
                if len(g) >= 2:
                    for i in range(len(g)):
                        for j in range(i + 1, len(g)):
                            if abs(g[i] - g[j]) % 12 in CONSONANT_INTERVALS:
                                cp += 1
                            tp += 1
            cons = cp / tp if tp > 0 else 0.9
            poly = float(np.mean([len(g) for g in og.values()]))
            insts = len(set(pr for _, _, _, pr in seg))
            qs.append({"sc": best_sc, "cons": cons, "poly": poly, "insts": insts})

        key_drift = _jsd(q_pc_hists[0], q_pc_hists[3])
        inst_drift = _jsd(q_inst_hists[0], q_inst_hists[3])
        return {
            "valid": True,
            "n_notes": len(notes),
            "duration_s": float(pm.get_end_time()),
            "quarters": qs,
            "key_drift_q1_q4": key_drift,
            "inst_drift_q1_q4": inst_drift,
        }
    except Exception as e:
        return {"valid": False, "error": str(e)}


def load_shikuang(ckpt_path: Path, vocab_path: Path, res: int, max_slices: int, device):
    vmaps = build_vocab_maps(vocab_path, in_beat_resolution=res)
    p2pc = torch.zeros(vmaps["num_pitch"], dtype=torch.long)
    for pid, mp in vmaps["pitch_id_to_midi"].items():
        p2pc[pid] = (mp % 12) + 1
    b2p, ts2bs = build_metric_tensors(vmaps)
    model = HPDiDModel(
        vocab_cfg=vmaps, pitch_id_to_pc=p2pc, dim=768, time_depth=12, diff_depth=4,
        heads=12, ff_dim=2048, max_slices=max_slices, dropout=0.1,
        use_voice_leading=True, use_bar_anchor=True, use_global_memory=True,
        use_active_ts=True, use_harmonic_plan=True, inner_paradigm="diffusion",
        future_plan_weight=0.1, full_mask_prob=0.15, min_mask_prob=0.10,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, vmaps, b2p, ts2bs


def load_1d(mode: str, ckpt_path: Path, vocab_path: Path, res: int, max_len: int, device):
    vocab = vocab_utils.MusicTokenVocabNB(in_vocab_file_path=vocab_path, event_data=None, encoding_scheme="nb", num_features=5)
    decoder = decoding_utils.MidiDecoder4NB(vocab=vocab, in_beat_resolution=res, dataset_name="SOD")
    if mode == "remi":
        codec = REMIFlatCodec(vocab)
        model = REMIModel(codec.vocab_size, dim=768, depth=18, heads=12, ff_dim=2048, max_len=max_len).to(device)
    else:
        codec = None
        vsizes = [int(vocab.get_vocab_size()[f]) for f in vocab.feature_list]
        model = Compound1DModel(mode, vsizes, dim=768, depth=18, heads=12, ff_dim=2048, max_len=max_len).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, vocab, decoder, codec


def gen_shikuang_batch(model, vmaps, b2p, ts2bs, out_dir: Path, n_pieces: int, steps: int, target_notes: int, max_slices: int, seed_base: int, bs: int = 16):
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_out = 0
    t0 = time.perf_counter()
    for start in range(0, n_pieces, bs):
        cur_bs = min(bs, n_pieces - start)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gh, gn = model.generate(
                batch_size=cur_bs, max_slices=max_slices, target_notes=target_notes,
                steps=steps, corrector_steps=0, temperature=1.0, top_p=0.98,
                schedule="margin", seed=seed_base + start, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
            )
        gh_np, gn_np = gh.numpy(), gn.numpy()
        for bi in range(cur_bs):
            h_tr, n_tr = trim_to_target_notes(gh_np[bi], gn_np[bi], target_notes)
            slices_to_midi(h_tr, n_tr, vmaps, output_path=out_dir / f"piece_{idx_out:04d}.mid")
            idx_out += 1
    return time.perf_counter() - t0


def gen_1d_batch(mode, model, vocab, decoder, codec, out_dir: Path, n_pieces: int, target_notes: int, seed_base: int, bs: int = 16):
    out_dir.mkdir(parents=True, exist_ok=True)
    sos_row = [int(x) for x in vocab.sos_token[0]]
    eos_type = int(vocab.event2idx["type"]["EOS"])
    idx_out = 0
    t0 = time.perf_counter()
    for start in range(0, n_pieces, bs):
        cur_bs = min(bs, n_pieces - start)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if mode == "remi":
                seqs = model.generate(codec, batch_size=cur_bs, target_notes=target_notes, max_tokens=int(target_notes * 3.7), temperature=1.0, top_p=0.98, seed=seed_base + start)
            else:
                seqs = model.generate(sos_row, eos_type, batch_size=cur_bs, max_steps=target_notes, temperature=1.0, top_p=0.98, seed=seed_base + start)
        for bi in range(cur_bs):
            try:
                if mode == "remi":
                    nb5 = codec.decode(seqs[bi].numpy(), max_notes=target_notes)
                    t_seq = torch.from_numpy(nb5).unsqueeze(0)
                else:
                    t_seq = seqs[bi : bi + 1]
                midi_obj = decoder(t_seq, output_path=None)
                midi_obj.dump(str(out_dir / f"piece_{idx_out:04d}.mid"))
            except Exception:
                pass
            idx_out += 1
    return time.perf_counter() - t0


def score_n256(mid_dir: Path, gt_dists: dict):
    """Score N=256 pieces split into 4 independent 64-piece seeds + pooled 2000-resample bootstrap."""
    files = sorted(mid_dir.glob("*.mid"))[:256]
    with ProcessPoolExecutor(max_workers=16) as pool:
        recs = list(pool.map(extract_midi_features, [str(p) for p in files]))
    valid = [r for r in recs if r.get("valid")]
    # 4 chunk-seeds of 64 pieces each
    seed_oas, seed_cons, seed_scs = [], [], []
    for si in range(4):
        chunk = [r for r in recs[si * 64 : (si + 1) * 64] if r.get("valid")]
        if not chunk:
            continue
        dists = collect_distributions(chunk)
        oa_pc = histogram_oa(dists["pcs"], gt_dists["pcs"], bins=np.arange(13))
        oa_pi = histogram_oa(dists["pitches"], gt_dists["pitches"], bins=np.arange(129))
        oa_du = histogram_oa(np.log2(np.clip(dists["durs"], 0.02, 8.0)), np.log2(np.clip(gt_dists["durs"], 0.02, 8.0)), bins=np.linspace(-6, 3, 37))
        oa_po = histogram_oa(dists["slice_sizes"], gt_dists["slice_sizes"], bins=np.arange(1, 20))
        oa_in = histogram_oa(dists["inst_progs"], gt_dists["inst_progs"], bins=np.arange(129))
        seed_oas.append(0.2 * (oa_pc + oa_pi + oa_du + oa_po + oa_in))
        seed_cons.append(float(np.mean([r["consonance"] for r in chunk if r.get("consonance") is not None])))
        seed_scs.append(float(np.mean([r["sc"] for r in chunk])))

    # Full pooled N=256 OA_Avg & bootstrap distribution
    dists_all = collect_distributions(valid)
    oa_all = 0.2 * (
        histogram_oa(dists_all["pcs"], gt_dists["pcs"], bins=np.arange(13))
        + histogram_oa(dists_all["pitches"], gt_dists["pitches"], bins=np.arange(129))
        + histogram_oa(np.log2(np.clip(dists_all["durs"], 0.02, 8.0)), np.log2(np.clip(gt_dists["durs"], 0.02, 8.0)), bins=np.linspace(-6, 3, 37))
        + histogram_oa(dists_all["slice_sizes"], gt_dists["slice_sizes"], bins=np.arange(1, 20))
        + histogram_oa(dists_all["inst_progs"], gt_dists["inst_progs"], bins=np.arange(129))
    )
    boots = _bootstrap_oa_ci(valid, gt_dists, n_boot=2000, seed=42)
    return {
        "n_valid": len(valid),
        "oa_pooled_256": float(oa_all),
        "oa_4seed_mean": float(np.mean(seed_oas)),
        "oa_4seed_std": float(np.std(seed_oas, ddof=1)) if len(seed_oas) > 1 else 0.0,
        "oa_4seeds": [round(x, 4) for x in seed_oas],
        "oa_boot_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        "cons_4seed_mean": float(np.mean(seed_cons)),
        "cons_4seed_std": float(np.std(seed_cons, ddof=1)) if len(seed_cons) > 1 else 0.0,
        "sc_4seed_mean": float(np.mean(seed_scs)),
        "sc_4seed_std": float(np.std(seed_scs, ddof=1)) if len(seed_scs) > 1 else 0.0,
    }, boots


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_root = ROOT / "outputs/hardening_audit"
    out_root.mkdir(parents=True, exist_ok=True)
    report = {"B1_multiseed_256": {}, "B1_bootstrap_pvals": {}, "B2_long_horizon_4096": {}}

    # ===================== B1: SOD N=256 (4x64 seeds) =====================
    print("=== [B1] SOD N=256 (4 x 64 Seeds) Statistical Robustness ===", flush=True)
    _, sod_gt = evaluate_midi_dir(ROOT / "outputs/sod_amadeus_127m/gt_val_samples", gt_dists=None)
    sod_boots = {}

    m_sk, vmaps, b2p, ts2bs = load_shikuang(
        ROOT / "outputs/sod_shikuang_final_512_127m/best.pt",
        ROOT / "vocab/vocab_SOD/vocab_SOD_nb5.json", 12, max_slices=2400, device=device,
    )
    for tag, st in [("ShiKuang_T4", 4), ("ShiKuang_T1", 1)]:
        d = out_root / f"sod_n256_{tag}"
        gen_shikuang_batch(m_sk, vmaps, b2p, ts2bs, d, n_pieces=256, steps=st, target_notes=1024, max_slices=600, seed_base=5000, bs=16)
        res, bts = score_n256(d, sod_gt)
        report["B1_multiseed_256"][f"SOD_{tag}"] = res
        sod_boots[tag] = bts
        print(f"  SOD {tag:14s} | 4-seed OA={res['oa_4seed_mean']:.4f}±{res['oa_4seed_std']:.4f} | Pooled256={res['oa_pooled_256']:.4f} CI95={res['oa_boot_ci95'][0]:.4f}-{res['oa_boot_ci95'][1]:.4f} | Cons={res['cons_4seed_mean']:.4f}±{res['cons_4seed_std']:.4f}", flush=True)

    # Also run B2 Long-Horizon (4,096 notes, N=32) for ShiKuang while model is loaded!
    print("\n=== [B2] SOD Long-Horizon Extrapolation (4,096 notes = >2.3x Train Window, N=32) ===", flush=True)
    for tag, st in [("ShiKuang_T4", 4), ("ShiKuang_T1", 1)]:
        d = out_root / f"sod_long4096_{tag}"
        el = gen_shikuang_batch(m_sk, vmaps, b2p, ts2bs, d, n_pieces=32, steps=st, target_notes=4096, max_slices=2200, seed_base=9000, bs=16)
        with ProcessPoolExecutor(max_workers=16) as pool:
            qrecs = list(pool.map(eval_quarter_drift_worker, [str(p) for p in sorted(d.glob("*.mid"))]))
        valid = [r for r in qrecs if r.get("valid")]
        q_agg = []
        for qi in range(4):
            q_agg.append({
                "sc": float(np.mean([r["quarters"][qi]["sc"] for r in valid])),
                "cons": float(np.mean([r["quarters"][qi]["cons"] for r in valid])),
                "insts": float(np.mean([r["quarters"][qi]["insts"] for r in valid])),
                "poly": float(np.mean([r["quarters"][qi]["poly"] for r in valid])),
            })
        b2_res = {
            "n_valid": len(valid), "gen_time_s": round(el, 2),
            "avg_notes": float(np.mean([r["n_notes"] for r in valid])),
            "avg_dur_s": float(np.mean([r["duration_s"] for r in valid])),
            "quarters": q_agg,
            "key_drift_q1_q4": float(np.mean([r["key_drift_q1_q4"] for r in valid])),
            "inst_drift_q1_q4": float(np.mean([r["inst_drift_q1_q4"] for r in valid])),
        }
        report["B2_long_horizon_4096"][tag] = b2_res
        print(
            f"  Long4k {tag:12s} | valid={len(valid)}/32 | dur={b2_res['avg_dur_s']:.0f}s | {el:.1f}s | "
            f"SC(Q1->Q4)={q_agg[0]['sc']:.3f}->{q_agg[3]['sc']:.3f} | Cons(Q1->Q4)={q_agg[0]['cons']:.3f}->{q_agg[3]['cons']:.3f} | "
            f"Inst(Q1->Q4)={q_agg[0]['insts']:.2f}->{q_agg[3]['insts']:.2f} | KeyDrift={b2_res['key_drift_q1_q4']:.4f} InstDrift={b2_res['inst_drift_q1_q4']:.4f}",
            flush=True,
        )
    del m_sk
    torch.cuda.empty_cache()

    # Load SOD CPWord & REMI for both B1 (N=256) and B2 (4,096 notes)
    for mode, cname, ckpt_p, max_l in [
        ("cpword", "CPWord", ROOT / "outputs/sod_cpword_127m/best.pt", 4200),
        ("remi", "REMI", ROOT / "outputs/sod_remi_127m/best.pt", 16000),
    ]:
        m1d, vocab, dec, codec = load_1d(mode, ckpt_p, ROOT / "vocab/vocab_SOD/vocab_SOD_nb5.json", 12, max_len=max_l, device=device)
        d256 = out_root / f"sod_n256_{cname}"
        gen_1d_batch(mode, m1d, vocab, dec, codec, d256, n_pieces=256, target_notes=1024, seed_base=5000, bs=16)
        res, bts = score_n256(d256, sod_gt)
        report["B1_multiseed_256"][f"SOD_{cname}"] = res
        sod_boots[cname] = bts
        print(f"  SOD {cname:14s} | 4-seed OA={res['oa_4seed_mean']:.4f}±{res['oa_4seed_std']:.4f} | Pooled256={res['oa_pooled_256']:.4f} CI95={res['oa_boot_ci95'][0]:.4f}-{res['oa_boot_ci95'][1]:.4f} | Cons={res['cons_4seed_mean']:.4f}±{res['cons_4seed_std']:.4f}", flush=True)

        d4k = out_root / f"sod_long4096_{cname}"
        el = gen_1d_batch(mode, m1d, vocab, dec, codec, d4k, n_pieces=32, target_notes=4096, seed_base=9000, bs=8)
        with ProcessPoolExecutor(max_workers=16) as pool:
            qrecs = list(pool.map(eval_quarter_drift_worker, [str(p) for p in sorted(d4k.glob("*.mid"))]))
        valid = [r for r in qrecs if r.get("valid")]
        q_agg = []
        for qi in range(4):
            q_agg.append({
                "sc": float(np.mean([r["quarters"][qi]["sc"] for r in valid])) if valid else 0.0,
                "cons": float(np.mean([r["quarters"][qi]["cons"] for r in valid])) if valid else 0.0,
                "insts": float(np.mean([r["quarters"][qi]["insts"] for r in valid])) if valid else 0.0,
                "poly": float(np.mean([r["quarters"][qi]["poly"] for r in valid])) if valid else 0.0,
            })
        b2_res = {
            "n_valid": len(valid), "gen_time_s": round(el, 2),
            "avg_notes": float(np.mean([r["n_notes"] for r in valid])) if valid else 0.0,
            "avg_dur_s": float(np.mean([r["duration_s"] for r in valid])) if valid else 0.0,
            "quarters": q_agg,
            "key_drift_q1_q4": float(np.mean([r["key_drift_q1_q4"] for r in valid])) if valid else 0.0,
            "inst_drift_q1_q4": float(np.mean([r["inst_drift_q1_q4"] for r in valid])) if valid else 0.0,
        }
        report["B2_long_horizon_4096"][cname] = b2_res
        print(
            f"  Long4k {cname:12s} | valid={len(valid)}/32 | dur={b2_res['avg_dur_s']:.0f}s | {el:.1f}s | "
            f"SC(Q1->Q4)={q_agg[0]['sc']:.3f}->{q_agg[3]['sc']:.3f} | Cons(Q1->Q4)={q_agg[0]['cons']:.3f}->{q_agg[3]['cons']:.3f} | "
            f"Inst(Q1->Q4)={q_agg[0]['insts']:.2f}->{q_agg[3]['insts']:.2f} | KeyDrift={b2_res['key_drift_q1_q4']:.4f} InstDrift={b2_res['inst_drift_q1_q4']:.4f}",
            flush=True,
        )
        del m1d
        torch.cuda.empty_cache()

    # Bootstrap p-values on SOD N=256
    for base in ("CPWord", "REMI"):
        for sk in ("ShiKuang_T4", "ShiKuang_T1"):
            diff = sod_boots[sk] - sod_boots[base]
            p_val = float(np.mean(diff <= 0.0))
            report["B1_bootstrap_pvals"][f"SOD_{sk}_vs_{base}"] = {
                "mean_diff": float(diff.mean()),
                "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                "p_one_sided": p_val,
            }
            print(f"  [Bootstrap p] SOD {sk} - {base} = {diff.mean():+.4f} (95% CI [{np.percentile(diff,2.5):+.4f}, {np.percentile(diff,97.5):+.4f}], p={p_val:.4f})", flush=True)

    # ===================== B1b: LakhClean N=256 (ShiKuang T=2 vs CPWord vs REMI) =====================
    print("\n=== [B1b] LakhClean N=256 (4 x 64 Seeds) Statistical Robustness ===", flush=True)
    _, lc_gt = evaluate_midi_dir(ROOT / "outputs/lakhclean_gt_val_samples", gt_dists=None)
    lc_boots = {}
    m_lc, vm_lc, b2p_lc, ts2bs_lc = load_shikuang(
        ROOT / "outputs/lakhclean_shikuang_final_512_127m/best.pt",
        ROOT / "vocab/vocab_LakhClean/vocab_LakhClean_nb5.json", 4, max_slices=700, device=device,
    )
    for tag, st in [("ShiKuang_T2", 2), ("ShiKuang_T4", 4)]:
        d = out_root / f"lakh_n256_{tag}"
        gen_shikuang_batch(m_lc, vm_lc, b2p_lc, ts2bs_lc, d, n_pieces=256, steps=st, target_notes=1024, max_slices=600, seed_base=6000, bs=16)
        res, bts = score_n256(d, lc_gt)
        report["B1_multiseed_256"][f"Lakh_{tag}"] = res
        lc_boots[tag] = bts
        print(f"  Lakh {tag:14s} | 4-seed OA={res['oa_4seed_mean']:.4f}±{res['oa_4seed_std']:.4f} | Pooled256={res['oa_pooled_256']:.4f} CI95={res['oa_boot_ci95'][0]:.4f}-{res['oa_boot_ci95'][1]:.4f} | Cons={res['cons_4seed_mean']:.4f}±{res['cons_4seed_std']:.4f}", flush=True)
    del m_lc
    torch.cuda.empty_cache()

    for mode, cname, ckpt_p in [
        ("cpword", "CPWord", ROOT / "outputs/lakhclean_cpword_127m/best.pt"),
        ("remi", "REMI", ROOT / "outputs/lakhclean_remi_127m/best.pt"),
    ]:
        m1d, vocab, dec, codec = load_1d(mode, ckpt_p, ROOT / "vocab/vocab_LakhClean/vocab_LakhClean_nb5.json", 4, max_len=4500, device=device)
        d256 = out_root / f"lakh_n256_{cname}"
        gen_1d_batch(mode, m1d, vocab, dec, codec, d256, n_pieces=256, target_notes=1024, seed_base=6000, bs=16)
        res, bts = score_n256(d256, lc_gt)
        report["B1_multiseed_256"][f"Lakh_{cname}"] = res
        lc_boots[cname] = bts
        print(f"  Lakh {cname:14s} | 4-seed OA={res['oa_4seed_mean']:.4f}±{res['oa_4seed_std']:.4f} | Pooled256={res['oa_pooled_256']:.4f} CI95={res['oa_boot_ci95'][0]:.4f}-{res['oa_boot_ci95'][1]:.4f} | Cons={res['cons_4seed_mean']:.4f}±{res['cons_4seed_std']:.4f}", flush=True)
        del m1d
        torch.cuda.empty_cache()

    for base in ("CPWord", "REMI"):
        diff = lc_boots["ShiKuang_T2"] - lc_boots[base]
        p_val = float(np.mean(diff <= 0.0))
        report["B1_bootstrap_pvals"][f"Lakh_ShiKuang_T2_vs_{base}"] = {
            "mean_diff": float(diff.mean()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "p_one_sided": p_val,
        }
        print(f"  [Bootstrap p] Lakh ShiKuang_T2 - {base} = {diff.mean():+.4f} (95% CI [{np.percentile(diff,2.5):+.4f}, {np.percentile(diff,97.5):+.4f}], p={p_val:.4f})", flush=True)

    out_json = out_root / "multiseed_and_long_horizon.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Package B report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
