#!/usr/bin/env python3
"""
Unified, ungameable multi-metric evaluation suite for SOD symbolic music models.
Computes:
  - Paper Table 1 metrics: SC (↑), PE (↓), PCE (↓) via MusPy
  - Structural & Orchestral metrics: Groove Consistency (↑), Polyphony, Active Instruments,
    Pitch Range, Vertical Harmonic Consonance (↑)
  - Distribution Fidelity vs Held-Out SOD Val GT: Overlapping Area (OA ↑) on Pitch-Class,
    Pitch, Duration, Polyphony, Instrument histograms + OA_Avg (↑)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import muspy
import numpy as np
import pretty_midi

CONSONANT_INTERVALS = {0, 3, 4, 5, 7, 8, 9}


def extract_midi_features(mid_path_str: str):
    res = {"path": mid_path_str, "valid": False}
    try:
        pm = pretty_midi.PrettyMIDI(mid_path_str)
        all_notes = []
        inst_progs = []
        for inst in pm.instruments:
            if inst.is_drum or len(inst.notes) == 0:
                continue
            for n in inst.notes:
                all_notes.append((n.start, n.end, n.pitch, inst.program))
                inst_progs.append(inst.program)
        if len(all_notes) < 8:
            return res

        m = muspy.read_midi(mid_path_str)
        sc = float(muspy.scale_consistency(m))
        pe = float(muspy.pitch_entropy(m))
        pce = float(muspy.pitch_class_entropy(m))
        pr = float(muspy.pitch_range(m))
        poly = float(muspy.polyphony(m))
        try:
            gc = float(muspy.groove_consistency(m, measure_resolution=48))
        except Exception:
            gc = float("nan")
        if any(np.isnan(v) for v in (sc, pe, pce)):
            return res

        # Vertical consonance across simultaneous onset / sounding notes
        # Group by quantized start time (10ms bin) to measure vertical chord consonance
        onset_groups = {}
        for s, e, p, prog in all_notes:
            key = round(s * 20)  # 50ms window
            onset_groups.setdefault(key, []).append(p)
        cons_pairs = 0
        total_pairs = 0
        slice_sizes = []
        for grp in onset_groups.values():
            slice_sizes.append(len(grp))
            if len(grp) >= 2:
                # cap at 16 for speed
                g = grp[:16]
                for i in range(len(g)):
                    for j in range(i + 1, len(g)):
                        iv = abs(g[i] - g[j]) % 12
                        if iv in CONSONANT_INTERVALS:
                            cons_pairs += 1
                        total_pairs += 1
        consonance = (cons_pairs / total_pairs) if total_pairs > 0 else float("nan")

        # Per-note histograms for OA computation
        pitches = [p for _, _, p, _ in all_notes]
        pcs = [p % 12 for p in pitches]
        durs = [min(max(e - s, 0.02), 8.0) for s, e, _, _ in all_notes]

        res.update(
            {
                "valid": True,
                "num_notes": len(all_notes),
                "duration_s": float(pm.get_end_time()),
                "num_instruments": len(set(inst_progs)),
                "sc": sc,
                "pe": pe,
                "pce": pce,
                "pr": pr,
                "poly": poly,
                "gc": gc if not np.isnan(gc) else None,
                "consonance": consonance if not np.isnan(consonance) else None,
                "pitches": pitches,
                "pcs": pcs,
                "durs": durs,
                "slice_sizes": slice_sizes,
                "inst_progs": inst_progs,
            }
        )
    except Exception as e:
        res["error"] = str(e)
    return res


def histogram_oa(samples_a, samples_b, bins):
    if len(samples_a) == 0 or len(samples_b) == 0:
        return 0.0
    ha, _ = np.histogram(samples_a, bins=bins, density=False)
    hb, _ = np.histogram(samples_b, bins=bins, density=False)
    pa = ha / max(ha.sum(), 1)
    pb = hb / max(hb.sum(), 1)
    return float(np.minimum(pa, pb).sum())


def collect_distributions(valid_recs):
    return {
        "pcs": np.concatenate([r["pcs"] for r in valid_recs]) if valid_recs else np.array([]),
        "pitches": np.concatenate([r["pitches"] for r in valid_recs]) if valid_recs else np.array([]),
        "durs": np.concatenate([r["durs"] for r in valid_recs]) if valid_recs else np.array([]),
        "slice_sizes": np.concatenate([r["slice_sizes"] for r in valid_recs]) if valid_recs else np.array([]),
        "inst_progs": np.concatenate([r["inst_progs"] for r in valid_recs]) if valid_recs else np.array([]),
    }


def evaluate_midi_dir(mid_dir: Path, gt_dists=None, max_files: int = 100):
    mid_files = sorted(mid_dir.glob("*.mid"))[:max_files]
    with ProcessPoolExecutor(max_workers=16) as pool:
        recs = list(pool.map(extract_midi_features, [str(p) for p in mid_files]))
    valid = [r for r in recs if r.get("valid")]
    if not valid:
        return {"n_total": len(mid_files), "n_valid": 0}, None

    dists = collect_distributions(valid)
    mean = lambda k: float(np.mean([r[k] for r in valid if r.get(k) is not None]))
    stats = {
        "n_total": len(mid_files),
        "n_valid": len(valid),
        "valid_rate": len(valid) / max(len(mid_files), 1),
        "avg_notes": mean("num_notes"),
        "avg_duration_s": mean("duration_s"),
        "sc": mean("sc"),
        "pe": mean("pe"),
        "pce": mean("pce"),
        "pr": mean("pr"),
        "poly": mean("poly"),
        "gc": mean("gc"),
        "insts": mean("num_instruments"),
        "consonance": mean("consonance"),
    }

    if gt_dists is not None:
        oa_pc = histogram_oa(dists["pcs"], gt_dists["pcs"], bins=np.arange(13))
        oa_pitch = histogram_oa(dists["pitches"], gt_dists["pitches"], bins=np.arange(129))
        oa_dur = histogram_oa(
            np.log2(np.clip(dists["durs"], 0.02, 8.0)),
            np.log2(np.clip(gt_dists["durs"], 0.02, 8.0)),
            bins=np.linspace(-6, 3, 37),
        )
        oa_poly = histogram_oa(dists["slice_sizes"], gt_dists["slice_sizes"], bins=np.arange(1, 20))
        oa_inst = histogram_oa(dists["inst_progs"], gt_dists["inst_progs"], bins=np.arange(129))
        is_single_inst = len(set(gt_dists["inst_progs"])) <= 1
        oa_terms = [oa_pc, oa_pitch, oa_dur, oa_poly] if is_single_inst else [oa_pc, oa_pitch, oa_dur, oa_poly, oa_inst]
        stats.update(
            {
                "oa_pc": oa_pc,
                "oa_pitch": oa_pitch,
                "oa_dur": oa_dur,
                "oa_poly": oa_poly,
                "oa_inst": oa_inst,
                "oa_avg": float(np.mean(oa_terms)),
            }
        )
    return stats, dists


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", type=Path, required=True)
    parser.add_argument("--dirs", type=str, required=True, help="Comma-separated label=path pairs")
    parser.add_argument("--out_json", type=Path, default=None)
    args = parser.parse_args()

    gt_stats, gt_dists = evaluate_midi_dir(args.gt_dir, gt_dists=None)
    all_res = {"GT_SOD_Val": gt_stats}
    print(
        f"{'Model':32s} | {'SC↑':>6s} {'PE↓':>6s} {'PCE↓':>6s} | {'GC↑':>6s} {'Cons↑':>6s} {'Poly':>5s} {'Inst':>5s} {'PR':>5s} | {'OA_PC':>6s} {'OA_Pi':>6s} {'OA_Du':>6s} {'OA_Po':>6s} {'OA_In':>6s} {'OA_Avg↑':>7s}"
    )
    print("-" * 135)
    print(
        f"{'GT_SOD_Val':32s} | {gt_stats['sc']:6.4f} {gt_stats['pe']:6.4f} {gt_stats['pce']:6.4f} | "
        f"{gt_stats['gc']:6.4f} {gt_stats['consonance']:6.4f} {gt_stats['poly']:5.2f} {gt_stats['insts']:5.2f} {gt_stats['pr']:5.1f} | "
        f"{'1.000':>6s} {'1.000':>6s} {'1.000':>6s} {'1.000':>6s} {'1.000':>6s} {'1.0000':>7s}"
    )

    for item in args.dirs.split(","):
        label, path_str = item.split("=", 1)
        st, _ = evaluate_midi_dir(Path(path_str), gt_dists=gt_dists)
        all_res[label] = st
        if st["n_valid"] == 0:
            print(f"{label:32s} | NO VALID MIDIS")
            continue
        print(
            f"{label:32s} | {st['sc']:6.4f} {st['pe']:6.4f} {st['pce']:6.4f} | "
            f"{st['gc']:6.4f} {st['consonance']:6.4f} {st['poly']:5.2f} {st['insts']:5.2f} {st['pr']:5.1f} | "
            f"{st['oa_pc']:6.3f} {st['oa_pitch']:6.3f} {st['oa_dur']:6.3f} {st['oa_poly']:6.3f} {st['oa_inst']:6.3f} {st['oa_avg']:7.4f}"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    main()


def save_pianoroll_comparison(mid_paths, titles, out_png: Path):
    """Render stacked quick-look piano-roll PNG for training sanity checks."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(mid_paths), 1, figsize=(12, 3.2 * len(mid_paths)))
    if len(mid_paths) == 1:
        axes = [axes]
    for ax, mp, title in zip(axes, mid_paths, titles):
        try:
            pm = pretty_midi.PrettyMIDI(str(mp))
            for inst in pm.instruments:
                if inst.is_drum:
                    continue
                for n in inst.notes:
                    if n.start <= 30.0:
                        ax.plot([n.start, min(n.end, 30.0)], [n.pitch, n.pitch], lw=1.6, alpha=0.8)
            ax.set_xlim(0, 30.0)
            ax.set_ylim(24, 100)
        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {e}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("MIDI Pitch")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
