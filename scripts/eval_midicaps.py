#!/usr/bin/env python3
"""
Package C (GPU 1): ICML Hardening — Large-Scale MidiCaps Hardening:
  C1: Deep Audit of saved N=200 MidiCaps MIDIs (Amadeus-S T=8/4/1 vs Text-ShiKuang T=4/2/1):
      - Harmonic Consonance (Cons), Polyphony, Groove (GC), Instrument Precision vs Recall,
      - Prompt-Complexity Stratified CI_F1 (1-2 vs 3-4 vs 5+ requested instruments).
  C2: Large-Scale N=1,000 Strictly Held-Out MidiCaps Evaluation (test_set == True):
      - Text-ShiKuang (T=1, T=2, T=4; cfg=1.5, temp=1.0, top_p=0.96) on N=1,000 held-out prompts
      - Official pretrained Amadeus-S (T=8) on the exact same first N=500 held-out prompts
      - Exact paired bootstrap 95% CIs and p-values on N=500 + full N=1,000 stability!
"""


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import muspy
import numpy as np
import pretty_midi
import torch
from transformers import T5EncoderModel, T5Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from Amadeus.symbolic_encoding import decoding_utils
from Amadeus.symbolic_encoding.compile_utils import reverse_shift_and_pad_for_tensor
from shikuang.metrics import CONSONANT_INTERVALS
from eval_text2midi import (
    FastSubDecoderHelper,
    aggregate_metrics,
    eval_single_midi,
    generate_batch_fast,
    load_amadeus_s,
)
from shikuang.text_model import TextShiKuangModel
from shikuang.midicaps_data import load_midicaps_vocab_cfg, slices_to_midi_midicaps, ts_to_bar_steps
from train_text_shikuang import _eval_ck10_worker


def _musical_quality_worker(mid_path_str: str):
    """Extract vertical consonance, polyphony, groove consistency from a MidiCaps MIDI."""
    try:
        pm = pretty_midi.PrettyMIDI(mid_path_str)
        notes = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            for n in inst.notes:
                notes.append((n.start, n.end, n.pitch))
        if len(notes) < 8:
            return {"valid": False}
        og = {}
        for s, e, p in notes:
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
        cons = cp / tp if tp > 0 else float("nan")
        m = muspy.read_midi(mid_path_str)
        poly = float(muspy.polyphony(m))
        try:
            gc = float(muspy.groove_consistency(m, measure_resolution=48))
        except Exception:
            gc = float("nan")
        return {
            "valid": True,
            "cons": cons if not np.isnan(cons) else None,
            "poly": poly if not np.isnan(poly) else None,
            "gc": gc if not np.isnan(gc) else None,
        }
    except Exception:
        return {"valid": False}


def evaluate_midicaps_dir(mid_dir: Path, gt_records: list, prog2name: dict):
    mid_jobs = [(mid_dir / f"sample_{i:04d}.mid", gt_records[i], prog2name) for i in range(len(gt_records))]
    with ProcessPoolExecutor(max_workers=16) as pool:
        per_res = list(pool.map(eval_single_midi, mid_jobs))
        ck10_vals = list(pool.map(_eval_ck10_worker, [(str(m), g["key"]) for m, g, _ in mid_jobs]))
        mq_res = list(pool.map(_musical_quality_worker, [str(m) for m, _, _ in mid_jobs]))

    agg = aggregate_metrics(per_res)
    agg["ck_10s"] = float(np.mean(ck10_vals))
    cons_vals = [r["cons"] for r in mq_res if r.get("valid") and r.get("cons") is not None]
    poly_vals = [r["poly"] for r in mq_res if r.get("valid") and r.get("poly") is not None]
    gc_vals = [r["gc"] for r in mq_res if r.get("valid") and r.get("gc") is not None]
    agg["consonance"] = float(np.mean(cons_vals)) if cons_vals else 0.0
    agg["poly"] = float(np.mean(poly_vals)) if poly_vals else 0.0
    agg["gc"] = float(np.mean(gc_vals)) if gc_vals else 0.0

    # Stratified by prompt complexity (number of GT instruments requested)
    strata = {"1_2_inst": [], "3_4_inst": [], "5plus_inst": []}
    for r, gt in zip(per_res, gt_records):
        if not r.get("valid"):
            continue
        k = len(set(gt.get("instrument_summary", [])))
        if k <= 2:
            strata["1_2_inst"].append(r)
        elif k <= 4:
            strata["3_4_inst"].append(r)
        else:
            strata["5plus_inst"].append(r)
    agg["stratified_f1"] = {
        sk: {
            "n": len(sv),
            "ci_f1": float(np.mean([x["ci_f1_name"] for x in sv])) if sv else 0.0,
            "ci_prec": float(np.mean([x["ci_prec_name"] for x in sv])) if sv else 0.0,
            "ci_rec": float(np.mean([x["ci_recall_name"] for x in sv])) if sv else 0.0,
        }
        for sk, sv in strata.items()
    }
    return agg, per_res, ck10_vals, mq_res


def paired_bootstrap_diff(a_vals, b_vals, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    N = len(a)
    diffs = np.empty(n_boot)
    for bi in range(n_boot):
        idx = rng.integers(0, N, size=N)
        diffs[bi] = a[idx].mean() - b[idx].mean()
    return {
        "mean_diff": float(a.mean() - b.mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_one_sided": float(np.mean(diffs <= 0.0)),
    }


def main():
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_root = ROOT / "outputs/hardening_audit/midicaps_scale"
    out_root.mkdir(parents=True, exist_ok=True)
    # CRITICAL: eval_single_midi expects STRING keys in prog2name!
    prog2name = json.loads((ROOT / "outputs/midicaps_prog2name.json").read_text())

    # Load full held-out test pool
    test_pool = []
    with open(ROOT / "data_manifests/midicaps/train.json") as f:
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

    report = {"C1_n200_deep_audit": {}, "C2_n1000_text_shikuang": {}, "C2_n500_paired_vs_amadeus": {}, "C2_n500_bootstrap_pvals": {}}

    # ===================== C1: Deep Audit of Existing N=200 MIDIs =====================
    print("=== [C1] Deep Musical Quality & Complexity Audit on Saved N=200 MidiCaps MIDIs ===", flush=True)
    sel200 = random.Random(42).sample(test_pool, 200)
    c1_dirs = [
        ("AmadeusS_T8", ROOT / "outputs/eval_midicaps_amadeus_locked/T8"),
        ("AmadeusS_T4", ROOT / "outputs/eval_midicaps_amadeus_locked/T4"),
        ("AmadeusS_T1", ROOT / "outputs/eval_midicaps_amadeus_locked/T1"),
        ("TextShiKuang_T4", ROOT / "outputs/midicaps_text_shikuang_v2_164m/eval_T4_cfg1.5"),
        ("TextShiKuang_T2", ROOT / "outputs/midicaps_text_shikuang_v2_164m/eval_T2_cfg1.5"),
        ("TextShiKuang_T1", ROOT / "outputs/midicaps_text_shikuang_v2_164m/eval_T1_cfg1.5"),
    ]
    for tag, d in c1_dirs:
        if not d.exists():
            continue
        agg, _, _, _ = evaluate_midicaps_dir(d, sel200, prog2name)
        report["C1_n200_deep_audit"][tag] = agg
        sf = agg["stratified_f1"]
        print(
            f"  {tag:16s} | Cons={agg['consonance']:.4f} SC={agg.get('sc',0):.4f} Poly={agg['poly']:.2f} | "
            f"Prec={agg.get('ci_prec_name',0)*100:5.2f}% Rec={agg.get('ci_recall_name',0)*100:5.2f}% F1={agg.get('ci_f1_name',0)*100:5.2f}% | "
            f"F1(1-2 / 3-4 / 5+ inst)={sf['1_2_inst']['ci_f1']*100:.1f}% / {sf['3_4_inst']['ci_f1']*100:.1f}% / {sf['5plus_inst']['ci_f1']*100:.1f}%",
            flush=True,
        )

    # ===================== C2: Large-Scale N=1,000 Held-Out Evaluation =====================
    print("\n=== [C2] Large-Scale N=1,000 Held-Out MidiCaps Evaluation (seed=1234) ===", flush=True)
    sel1000 = random.Random(1234).sample(test_pool, 1000)
    prompts1000 = [r["caption"] for r in sel1000]

    # Encode 1,000 prompts once with Flan-T5-Base
    tokenizer = T5Tokenizer.from_pretrained(str(ROOT / "models/flan-t5-base"))
    t5 = T5EncoderModel.from_pretrained(str(ROOT / "models/flan-t5-base"), torch_dtype=torch.bfloat16).to(device).eval()
    all_ctx, all_mask = [], []
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(prompts1000), 64):
            toks = tokenizer(prompts1000[i : i + 64], return_tensors="pt", padding="max_length", truncation=True, max_length=128).to(device)
            all_ctx.append(t5(input_ids=toks.input_ids, attention_mask=toks.attention_mask).last_hidden_state.cpu())
            all_mask.append(toks.attention_mask.bool().cpu())
    all_ctx = torch.cat(all_ctx, dim=0)
    all_mask = torch.cat(all_mask, dim=0)
    del t5
    torch.cuda.empty_cache()

    # Load Text-ShiKuang (164M)
    vcfg = load_midicaps_vocab_cfg(ROOT / "dataset/represented_data/slices2d_MidiCaps/vocab_midicaps_2d.json")
    p2pc = torch.zeros(vcfg["num_pitch"], dtype=torch.long)
    for pid, mp in vcfg["pitch_id_to_midi"].items():
        p2pc[int(pid)] = (int(mp) % 12) + 1
    b2p = torch.zeros(vcfg["num_beat"], dtype=torch.long)
    for bid in range(1, vcfg["num_beat"]):
        b2p[bid] = bid - 1
    ts2bs = torch.full((vcfg["num_ts"],), 16, dtype=torch.long)
    for tid_s, ts_name in vcfg["ts_i2e"].items():
        if ts_name:
            ts2bs[int(tid_s)] = ts_to_bar_steps(ts_name)

    ckpt = torch.load(ROOT / "outputs/midicaps_text_shikuang_v2_164m/best.pt", map_location=device, weights_only=False)
    model = TextShiKuangModel(vcfg, p2pc, dim=768, time_depth=12, diff_depth=4, heads=12, ff_dim=2048, max_slices=512).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ts_per500 = {}
    for st in (1, 2, 4):
        tag = f"T{st}"
        sdir = out_root / f"text_shikuang_{tag}"
        sdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        tot_notes = 0
        if not (sdir / "sample_0999.mid").exists():
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for start in range(0, 1000, 32):
                    end = min(start + 32, 1000)
                    gh, gn = model.generate(
                        all_ctx[start:end], all_mask[start:end],
                        max_slices=384, target_notes=1024, steps=st,
                        temperature=1.0, top_p=0.96, cfg_scale=1.5,
                        seed=1234 + start, beat_id_to_pos=b2p, ts_id_to_bar_steps=ts2bs,
                    )
                    gh_np, gn_np = gh.numpy(), gn.numpy()
                    for off in range(end - start):
                        idx = start + off
                        slices_to_midi_midicaps(gh_np[off], gn_np[off], sdir / f"sample_{idx:04d}.mid")
                        tot_notes += int(gh_np[off, :, 5].sum())
        el = time.perf_counter() - t0
        agg1000, per1000, ck10_1000, mq1000 = evaluate_midicaps_dir(sdir, sel1000, prog2name)
        agg1000["gen_time_s"] = round(el, 2)
        agg1000["batched_nps"] = round(tot_notes / max(el, 1e-6), 2)
        report["C2_n1000_text_shikuang"][tag] = agg1000
        print(
            f"  [N=1000 Text-ShiKuang {tag}] ({el:.1f}s, {agg1000['batched_nps']:.0f} n/s) | "
            f"CTS={agg1000.get('cts',0)*100:.2f}% TBT={agg1000.get('tbt',0)*100:.2f}% "
            f"CK10/full={agg1000['ck_10s']*100:.2f}/{agg1000.get('ck',0)*100:.2f}% | "
            f"CI_full={agg1000.get('ci_full_name',0)*100:.2f}% Prec={agg1000.get('ci_prec_name',0)*100:.2f}% "
            f"F1={agg1000.get('ci_f1_name',0)*100:.2f}% Jacc={agg1000.get('ci_jaccard_name',0)*100:.2f}% | "
            f"SC={agg1000.get('sc',0):.4f} Cons={agg1000['consonance']:.4f}",
            flush=True,
        )
        # Also slice first N=500 for exact paired comparison vs Amadeus-S T=8
        agg500 = aggregate_metrics(per1000[:500])
        agg500["ck_10s"] = float(np.mean(ck10_1000[:500]))
        c500 = [r["cons"] for r in mq1000[:500] if r.get("valid") and r.get("cons") is not None]
        agg500["consonance"] = float(np.mean(c500)) if c500 else 0.0
        report["C2_n500_paired_vs_amadeus"][f"TextShiKuang_{tag}"] = agg500
        ts_per500[tag] = (per1000[:500], ck10_1000[:500], mq1000[:500])

    del model
    torch.cuda.empty_cache()

    # Run official pretrained Amadeus-S (T=8) on the exact same first N=500 prompts
    print("\n=== [C2b] Official Pretrained Amadeus-S (T=8) on Exact Same N=500 Held-Out Prompts ===", flush=True)
    cfg_a, model_a, vocab_a = load_amadeus_s(ROOT / "models/Amadeus-S", str(ROOT / "models/flan-t5-base"), device)
    helper_a = FastSubDecoderHelper(model_a.decoder.net.sub_decoder, vocab_a)
    decoder_a = decoding_utils.MidiDecoder4NB(vocab=vocab_a, in_beat_resolution=4, dataset_name=cfg_a.dataset)
    first_feat = cfg_a.data_params.first_pred_feature

    adir = out_root / "amadeus_s_T8_n500"
    adir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tot_tok_a = 0
    for start in range(0, 500, 16):
        end = min(start + 16, 500)
        seqs, _, _ = generate_batch_fast(
            model_a, helper_a, all_ctx[start:end].float(),
            max_seq_len=1024, steps=8, threshold=0.99, temperature=1.0,
            use_bf16=True, seed=1234 + start,
        )
        tot_tok_a += sum(s.shape[1] - 1 for s in seqs)
        for off, seq in enumerate(seqs):
            idx = start + off
            rev = reverse_shift_and_pad_for_tensor(seq, first_feat)
            try:
                midi_obj = decoder_a(rev, output_path=None)
                midi_obj.dump(str(adir / f"sample_{idx:04d}.mid"))
            except Exception:
                pass
    el_a = time.perf_counter() - t0
    agg_a500, per_a500, ck10_a500, mq_a500 = evaluate_midicaps_dir(adir, sel1000[:500], prog2name)
    agg_a500["gen_time_s"] = round(el_a, 2)
    agg_a500["batched_nps"] = round(tot_tok_a / max(el_a, 1e-6), 2)
    report["C2_n500_paired_vs_amadeus"]["AmadeusS_T8"] = agg_a500
    print(
        f"  [N=500  Amadeus-S T=8 ] ({el_a:.1f}s, {agg_a500['batched_nps']:.0f} n/s) | "
        f"CTS={agg_a500.get('cts',0)*100:.2f}% TBT={agg_a500.get('tbt',0)*100:.2f}% "
        f"CK10/full={agg_a500['ck_10s']*100:.2f}/{agg_a500.get('ck',0)*100:.2f}% | "
        f"CI_full={agg_a500.get('ci_full_name',0)*100:.2f}% Prec={agg_a500.get('ci_prec_name',0)*100:.2f}% "
        f"F1={agg_a500.get('ci_f1_name',0)*100:.2f}% Jacc={agg_a500.get('ci_jaccard_name',0)*100:.2f}% | "
        f"SC={agg_a500.get('sc',0):.4f} Cons={agg_a500['consonance']:.4f}",
        flush=True,
    )

    # Paired bootstrap p-values on N=500 (Text-ShiKuang T=1 & T=4 vs Amadeus-S T=8)
    for tag in ("T1", "T4"):
        p_ts, ck_ts, mq_ts = ts_per500[tag]
        pvals = {}
        for mk in ("cts", "tbt", "ck", "ci_full_name", "ci_f1_name", "ci_jaccard_name", "sc"):
            av = [float(x.get(mk, 0.0) or 0.0) for x in p_ts]
            bv = [float(x.get(mk, 0.0) or 0.0) for x in per_a500]
            pvals[mk] = paired_bootstrap_diff(av, bv)
        pvals["ck_10s"] = paired_bootstrap_diff(ck_ts, ck10_a500)
        c_av = [float(x.get("cons") or 0.0) for x in mq_ts]
        c_bv = [float(x.get("cons") or 0.0) for x in mq_a500]
        pvals["consonance"] = paired_bootstrap_diff(c_av, c_bv)
        report["C2_n500_bootstrap_pvals"][f"TextShiKuang_{tag}_vs_AmadeusS_T8"] = pvals
        print(f"  [Paired Bootstrap N=500] Text-ShiKuang {tag} vs Amadeus-S T=8:", flush=True)
        for mk in ("tbt", "ck_10s", "ci_full_name", "ci_f1_name", "sc", "consonance"):
            d = pvals[mk]
            print(f"    {mk:14s}: diff={d['mean_diff']:+.4f} CI95=[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] p={d['p_one_sided']:.4f}", flush=True)

    out_json = out_root / "midicaps_hardening_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Package C report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
