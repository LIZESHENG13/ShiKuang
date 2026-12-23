#!/usr/bin/env python3
"""
Unblind & Analyze Multi-Model Audio-LLM-as-a-Judge Results + Human-Judge Agreement.

Reads all judge output JSON files in:
  ./human_eval_private/llm_judges/*.json
Unblinds against blind_key.json, computes:
  - Track A: System Means +/- 95% CI, Mann-Whitney U vs Amadeus_T1, Clip-level Pearson/Spearman vs Human (N=27)
  - Track B: Debiased (3-perm averaged) Alignment, Quality, Win Rate, Position Consistency, Agreement vs Human
  - Track C: Raw (16 votes) & Position-Consistent Debiased (8 pairs, MT-Bench rule) Win Rates, Swap Consistency, Agreement vs Human
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PRIV = ROOT / "human_eval_private"
KEY_PATH = PRIV / "blind_key.json"
TASKS_PATH = ROOT / "audio_judge/tasks_86.json"
JUDGES_DIR = PRIV / "llm_judges"

sys.path.insert(0, str(ROOT))
import analyze_human_eval as ahe


def mean_ci95(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0
    m = float(arr.mean())
    if len(arr) < 2:
        return m, 0.0
    se = float(arr.std(ddof=1) / np.sqrt(len(arr)))
    ci = float(stats.t.ppf(0.975, df=len(arr) - 1) * se)
    return m, ci


def compute_human_reference(key):
    """Compute clip-level and system-level ground reference from valid N=27 real human submissions."""
    subs = list({s["submission_id"]: s for s in ahe.load_submissions()}.values())
    valid = [
        s for s in subs
        if np.std([it[k] for it in s["track_a"] for k in ("harmony", "coherence", "orchestration", "overall")]) > 1e-6
    ]

    # Track A clip-level & system-level human means
    ha_clip = defaultdict(list)
    ha_sys = defaultdict(list)
    for s in valid:
        for it in s["track_a"]:
            ha_clip[it["id"]].append(float(it["overall"]))
            ha_sys[key["track_a"][it["id"]]["system"]].append(float(it["overall"]))
    ha_clip_mean = {cid: float(np.mean(v)) for cid, v in ha_clip.items()}
    ha_sys_mean = {sn: float(np.mean(v)) for sn, v in ha_sys.items()}

    # Track B group-level human majority winner & system means
    hb_grp_votes = defaultdict(Counter)
    hb_sys_align = defaultdict(list)
    hb_sys_qual = defaultdict(list)
    for s in valid:
        for g in s["track_b"]:
            gid = g["group_id"]
            cmap = key["track_b"][gid]["clips"]
            hb_grp_votes[gid][cmap[g["best_id"]]["system"]] += 1
            for r in g["ratings"]:
                sn = cmap[r["id"]]["system"]
                hb_sys_align[sn].append(float(r["alignment"]))
                hb_sys_qual[sn].append(float(r["quality"]))
    hb_grp_maj = {gid: cnt.most_common(1)[0][0] for gid, cnt in hb_grp_votes.items()}

    # Track C pair-level human majority winner
    hc_pair_votes = defaultdict(Counter)
    for s in valid:
        for p in s["track_c"]:
            pid = p["pair_id"]
            ch = p["choice_id"]
            w = "Tie" if ch == "tie" else key["track_c"][pid]["clips"][ch]["system"]
            if w != "Tie":
                hc_pair_votes[pid][w] += 1
    hc_pair_maj = {}
    for pid, cnt in hc_pair_votes.items():
        top = cnt.most_common(2)
        if len(top) == 1 or top[0][1] > top[1][1]:
            hc_pair_maj[pid] = top[0][0]
        else:
            hc_pair_maj[pid] = "Tie"

    return {
        "n_humans": len(valid),
        "ha_clip": ha_clip_mean,
        "ha_sys": ha_sys_mean,
        "hb_grp_maj": hb_grp_maj,
        "hc_pair_maj": hc_pair_maj,
    }


def analyze_one_judge(jpath: Path, key: dict, tasks: dict, href: dict):
    data = json.loads(jpath.read_text())
    jname = data.get("judge_name", jpath.stem)
    print(f"\n{'='*78}")
    print(f"AUDIO-LLM JUDGE: {jname}  ({jpath.name})")
    print(f"{'='*78}")

    # ---------------- TRACK A ----------------
    ta_sys = defaultdict(lambda: defaultdict(list))
    ja_clip = {}
    for r in data.get("track_a", []):
        cid = r["clip_id"]
        sn = key["track_a"][cid]["system"]
        for d in ("harmony", "coherence", "orchestration", "overall"):
            ta_sys[sn][d].append(float(r[d]))
        ja_clip[cid] = float(r["overall"])

    a_order = ["Real_GT", "ShiKuang_T4", "ShiKuang_T1", "REMI", "Amadeus_T1"]
    print(f"\n[Track A: SOD Unconditional MOS ({len(ja_clip)}/40 clips)]")
    for sn in a_order:
        if sn not in ta_sys:
            continue
        parts = [f"{d[:4]}={mean_ci95(ta_sys[sn][d])[0]:.2f}" for d in ("harmony", "coherence", "orchestration")]
        mo, cio = mean_ci95(ta_sys[sn]["overall"])
        print(f"  {sn:12s} (n={len(ta_sys[sn]['overall']):2d}): {' | '.join(parts)} | Over={mo:.2f}±{cio:.2f}")

    for sk in ("ShiKuang_T4", "ShiKuang_T1"):
        if sk in ta_sys and "Amadeus_T1" in ta_sys:
            _, p = stats.mannwhitneyu(ta_sys[sk]["overall"], ta_sys["Amadeus_T1"]["overall"], alternative="greater")
            print(f"  [MW] {sk} > Amadeus_T1 (Overall): p = {p:.4g}")

    # Human agreement on Track A
    common_cids = sorted(set(ja_clip.keys()) & set(href["ha_clip"].keys()))
    if len(common_cids) >= 5:
        jx = [ja_clip[c] for c in common_cids]
        hx = [href["ha_clip"][c] for c in common_cids]
        r_clip, p_clip = stats.pearsonr(jx, hx)
        rho_clip, prho_clip = stats.spearmanr(jx, hx)
        jsys = [float(np.mean(ta_sys[s]["overall"])) for s in a_order if s in ta_sys]
        hsys = [href["ha_sys"][s] for s in a_order if s in ta_sys]
        rho_sys, _ = stats.spearmanr(jsys, hsys)
        tau_sys, _ = stats.kendalltau(jsys, hsys)
        print(
            f"  [Human Agreement vs N={href['n_humans']}] "
            f"System Spearman rho={rho_sys:.3f}, Kendall tau={tau_sys:.3f} | "
            f"Clip-level (n={len(common_cids)}) Pearson r={r_clip:.3f} (p={p_clip:.3g}), Spearman rho={rho_clip:.3f}"
        )

    # ---------------- TRACK B ----------------
    tb_task_map = {(t["group_id"], t["perm_id"]): t for t in tasks["track_b"]}
    tb_align = defaultdict(list)
    tb_qual = defaultdict(list)
    tb_raw_wins = Counter()
    tb_grp_votes = defaultdict(list)

    for r in data.get("track_b", []):
        gid, pid = r["group_id"], r["perm_id"]
        tinfo = tb_task_map[(gid, pid)]
        cmap = key["track_b"][gid]["clips"]
        for slot_l, slot_k in (("A", "slot_a"), ("B", "slot_b"), ("C", "slot_c")):
            cid = tinfo["slot_ids"][slot_l]
            sn = cmap[cid]["system"]
            tb_align[sn].append(float(r[f"{slot_k}_alignment"]))
            tb_qual[sn].append(float(r[f"{slot_k}_quality"]))
        win_cid = tinfo["slot_ids"][r["best_slot"]]
        win_sn = cmap[win_cid]["system"]
        tb_raw_wins[win_sn] += 1
        tb_grp_votes[gid].append(win_sn)

    tot_b = sum(tb_raw_wins.values())
    unanimous_b = sum(1 for vs in tb_grp_votes.values() if len(vs) == 3 and len(set(vs)) == 1)
    maj_b_wins = Counter()
    agree_b = 0
    for gid, vs in tb_grp_votes.items():
        top = Counter(vs).most_common(2)
        maj = top[0][0] if (len(top) == 1 or top[0][1] > top[1][1]) else "Tie"
        maj_b_wins[maj] += 1
        if maj == href["hb_grp_maj"].get(gid):
            agree_b += 1

    print(f"\n[Track B: MidiCaps Text-to-MIDI ({tot_b}/30 perm runs, {len(tb_grp_votes)} prompts)]")
    for sn in ("TextShiKuang_T1", "AmadeusS_T8", "AmadeusS_T1"):
        ma, cia = mean_ci95(tb_align[sn])
        mq, ciq = mean_ci95(tb_qual[sn])
        wr = 100.0 * tb_raw_wins[sn] / max(1, tot_b)
        print(
            f"  {sn:16s}: Align={ma:.2f}±{cia:.2f} | Qual={mq:.2f}±{ciq:.2f} | "
            f"PermWin={wr:5.1f}% ({tb_raw_wins[sn]}/{tot_b}) | MajWin={maj_b_wins[sn]}/10"
        )
    print(
        f"  [Reliability] 3-Perm Unanimous Consistency: {unanimous_b}/{len(tb_grp_votes)} ({100*unanimous_b/max(1,len(tb_grp_votes)):.1f}%) | "
        f"Prompt-Majority Agreement vs Human: {agree_b}/{len(tb_grp_votes)} ({100*agree_b/max(1,len(tb_grp_votes)):.1f}%)"
    )
    if len(tb_align["TextShiKuang_T1"]) == len(tb_align["AmadeusS_T1"]) and len(tb_align["TextShiKuang_T1"]) >= 6:
        try:
            _, p_ba = stats.wilcoxon(tb_align["TextShiKuang_T1"], tb_align["AmadeusS_T1"], alternative="greater")
            _, p_bq = stats.wilcoxon(tb_qual["TextShiKuang_T1"], tb_qual["AmadeusS_T1"], alternative="greater")
            print(f"  [Wilcoxon] TextShiKuang_T1 > AmadeusS_T1: Align p={p_ba:.3g}, Qual p={p_bq:.3g}")
        except Exception:
            pass

    # ---------------- TRACK C ----------------
    tc_task_map = {(t["pair_id"], t["order_id"]): t for t in tasks["track_c"]}
    tc_raw = Counter()
    tc_pair_res = defaultdict(dict)
    for r in data.get("track_c", []):
        pid, oid = r["pair_id"], r["order_id"]
        tinfo = tc_task_map[(pid, oid)]
        cmap = key["track_c"][pid]["clips"]
        ch = r["choice"]
        if ch == "tie":
            sn = "Tie"
        else:
            sn = cmap[tinfo["slot_ids"][ch]]["system"]
        tc_raw[sn] += 1
        tc_pair_res[pid][oid] = sn

    tc_debiased = Counter()
    consistent_c = 0
    agree_c = 0
    agree_c_denom = 0
    for pid, res in tc_pair_res.items():
        if "o0" in res and "o1" in res:
            if res["o0"] == res["o1"]:
                consistent_c += 1
                final = res["o0"]
            else:
                final = "Tie"
            tc_debiased[final] += 1
            hmaj = href["hc_pair_maj"].get(pid, "Tie")
            if hmaj != "Tie" and final != "Tie":
                agree_c_denom += 1
                if final == hmaj:
                    agree_c += 1

    tot_c_raw = sum(tc_raw.values())
    tot_c_deb = sum(tc_debiased.values())
    print(f"\n[Track C: C4 Bass Harmonization A/B ({tot_c_raw}/16 swap runs, {tot_c_deb} pairs)]")
    print(
        f"  Raw (16 runs):       ShiKuang_T4={tc_raw['ShiKuang_T4']} ({100*tc_raw['ShiKuang_T4']/max(1,tot_c_raw):.1f}%) | "
        f"Serial_AR={tc_raw['Serial_AR']} ({100*tc_raw['Serial_AR']/max(1,tot_c_raw):.1f}%) | Tie={tc_raw['Tie']}"
    )
    print(
        f"  Debiased (8 pairs):  ShiKuang_T4={tc_debiased['ShiKuang_T4']} | "
        f"Serial_AR={tc_debiased['Serial_AR']} | Tie/Inconsistent={tc_debiased['Tie']}"
    )
    print(
        f"  [Reliability] Swap-Order Consistency: {consistent_c}/{tot_c_deb} ({100*consistent_c/max(1,tot_c_deb):.1f}%) | "
        f"Decisive Agreement vs Human: {agree_c}/{agree_c_denom}"
    )

    tb_grp_maj = {}
    for gid, vs in tb_grp_votes.items():
        top = Counter(vs).most_common(2)
        tb_grp_maj[gid] = top[0][0] if (len(top) == 1 or top[0][1] > top[1][1]) else "Tie"

    tc_pair_final = {}
    for pid, res in tc_pair_res.items():
        if "o0" in res and "o1" in res:
            tc_pair_final[pid] = res["o0"] if res["o0"] == res["o1"] else "Tie"

    return {
        "judge_name": jname,
        "ja_clip": ja_clip,
        "ta_sys": {sn: float(np.mean(ta_sys[sn]["overall"])) for sn in a_order if sn in ta_sys},
        "tb_grp_maj": tb_grp_maj,
        "tb_align": {sn: float(np.mean(tb_align[sn])) for sn in ("TextShiKuang_T1", "AmadeusS_T8", "AmadeusS_T1") if tb_align[sn]},
        "tb_qual": {sn: float(np.mean(tb_qual[sn])) for sn in ("TextShiKuang_T1", "AmadeusS_T8", "AmadeusS_T1") if tb_qual[sn]},
        "tc_pair_final": tc_pair_final,
    }


def analyze_cross_judge(summaries: list, key: dict, href: dict):
    if len(summaries) < 2:
        return
    print(f"\n{'='*78}")
    print("CROSS-FAMILY INTER-JUDGE AGREEMENT & MULTI-JUDGE ENSEMBLE")
    print(f"{'='*78}")
    for i in range(len(summaries)):
        for j in range(i + 1, len(summaries)):
            s1, s2 = summaries[i], summaries[j]
            cids = sorted(set(s1["ja_clip"]) & set(s2["ja_clip"]))
            r, p = stats.pearsonr([s1["ja_clip"][c] for c in cids], [s2["ja_clip"][c] for c in cids])
            rho, _ = stats.spearmanr([s1["ja_clip"][c] for c in cids], [s2["ja_clip"][c] for c in cids])
            gids = sorted(set(s1["tb_grp_maj"]) & set(s2["tb_grp_maj"]))
            b_ag = sum(1 for g in gids if s1["tb_grp_maj"][g] == s2["tb_grp_maj"][g])
            pids = sorted(set(s1["tc_pair_final"]) & set(s2["tc_pair_final"]))
            c_ag = sum(1 for k in pids if s1["tc_pair_final"][k] == s2["tc_pair_final"][k])
            print(
                f"  {s1['judge_name']} vs {s2['judge_name']}:\n"
                f"    Track A clip (n={len(cids)}): Pearson r={r:.3f} (p={p:.3g}), Spearman rho={rho:.3f}\n"
                f"    Track B prompt-maj agree: {b_ag}/{len(gids)} ({100*b_ag/max(1,len(gids)):.1f}%)\n"
                f"    Track C pair-debiased agree: {c_ag}/{len(pids)} ({100*c_ag/max(1,len(pids)):.1f}%)"
            )

    # Equal-weight multi-judge ensemble on Track A clips
    common_cids = sorted(set.intersection(*(set(s["ja_clip"]) for s in summaries)) & set(href["ha_clip"]))
    if len(common_cids) >= 5:
        ens_clip = {c: float(np.mean([s["ja_clip"][c] for s in summaries])) for c in common_cids}
        ex = [ens_clip[c] for c in common_cids]
        hx = [href["ha_clip"][c] for c in common_cids]
        r_e, p_e = stats.pearsonr(ex, hx)
        rho_e, _ = stats.spearmanr(ex, hx)
        print(f"\n  [Multi-Family Ensemble ({len(summaries)} Judges) vs Human N={href['n_humans']}]")
        print(f"    Track A clip (n={len(common_cids)}): Pearson r={r_e:.3f} (p={p_e:.3g}), Spearman rho={rho_e:.3f}")
        by_sys = defaultdict(list)
        for c in common_cids:
            by_sys[key["track_a"][c]["system"]].append(ens_clip[c])
        for sn in ("Real_GT", "ShiKuang_T4", "ShiKuang_T1", "REMI", "Amadeus_T1"):
            if sn in by_sys:
                m, ci = mean_ci95(by_sys[sn])
                print(f"    Ensemble {sn:12s}: Over={m:.2f}±{ci:.2f} (Human={href['ha_sys'][sn]:.2f})")


def main():
    key = json.loads(KEY_PATH.read_text())
    tasks = json.loads(TASKS_PATH.read_text())
    href = compute_human_reference(key)
    print(f"Loaded Human Reference: N={href['n_humans']} valid external real humans.")

    if not JUDGES_DIR.exists():
        print(f"No judge files found yet in {JUDGES_DIR}")
        return
    files = sorted(JUDGES_DIR.glob("*.json"))
    if not files:
        print(f"No judge files found yet in {JUDGES_DIR}")
        return
    summaries = []
    for jp in files:
        summaries.append(analyze_one_judge(jp, key, tasks, href))
    analyze_cross_judge(summaries, key, href)


if __name__ == "__main__":
    main()
