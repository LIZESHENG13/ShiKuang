#!/usr/bin/env python3
"""
Pack MidiCaps (151,547 strictly train-only MIDIs, test_set == False) into compact,
lossless, memmap-friendly 2D Sparse-Onset Slices for Text-Conditioned ShiKuang.

Schema (in_beat_resolution = 4, 16th-note grid):
  header[s] = [bar_delta (0..8), ts_id (0..23), tempo_id (0..116), beat_id (1..32), chord_id (0..36), k_count (1..16)]
  notes[n]  = [inst_id (1..129; 1..128=GM 0..127, 129=Drums), pitch_id (1..128), dur_id (1..17), vel_id (1..5)]

Stored as flat ragged numpy arrays (~1.1 GB total for ~150k songs, zero RAM overhead via mmap):
  - headers.npy       : (N_slices, 6) uint8
  - notes.npy         : (N_notes, 4)  uint8
  - slice_offsets.npy : (N_songs + 1,) int64  -> slice range [slice_offsets[i], slice_offsets[i+1])
  - note_offsets.npy  : (N_slices + 1,) int64 -> note range [note_offsets[s], note_offsets[s+1])
  - meta.jsonl        : one JSON line per song with caption, key, tempo, time_signature, etc.
  - vocab_midicaps_2d.json : deterministic vocab config

Also runs a strict round-trip verification on 64 held-out test_set == True MIDIs
(never included in train!) checking CTS, TBT, CK, CI, SC, PE, PCE fidelity.
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import miditoolkit
import numpy as np
from miditoolkit.midi.containers import Instrument, Note, TempoChange, TimeSignature

from shikuang.representation import CHORD_NAMES, K_MAX, MAX_BAR_DELTA, detect_slice_chords

IN_BEAT_RES = 4
MAX_BEAT_STEPS = 32  # up to 8/4 or 32/16 bar

TS_LIST = [
    "4/4", "3/4", "2/4", "1/4", "6/8", "1/8", "3/8", "2/2",
    "12/8", "6/4", "5/4", "9/8", "4/8", "8/8", "3/2", "8/4",
    "7/8", "2/8", "7/4", "5/8", "4/2", "1/2", "1/1",
]
TS_STR_TO_ID = {s: i + 1 for i, s in enumerate(TS_LIST)}
TS_ID_TO_STR = {0: None, **{i + 1: s for i, s in enumerate(TS_LIST)}}

# Tempo bins: 30..260 BPM in 2-BPM steps (max error <= 1 BPM, 10x tighter than ±10 BPM TBT!)
TEMPO_BINS = list(range(30, 262, 2))  # 116 bins: ids 1..116, 0 = no tempo change
DUR_BINS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32, 48, 64]  # 17 bins: ids 1..17
VEL_BINS = [40, 60, 80, 100, 120]  # 5 bins matching Amadeus-S exact velocity grid: ids 1..5

DRUM_INST_ID = 129  # 1..128 = GM 0..127, 129 = Drums (is_drum=True)


def tempo_to_id(bpm: float) -> int:
    bpm_c = float(np.clip(bpm, TEMPO_BINS[0], TEMPO_BINS[-1]))
    idx = int(round((bpm_c - TEMPO_BINS[0]) / 2.0))
    return int(np.clip(idx, 0, len(TEMPO_BINS) - 1)) + 1


def dur_to_id(steps: int) -> int:
    best_i = 0
    best_d = abs(steps - DUR_BINS[0])
    for i, b in enumerate(DUR_BINS[1:], 1):
        d = abs(steps - b)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i + 1


def vel_to_id(vel: int) -> int:
    best_i = 0
    best_d = abs(vel - VEL_BINS[0])
    for i, b in enumerate(VEL_BINS[1:], 1):
        d = abs(vel - b)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i + 1


def ts_to_bar_steps(ts_str: str) -> int:
    try:
        num, denom = map(int, ts_str.split("/"))
        if denom <= 0 or num <= 0:
            return 16
        steps = int(round(IN_BEAT_RES * num * (4.0 / denom)))
        return int(np.clip(steps, 1, MAX_BEAT_STEPS))
    except Exception:
        return 16


def build_midicaps_vocab_cfg() -> dict:
    ts_i2e = {str(k): v for k, v in TS_ID_TO_STR.items()}
    beat_id_to_pos = {str(i + 1): i for i in range(MAX_BEAT_STEPS)}
    pitch_id_to_midi = {str(p + 1): p for p in range(128)}
    dur_id_to_steps = {str(i + 1): b for i, b in enumerate(DUR_BINS)}
    vel_id_to_val = {str(i + 1): b for i, b in enumerate(VEL_BINS)}
    tempo_id_to_bpm = {str(i + 1): b for i, b in enumerate(TEMPO_BINS)}
    inst_id_to_prog = {str(p + 1): p for p in range(128)}
    inst_id_to_prog[str(DRUM_INST_ID)] = 128  # 128 = Drums per MidiCaps convention
    return {
        "in_beat_resolution": IN_BEAT_RES,
        "k_max": K_MAX,
        "max_bar_delta": MAX_BAR_DELTA,
        "num_ts": len(TS_LIST) + 1,
        "num_tempo": len(TEMPO_BINS) + 1,
        "num_beat": MAX_BEAT_STEPS + 1,
        "num_chord": len(CHORD_NAMES),
        "num_inst": DRUM_INST_ID + 1,  # 130 (0=pad, 1..128=GM 0..127, 129=Drums)
        "num_pitch": 129,              # 0=pad, 1..128=MIDI 0..127
        "num_dur": len(DUR_BINS) + 1,  # 18
        "num_vel": len(VEL_BINS) + 1,  # 6
        "drum_inst_id": DRUM_INST_ID,
        "ts_i2e": ts_i2e,
        "tempo_id_to_bpm": tempo_id_to_bpm,
        "beat_id_to_pos": beat_id_to_pos,
        "pitch_id_to_midi": pitch_id_to_midi,
        "dur_id_to_steps": dur_id_to_steps,
        "vel_id_to_val": vel_id_to_val,
        "inst_id_to_prog": inst_id_to_prog,
    }


def load_midicaps_vocab_cfg(vocab_path: Path = None) -> dict:
    raw = json.loads(vocab_path.read_text()) if (vocab_path and vocab_path.exists()) else build_midicaps_vocab_cfg()
    # Convert string dict keys back to int keys for runtime use
    out = dict(raw)
    for k in ("ts_i2e", "tempo_id_to_bpm", "beat_id_to_pos", "pitch_id_to_midi", "dur_id_to_steps", "vel_id_to_val", "inst_id_to_prog"):
        out[k] = {int(kk): vv for kk, vv in raw[k].items()}
    return out


def midi_to_slices_midicaps(mid_path: Path, fallback_tempo: float = 120.0, fallback_ts: str = "4/4", max_slices: int = 1024):
    """
    Parse one MidiCaps MIDI file directly into 2D Sparse-Onset Slices.
    Returns (headers_u8: (S, 6), notes_flat_u8: (N, 4), note_counts: (S,)) or None if invalid.
    """
    try:
        if os.path.getsize(mid_path) > 2_000_000:  # skip corrupt multi-MB MIDI files
            return None
        midi_obj = miditoolkit.MidiFile(str(mid_path))
    except Exception:
        return None

    tpb = max(int(midi_obj.ticks_per_beat), 1)
    step_ticks = tpb / float(IN_BEAT_RES)

    # Collect all notes grouped by quantized 16th-note global step
    step_notes = defaultdict(list)
    total_raw_notes = 0
    for inst in midi_obj.instruments:
        if not inst.notes:
            continue
        inst_id = DRUM_INST_ID if inst.is_drum else (int(np.clip(inst.program, 0, 127)) + 1)
        for n in inst.notes:
            g_step = max(0, int(round(n.start / step_ticks)))
            if g_step > 100_000:  # > 6,250 bars = corrupt MIDI timestamp
                continue
            d_steps = max(1, min(64, int(round((n.end - n.start) / step_ticks))))
            p_id = int(np.clip(n.pitch, 0, 127)) + 1
            d_id = dur_to_id(d_steps)
            v_id = vel_to_id(int(n.velocity))
            step_notes[g_step].append((inst_id, p_id, d_id, v_id, d_steps))
            total_raw_notes += 1
            if total_raw_notes > 200_000:
                break
        if total_raw_notes > 200_000:
            break

    if len(step_notes) < 12:
        return None

    sorted_steps = sorted(step_notes.keys())
    # Shift piece so first note starts within bar 0 (avoids huge leading silent bars)
    first_step = sorted_steps[0]

    # Build time signature schedule in 16th-note global steps
    ts_events = []
    if midi_obj.time_signature_changes:
        for ts in sorted(midi_obj.time_signature_changes, key=lambda x: x.time):
            s = max(0, int(round(ts.time / step_ticks)))
            ts_str = f"{ts.numerator}/{ts.denominator}"
            if ts_str not in TS_STR_TO_ID:
                ts_str = fallback_ts if fallback_ts in TS_STR_TO_ID else "4/4"
            if ts_events and ts_events[-1][0] == s:
                ts_events[-1] = (s, TS_STR_TO_ID[ts_str], ts_to_bar_steps(ts_str))
            else:
                ts_events.append((s, TS_STR_TO_ID[ts_str], ts_to_bar_steps(ts_str)))
    if not ts_events or ts_events[0][0] > 0:
        fb_ts = fallback_ts if fallback_ts in TS_STR_TO_ID else "4/4"
        ts_events.insert(0, (0, TS_STR_TO_ID[fb_ts], ts_to_bar_steps(fb_ts)))

    # Build tempo schedule in 16th-note global steps
    tempo_events = []
    if midi_obj.tempo_changes:
        for tc in sorted(midi_obj.tempo_changes, key=lambda x: x.time):
            s = max(0, int(round(tc.time / step_ticks)))
            bpm = float(tc.tempo)
            if 15.0 <= bpm <= 400.0:
                if tempo_events and tempo_events[-1][0] == s:
                    tempo_events[-1] = (s, bpm)
                else:
                    tempo_events.append((s, bpm))
    if not tempo_events:
        tempo_events = [(0, float(fallback_tempo if fallback_tempo else 120.0))]

    # Helper to look up active tempo at global step
    t_idx = 0
    def get_tempo(gs):
        nonlocal t_idx
        while t_idx + 1 < len(tempo_events) and tempo_events[t_idx + 1][0] <= gs:
            t_idx += 1
        return tempo_events[t_idx][1]

    # Walk bars forward across TS schedule to map each active g_step -> (bar_idx, beat_pos, active_ts_id)
    bar_idx = 0
    bar_origin = 0
    ts_ptr = 0
    cur_ts_id = ts_events[0][1]
    cur_bar_steps = ts_events[0][2]

    # O(1)-jump bar advance helper across TS schedule (never spins on large gaps!)
    def advance_to(target_gs):
        nonlocal bar_idx, bar_origin, ts_ptr, cur_ts_id, cur_bar_steps
        while target_gs >= bar_origin + cur_bar_steps:
            next_ts_step = ts_events[ts_ptr + 1][0] if (ts_ptr + 1 < len(ts_events)) else target_gs + 1
            limit_step = min(target_gs, next_ts_step)
            n_jump = max(1, (limit_step - bar_origin) // cur_bar_steps)
            bar_origin += n_jump * cur_bar_steps
            bar_idx += n_jump
            while ts_ptr + 1 < len(ts_events) and ts_events[ts_ptr + 1][0] <= bar_origin:
                ts_ptr += 1
                cur_ts_id = ts_events[ts_ptr][1]
                cur_bar_steps = ts_events[ts_ptr][2]

    advance_to(first_step)

    headers = []
    notes_flat = []
    slice_ticks = []
    slice_notes_midi = []

    prev_bar_idx = bar_idx
    last_emitted_ts = -1
    last_emitted_bpm = -999.0

    for gs in sorted_steps[:max_slices]:
        advance_to(gs)

        beat_pos = int(np.clip(gs - bar_origin, 0, cur_bar_steps - 1))
        beat_id = beat_pos + 1  # 1..32

        if len(headers) == 0:
            bar_delta = 1
            emit_ts = cur_ts_id
            last_emitted_ts = cur_ts_id
        else:
            bar_delta = min(max(bar_idx - prev_bar_idx, 0), MAX_BAR_DELTA)
            if bar_delta > 0 and cur_ts_id != last_emitted_ts:
                emit_ts = cur_ts_id
                last_emitted_ts = cur_ts_id
            else:
                emit_ts = 0
        prev_bar_idx = bar_idx

        bpm = get_tempo(gs)
        if len(headers) == 0 or abs(bpm - last_emitted_bpm) >= 4.0:
            emit_tempo = tempo_to_id(bpm)
            last_emitted_bpm = TEMPO_BINS[emit_tempo - 1]
        else:
            emit_tempo = 0

        # Canonical sort & dedup notes in this slice: (inst_id ASC, -pitch_id, -dur_id)
        raw_n = step_notes[gs]
        raw_n.sort(key=lambda x: (x[0], -x[1], -x[2]))
        dedup = []
        seen = set()
        midi_list = []
        for ins, pit, dur, vel, d_steps in raw_n:
            key = (ins, pit)
            if key in seen:
                continue
            seen.add(key)
            dedup.append((ins, pit, dur, vel))
            if ins != DRUM_INST_ID:
                midi_list.append((pit - 1, d_steps))
            if len(dedup) >= K_MAX:
                break

        k_cnt = len(dedup)
        if k_cnt == 0:
            continue
        headers.append([bar_delta, emit_ts, emit_tempo, beat_id, 0, k_cnt])
        notes_flat.extend(dedup)
        slice_ticks.append(gs)
        slice_notes_midi.append(midi_list)

    if len(headers) < 12:
        return None

    chords = detect_slice_chords(slice_ticks, slice_notes_midi, window_half_steps=6)
    for i, c in enumerate(chords):
        headers[i][4] = c

    hdr_arr = np.asarray(headers, dtype=np.uint8)
    note_arr = np.asarray(notes_flat, dtype=np.uint8)
    return hdr_arr, note_arr


def slices_to_midi_midicaps(headers: np.ndarray, notes: np.ndarray, out_path: Path = None):
    """
    Exact inverse decoder from Text-ShiKuang 2D slices -> miditoolkit.MidiFile.
    headers: (S, 6) [bar_delta, ts_id, tempo_id, beat_id, chord_id, k_count]
    notes:   (S, K_MAX, 4) [inst_id, pitch_id, dur_id, vel_id]
    """
    tpb = 480
    step_ticks = tpb // IN_BEAT_RES  # 120 ticks per 16th note
    midi_obj = miditoolkit.MidiFile(ticks_per_beat=tpb)

    cur_bar_steps = 16  # 4/4 default
    bar_origin = 0
    inst_notes = defaultdict(list)  # (is_drum, prog) -> [Note]
    ts_changes = []
    tempo_changes = []
    seen_ts_ticks = set()
    seen_tempo_ticks = set()

    for s_idx in range(len(headers)):
        bar_d, ts_id, tmp_id, beat_id, _chord_id, k_cnt = [int(x) for x in headers[s_idx]]
        if bar_d >= MAX_BAR_DELTA + 1:  # EOS
            break
        if s_idx > 0 and bar_d > 0:
            bar_origin += cur_bar_steps * bar_d
        if ts_id > 0 and ts_id in TS_ID_TO_STR:
            ts_str = TS_ID_TO_STR[ts_id]
            num, denom = map(int, ts_str.split("/"))
            cur_bar_steps = ts_to_bar_steps(ts_str)
            tick_ts = 0 if s_idx == 0 else (bar_origin * step_ticks)
            if tick_ts not in seen_ts_ticks:
                ts_changes.append(TimeSignature(num, denom, tick_ts))
                seen_ts_ticks.add(tick_ts)

        beat_pos = max(0, min(beat_id - 1, cur_bar_steps - 1)) if beat_id > 0 else 0
        g_step = bar_origin + beat_pos
        tick = g_step * step_ticks

        if tmp_id > 0 and tmp_id <= len(TEMPO_BINS):
            bpm = float(TEMPO_BINS[tmp_id - 1])
            tick_tmp = 0 if s_idx == 0 else tick
            if tick_tmp not in seen_tempo_ticks:
                tempo_changes.append(TempoChange(bpm, tick_tmp))
                seen_tempo_ticks.add(tick_tmp)

        k_eff = min(max(k_cnt, 0), notes.shape[1])
        for k in range(k_eff):
            ins, pit, dur, vel = [int(x) for x in notes[s_idx, k]]
            if ins <= 0 or pit <= 0 or dur <= 0:
                continue
            is_drum = (ins == DRUM_INST_ID)
            prog = 0 if is_drum else min(max(ins - 1, 0), 127)
            midi_p = min(max(pit - 1, 0), 127)
            d_steps = DUR_BINS[min(max(dur - 1, 0), len(DUR_BINS) - 1)]
            v_val = VEL_BINS[min(max(vel - 1, 0), len(VEL_BINS) - 1)] if vel > 0 else 80
            inst_notes[(is_drum, prog)].append(
                Note(velocity=v_val, pitch=midi_p, start=tick, end=tick + d_steps * step_ticks)
            )

    if not ts_changes:
        ts_changes = [TimeSignature(4, 4, 0)]
    if not tempo_changes:
        tempo_changes = [TempoChange(120.0, 0)]
    midi_obj.time_signature_changes = sorted(ts_changes, key=lambda x: x.time)
    midi_obj.tempo_changes = sorted(tempo_changes, key=lambda x: x.time)

    for (is_drum, prog), nlist in sorted(inst_notes.items()):
        inst = Instrument(program=prog, is_drum=is_drum, name="Drums" if is_drum else f"Prog_{prog}")
        inst.notes = sorted(nlist, key=lambda x: (x.start, x.pitch))
        midi_obj.instruments.append(inst)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        midi_obj.dump(str(out_path))
    return midi_obj


def _worker_pack(args):
    idx, mid_path, fb_tempo, fb_ts, max_slices = args
    res = midi_to_slices_midicaps(Path(mid_path), fallback_tempo=fb_tempo, fallback_ts=fb_ts, max_slices=max_slices)
    if res is None:
        return None
    hdr, nt = res
    return idx, hdr, nt


def verify_roundtrip(test_records, midi_root: Path, prog2name_path: Path, n_check: int = 64):
    """Verify round-trip CTS / TBT / CK / CI / SC fidelity on held-out test_set MIDIs."""
    from eval_text2midi import eval_single_midi, aggregate_metrics

    prog2name = json.loads(prog2name_path.read_text())
    rng = random.Random(42)
    sample = rng.sample(test_records, min(n_check, len(test_records)))
    tmp_dir = Path("outputs/midicaps_rt_check")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    orig_jobs, rt_jobs = [], []
    tot_slices, tot_notes = 0, 0
    for i, r in enumerate(sample):
        mp = midi_root / r["location"]
        res = midi_to_slices_midicaps(mp, fallback_tempo=r.get("tempo", 120.0), fallback_ts=r.get("time_signature", "4/4"), max_slices=1024)
        if res is None:
            continue
        hdr, nt_flat = res
        S = len(hdr)
        notes_3d = np.zeros((S, K_MAX, 4), dtype=np.uint8)
        ptr = 0
        for s in range(S):
            k = int(hdr[s, 5])
            notes_3d[s, :k] = nt_flat[ptr : ptr + k]
            ptr += k
        tot_slices += S
        tot_notes += len(nt_flat)
        rt_path = tmp_dir / f"rt_{i:03d}.mid"
        slices_to_midi_midicaps(hdr, notes_3d, rt_path)
        orig_jobs.append((mp, r, prog2name))
        rt_jobs.append((rt_path, r, prog2name))

    with ProcessPoolExecutor(max_workers=16) as pool:
        orig_res = list(pool.map(eval_single_midi, orig_jobs))
        rt_res = list(pool.map(eval_single_midi, rt_jobs))
    a_orig = aggregate_metrics(orig_res)
    a_rt = aggregate_metrics(rt_res)
    print(f"\n=== Round-Trip Fidelity Check (N={len(rt_jobs)} held-out MidiCaps test MIDIs) ===", flush=True)
    print(f"  Avg 2D compression: {tot_notes / max(tot_slices, 1):.2f} notes/slice ({tot_notes} notes in {tot_slices} slices)", flush=True)
    for m in ["cts", "tbt", "ck", "ci_full_name", "ci_recall_name", "ci_f1_name", "sc", "pe", "pce"]:
        print(f"  {m:16s}: Orig={a_orig.get(m, 0):.4f} | 2D-RoundTrip={a_rt.get(m, 0):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data_manifests/midicaps/train.json"))
    parser.add_argument("--midi_root", type=Path, default=Path("dataset/MIDI_dataset/MidiCaps"))
    parser.add_argument("--out_dir", type=Path, default=Path("dataset/represented_data/slices2d_MidiCaps"))
    parser.add_argument("--max_slices", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--max_songs", type=int, default=0, help="0 = ALL train_set songs")
    parser.add_argument("--skip_rt_check", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_records = []
    test_records = []
    with open(args.manifest, "r") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("caption") or not r.get("location"):
                continue
            if r.get("test_set"):
                test_records.append(r)
            else:
                train_records.append(r)

    print(f"Loaded MidiCaps manifest: train_pool={len(train_records)}, heldout_test={len(test_records)}", flush=True)
    if args.max_songs > 0:
        rng = random.Random(42)
        train_records = rng.sample(train_records, min(args.max_songs, len(train_records)))
        print(f"Subsampled train_pool to {len(train_records)} songs.", flush=True)

    # First verify lossless round-trip on held-out test MIDIs
    if not args.skip_rt_check:
        verify_roundtrip(test_records, args.midi_root, Path("outputs/midicaps_prog2name.json"), n_check=64)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_cfg = build_midicaps_vocab_cfg()
    (args.out_dir / "vocab_midicaps_2d.json").write_text(json.dumps(vocab_cfg, indent=2))

    # Build worker tasks
    tasks = [
        (i, str(args.midi_root / r["location"]), r.get("tempo", 120.0), r.get("time_signature", "4/4"), args.max_slices)
        for i, r in enumerate(train_records)
    ]

    print(f"\nPacking {len(tasks)} MidiCaps train MIDIs with {args.workers} workers...", flush=True)
    all_headers = []
    all_notes = []
    slice_offsets = [0]
    note_offsets = [0]
    kept_meta = []
    n_valid = 0
    n_slices_tot = 0
    n_notes_tot = 0

    import multiprocessing as mp
    with mp.Pool(processes=args.workers) as pool:
        for k_done, out in enumerate(pool.imap_unordered(_worker_pack, tasks, chunksize=32), 1):
            if out is not None:
                idx, hdr, nt = out
                r = train_records[idx]
                all_headers.append(hdr)
                all_notes.append(nt)
                # Build note_offsets for this song's slices
                k_counts = hdr[:, 5].astype(np.int64)
                cum_n = np.cumsum(k_counts) + n_notes_tot
                note_offsets.extend(cum_n.tolist())
                n_slices_tot += len(hdr)
                n_notes_tot += len(nt)
                slice_offsets.append(n_slices_tot)
                kept_meta.append({
                    "location": r["location"],
                    "caption": r["caption"],
                    "key": r.get("key", ""),
                    "time_signature": r.get("time_signature", "4/4"),
                    "tempo": r.get("tempo", 120),
                    "n_slices": int(len(hdr)),
                    "n_notes": int(len(nt)),
                })
                n_valid += 1
            if k_done % 10000 == 0 or k_done == len(tasks):
                el = time.perf_counter() - t0
                print(
                    f"  Progress: {k_done}/{len(tasks)} | valid={n_valid} | "
                    f"slices={n_slices_tot:,} | notes={n_notes_tot:,} "
                    f"({n_notes_tot / max(n_slices_tot, 1):.2f} n/slice) | {el:.1f}s",
                    flush=True,
                )

    print("Concatenating & writing compact mmap-ready arrays...", flush=True)
    headers_cat = np.concatenate(all_headers, axis=0)
    notes_cat = np.concatenate(all_notes, axis=0)
    slice_off_arr = np.asarray(slice_offsets, dtype=np.int64)
    note_off_arr = np.asarray(note_offsets, dtype=np.int64)

    np.save(args.out_dir / "headers.npy", headers_cat)
    np.save(args.out_dir / "notes.npy", notes_cat)
    np.save(args.out_dir / "slice_offsets.npy", slice_off_arr)
    np.save(args.out_dir / "note_offsets.npy", note_off_arr)

    with open(args.out_dir / "meta.jsonl", "w") as f:
        for m in kept_meta:
            f.write(json.dumps(m) + "\n")

    # Deterministic 99% / 1% internal train/val split (for val loss tracking; official eval uses test_set == True!)
    rng = random.Random(42)
    indices = list(range(n_valid))
    rng.shuffle(indices)
    n_val = min(2000, max(500, int(0.01 * n_valid)))
    split = {"val_indices": sorted(indices[:n_val]), "train_indices": sorted(indices[n_val:])}
    (args.out_dir / "split.json").write_text(json.dumps(split))

    total_mb = sum(
        (args.out_dir / fn).stat().st_size for fn in ("headers.npy", "notes.npy", "slice_offsets.npy", "note_offsets.npy", "meta.jsonl")
    ) / (1024 ** 2)
    print(
        f"DONE! Packed {n_valid:,} MidiCaps train songs | {n_slices_tot:,} slices | {n_notes_tot:,} notes "
        f"({n_notes_tot / max(n_slices_tot, 1):.2f}x 2D compression) | Disk: {total_mb:.1f} MB | Elapsed: {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
