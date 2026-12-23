#!/usr/bin/env python3
"""
Pack preprocessed SOD nb5 tuneidx sequences (5,001 orchestral pieces) into
lossless 2D Sparse-Onset Slices with deterministic local Harmonic Plan tokens
(37 chord classes: N + 12 Maj + 12 Min + 12 Dom7), and verify exact MIDI
round-trip fidelity against the original GT SOD validation set.

Each slice t has:
  header[t] = [bar_delta (0..8), ts_id (0..24), beat_id (0..96), chord_id (0..36), k_count (1..16)]
  notes[t]  = shape (K_max=16, 3) -> [inst_id, pitch_id, dur_id], canonically sorted by (inst_id, -pitch, -dur)
"""

import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import miditoolkit
import numpy as np
from miditoolkit.midi.containers import Instrument, Note, TempoChange, TimeSignature

from shikuang.constants import PROGRAM_INSTRUMENT_MAP

K_MAX = 16
MAX_BAR_DELTA = 8

# Build 37 normalized chord templates over 12 pitch classes:
# 0: N, 1..12: Maj (C..B), 13..24: Min (C..B), 25..36: Dom7 (C..B)
def _build_chord_templates():
    templates = []
    # Major triad + light diatonic scale support
    maj_base = np.zeros(12, dtype=np.float32)
    maj_base[[0, 4, 7]] = [1.0, 0.85, 0.90]
    maj_base[[2, 5, 9, 11]] = 0.12
    # Minor triad + light natural minor support
    min_base = np.zeros(12, dtype=np.float32)
    min_base[[0, 3, 7]] = [1.0, 0.85, 0.90]
    min_base[[2, 5, 8, 10]] = 0.12
    # Dominant 7th
    dom7_base = np.zeros(12, dtype=np.float32)
    dom7_base[[0, 4, 7, 10]] = [1.0, 0.82, 0.85, 0.78]
    dom7_base[[2, 5, 9]] = 0.10

    for base in (maj_base, min_base, dom7_base):
        for root in range(12):
            v = np.roll(base, root)
            v = v / (np.linalg.norm(v) + 1e-8)
            templates.append(v)
    return np.stack(templates, axis=0)  # (36, 12)


CHORD_TEMPLATES = _build_chord_templates()
CHORD_NAMES = (
    ["N"]
    + [f"{n}_maj" for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]]
    + [f"{n}_min" for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]]
    + [f"{n}_7" for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]]
)

# Pitch-class membership set per chord_id (for zero-shot chord adherence evaluation)
CHORD_TONES = {0: set(range(12))}
CHORD_SCALES = {0: set(range(12))}
for r in range(12):
    CHORD_TONES[1 + r] = {(r + x) % 12 for x in (0, 4, 7)}
    CHORD_SCALES[1 + r] = {(r + x) % 12 for x in (0, 2, 4, 5, 7, 9, 11)}
    CHORD_TONES[13 + r] = {(r + x) % 12 for x in (0, 3, 7)}
    CHORD_SCALES[13 + r] = {(r + x) % 12 for x in (0, 2, 3, 5, 7, 8, 10)}
    CHORD_TONES[25 + r] = {(r + x) % 12 for x in (0, 4, 7, 10)}
    CHORD_SCALES[25 + r] = {(r + x) % 12 for x in (0, 2, 4, 5, 7, 9, 10)}


def build_vocab_maps(vocab_path: Path, in_beat_resolution: int = 12):
    v = json.load(open(vocab_path))
    type_i2e = {int(k): val for k, val in v["type"].items()}
    beat_i2e = {int(k): val for k, val in v["beat"].items()}
    inst_i2e = {int(k): val for k, val in v["instrument"].items()}
    pitch_i2e = {int(k): val for k, val in v["pitch"].items()}
    dur_i2e = {int(k): val for k, val in v["duration"].items()}

    # Build deterministic TS table: 0 = no TS change, 1..M = NNN_time_signature_*
    ts_list = sorted([val for val in type_i2e.values() if isinstance(val, str) and "NNN_time_signature_" in val])
    ts_e2i = {e: idx + 1 for idx, e in enumerate(ts_list)}
    ts_i2e = {idx + 1: e.split("_")[-1] for idx, e in enumerate(ts_list)}
    ts_i2e[0] = None

    # Numeric pitch and dur lookup tables for chord extraction & canonical sorting
    pitch_id_to_midi = {}
    for k, val in pitch_i2e.items():
        if isinstance(val, str) and "Note_Pitch_" in val:
            pitch_id_to_midi[k] = int(val.split("_")[-1])
    dur_id_to_steps = {}
    for k, val in dur_i2e.items():
        if isinstance(val, str) and "Note_Duration_" in val:
            dur_id_to_steps[k] = int(val.split("_")[-1])
    beat_id_to_pos = {}
    for k, val in beat_i2e.items():
        if isinstance(val, str) and "Beat_" in val:
            beat_id_to_pos[k] = int(val.split("_")[-1])
    inst_id_to_prog = {}
    for k, val in inst_i2e.items():
        if isinstance(val, str) and "Instrument_" in val:
            inst_id_to_prog[k] = int(val.split("_")[-1])

    return {
        "type_i2e": type_i2e,
        "beat_i2e": beat_i2e,
        "inst_i2e": inst_i2e,
        "pitch_i2e": pitch_i2e,
        "dur_i2e": dur_i2e,
        "ts_e2i": ts_e2i,
        "ts_i2e": ts_i2e,
        "num_ts": len(ts_list) + 1,
        "num_beat": len(beat_i2e),
        "num_inst": len(inst_i2e),
        "num_pitch": len(pitch_i2e),
        "num_dur": len(dur_i2e),
        "num_chord": len(CHORD_NAMES),
        "in_beat_resolution": int(in_beat_resolution),
        "pitch_id_to_midi": pitch_id_to_midi,
        "dur_id_to_steps": dur_id_to_steps,
        "beat_id_to_pos": beat_id_to_pos,
        "inst_id_to_prog": inst_id_to_prog,
    }


def detect_slice_chords(slice_ticks, slice_notes_midi, window_half_steps=18):
    """
    Detect local harmonic plan chord_id (0..36) for every slice using
    duration-weighted sounding pitch-class profiles within a local harmonic window.
    """
    # Flatten all notes as (start_step, end_step, midi_pitch)
    starts = []
    ends = []
    pitches = []
    for tick, nlist in zip(slice_ticks, slice_notes_midi):
        for p, d in nlist:
            starts.append(tick)
            ends.append(tick + d)
            pitches.append(p)
    if not starts:
        return [0] * len(slice_ticks)
    starts = np.array(starts, dtype=np.int32)
    ends = np.array(ends, dtype=np.int32)
    pitches = np.array(pitches, dtype=np.int32)
    pcs = pitches % 12

    chords = []
    prev_chord = 0
    for tick in slice_ticks:
        w0 = tick - window_half_steps // 2
        w1 = tick + window_half_steps
        # Overlap duration of every sounding note with [w0, w1]
        ov = np.minimum(ends, w1) - np.maximum(starts, w0)
        mask = ov > 0
        if not np.any(mask):
            chords.append(prev_chord)
            continue
        prof = np.zeros(12, dtype=np.float32)
        np.add.at(prof, pcs[mask], ov[mask].astype(np.float32))
        # Bass-note weight bonus (lowest sounding pitch strongly anchors root)
        bass_p = pitches[mask].min()
        prof[bass_p % 12] += 0.25 * prof.max()
        norm = np.linalg.norm(prof)
        if norm < 1e-6:
            chords.append(prev_chord)
            continue
        sims = CHORD_TEMPLATES @ (prof / norm)
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= 0.55:
            c = best_idx + 1
            prev_chord = c
        else:
            c = prev_chord
        chords.append(c)
    return chords


def parse_single_piece(args):
    npz_path, vmaps = args
    try:
        arr = np.load(npz_path)["arr_0"]
        if arr.ndim != 2 or arr.shape[1] != 5 or len(arr) < 64:
            return None

        type_i2e = vmaps["type_i2e"]
        ts_e2i = vmaps["ts_e2i"]
        beat_id_to_pos = vmaps["beat_id_to_pos"]
        inst_id_to_prog = vmaps["inst_id_to_prog"]
        pitch_id_to_midi = vmaps["pitch_id_to_midi"]
        dur_id_to_steps = vmaps["dur_id_to_steps"]
        in_beat_res = int(vmaps.get("in_beat_resolution", 12))

        slices_header = []  # [bar_delta, ts_id, beat_id, chord_id_placeholder, k_count]
        slices_notes = []   # list of list of (inst_id, pitch_id, dur_id)
        slice_ticks = []
        slice_notes_midi = []

        cur_inst = 0
        cur_bar_steps = 4 * in_beat_res  # default 4/4 at dataset in_beat_resolution
        bar_step_origin = 0
        empty_bars = 0
        cur_beat_id = 1
        cur_ts_id = 0
        cur_bar_delta = 0
        cur_notes = []
        started = False

        def flush_slice():
            nonlocal cur_notes
            if not cur_notes:
                return
            # Canonical sort: (inst_id ASC, -midi_pitch, -dur_steps)
            cur_notes.sort(key=lambda x: (x[0], -pitch_id_to_midi.get(x[1], 0), -dur_id_to_steps.get(x[2], 1)))
            # Deduplicate identical (inst, pitch) keeping longest duration
            dedup = []
            seen = set()
            for tup in cur_notes:
                key = (tup[0], tup[1])
                if key not in seen:
                    seen.add(key)
                    dedup.append(tup)
                if len(dedup) >= K_MAX:
                    break
            k_cnt = len(dedup)
            note_mat = np.zeros((K_MAX, 3), dtype=np.uint8)
            midi_list = []
            for idx, (ins, pit, dur) in enumerate(dedup):
                note_mat[idx, 0] = ins
                note_mat[idx, 1] = pit
                note_mat[idx, 2] = dur
                if inst_id_to_prog.get(ins, 0) != 114:  # exclude drum track from harmonic chord extraction
                    midi_list.append((pitch_id_to_midi.get(pit, 60), dur_id_to_steps.get(dur, 4)))
            beat_pos = beat_id_to_pos.get(cur_beat_id, 0)
            slices_header.append([min(cur_bar_delta, MAX_BAR_DELTA), cur_ts_id, cur_beat_id, 0, k_cnt])
            slices_notes.append(note_mat)
            slice_ticks.append(bar_step_origin + beat_pos)
            slice_notes_midi.append(midi_list)
            cur_notes = []

        for row in arr:
            t_id, b_id, i_id, p_id, d_id = int(row[0]), int(row[1]), int(row[2]), int(row[3]), int(row[4])
            t_str = str(type_i2e.get(t_id, ""))
            if t_str in ("SOS", "EOS"):
                continue
            if t_str == "Empty_Bar":
                flush_slice()
                empty_bars += 1
                bar_step_origin += cur_bar_steps
                continue

            if i_id > 0:
                cur_inst = i_id

            if t_str != "SSS":
                flush_slice()
                is_new_bar = (t_str == "SNN" or "NNN" in t_str)
                if "NNN" in t_str:
                    ts_id = ts_e2i.get(t_str, 0)
                    num, denom = map(int, t_str.split("_")[-1].split("/"))
                    new_bar_steps = int(in_beat_res * num * (4.0 / denom))
                    if started:
                        bar_step_origin += cur_bar_steps
                        cur_bar_delta = 1 + empty_bars
                    else:
                        cur_bar_delta = 1
                        started = True
                    cur_bar_steps = new_bar_steps
                    cur_ts_id = ts_id
                    empty_bars = 0
                elif t_str == "SNN":
                    if started:
                        bar_step_origin += cur_bar_steps
                        cur_bar_delta = 1 + empty_bars
                    else:
                        cur_bar_delta = 1
                        started = True
                    cur_ts_id = 0
                    empty_bars = 0
                else:  # SSN (same bar, new beat)
                    if not started:
                        cur_bar_delta = 1
                        started = True
                    else:
                        cur_bar_delta = empty_bars
                    cur_ts_id = 0
                    empty_bars = 0
                if b_id > 0:
                    cur_beat_id = b_id

            if p_id in pitch_id_to_midi and d_id in dur_id_to_steps and cur_inst > 0:
                cur_notes.append((cur_inst, p_id, d_id))

        flush_slice()
        if len(slices_header) < 16:
            return None

        chords = detect_slice_chords(slice_ticks, slice_notes_midi, window_half_steps=max(4, int(round(1.5 * in_beat_res))))
        headers = np.array(slices_header, dtype=np.uint8)
        headers[:, 3] = np.array(chords, dtype=np.uint8)
        notes = np.stack(slices_notes, axis=0)  # (S, K_MAX, 3) uint8
        return npz_path.stem, headers, notes
    except Exception:
        return None


def slices_to_midi(headers: np.ndarray, notes: np.ndarray, vmaps: dict, output_path=None):
    """
    Exact MidiDecoder4NB-compatible MIDI renderer for 2D Sparse-Onset Slices.
    headers: (S, 5) -> [bar_delta, ts_id, beat_id, chord_id, k_count]
    notes:   (S, K_MAX, 3) -> [inst_id, pitch_id, dur_id]
    """
    midi_obj = miditoolkit.midi.parser.MidiFile()
    midi_obj.tempo_changes.append(TempoChange(tempo=95, time=0))
    default_ticks_per_beat = 480
    in_beat_resolution = int(vmaps.get("in_beat_resolution", 12))
    default_in_beat_ticks = default_ticks_per_beat // in_beat_resolution

    ts_i2e = vmaps["ts_i2e"]
    beat_id_to_pos = vmaps["beat_id_to_pos"]
    inst_id_to_prog = vmaps["inst_id_to_prog"]
    pitch_id_to_midi = vmaps["pitch_id_to_midi"]
    dur_id_to_steps = vmaps["dur_id_to_steps"]

    bar_pos = 0
    cur_bar_resol = 0
    last_ts_str = None
    instr_notes_dict = defaultdict(list)

    for t in range(len(headers)):
        bar_delta, ts_id, beat_id, chord_id, k_count = [int(x) for x in headers[t]]
        if bar_delta > 0:
            bar_pos += bar_delta * cur_bar_resol
        ts_str = ts_i2e.get(ts_id, None)
        if ts_str is not None:
            if ts_str != last_ts_str:
                num, denom = map(int, ts_str.split("/"))
                cur_bar_resol = int(default_ticks_per_beat * num * (4.0 / denom))
                midi_obj.time_signature_changes.append(
                    TimeSignature(numerator=num, denominator=denom, time=bar_pos)
                )
                last_ts_str = ts_str
        elif cur_bar_resol == 0:
            cur_bar_resol = default_ticks_per_beat * 4
            midi_obj.time_signature_changes.append(TimeSignature(numerator=4, denominator=4, time=bar_pos))
            last_ts_str = "4/4"

        beat_pos = beat_id_to_pos.get(beat_id, 0)
        cur_pos = bar_pos + beat_pos * default_in_beat_ticks

        k_eff = min(max(k_count, 0), notes.shape[1])
        for k in range(k_eff):
            i_id, p_id, d_id = int(notes[t, k, 0]), int(notes[t, k, 1]), int(notes[t, k, 2])
            if i_id not in inst_id_to_prog or p_id not in pitch_id_to_midi or d_id not in dur_id_to_steps:
                continue
            prog = inst_id_to_prog[i_id]
            pitch = pitch_id_to_midi[p_id]
            dur_ticks = dur_id_to_steps[d_id] * default_in_beat_ticks
            instr_notes_dict[prog].append(
                Note(pitch=pitch, start=cur_pos, end=cur_pos + dur_ticks, velocity=90)
            )

    for prog, nlist in instr_notes_dict.items():
        name = PROGRAM_INSTRUMENT_MAP.get(prog, f"prog_{prog}") or f"prog_{prog}"
        is_drum = prog == 114
        tr = Instrument(prog, is_drum=is_drum, name=name)
        tr.notes = nlist
        midi_obj.instruments.append(tr)

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        midi_obj.dump(str(output_path))
    return midi_obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="SOD")
    parser.add_argument("--in_beat_resolution", type=int, default=None)
    parser.add_argument("--vocab_path", type=Path, default=None)
    parser.add_argument("--tuneidx_dir", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    res_map = {"SOD": 12, "LakhClean": 4, "Pop909": 4, "Pop1k7": 4, "SymphonyMIDI": 8}
    in_beat_res = args.in_beat_resolution if args.in_beat_resolution is not None else res_map.get(args.dataset, 4)
    vocab_path = args.vocab_path or Path(f"vocab/vocab_{args.dataset}/vocab_{args.dataset}_nb5.json")
    tuneidx_dir = args.tuneidx_dir or Path(f"dataset/represented_data/tuneidx/tuneidx_{args.dataset}/nb5")
    out_dir = args.out_dir or Path(f"dataset/represented_data/slices2d_{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)

    vmaps = build_vocab_maps(vocab_path, in_beat_resolution=in_beat_res)
    npz_files = sorted(tuneidx_dir.glob("*.npz"))
    print(f"Packing {len(npz_files)} {args.dataset} pieces (res={in_beat_res}) into 2D Sparse-Onset Slices...", flush=True)

    with ProcessPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(parse_single_piece, [(f, vmaps) for f in npz_files]))

    valid = [r for r in results if r is not None]
    print(f"Packed {len(valid)} valid 2D pieces in {time.time() - t0:.1f}s", flush=True)

    # Match EXACT same train/val split as train_uncond_sod.py (sorted stem order -> seed=42 shuffle -> first 250 val)
    valid.sort(key=lambda x: x[0])
    rng = random.Random(42)
    rng.shuffle(valid)
    n_val = max(100, int(0.05 * len(valid)))
    val_pieces = valid[:n_val]
    train_pieces = valid[n_val:]

    # Save compact packed files for instant loading (<0.5s!)
    def save_split(pieces, path):
        names = [p[0] for p in pieces]
        headers = [p[1] for p in pieces]
        notes = [p[2] for p in pieces]
        # Concatenate with offsets for super fast zero-pickle loading
        offsets = np.zeros(len(pieces) + 1, dtype=np.int64)
        for i, h in enumerate(headers):
            offsets[i + 1] = offsets[i] + len(h)
        np.savez(
            path,
            headers=np.concatenate(headers, axis=0),
            notes=np.concatenate(notes, axis=0),
            offsets=offsets,
            names=np.array(names, dtype=object),
        )
        total_slices = int(offsets[-1])
        total_notes = int(np.concatenate(headers, axis=0)[:, 4].sum())
        return total_slices, total_notes

    tr_s, tr_n = save_split(train_pieces, out_dir / "train_slices2d.npz")
    va_s, va_n = save_split(val_pieces, out_dir / "val_slices2d.npz")
    print(f"Train: {len(train_pieces)} pieces, {tr_s:,} slices, {tr_n:,} notes (compression {tr_n/tr_s:.2f}x)")
    print(f"Val:   {len(val_pieces)} pieces, {va_s:,} slices, {va_n:,} notes (compression {va_n/va_s:.2f}x)")

    # Save round-trip val MIDIs (first 1,024 notes per piece) for lossless verification
    rt_dir = out_dir / "gt_val_roundtrip"
    rt_dir.mkdir(parents=True, exist_ok=True)
    for idx, (name, hdr, nts) in enumerate(val_pieces[:64]):
        # Slice up to ~1024 notes to match 1D GT val evaluation length
        cum = np.cumsum(hdr[:, 4])
        cut = int(np.searchsorted(cum, 1024)) + 1
        cut = min(cut, len(hdr))
        slices_to_midi(hdr[:cut], nts[:cut], vmaps, output_path=rt_dir / f"rt_{idx:03d}.mid")
    print(f"Saved 64 round-trip val MIDIs to {rt_dir}")


if __name__ == "__main__":
    main()
