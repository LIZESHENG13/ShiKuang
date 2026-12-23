import os
#!/usr/bin/env python3
"""
Unified Cross-Model Audio-LLM-as-a-Judge Prompts & Standardized 86-Task Generator.

Strictly double-blind: contains ZERO model names, method names, or paper metadata.
Generates a deterministic byte-identical `tasks_86.json` consumed by ALL Audio-LLM
judge families (Gemini, GPT-4o-Audio, Qwen2.5-Omni, Qwen2-Audio, etc.):
  - Track A: 40 single-clip unconditional orchestral ratings (5 systems x 8 clips)
  - Track B: 30 paired text-to-music evaluations (10 prompts x 3 cyclic slot permutations)
  - Track C: 16 paired bass-harmonization A/B evaluations (8 pairs x 2 swapped orders)
"""

import json
import random
from pathlib import Path

SITE_DIR = Path(os.environ.get("SHIKUANG_EVAL_SITE", "./eval_site"))
MANIFEST_PATH = SITE_DIR / "manifest.json"
OUT_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (
    "You are an expert musicologist, conservatory-trained orchestrator, and critical "
    "audio evaluator specializing in multi-track symbolic music synthesis. All audio "
    "excerpts you hear are 21-22 second multi-track MIDI realizations rendered through "
    "the exact same General MIDI soundfont and loudness-normalized to -16 LUFS. "
    "Listen carefully to the full duration of every audio clip before deciding. "
    "Be critical and discriminating: use the full 1-5 rating scale rather than "
    "clustering scores at 4-5. Assign 1-2 to clips with harsh dissonance, broken rhythm, "
    "abrupt stalls, chaotic note clusters, or severe instrumentation failure; assign 3 "
    "to passable passages with noticeable flaws or mechanical stiffness; assign 4 to "
    "genuinely musical, coherent passages with minor imperfections; reserve 5 for "
    "expressive, natural, well-voiced, human-like musical passages. "
    "Evaluate strictly on acoustic and musical content, ignoring clip labels or order."
)

RUBRIC_SCALE_TEXT = (
    "Rating Scale (integers 1 to 5):\n"
    "  1 = Very Poor (severely dissonant/random pitches, broken pulse/stuttering, or unlistenable)\n"
    "  2 = Poor (frequent harmonic clashes, erratic timing, or muddy/collapsed voicing)\n"
    "  3 = Fair (recognizably musical, but rough transitions, awkward harmony, or thin/repetitive)\n"
    "  4 = Good (pleasant harmony, steady pulse, balanced multi-instrument voicing, minor flaws only)\n"
    "  5 = Excellent (natural, coherent, expressive, human-like harmony, rhythm, and orchestration)"
)

TRACK_A_SCHEMA = {
    "type": "object",
    "properties": {
        "clip_id": {"type": "string"},
        "rationale": {
            "type": "string",
            "description": "Concise 1-2 sentence acoustic justification citing harmony, rhythm, and orchestration.",
        },
        "harmony": {"type": "integer", "minimum": 1, "maximum": 5},
        "coherence": {"type": "integer", "minimum": 1, "maximum": 5},
        "orchestration": {"type": "integer", "minimum": 1, "maximum": 5},
        "overall": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["clip_id", "rationale", "harmony", "coherence", "orchestration", "overall"],
    "additionalProperties": False,
}

TRACK_B_SCHEMA = {
    "type": "object",
    "properties": {
        "group_id": {"type": "string"},
        "perm_id": {"type": "string"},
        "rationale": {
            "type": "string",
            "description": "Concise 2-3 sentence comparison of Clips A, B, and C on prompt match and musicality.",
        },
        "slot_a_alignment": {"type": "integer", "minimum": 1, "maximum": 5},
        "slot_a_quality": {"type": "integer", "minimum": 1, "maximum": 5},
        "slot_b_alignment": {"type": "integer", "minimum": 1, "maximum": 5},
        "slot_b_quality": {"type": "integer", "minimum": 1, "maximum": 5},
        "slot_c_alignment": {"type": "integer", "minimum": 1, "maximum": 5},
        "slot_c_quality": {"type": "integer", "minimum": 1, "maximum": 5},
        "best_slot": {"type": "string", "enum": ["A", "B", "C"]},
    },
    "required": [
        "group_id",
        "perm_id",
        "rationale",
        "slot_a_alignment",
        "slot_a_quality",
        "slot_b_alignment",
        "slot_b_quality",
        "slot_c_alignment",
        "slot_c_quality",
        "best_slot",
    ],
    "additionalProperties": False,
}

TRACK_C_SCHEMA = {
    "type": "object",
    "properties": {
        "pair_id": {"type": "string"},
        "order_id": {"type": "string"},
        "rationale": {
            "type": "string",
            "description": "Concise 1-2 sentence comparison of how well Clip A vs Clip B harmonizes above the shared bass line.",
        },
        "choice": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["pair_id", "order_id", "rationale", "choice"],
    "additionalProperties": False,
}


def build_track_a_prompt(clip_id: str) -> str:
    return (
        f"Task: Unconditional Multi-Track Orchestral Music Evaluation (Clip ID: {clip_id})\n\n"
        "Listen carefully to the entire 22-second orchestral audio excerpt provided.\n"
        "Rate it independently on four 1-5 integer dimensions:\n"
        "1. harmony (Harmony & Musicality): pleasant, consonant pitch and chord progressions without harsh clashes.\n"
        "2. coherence (Rhythm & Temporal Coherence): steady pulse, natural phrasing, and smooth temporal continuity.\n"
        "3. orchestration (Orchestration & Voicing): well-balanced multi-instrument interplay and clear part separation.\n"
        "4. overall (Overall Quality): holistic naturalness and musical appeal as a complete orchestral excerpt.\n\n"
        f"{RUBRIC_SCALE_TEXT}\n\n"
        "First write a concise 1-2 sentence acoustic rationale, then output integer scores (1-5) "
        f'for clip_id "{clip_id}" matching the required JSON schema.'
    )


def build_track_b_prompt(group: dict, perm_id: str) -> str:
    inst_str = ", ".join(group["instruments"])
    return (
        f"Task: Text-to-Music Alignment & Quality Comparison (Group: {group['group_id']}, Order: {perm_id})\n\n"
        "Target Musical Prompt:\n"
        f'  Caption: "{group["caption"]}"\n'
        f"  Key: {group['key']} | Tempo: {group['tempo']} BPM | Time Signature: {group['time_signature']}\n"
        f"  Target Instruments: {inst_str}\n\n"
        "You are given three anonymous candidate clips in order: Clip A, Clip B, and Clip C.\n"
        "Listen completely to ALL THREE clips before scoring. For each clip (A, B, C), assign two 1-5 integer scores:\n"
        "1. alignment (Text Alignment): how faithfully the key/mood, tempo/feel, instrumentation, and style match the target prompt.\n"
        "2. quality (Musical Quality): intrinsic harmony, rhythm, coherence, and naturalness regardless of prompt.\n"
        "Finally, pick the single best_slot ('A', 'B', or 'C') that achieves the strongest overall combination of prompt match and musical quality.\n\n"
        f"{RUBRIC_SCALE_TEXT}\n\n"
        "Do NOT favor any slot by position. First write a concise 2-3 sentence comparison rationale, "
        f'then output the integer ratings and best_slot for group_id "{group["group_id"]}", perm_id "{perm_id}".'
    )


def build_track_c_prompt(pair_id: str, order_id: str) -> str:
    return (
        f"Task: Paired Bottom-Up Bass Harmonization A/B Comparison (Pair: {pair_id}, Order: {order_id})\n\n"
        "You are given two anonymous 22-second multi-track clips: Clip A and Clip B.\n"
        "BOTH clips share the EXACT same frozen bass line.\n"
        "Listen carefully to BOTH full clips and focus specifically on the upper voices "
        "(melody, chords, counter-melodies, and multi-instrument accompaniment) generated above that shared bass line:\n"
        "- Which arrangement fits the bass line more harmonically and consonantly?\n"
        "- Which has smoother voice-leading, stronger rhythmic cohesion, and richer musicality?\n\n"
        "Choose 'A' if Clip A is better, 'B' if Clip B is better, or 'tie' ONLY if the two upper arrangements "
        "are genuinely indistinguishable in overall musical quality. Ignore presentation order.\n"
        f'First write a concise 1-2 sentence rationale comparing A vs B, then output choice for pair_id "{pair_id}", order_id "{order_id}".'
    )


def build_all_tasks() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text())
    rng = random.Random(101)

    # Track A: all 40 clips (shuffled deterministically, zero system labels)
    track_a_clips = [c for b in manifest["track_a_buckets"] for c in b]
    rng.shuffle(track_a_clips)
    tasks_a = []
    for c in track_a_clips:
        tasks_a.append({
            "task_id": f"ta_{c['id']}",
            "track": "track_a",
            "clip_id": c["id"],
            "audio_paths": [str(SITE_DIR / c["audio"])],
            "audio_rel": [c["audio"]],
            "prompt": build_track_a_prompt(c["id"]),
        })

    # Track B: all 10 prompts x 3 cyclic slot permutations = 30 tasks
    perms = [("p0", (0, 1, 2)), ("p1", (1, 2, 0)), ("p2", (2, 0, 1))]
    tasks_b = []
    for g in manifest["track_b"]:
        for perm_id, idxs in perms:
            ordered = [g["clips"][i] for i in idxs]
            tasks_b.append({
                "task_id": f"tb_{g['group_id']}_{perm_id}",
                "track": "track_b",
                "group_id": g["group_id"],
                "perm_id": perm_id,
                "slot_ids": {"A": ordered[0]["id"], "B": ordered[1]["id"], "C": ordered[2]["id"]},
                "audio_paths": [str(SITE_DIR / c["audio"]) for c in ordered],
                "audio_rel": [c["audio"] for c in ordered],
                "prompt": build_track_b_prompt(g, perm_id),
            })

    # Track C: all 8 pairs x 2 swapped orders = 16 tasks
    orders = [("o0", (0, 1)), ("o1", (1, 0))]
    tasks_c = []
    for p in manifest["track_c"]:
        for order_id, idxs in orders:
            ordered = [p["clips"][i] for i in idxs]
            tasks_c.append({
                "task_id": f"tc_{p['pair_id']}_{order_id}",
                "track": "track_c",
                "pair_id": p["pair_id"],
                "order_id": order_id,
                "slot_ids": {"A": ordered[0]["id"], "B": ordered[1]["id"]},
                "audio_paths": [str(SITE_DIR / c["audio"]) for c in ordered],
                "audio_rel": [c["audio"] for c in ordered],
                "prompt": build_track_c_prompt(p["pair_id"], order_id),
            })

    return {
        "version": "1.0",
        "system_prompt": SYSTEM_PROMPT,
        "schemas": {
            "track_a": TRACK_A_SCHEMA,
            "track_b": TRACK_B_SCHEMA,
            "track_c": TRACK_C_SCHEMA,
        },
        "counts": {"track_a": len(tasks_a), "track_b": len(tasks_b), "track_c": len(tasks_c)},
        "track_a": tasks_a,
        "track_b": tasks_b,
        "track_c": tasks_c,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = build_all_tasks()
    out_path = OUT_DIR / "tasks_86.json"
    out_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False))
    print(f"Saved standardized blind 86-task bundle to {out_path}")
    print(f"Counts: {bundle['counts']} (total = {sum(bundle['counts'].values())})")


if __name__ == "__main__":
    main()
