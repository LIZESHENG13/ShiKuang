# Unified Cross-Model Audio-LLM-as-a-Judge Protocol & Prompts

All Audio-LLM judge families (**Gemini**, **GPT-4o-Audio**, **Qwen2.5-Omni**, **Qwen2-Audio**, etc.) MUST consume the **exact same byte-identical blind prompt bundle** (`tasks_86.json`) and the **exact same 86 loudness-normalized (`-16 LUFS`) MP3 audio files** evaluated in the human listening study.

## Anti-Bias & Double-Blind Protocol
1. **Strict Blindness**: Zero mention of any model name, architecture, decoding method, or paper identity anywhere in prompts or audio filenames.
2. **Stateless Single-Task Isolation**: Every task is evaluated in an independent stateless call (no cross-clip memory and no memory across slot permutations).
3. **Full-Pool Coverage & Position-Bias Debiasing (86 Total Calls / Judge)**:
   - **Track A (40 calls)**: All 40 clips (5 systems × 8 pieces) scored independently on 4 dimensions (`1–5`).
   - **Track B (30 calls)**: All 10 paired text prompts × **3 cyclic slot permutations** (`p0=(0,1,2)`, `p1=(1,2,0)`, `p2=(2,0,1)`), so every system appears once in Slot A, once in Slot B, and once in Slot C.
   - **Track C (16 calls)**: All 8 bass-harmonization pairs × **2 swapped orders** (`o0=(0,1)`, `o1=(1,0)`). Consistent `(A,B)` & `(B,A)` decisions count as a win; order-inconsistent decisions resolve automatically to `Tie` (standard MT-Bench protocol).
4. **CoT-Before-Score**: Every prompt requests a concise 1–3 sentence acoustic `rationale` *before* integer scores/choices in strict JSON.

---

## Unified System Prompt (Identical Across All Models)

```text
You are an expert musicologist, conservatory-trained orchestrator, and critical audio evaluator specializing in multi-track symbolic music synthesis. All audio excerpts you hear are 21-22 second multi-track MIDI realizations rendered through the exact same General MIDI soundfont and loudness-normalized to -16 LUFS. Listen carefully to the full duration of every audio clip before deciding. Be critical and discriminating: use the full 1-5 rating scale rather than clustering scores at 4-5. Assign 1-2 to clips with harsh dissonance, broken rhythm, abrupt stalls, chaotic note clusters, or severe instrumentation failure; assign 3 to passable passages with noticeable flaws or mechanical stiffness; assign 4 to genuinely musical, coherent passages with minor imperfections; reserve 5 for expressive, natural, well-voiced, human-like musical passages. Evaluate strictly on acoustic and musical content, ignoring clip labels or order.
```

---

## Track A User Prompt Template (Unconditional Multi-Track Orchestral)

```text
Task: Unconditional Multi-Track Orchestral Music Evaluation (Clip ID: {clip_id})

Listen carefully to the entire 22-second orchestral audio excerpt provided.
Rate it independently on four 1-5 integer dimensions:
1. harmony (Harmony & Musicality): pleasant, consonant pitch and chord progressions without harsh clashes.
2. coherence (Rhythm & Temporal Coherence): steady pulse, natural phrasing, and smooth temporal continuity.
3. orchestration (Orchestration & Voicing): well-balanced multi-instrument interplay and clear part separation.
4. overall (Overall Quality): holistic naturalness and musical appeal as a complete orchestral excerpt.

Rating Scale (integers 1 to 5):
  1 = Very Poor (severely dissonant/random pitches, broken pulse/stuttering, or unlistenable)
  2 = Poor (frequent harmonic clashes, erratic timing, or muddy/collapsed voicing)
  3 = Fair (recognizably musical, but rough transitions, awkward harmony, or thin/repetitive)
  4 = Good (pleasant harmony, steady pulse, balanced multi-instrument voicing, minor flaws only)
  5 = Excellent (natural, coherent, expressive, human-like harmony, rhythm, and orchestration)

First write a concise 1-2 sentence acoustic rationale, then output integer scores (1-5) for clip_id "{clip_id}" matching the required JSON schema.
```

**Required JSON Output (`TRACK_A_SCHEMA`)**:
```json
{"clip_id": "a_xxxxxxxx", "rationale": "...", "harmony": 4, "coherence": 4, "orchestration": 4, "overall": 4}
```

---

## Track B User Prompt Template (Text-to-Music, 3 Clips × 3 Cyclic Permutations)

```text
Task: Text-to-Music Alignment & Quality Comparison (Group: {group_id}, Order: {perm_id})

Target Musical Prompt:
  Caption: "{caption}"
  Key: {key} | Tempo: {tempo} BPM | Time Signature: {time_signature}
  Target Instruments: {instruments}

You are given three anonymous candidate clips in order: Clip A, Clip B, and Clip C.
Listen completely to ALL THREE clips before scoring. For each clip (A, B, C), assign two 1-5 integer scores:
1. alignment (Text Alignment): how faithfully the key/mood, tempo/feel, instrumentation, and style match the target prompt.
2. quality (Musical Quality): intrinsic harmony, rhythm, coherence, and naturalness regardless of prompt.
Finally, pick the single best_slot ('A', 'B', or 'C') that achieves the strongest overall combination of prompt match and musical quality.

[Same 1-5 Rating Scale]

Do NOT favor any slot by position. First write a concise 2-3 sentence comparison rationale, then output the integer ratings and best_slot for group_id "{group_id}", perm_id "{perm_id}".
```

**Required JSON Output (`TRACK_B_SCHEMA`)**:
```json
{
  "group_id": "b_grp_01", "perm_id": "p0", "rationale": "...",
  "slot_a_alignment": 4, "slot_a_quality": 4,
  "slot_b_alignment": 3, "slot_b_quality": 3,
  "slot_c_alignment": 2, "slot_c_quality": 2,
  "best_slot": "A"
}
```

---

## Track C User Prompt Template (Bottom-Up Bass Harmonization A/B × 2 Swapped Orders)

```text
Task: Paired Bottom-Up Bass Harmonization A/B Comparison (Pair: {pair_id}, Order: {order_id})

You are given two anonymous 22-second multi-track clips: Clip A and Clip B.
BOTH clips share the EXACT same frozen bass line.
Listen carefully to BOTH full clips and focus specifically on the upper voices (melody, chords, counter-melodies, and multi-instrument accompaniment) generated above that shared bass line:
- Which arrangement fits the bass line more harmonically and consonantly?
- Which has smoother voice-leading, stronger rhythmic cohesion, and richer musicality?

Choose 'A' if Clip A is better, 'B' if Clip B is better, or 'tie' ONLY if the two upper arrangements are genuinely indistinguishable in overall musical quality. Ignore presentation order.
First write a concise 1-2 sentence rationale comparing A vs B, then output choice for pair_id "{pair_id}", order_id "{order_id}".
```

**Required JSON Output (`TRACK_C_SCHEMA`)**:
```json
{"pair_id": "c_pair_01", "order_id": "o0", "rationale": "...", "choice": "A"}
```
