# ShiKuang: Autoregressive in Time, Parallel in Polyphony

> **Anonymous ICML 2026 Submission Artifact** — Clean source code, reproducible training/evaluation pipelines, multi-family native Audio-LLM-as-a-Judge harness, and interactive audio showcase (`docs/index.html`).

---

## Overview

**ShiKuang** decouples **musical time** from **simultaneous polyphony**:

- **Outer Autoregressive Planner (Time)**: Advances one onset slice at a time (`L = 512` slices, compressing sequence length by `1.87×–4.24×` across five symbolic music corpora) using a 12-layer RoPE causal Transformer with Multi-Scale Musical Memory ($\mathrm{M}^3$: running global profile, bar anchor, previous-slice note vectors, and current harmonic plan).
- **Inner Parallel Masked Diffusion (Polyphony)**: Generates all simultaneous notes (instrument, pitch, duration, and velocity on MidiCaps) in parallel via a 4-layer bidirectional denoiser trained on partial grids ($u \sim \mathrm{Uniform}(0.1, 1.0)$, $p_{\text{full}} = 0.15$) with inverse-noise loss weighting and margin-based iterative unmasking.
- **Native Zero-Shot Control Without Retraining**: Locking any subset of cells or header fields directly supports **Lead-Locked Accompaniment (C1)**, **Bottom-Up Bass Harmonization (C4)**, **Time-Varying Chord Progression Control (C2)**, and **Ensemble Specification (C3)**.
- **Text-ShiKuang (Text-to-MIDI)**: Attends to frozen Flan-T5-Base caption embeddings and predicts a piece-level **Song Plan** (instrument roster + non-drum pitch-class profile) before the first onset, achieving `78.4%` instrument F1 (`70.2%` exact ensemble coverage vs. `26.0%` for 8-step Amadeus-S) at `131.9 notes/s` in a single denoising pass ($T = 1$).

---

## Repository Structure

```text
ShiKuang_Release/
├── shikuang/
│   ├── __init__.py          # Public API (ShiKuangModel, TextShiKuangModel, slice codec)
│   ├── constants.py         # General MIDI program-to-instrument mappings
│   ├── representation.py    # Sparse-onset 2D slice encoding/decoding & chord extraction
│   ├── midicaps_data.py     # MidiCaps 2D slice & song-plan packing
│   ├── model.py             # ShiKuang 2D architecture, M^3 memory, 5 inner decoder paradigms & C1–C4 controls
│   ├── text_model.py        # Text-ShiKuang with TextSongPlanHead & Classifier-Free Guidance
│   ├── metrics.py           # Distributional OA, consonance, scale consistency & piano-roll helpers
│   └── synth.py             # FluidSynth -> -16 LUFS MP3 studio rendering utilities
├── scripts/
│   ├── train_unconditional.py  # Unconditional training & zero-shot C1–C4 evaluation (SOD/LakhClean/POP909/Pop1k7)
│   ├── train_text2midi.py      # Text-ShiKuang training on MidiCaps (single-GPU / DDP)
│   ├── train_1d_baselines.py   # Matched-capacity 1D baselines (REMI, Compound Word, MMT)
│   ├── eval_paradigm_matrix.py # Controlled 5-way inner decoder comparison (Serial AR / NAR / MaskGIT / ShiKuang)
│   ├── eval_long_horizon.py    # 4,096-note long-form evaluation & multi-seed bootstrap CIs
│   └── eval_midicaps.py        # Paired 200 / 500 / 1,000-prompt MidiCaps evaluation
├── audio_judge/
│   ├── prompts.py              # Unified zero-leak blind prompt & cyclic/swap debiasing generator
│   ├── run_judge.py            # Native audio evaluation runner (OpenAI Responses, Gemini API, local Qwen2.5-Omni-7B)
│   ├── analyze_judges.py       # Unblinding, Human/Inter-Judge correlation & position-bias audit
│   └── UNIFIED_PROMPTS.md      # Full verbatim prompt reference
└── docs/
    └── index.html              # Self-contained anonymous interactive audio demo page
```

---

## Installation

```bash
conda create -n shikuang python=3.11 -y
conda activate shikuang
pip install -r requirements.txt
pip install -e .
```

Optional audio rendering requires `fluidsynth`, `ffmpeg`, and a General MIDI `.sf2` SoundFont.

---

## Quickstart

### 1. Encode Symbolic Corpora into Sparse-Onset 2D Slices
```bash
# Multi-track orchestral (SOD) or band (LakhClean) / piano (POP909, Pop1k7)
python -m shikuang.representation     --midi_dir ./dataset/SOD     --vocab_path ./vocab/vocab_SOD.json     --out_dir ./dataset/slices2d_SOD     --in_beat_resolution 12

# MidiCaps Text-to-MIDI
python -m shikuang.midicaps_data     --midi_dir ./dataset/MidiCaps     --out_dir ./dataset/slices2d_MidiCaps
```

### 2. Train Unconditional ShiKuang & Evaluate Zero-Shot Controls (C1–C4)
```bash
python scripts/train_unconditional.py     --data_dir ./dataset/slices2d_SOD     --vocab_path ./vocab/vocab_SOD.json     --out_dir ./outputs/sod_shikuang     --slice_len 512 --max_steps 4000 --batch_size 8 --grad_accum 4     --use_chord_plan --use_prev_notes --use_bar_anchor --use_global_memory --use_future_chords
```

### 3. Train Text-ShiKuang on MidiCaps
```bash
torchrun --nproc_per_node=2 scripts/train_text2midi.py     --data_dir ./dataset/slices2d_MidiCaps     --out_dir ./outputs/midicaps_text_shikuang     --max_steps 10000 --batch_size 8 --grad_accum 2 --cfg_drop_prob 0.1
```

### 4. Controlled 5-Way Inner Decoder Comparison (Section 5.1)
```bash
python scripts/eval_paradigm_matrix.py
```

### 5. Reproducible Multi-Family Native Audio-LLM-as-a-Judge (Section 6)
```bash
# Open-weight local native audio judge (Qwen2.5-Omni-7B)
python audio_judge/run_judge.py     --backend qwen25_omni --model Qwen/Qwen2.5-Omni-7B     --judge-id qwen25_omni_7b --judge-name "Qwen2.5-Omni-7B" --temperature 0.0

# Closed native audio judge via OpenAI Responses API
OPENAI_API_KEY=... python audio_judge/run_judge.py     --backend openai_responses_audio --model gpt-6.3-astra     --judge-id gpt63_astra --judge-name "GPT-6.3-Astra" --reasoning-effort low --workers 4

# Unblind and compute agreement & slot-bias diagnostics
python audio_judge/analyze_judges.py
```

---

## Interactive Audio Showcase

Open `docs/index.html` directly in any modern browser (or serve via `python -m http.server -d docs 8080`) to audition all paired demonstrations in exact paper order: unconditional multi-corpus generation, MidiCaps text-to-MIDI, C1/C4 bidirectional voice control, C2/C3 harmonic & ensemble control, and 4,096-note long-form continuity.

---

## License

Released under the [MIT License](LICENSE). All identifiers are anonymized for double-blind review.
