<div align="center">

<h1>ShiKuang</h1>
<h3><em>Autoregressive in Time, Parallel in Polyphony</em></h3>

<p>
  <a href="https://lizesheng13.github.io/ShiKuang/">
    <img src="https://img.shields.io/badge/Interactive_Audio_Showcase-Live_Demo-176352?style=for-the-badge" alt="Interactive Audio Showcase" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2C3E50?style=for-the-badge" alt="MIT License" />
  </a>
  <img src="https://img.shields.io/badge/PyTorch-2.x-B85A3A?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Python-3.10+-C08A2B?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#main-results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#zero-shot-control--long-form-continuity">Control &amp; Long-Form</a> &nbsp;&middot;&nbsp;
  <a href="#listening-evaluation">Listening Study</a> &nbsp;&middot;&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#audio-llm-as-a-judge">Audio Judge</a>
</p>

<blockquote>
  <em>Named after <strong>Shi Kuang (师旷)</strong>, the blind court music master of ancient Jin. As Mencius (4A.1) observes, even with Shi Kuang's extraordinary hearing, one cannot tune the five tones without the six pitch standards — before sampling simultaneous notes at an onset, an explicit harmonic plan gives every voice a shared tonal reference.</em>
</blockquote>

<table>
  <tr>
    <td width="30%" align="center" valign="middle">
      <img src="docs/assets/figs/fig1_onsets.png" alt="Figure 1: Twelve notes, three onsets" width="100%" />
      <br /><sub><b>Figure 1 · Core Insight.</b> Twelve notes occupy only three musical onsets.</sub>
    </td>
    <td width="70%" align="center" valign="middle">
      <img src="docs/assets/figs/fig2_arch.png" alt="Figure 2: ShiKuang Architecture and M3 Memory" width="100%" />
      <br /><sub><b>Figure 2 · Architecture &amp; M³ Memory.</b> Autoregressive onset planning + parallel polyphonic masked diffusion.</sub>
    </td>
  </tr>
</table>

</div>

---

## Highlights

Most symbolic music generators serialize polyphonic scores into 1D note sequences—spending extra sequential steps whenever voices double in unison and forcing a fixed pitch order that blocks bottom-up harmonization. **ShiKuang** lets musical time drive the outer sequence while resolving all simultaneous notes at each onset in parallel:

| Dimension | Headline Result | Comparison |
| :--- | :---: | :--- |
| **Unconditional Speed & Fidelity** | **`89.5 notes/s`** ($T{=}1$) &middot; **`0.8990` Mean OA** ($T{=}4$) | **`4.9×`** faster than REMI (`18.2 n/s`) with higher 4-corpus OA (`0.8860` vs. `0.8825`) and lower FMD (`7.61` vs. `9.21`); lowest FMD **`6.81`** at $T{=}2$ |
| **Bidirectional Control (C1 / C4)** | **`85.6%`** Lead &middot; **`85.9%`** Bass ($T{=}4$) | **`+12.5 pp`** over matched Serial Inner AR (`73.4%`) on bottom-up bass harmonization; **`+9.4 / +9.6 pp`** over Parallel Transformer in a single pass ($T{=}1$) |
| **Text-to-MIDI (MidiCaps, 500)** | **`70.2%`** Exact Coverage &middot; **`78.4%`** F1 ($T{=}1$) | **`2.7×`** the exact ensemble coverage of 8-step Amadeus-S (`26.0%`) at **`131.9 notes/s`** (**`6.9×`** faster), with zero external MIDI pretraining |
| **Long-Horizon Continuity (4,096 notes)** | **`0.894`** Q4 Consonance (~`8.7 min`) | Drops only **`−1.5 pp`** (Q1→Q4) vs. `−5.6 pp` (REMI) and `−8.7 pp` (Compound Word); lowest instrument drift (`0.068` bits) and pitch-class drift (`0.075` bits) |
| **Blinded Listening Consensus** | **`#1` Generator (`4 / 4` Evaluators)** | Ranked #1 by **47 blinded human listeners** (`4.032` vs. `4.074` real reference) and all 3 native Audio-LLM families (**Gemini 4 Neon**, **GPT-6.3 Astra**, **Qwen2.5-Omni-7B**) |

> **Audition all paired generations in paper order on the [Interactive Audio Showcase](https://lizesheng13.github.io/ShiKuang/)** (44.1 kHz, −16 LUFS deterministic SoundFont synthesis).

---

## Architecture

ShiKuang factorizes a polyphonic score $S_{1:L}$ into **sparse musical onsets** $S_t = (z_t, N_t)$, compressing sequence length by **`1.87×–4.24×`** across five symbolic corpora (Pop1k7 → MidiCaps):

1. **Outer Autoregressive Planner (Time)** — A 12-layer RoPE causal Transformer pools each chord into a single onset vector and autoregressively predicts the onset header $z_t = (\Delta\text{bar}_t, \text{meter}_t, \text{beat}_t, \text{chord}_t, K_t)$, regularized with multi-horizon future chord prediction ($\mathcal{L}_{\text{fut}}$).
2. **Multi-Scale Musical Memory ($\mathrm{M}^3$)** — Supplies the inner denoiser with four musical timescales simultaneously: running global ensemble/pitch profile $m_{\text{glob},t}$ (replaced by a learned **Song Plan** from frozen Flan-T5 in `Text-ShiKuang`), bar-start causal anchor $h_{\text{bar}(t)}$, individual note vectors from the preceding chord $v_{t-1,0:K_{t-1}}$ for voice-leading, and the current plan $(h_t, p_t)$.
3. **Inner Parallel Polyphonic Masked Diffusion (Polyphony)** — A 4-layer bidirectional Transformer denoises all $K_t \times A$ note-attribute cells (instrument, pitch, duration; plus velocity on MidiCaps) jointly. Training on random partial grids ($u \sim \mathrm{Uniform}(0.1, 1.0)$, $p_{\text{full}} = 0.15$) with inverse-noise weighting and margin-based locking enables **zero-shot C1–C4 control** from the exact same checkpoint.

---

## Main Results

### 1. Cross-Dataset Fidelity & Quality–Efficiency Frontier (Table 1 & Figure 3)

<div align="center">
  <img src="docs/assets/figs/fig3_frontier.png" alt="Figure 3: Quality-Efficiency Frontier" width="68%" />
  <br /><sub><b>Figure 3.</b> Four-corpus mean overlapping area (OA) vs. single-stream speed (a), and MidiCaps instrument F1 vs. speed (b).</sub>
</div>

<br />

| Model | Venue | SOD<br/>OA ↑ / FMD ↓ | LakhClean<br/>OA ↑ / FMD ↓ | POP909<br/>OA ↑ / FMD ↓ | Pop1k7<br/>OA ↑ / FMD ↓ | **4-Corpus Mean**<br/>**OA ↑** | **Mean**<br/>**FMD ↓** | **Speed**<br/>**(notes/s) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real vs. real* | — | *0.9157 / —* | *0.9105 / 2.75* | *0.9559 / 2.66* | *0.9150 / 1.08* | *0.9243* | *—* | *—* |
| REMI | ACM MM'20 | 0.8713 / 13.98 | 0.8754 / 15.64 | 0.9008 / **4.76** | 0.8827 / 2.48 | 0.8825 | 9.21 | 18.2 |
| Compound Word | AAAI'21 | 0.8728 / 7.53 | 0.8828 / 22.50 | 0.8254 / 40.81 | 0.8477 / **2.16** | 0.8572 | 18.25 | 46.7 |
| MMT | ICASSP'23 | 0.8341 / 14.47 | 0.8433 / 151.6 | 0.7967 / 119.5 | 0.7663 / 5.33 | 0.8101 | 72.71 | 52.8 |
| NMT | ISMIR'24 | 0.7717 / 22.71 | 0.7708 / 223.3 | **0.9344** / 23.52 | 0.9005 / 8.29 | 0.8444 | 69.45 | 26.3 |
| Amadeus\* ($T{=}5$) | ACL'26 | 0.6903 / 817.8 | 0.7294 / 1491 | 0.8007 / 174.1 | 0.8181 / 6.62 | 0.7596 | 622.5 | 18.9 |
| Amadeus\* ($T{=}3$) | ACL'26 | 0.7647 / 521.5 | 0.7882 / 1449 | 0.8084 / 179.3 | 0.8191 / 7.21 | 0.7951 | 539.3 | 26.6 |
| Amadeus\* ($T{=}1$) | ACL'26 | 0.8095 / 285.0 | 0.7681 / 1043 | 0.8983 / 562.0 | 0.9071 / 20.16 | 0.8458 | 477.5 | 44.8 |
| **ShiKuang ($T{=}4$)** | **Ours** | **0.8970** / 7.26 | 0.8642 / 9.35 | 0.9280 / 9.26 | 0.9067 / 2.86 | **0.8990** | 7.18 | 46.9 |
| **ShiKuang ($T{=}2$)** | **Ours** | 0.8666 / **3.81** | **0.8898** / 9.11 | 0.8945 / 11.00 | **0.9222** / 3.32 | 0.8933 | **6.81** | 63.3 |
| **ShiKuang ($T{=}1$)** | **Ours** | 0.8929 / 6.26 | 0.8451 / **9.00** | 0.8959 / 10.92 | 0.9100 / 4.24 | 0.8860 | 7.61 | **89.5** |

<sub>*Single-stream throughput measured on NVIDIA A800 (BF16, batch size 1). Piano corpora (POP909, Pop1k7) average the four non-constant attributes (pitch class, absolute pitch, duration, onset polyphony), matching `shikuang/metrics.py`.*</sub>

### 2. Text-Conditioned Ensemble Generation on 500 Paired MidiCaps Prompts (Table 2)

| Model | Time Sig. (CTS) ↑ | Tempo ±10 BPM (TBT) ↑ | Key (CK) ↑ | Exact Ensemble Cov. ↑ | Precision ↑ | Instrument F1 ↑ | Speed (notes/s) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Amadeus-S ($T{=}8$) | 95.4% | 73.0% | 61.4% | 26.0% | **82.2%** | 73.4% | 19.1 |
| **Text-ShiKuang ($T{=}4$)** | **97.4%** | **79.6%** | 64.6% | 60.4% | 77.6% | 78.1% | 65.8 |
| **Text-ShiKuang ($T{=}1$)** | **97.4%** | **79.6%** | **67.4%** | **70.2%** | 75.8% | **78.4%** | **131.9** |

---

## Zero-Shot Control & Long-Form Continuity

### Controlled 5-Way Inner Decoder Comparison & Zero-Shot C1–C4 Controls (Figures 5 & 6)

Matching the exact 127M outer backbone, harmonic plan, $\mathrm{M}^3$ memory, and training budget across five inner decoders isolates *why* parallel masked diffusion is essential: serial decoders collapse on bottom-up bass harmonization (`87.1% → 73.4%`), while non-masked parallel baselines fail to condition on observed notes (`73.2% / 73.7%`).

<div align="center">
  <img src="docs/assets/figs/fig5_directions.png" alt="Figure 5: Five-way inner decoder comparison" width="96%" />
  <br /><sub><b>Figure 5.</b> (a) Intra-slice dependency graphs, (b) top-down (C1) vs. bottom-up (C4) consonance across 5 paradigms (including MaskGIT at T=1 and T=4), and (c) step-scaling trade-offs.</sub>
  <br /><br />
  <img src="docs/assets/figs/fig6_controls.png" alt="Figure 6: Paired Zero-Shot Control vs Baselines" width="96%" />
  <br /><sub><b>Figure 6.</b> Paired 8-second SOD excerpts under identical constraints (gold = condition, teal = target-satisfying, red = violation).</sub>
</div>

### Long-Horizon Continuity Far Beyond the Training Window (Figure 7)

<div align="center">
  <img src="docs/assets/figs/fig7_longform.png" alt="Figure 7: Long-form continuity over 4,096 notes" width="96%" />
  <br /><sub><b>Figure 7.</b> Extrapolation to 4,096 notes (~8.7 min on SOD, ~3× the 512-slice training window): quartile consonance retention, first-to-last distribution drift, and matched 5-minute Chroma self-similarity matrices.</sub>
</div>

---

## Listening Evaluation

We evaluated identical 22-second loudness-normalized excerpts with **47 complete blinded human submissions** alongside **three independent native-audio multimodal model families** using cyclic slot rotations (Track B) and bidirectional order swaps (Track C):

| Track & System (Steps) | Human Listeners (N=47) | Gemini 4 Neon | GPT-6.3 Astra | Qwen2.5-Omni-7B |
| :--- | :---: | :---: | :---: | :---: |
| ***A. Overall Quality on SOD (1–5 MOS)*** | *94 ratings/sys* | *8/sys* | *8/sys* | *8/sys* |
| Reference Music (Real GT) | 4.074 | 3.625 | 3.875 | 4.250 |
| **ShiKuang ($T{=}1$)** | **4.032** | **3.875** | **3.750** | 3.875 |
| **ShiKuang ($T{=}4$)** | 3.947 | 3.375 | **3.750** | **4.125** |
| REMI | 3.840 | 3.250 | 3.500 | 4.000 |
| Amadeus\* ($T{=}1$) | 3.160 | 1.250 | 2.625 | 3.750 |
| ***B. Caption Choices (3-Way Blind Vote)*** | *188 votes* | *30 runs* | *30 runs* | *30 runs* |
| **Text-ShiKuang ($T{=}1$)** | **95 (50.5%)** | 13 | 14 | **14** |
| Amadeus-S ($T{=}8$) | 72 (38.3%) | **17** | **16** | **14** |
| Amadeus-S ($T{=}1$) | 21 (11.2%) | 0 | 0 | 2 |
| ***C. Bottom-Up Bass Harmonization (A/B)*** | *188 votes* | *8 pairs* | *8 pairs* | *8 pairs* |
| **ShiKuang ($T{=}4$)** | **81 (59.1% dec.)** | **5** | **4** | **1** |
| Serial Inner AR | 56 | 2 | 1 | 0 |
| Listener Tie / Model Order Reversal | 51 ties | 1 rev. | 3 rev. | 7 rev. |

---

## Quickstart

### Installation

```bash
conda create -n shikuang python=3.11 -y
conda activate shikuang
pip install -r requirements.txt
pip install -e .
```

<sub>Optional audio rendering uses `fluidsynth`, `ffmpeg`, and a General MIDI `.sf2` SoundFont.</sub>

### 1. Encode Symbolic Corpora into Sparse-Onset 2D Slices

```bash
# Multi-track orchestral (SOD), band (LakhClean), or piano (POP909, Pop1k7)
python -m shikuang.representation \
    --midi_dir ./dataset/SOD \
    --vocab_path ./vocab/vocab_SOD.json \
    --out_dir ./dataset/slices2d_SOD \
    --in_beat_resolution 12

# MidiCaps Text-to-MIDI
python -m shikuang.midicaps_data \
    --midi_dir ./dataset/MidiCaps \
    --out_dir ./dataset/slices2d_MidiCaps
```

### 2. Train Unconditional ShiKuang & Evaluate Zero-Shot Controls (C1–C4)

```bash
python scripts/train_unconditional.py \
    --data_dir ./dataset/slices2d_SOD \
    --vocab_path ./vocab/vocab_SOD.json \
    --out_dir ./outputs/sod_shikuang \
    --slice_len 512 --max_steps 4000 --batch_size 8 --grad_accum 4 \
    --use_chord_plan --use_prev_notes --use_bar_anchor \
    --use_global_memory --use_future_chords
```

### 3. Train Text-ShiKuang on MidiCaps

```bash
torchrun --nproc_per_node=2 scripts/train_text2midi.py \
    --data_dir ./dataset/slices2d_MidiCaps \
    --out_dir ./outputs/midicaps_text_shikuang \
    --max_steps 10000 --batch_size 8 --grad_accum 2 --cfg_drop_prob 0.1
```

### 4. Controlled 5-Way Inner Decoder Comparison (Section 4.1)

```bash
python scripts/eval_paradigm_matrix.py
```

---

## Audio-LLM-as-a-Judge

The `audio_judge/` harness implements unified zero-leak prompts (`audio_judge/UNIFIED_PROMPTS.md`), cyclic 3-way permutation testing (Track B), and swapped-order consistency auditing (Track C) across open-weight and API backends:

```bash
# Open-weight local native audio judge (Qwen2.5-Omni-7B)
python audio_judge/run_judge.py \
    --backend qwen25_omni --model Qwen/Qwen2.5-Omni-7B \
    --judge-id qwen25_omni_7b --judge-name "Qwen2.5-Omni-7B" --temperature 0.0

# Native audio judge via OpenAI Responses API
OPENAI_API_KEY=... python audio_judge/run_judge.py \
    --backend openai_responses_audio --model gpt-6.3-astra \
    --judge-id gpt63_astra --judge-name "GPT-6.3-Astra" --reasoning-effort low --workers 4

# Unblind and compute agreement & order-bias diagnostics
python audio_judge/analyze_judges.py
```

---

<details>
<summary><b>Repository Structure</b> (click to expand)</summary>

```text
ShiKuang/
├── shikuang/
│   ├── __init__.py             # Public API (ShiKuangModel, TextShiKuangModel, slice codec)
│   ├── constants.py            # General MIDI program-to-instrument mappings
│   ├── representation.py       # Sparse-onset 2D slice encoding/decoding & chord extraction
│   ├── midicaps_data.py        # MidiCaps 2D slice & song-plan packing
│   ├── model.py                # ShiKuang 2D architecture, M^3 memory, 5 inner decoders & C1–C4 controls
│   ├── text_model.py           # Text-ShiKuang with TextSongPlanHead & Classifier-Free Guidance
│   ├── metrics.py              # Distributional OA (4/5-attr), consonance, scale consistency & piano-rolls
│   └── synth.py                # FluidSynth -> -16 LUFS MP3 studio rendering utilities
├── scripts/
│   ├── train_unconditional.py  # Unconditional training & zero-shot C1–C4 evaluation
│   ├── train_text2midi.py      # Text-ShiKuang training on MidiCaps (single-GPU / DDP)
│   ├── train_1d_baselines.py   # Matched-capacity 1D baselines (REMI, Compound Word, MMT)
│   ├── eval_paradigm_matrix.py # Controlled 5-way inner decoder comparison (Serial AR / NAR / MaskGIT / ShiKuang)
│   ├── eval_long_horizon.py    # 4,096-note long-form evaluation & multi-seed bootstrap CIs
│   └── eval_midicaps.py        # Paired 200 / 500 / 1,000-prompt MidiCaps evaluation
├── audio_judge/
│   ├── prompts.py              # Unified zero-leak blind prompt & cyclic/swap debiasing generator
│   ├── run_judge.py            # Native audio evaluation runner (OpenAI, Gemini, local Qwen2.5-Omni-7B)
│   ├── analyze_judges.py       # Unblinding, Human/Inter-Judge correlation & position-bias audit
│   └── UNIFIED_PROMPTS.md      # Full verbatim prompt reference
└── docs/
    ├── index.html              # Self-contained interactive audio showcase (GitHub Pages)
    └── assets/                 # Figures and loudness-normalized (-16 LUFS) MP3 excerpts
```

</details>

<details>
<summary><b>Running the Audio Showcase Locally</b></summary>

```bash
python -m http.server -d docs 8080
# Open http://localhost:8080 in your browser
```

</details>

---

## Citation & License

If you find ShiKuang useful in your research, please consider citing:

```bibtex
@inproceedings{shikuang2026,
  title     = {ShiKuang: Autoregressive in Time, Parallel in Polyphony},
  author    = {Anonymous Authors},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

Released under the [MIT License](LICENSE).
