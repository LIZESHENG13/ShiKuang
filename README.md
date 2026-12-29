<div align="center">

<h1>ShiKuang</h1>
<h3><em>Autoregressive in Time, Parallel in Polyphony</em></h3>

<p>
  <a href="https://lizesheng13.github.io/ShiKuang/">
    <img src="https://img.shields.io/badge/Interactive_Audio_Showcase-Live_Demo-176352?style=for-the-badge" alt="Interactive Audio Showcase" />
  </a>
  <a href="https://huggingface.co/LiZesheng/ShiKuang">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Pretrained_Weights-FFD21E?style=for-the-badge&logoColor=black" alt="Hugging Face Pretrained Weights" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-2C3E50?style=for-the-badge" alt="MIT License" />
  </a>
  <img src="https://img.shields.io/badge/PyTorch-2.x-B85A3A?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Python-3.10+-C08A2B?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&middot;&nbsp;
  <a href="#pretrained-checkpoints">Weights</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#main-results">Results</a> &nbsp;&middot;&nbsp;
  <a href="#zero-shot-control--long-form-continuity">Control &amp; Long-Form</a> &nbsp;&middot;&nbsp;
  <a href="#listening-evaluation">Listening Study</a> &nbsp;&middot;&nbsp;
  <a href="#quickstart">Quickstart</a>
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
| **Unconditional Speed & Fidelity** | **`111.9 notes/s`** ($T{=}1$) &middot; **`0.8968` Mean OA** ($T{=}1$) &middot; **`4.56` FMD** ($T{=}2$) | **`4.3×`** faster than REMI (`26.2 n/s`) and **`3.7×`** faster than Amadeus (`29.9 n/s`); sweeps all top 3 ranks in both 4-corpus mean OA (`0.8941–0.8968` vs. `0.8743` Amadeus, `0.8718` NMT, `0.8664` REMI) and mean FMD (`4.56–4.86` vs. `6.40` REMI, `7.08` NMT, `14.02` Amadeus) |
| **Bidirectional Control (C1 / C4)** | **`85.6%`** Lead &middot; **`85.9%`** Bass ($T{=}4$) | **`+12.5 pp`** over matched Serial Inner AR (`73.4%`) on bottom-up bass harmonization; **`+9.4 / +9.6 pp`** over Parallel Transformer in a single pass ($T{=}1$) |
| **Text-to-MIDI (MidiCaps, 40k)** | **`68.0%`** Exact Coverage &middot; **`82.3%`** F1 ($T{=}1$) | **`2.7×`** the exact ensemble coverage of 8-step Amadeus-S (`25.5%`) and **`3.6×`** Text2midi (`19.0%`) at **`132.8 notes/s`** (**`6.9×`** faster than Amadeus-S, **`14.3×`** faster than Text2midi); **`99.0%`** meter & **`86.0%`** tempo accuracy |
| **Long-Horizon Continuity (4,096 notes)** | **`+1.5 pp`** Q1→Q4 Consonance (~`10.6 min`) | Consonance *rises* **`+1.5 pp`** (`T=4`) and **`+0.6 pp`** (`T=1`) over ~10.6 min on SOD, vs. **`−6.1 pp`** (REMI) and **`−7.6 pp`** (Compound Word) |
| **Blinded Listening & Audio-LLM Judges** | **`4.032` Human MOS** &middot; **`#1` 5-Way Sweep** | Ranked #1 by **47 blinded human listeners** (`4.032` vs. `4.074` reference, `p=0.030` vs. REMI) and across **372 blind native-audio trials** (Gemini Neon, GPT-6.3 Astra, Qwen2.5-Omni-7B), where 40k `Text-ShiKuang (T=4)` sweeps #1 in Alignment & Quality across all 3 families |

> **Audition all upgraded generations in paper order on the [Interactive Audio Showcase](https://lizesheng13.github.io/ShiKuang/)** (44.1 kHz, −16 LUFS deterministic SoundFont synthesis).

---

## Pretrained Checkpoints

All five final validation-selected checkpoints (`best.pt`) and dataset vocabularies are publicly hosted on Hugging Face Hub at **[`LiZesheng/ShiKuang`](https://huggingface.co/LiZesheng/ShiKuang)**:

| Checkpoint | Domain | Params | Budget | Hugging Face Path |
| :--- | :--- | :---: | :---: | :--- |
| **ShiKuang-SOD** | Orchestral (SOD) | 127.7M | 12k steps | [`shikuang-sod-127m/best.pt`](https://huggingface.co/LiZesheng/ShiKuang/tree/main/shikuang-sod-127m) |
| **ShiKuang-LakhClean** | Multi-Track Band | 127.7M | 16k steps | [`shikuang-lakhclean-127m/best.pt`](https://huggingface.co/LiZesheng/ShiKuang/tree/main/shikuang-lakhclean-127m) |
| **ShiKuang-POP909** | Pop Piano | 127.7M | 6k steps | [`shikuang-pop909-127m/best.pt`](https://huggingface.co/LiZesheng/ShiKuang/tree/main/shikuang-pop909-127m) |
| **ShiKuang-Pop1k7** | Expressive Piano | 127.7M | 7.5k steps | [`shikuang-pop1k7-127m/best.pt`](https://huggingface.co/LiZesheng/ShiKuang/tree/main/shikuang-pop1k7-127m) |
| **Text-ShiKuang-MidiCaps** | Text-to-MIDI (Flan-T5) | 164.0M | 40k steps | [`text-shikuang-midicaps-164m/best.pt`](https://huggingface.co/LiZesheng/ShiKuang/tree/main/text-shikuang-midicaps-164m) |

```python
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="LiZesheng/ShiKuang",
    filename="text-shikuang-midicaps-164m/best.pt",
)
```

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
  <img src="docs/assets/figs/fig3_frontier.png" alt="Figure 3: Quality-Efficiency Frontier" width="96%" />
  <br /><sub><b>Figure 3.</b> Four-corpus mean overlapping area (OA) vs. single-stream speed (a), and MidiCaps instrument F1 vs. speed on 200 shared prompts (b).</sub>
</div>

<br />

| Model | Venue | SOD<br/>OA ↑ / FMD ↓ | LakhClean<br/>OA ↑ / FMD ↓ | POP909<br/>OA ↑ / FMD ↓ | Pop1k7<br/>OA ↑ / FMD ↓ | **4-Corpus Mean**<br/>**OA ↑** | **Mean**<br/>**FMD ↓** | **Speed**<br/>**(notes/s) ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real vs. real* | — | *0.9157 / 1.54* | *0.9105 / 2.75* | *0.9559 / 2.66* | *0.9150 / 1.08* | *0.9243* | *2.01* | *—* |
| REMI | ACM MM'20 | 0.8618 / 10.60 | 0.8785 / 7.88 | 0.8427 / **4.99** | 0.8826 / **2.12** | 0.8664 | 6.40 | 26.2 |
| Compound Word | AAAI'21 | 0.8529 / 7.03 | 0.8659 / 7.02 | 0.8586 / 23.27 | 0.8383 / 2.51 | 0.8539 | 9.96 | 64.1 |
| MMT | ICASSP'23 | 0.8281 / 19.96 | 0.8464 / 127.0 | 0.7603 / 114.7 | 0.7058 / 6.99 | 0.7852 | 67.14 | 69.0 |
| NMT | ISMIR'24 | 0.8692 / 6.09 | **0.8878** / 4.88 | 0.8574 / 7.69 | 0.8726 / 9.67 | 0.8718 | 7.08 | 55.0 |
| Amadeus ($T{=}5$) | ACL'26 | 0.8789 / 14.82 | 0.8583 / 31.72 | 0.8795 / 6.35 | 0.8804 / 3.19 | 0.8743 | 14.02 | 29.9 |
| Amadeus ($T{=}1$) | ACL'26 | 0.8556 / 15.20 | 0.7791 / 238.4 | 0.8359 / 64.00 | 0.8307 / 16.82 | 0.8253 | 83.60 | 71.4 |
| **ShiKuang ($T{=}4$)** | **Ours** | 0.8834 / 4.66 | 0.8800 / 4.28 | 0.9136 / 7.91 | 0.8996 / 2.58 | 0.8941 | 4.86 | 69.4 |
| **ShiKuang ($T{=}2$)** | **Ours** | 0.8879 / **4.46** | 0.8750 / 3.54 | **0.9174** / 7.29 | 0.8983 / 2.93 | 0.8946 | **4.56** | 88.0 |
| **ShiKuang ($T{=}1$)** | **Ours** | **0.9000** / 4.68 | 0.8606 / **3.30** | 0.9124 / 7.96 | **0.9143** / 2.72 | **0.8968** | 4.66 | **111.9** |

<sub>*All 24 models are trained with matched update budgets per corpus (12k SOD, 16k LakhClean, 6k POP909, 7.5k Pop1k7; effective batch size 32), selected at their validation minimum (`best.pt`), and evaluated over $N{=}256$ pieces ($4{\times}64$ seeds, 1,024 notes each) with idle-GPU BF16+TF32 $B{=}1$ timing. Piano corpora average the four non-constant attributes (omitting instrument), matching `shikuang/metrics.py`.*</sub>

### 2. Text-Conditioned Ensemble Generation on 200 Paired MidiCaps Prompts (Table 2, 40k Converged)

| Model | Time Sig. (CTS) ↑ | Tempo ±10 BPM (TBT) ↑ | Key (CK) ↑ | Exact Ensemble Cov. ↑ | Precision ↑ | Instrument F1 ↑ | Speed (notes/s) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text2midi (AAAI'25) | 81.0% | 32.0% | 29.5% | 19.0% | 35.0% | 43.1% | 9.3 |
| Amadeus-S ($T{=}8$) | 97.0% | 68.0% | 67.0% | 25.5% | 75.9% | 72.3% | 19.1 |
| **Text-ShiKuang ($T{=}4$)** | **99.0%** | **86.0%** | 73.5% | 65.5% | 79.7% | 81.6% | 66.1 |
| **Text-ShiKuang ($T{=}2$)** | **99.0%** | **86.0%** | **75.0%** | 64.5% | 78.7% | 80.8% | 95.8 |
| **Text-ShiKuang ($T{=}1$)** | **99.0%** | **86.0%** | 72.5% | **68.0%** | **79.9%** | **82.3%** | **132.8** |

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
  <br /><sub><b>Figure 7.</b> Extrapolation to 4,096 notes (averaging 10.6 min for 4-pass ShiKuang on SOD): quartile consonance retention (+1.5 pp for T=4 vs. −6.1 pp REMI and −7.6 pp Compound Word), Q1→Q4 drift, and matched 5-minute Chroma self-similarity matrices.</sub>
</div>

---

## Listening Evaluation

We report **47 complete blinded human submissions** alongside a full **124-trial × 3-family (372 total)** blinded evaluation across **Gemini Neon**, **GPT-6.3 Astra**, and open-weight **Qwen2.5-Omni-7B** using cyclic 5-way slot rotations (Track B, 40k `Text-ShiKuang` + `Text2midi` + `Amadeus-S`) and bidirectional order swaps (Track C):

| Track & System (Passes) | Human Listeners (N=47) | Gemini Neon (124) | GPT-6.3 Astra (124) | Qwen2.5-Omni-7B (124) |
| :--- | :---: | :---: | :---: | :---: |
| ***A. Overall Quality on SOD (1–5 MOS)*** | *94 ratings/sys* | *8/sys* | *8/sys* | *8/sys* |
| Reference Music (Real GT) | 4.074 | 3.88 | 3.38 | 4.12 |
| **ShiKuang ($T{=}1$)** | **4.032** | 3.38 | **3.25** | **4.25** |
| **ShiKuang ($T{=}4$)** | 3.947 | 3.38 | 3.00 | 3.88 |
| REMI | 3.840 | 3.12 | **3.25** | **4.25** |
| Amadeus ($T{=}5$) | — | **3.50** | 3.12 | 4.12 |
| Amadeus ($T{=}1$) | — | 2.25 | 2.62 | 3.88 |
| ***B. Caption Choices (3-Way Human / 5-Way AI)*** | *188 votes* | *60 runs* | *60 runs* | *60 runs* |
| **Text-ShiKuang ($T{=}4$, 40k)** | — | **26** | **33** | 15 |
| **Text-ShiKuang ($T{=}1$)** | **95** | 14 | 9 | 17 |
| Amadeus-S ($T{=}8$) | 72 | 18 | 18 | **20** |
| Amadeus-S ($T{=}1$) | 21 | 0 | 0 | 6 |
| Text2midi | — | 2 | 0 | 2 |
| ***C. Bottom-Up Bass Harmonization (A/B)*** | *188 votes* | *8 pairs* | *8 pairs* | *8 pairs* |
| **ShiKuang ($T{=}4$)** | **81 (59.1% dec.)** | **4** | **4** | 1 |
| Serial Inner AR | 56 | 3 | 3 | **2** |
| Listener Tie / Order Reversal | 51 ties | 1 rev. | 1 rev. | 5 rev. |

<sub>*In Track B (5-way AI evaluation on 40k `Text-ShiKuang`), `Text-ShiKuang (T=4)` attains the #1 mean Alignment and Quality across all three judge families (3-judge mean `3.61 / 3.47`, solo `74/180` wins, combined `T=1+T=4` `114/180 = 63.3%` vs. `56/180 = 31.1%` for 8-step Amadeus-S).*</sub>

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
    --slice_len 512 --max_steps 12000 --batch_size 8 --grad_accum 4 \
    --use_chord_plan --use_prev_notes --use_bar_anchor \
    --use_global_memory --use_future_chords
```

### 3. Train Text-ShiKuang on MidiCaps

```bash
torchrun --nproc_per_node=2 scripts/train_text2midi.py \
    --data_dir ./dataset/slices2d_MidiCaps \
    --out_dir ./outputs/midicaps_text_shikuang \
    --max_steps 40000 --batch_size 8 --grad_accum 2 --cfg_drop_prob 0.1
```

### 4. Controlled 5-Way Inner Decoder Comparison (Section 4.1)

```bash
python scripts/eval_paradigm_matrix.py
```

---

## Audio-LLM-as-a-Judge

The `audio_judge/` harness implements unified zero-leak prompts (`audio_judge/UNIFIED_PROMPTS.md`), cyclic permutation testing (Track B), and swapped-order consistency auditing (Track C) across open-weight and API backends:

```bash
# Open-weight local native audio judge (Qwen2.5-Omni-7B)
python audio_judge/run_judge.py \
    --backend qwen25_omni --model Qwen/Qwen2.5-Omni-7B \
    --judge-id qwen25_omni_7b --judge-name "Qwen2.5-Omni-7B" --temperature 0.0

# Native audio judge via OpenAI Chat Completions audio input
OPENAI_API_KEY=... python audio_judge/run_judge.py \
    --backend openai_audio --model gpt-6.3-astra \
    --judge-id gpt63_astra --judge-name "GPT-6.3-Astra" --workers 4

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
│   ├── representation.py       # Sparse-onset 2D slice codec & chord extraction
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
@inproceedings{li2026shikuang,
  title     = {ShiKuang: Autoregressive in Time, Parallel in Polyphony},
  author    = {Li, Zesheng and Pan, Chengchang and Qi, Honggang},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  year      = {2026}
}
```

Released under the [MIT License](LICENSE).
