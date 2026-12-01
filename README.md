<div align="center">
<br>
<h3>Multi-Branch AI-Generated Image Detection with Residual Correction & Text Evidence Fusion</h3>

<div class="is-size-6 publication-authors">
  <p class="footnote">
    Combining <b>Semantic (S)</b>, <b>Forensic (F)</b>, and <b>Provenance (P)</b> Evidence
  </p>
</div>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Transformers-HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Transformers">
</p>
</div>

## 🔥 News

- 🎉 Released modular Python package (`src/`) and standalone training/evaluation scripts (`scripts/baselines/`, `scripts/tef/`) refactored from the research notebooks.
- 🔥 Added **Multi-Head Residual Correction (RC)** + 10-seed × 7-config ablation pipeline (`rc_baseline.py`, `rc_ablation.py`).
- 🔥 Added **Text Evidence Fusion (TEF)** experiments (`jtp`, `scca`, `scsa`, `rcca`, `rccg`, `rcsa`) powered by frozen `ModernBERT-base`.

## 🔍 Provenance Scenarios & Evaluation Benchmarks

Real-world authenticity verification rarely receives complete metadata or clean forensic cues. To systematically evaluate robustness under partial or missing provenance, this project evaluates models under **Controlled Scenarios (`P0`–`P4`)** and **Raw Metadata (`raw`)**, alongside zero-shot evaluation on **Chameleon**:

- **`P0` (No Provenance)**: Neither metadata nor C2PA manifest is available.
- **`P1` (EXIF/XMP/DNG Only)**: Standard capture/software tags without C2PA.
- **`P2` (Root C2PA)**: Active C2PA manifest with origin assertion (`digitalCapture` / `trainedAlgorithmicMedia`).
- **`P3` (Linked Parent C2PA)**: Edited asset with resolved parent origin manifest.
- **`P4` (Unresolved Parent C2PA)**: Edited asset whose parent origin manifest is missing.

Images span **6 AI generators** (`sd35_image`, `sd3_image`, `sd21_image`, `sdxl_image`, `dalle_image`, `midjourney_image`) paired with real images (`coco_image`), and three metadata masking profiles (`minimal`, `standard`, `leaky`).

## 👀 Method

We investigate how **Semantic (`S`)**, **Forensic (`F`)**, and **Provenance (`P`)** signals complement one another across four model families:

1. **Single-Branch Baselines (`F`, `S`, `P`)**:
   - **F (`f_baseline.py`)**: Zero-shot [SPAI](https://github.com/mever-team/spai) forensic embeddings (1,097-dim: ViT embedding + logit) and spectral-reconstruction statistics (`SRS`).
   - **S (`s_baseline.py`)**: `microsoft/deberta-v3-xsmall` classifier trained on VLM-generated semantic inspection reports.
   - **P (`p_baseline.py`)**: `microsoft/deberta-v3-xsmall` encoder over serialized `[PROVENANCE]` JSON blocks.
2. **MLP Late Fusion (`FP`, `SF`, `SP`, `SFP`)**:
   - Projects each available branch to 128 dims with `LayerNorm + Linear + GELU`, masks unavailable branches (`s`, `p`), and classifies via a 2-layer MLP head (`src/mlp_fusion.py`).
3. **Multi-Head Residual Correction (`RC` & `RC Ablation`)**:
   - Freezes the trained `SFP` base model and adds orthogonal-initialized multi-head cross-attention `CorrectionChannel` modules (`S` and `P` token memories with optional null-token gating) to refine the frozen `SFP` hidden state (`src/rc_common.py`).
4. **Text Evidence Fusion (`TEF`)**:
   - Unifies all branches into structured text (`[SEMANTIC]`, `[FORENSIC]`, `[PROVENANCE]`) encoded by frozen `answerdotai/ModernBERT-base`:
     - **JTP**: Joint text encoding + learned `TokenPooler`.
     - **SCCA / SCSA**: Separate coalition encoding across 7 subsets (`S, F, P, SF, SP, FP, SFP`) followed by cross-attention (`DECBlock`) or self-attention (`CoalitionSelfAttentionHead`).
     - **RCCA / RCCG / RCSA**: Routing-table masked ModernBERT attention over branch tokens and learnable coalition/grouped pool tokens (`RoutedCoalitionHead` / `CoalitionSelfAttentionHead`).

### Project Structure

```
detect_ai_image/
├── src/                         # Shared Python modules
│   ├── common.py                # Path resolution, seeding, atomic I/O & hashing
│   ├── metrics.py               # Classification metrics, validation threshold & breakdowns
│   ├── provenance.py            # EXIF/XMP/DNG/C2PA normalization & balanced epoch builder
│   ├── spai_utils.py            # SPAI loading, DNG/RGB decoding & SRS extraction
│   ├── mlp_fusion.py            # Shared MLPFusion training/eval for SF, SP, SFP
│   ├── rc_common.py             # Multi-Head Residual Correction & ablation runner
│   └── tef_common.py            # ModernBERT encoders, routing tables & TEF training loop
├── scripts/
│   ├── baselines/               # Single-branch, MLP fusion, RC, and Chameleon scripts
│   └── tef/                     # TEF experiment scripts (JTP, SCCA, SCSA, RCCA, RCCG, RCSA)
├── notebooks/                   # Original Jupyter notebooks (including Colab data prep)
├── datasets/                    # Local datasets & cached features (ignored by git)
├── weight/                      # Saved model checkpoints (ignored by git)
└── experiments/                 # Evaluation metrics, predictions & summaries (ignored by git)
```

## Requirements

Tested in the following environment (other recent versions should also be compatible):

- CUDA 11.8+ (required for ModernBERT TEF experiments; recommended for SPAI/DeBERTa)
- Python 3.10+
- PyTorch 2.0+

## Setup

First, clone the repository locally:

```bash
git clone <https://github.com/TranTheHung2312332/evidences-fusion-for-ai-img-detection>
cd detect_ai_image
```

Create an environment and install PyTorch with CUDA support, then install the required packages:

```bash
pip install -r requirements.txt
```

Optionally override default directory locations via environment variables (defaults point inside the repo root):

```bash
export DETECT_AI_ROOT=/path/to/detect_ai_image
export DETECT_AI_DATA_DIR=/path/to/datasets
export DETECT_AI_WEIGHT_DIR=/path/to/weight
export DETECT_AI_EXPERIMENTS_DIR=/path/to/experiments
```

## Get Started

### Training

Because downstream fusion, Residual Correction, and TEF models depend on upstream branch checkpoints and cached features, train in the following order:

1. **Forensic Features (`F`, zero-shot SPAI)**:

   ```bash
   python scripts/baselines/f_baseline.py --split validation --download-weights
   python scripts/baselines/f_baseline.py --split test
   ```

   _(Training chunked `F` features `datasets/features/f/train/` are generated via [notebooks/preparation/f_train.ipynb](notebooks/preparation/f_train.ipynb))._

2. **Single-Branch Text Encoders (`S` & `P`)**:

   ```bash
   python scripts/baselines/s_baseline.py --mode train
   python scripts/baselines/p_baseline.py --mode train
   ```

3. **Pairwise & Full MLP Late Fusion (`FP`, `SF`, `SP`, `SFP`)**:

   ```bash
   python scripts/baselines/fp_baseline.py --mode train
   python scripts/baselines/sf_baseline.py --mode train
   python scripts/baselines/sp_baseline.py --mode train
   python scripts/baselines/sfp_baseline.py --mode train
   ```

4. **Text Evidence Fusion (`TEF`)**:
   ```bash
   python scripts/tef/jtp_baseline.py --mode train
   python scripts/tef/scca_baseline.py --mode train
   python scripts/tef/scsa_baseline.py --mode train   # Requires weight/scca.pt
   python scripts/tef/rcca_baseline.py --mode train
   python scripts/tef/rccg_baseline.py --mode train
   python scripts/tef/rcsa_baseline.py --mode train   # Requires weight/rcca.pt
   ```

> **Resume support:** Scripts automatically resume from saved checkpoints (pass `--resume` for `s`/`p`/`fp`/`sf`/`sp`/`sfp`/`rcsa`, or `--no-resume` to restart for `rc`/`rc_ablation`/`jtp`/`scca`/`scsa`/`rcca`/`rccg`).

### Inference

#### Evaluate Saved Checkpoints

All baseline and TEF scripts support `--mode eval` to evaluate trained weights in `weight/` and write metrics/predictions to `experiments/`:

```bash
# Single-branch & MLP fusion baselines
python scripts/baselines/s_baseline.py --mode eval
python scripts/baselines/p_baseline.py --mode eval
python scripts/baselines/fp_baseline.py --mode eval
python scripts/baselines/sf_baseline.py --mode eval
python scripts/baselines/sp_baseline.py --mode eval
python scripts/baselines/sfp_baseline.py --mode eval

# Residual Correction (eval generates metrics.csv; summary aggregates existing metrics.csv)
python scripts/baselines/rc_baseline.py --mode eval
python scripts/baselines/rc_baseline.py --mode summary
python scripts/baselines/rc_ablation.py --mode eval
python scripts/baselines/rc_ablation.py --mode summary

# TEF models
python scripts/tef/jtp_baseline.py --mode eval
python scripts/tef/scca_baseline.py --mode eval
python scripts/tef/scsa_baseline.py --mode eval
python scripts/tef/rcca_baseline.py --mode eval
python scripts/tef/rccg_baseline.py --mode eval
python scripts/tef/rcsa_baseline.py --mode eval
```

#### Single-Image Inference (`FP`)

```bash
# Single-image inference with F+P fusion
python scripts/baselines/fp_baseline.py --mode eval --image /path/to/image.jpg

Each evaluation writes `{split}_metrics.json`, `{split}_predictions.csv`, `{split}_per_generator.csv`, and `{split}_per_real_source.csv` (plus `{split}_raw_*` for raw metadata) under `experiments/<baseline>/`.

### Training Set

- Balanced `10,017` real/AI image pairs per epoch across 6 generators (`sd35_image`, `sd3_image`, `sd21_image`, `sdxl_image`, `dalle_image`, `midjourney_image`) sourced from [`NasrinImp/COCO_AI`](https://huggingface.co/datasets/NasrinImp/COCO_AI) (revision `f30468bcfcfbfe5a38795218908eddd7c747d40e`).
- Controlled provenance (`P0`–`P4` with ratios `0.6 / 0.2 / 0.1 / 0.06 / 0.04`) and masking (`minimal / standard / leaky` with ratios `0.7 / 0.25 / 0.05`) are generated deterministically by `src/provenance.py`.

### Validation, Test & Preparation Notebooks

Place prepared data under `datasets/` with the following layout (see `notebooks/preparation/` for the original Colab data preparation pipelines):

```

datasets/
├── raw/
│ ├── metadata/{validation.csv, test.csv}
└── features/
├── f/{train/chunks/\*.npz, validation/features.npz, test/features.npz}
├── s/{train, validation, test}/reports.jsonl
└── p/{validation.jsonl, test.jsonl}

````

## Acknowledgement

This repository builds upon [SPAI](https://github.com/mever-team/spai), [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-xsmall), [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base), [`NasrinImp/COCO_AI`](https://huggingface.co/datasets/NasrinImp/COCO_AI), and the [Chameleon](https://github.com/shilinyan99/AIDE) benchmark. Thanks to the authors for releasing their code, models, and datasets.

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@misc{detect_ai_image,
  title={Multi-Branch AI-Generated Image Detection with Residual Correction and Text Evidence Fusion},
  year={2026},
  howpublished={\url{<your-repo-url>}}
}
````
