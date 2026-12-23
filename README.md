# Multi-Branch AI-Generated Image Detection

This project classifies an image as a photograph or an AI-generated image using three kinds of evidence. **Semantic (S)** reports describe visible details, **forensic (F)** features capture pixel-level traces, and **provenance (P)** records describe the file's origin and edit history.

The main question is how much each source helps when metadata is incomplete. On the original test set, **Residual Correction (RC)** improved accuracy over the three-branch SFP model by **2.28 percentage points** with raw metadata and **3.52 points** with controlled provenance.

[Results](#test-results) · [Architecture](#how-the-models-work) · [Setup](#setup) · [Web demo](#web-demo) · [Evaluation](#evaluate-saved-checkpoints) · [Training](#train-from-prepared-inputs) · [Limitations](#reproducibility-limits)

## Test results

These are the original notebook results from Chapter 4 of the thesis (Tables 4.8, 4.11, 4.16 and 4.21). The converted Python pipelines have yet to be benchmarked end to end.

Both evaluation settings use the same 2,500 test images. **Raw** reads metadata from the original files. **Controlled** assigns each image a provenance scenario from P0 to P4. S, F and SF ignore provenance, so their scores are identical in both settings.

| Model | Raw accuracy | Controlled accuracy | Raw ROC-AUC | Controlled ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| S | 83.40% | 83.40% | 0.9202 | 0.9202 |
| F | 76.56% | 76.56% | 0.8292 | 0.8292 |
| P | 66.36% | 61.12% | 0.9058 | 0.6908 |
| SF | 86.76% | 86.76% | 0.9538 | 0.9538 |
| SP | 84.16% | 86.24% | 0.9251 | 0.9366 |
| FP | 82.44% | 80.00% | 0.9157 | 0.8822 |
| SFP | 90.32% | 89.16% | 0.9732 | 0.9685 |
| JTP | 87.60% | 87.08% | 0.9495 | 0.9467 |
| SCCA | 88.68% | 88.76% | 0.9525 | 0.9519 |
| RCCA | 88.32% | 89.00% | 0.9521 | 0.9539 |
| **RC** | **92.60%** | **92.68%** | **0.9819** | **0.9796** |

Accuracy uses a fixed threshold of 0.5. P assigns 0.5 to missing evidence and predicts AI only above 0.5. Other models predict AI at or above 0.5. ROC-AUC uses continuous scores.

The RC row uses seed 42. Across ten seeds (42–51), full RC averaged **92.79% ± 0.37** raw and **92.81% ± 0.26** controlled accuracy at the same threshold. Removing the semantic correction channel caused the largest mean drop, 2.72 and 3.73 points respectively (Table 4.24).

## How the models work

| Branch | Input | Representation |
| --- | --- | --- |
| Semantic (S) | A Gemma 4 report describing the scene, suspicious details and limits of visibility | Frozen [DeBERTa-v3-xsmall](https://huggingface.co/microsoft/deberta-v3-xsmall) with a trained pooler and classifier |
| Forensic (F) | RGB patches from the image | Frozen [SPAI](https://github.com/mever-team/spai) produces a zero-shot score, an embedding and spectral reconstruction statistics (SRS) |
| Provenance (P) | Selected EXIF, XMP, DNG and C2PA fields serialized as text | A separate DeBERTa-v3-xsmall encoder fine-tuned on available provenance |

### Late fusion and residual correction

**SF, SP, FP and SFP** use the branches named by their letters. Each branch projects its features to 128 dimensions. F uses the SPAI embedding plus its logit (1,097 values in total). The model zeros out missing S or P projections and appends availability flags before an MLP predicts the AI score.

**Multi-Head Residual Correction (RC)** freezes the trained SFP model. Its hidden state queries the original semantic and provenance tokens through two four-head attention channels. A null token lets a channel give little weight to the input. Each channel produces a correction vector. The frozen classifier then scores the updated state `h_SFP + ΔS + ΔP`.

### Text evidence fusion (TEF)

TEF converts the SPAI logit, probability and six SRS values to text and combines them with the report and provenance. All three variants use a frozen [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base). They consume the evidence directly and train independently of the S, P and SFP checkpoints.

| Script | Method | How evidence is combined |
| --- | --- | --- |
| [JTP](scripts/tef/jtp_baseline.py) | Joint Text Attention Pooling | Encode the available evidence together, then learn attention weights over tokens to form one vector. |
| [SCCA](scripts/tef/scca_baseline.py) | Separate Coalition Cross-Attention | Encode each available subset separately. Train a pooler, freeze it, then train a cross-attention classifier over the pooled vectors. |
| [RCCA](scripts/tef/rcca_baseline.py) | Routed Coalition Cross-Attention | Use an attention mask to route evidence to seven learned pooling tokens in one encoder pass, then combine them with cross-attention. |

A coalition is one of the seven nonempty subsets of the three branches (`S`, `F`, `P`, `SF`, `SP`, `FP`, `SFP`). TEF changes both the representation and the fusion method, so comparing it with SFP measures the whole system.

## Data and evaluation protocol

- **Training** uses 10,017 [COCO_AI](https://huggingface.co/datasets/NasrinImp/COCO_AI) records. Each contains a COCO photograph and six generated alternatives. The balanced sampler pairs each photograph with one generated image per epoch, rotating across generators.
- **Validation and test** each contain 1,250 photographs (500 MIT-Adobe FiveK, 400 Forchheim Image Database, 350 Unsplash Lite) and 1,250 generated images from AIGenImages2026 and T2I-CoReBench. Each split covers ten generators with 125 images each. Validation and test use disjoint generator sets.
- **Controlled provenance** ranges from missing evidence to a traceable origin. Three masking profiles (`minimal`, `standard`, `leaky`) vary how much metadata is exposed.

| Scenario | Evidence available | Images per evaluation split |
| --- | --- | ---: |
| P0 | No provenance | 1,500 |
| P1 | Conventional metadata without C2PA | 500 |
| P2 | C2PA manifest with a direct origin assertion | 260 |
| P3 | Edited image with a traceable parent manifest | 140 |
| P4 | Edited image with an unresolved parent manifest | 100 |

## Setup

Use a clean Python 3.11 environment with Git and a PyTorch build suitable for your GPU. Run commands from the repository root. A CUDA GPU is recommended, especially for the long ModernBERT sequences.

```bash
git clone https://github.com/TranTheHung2312332/evidences-fusion-for-ai-img-detection.git
cd evidences-fusion-for-ai-img-detection
python -m pip install -r requirements.txt sentencepiece protobuf accelerate
```

Datasets, semantic reports, feature caches and trained checkpoints must be supplied separately. The trained checkpoints are stored in [Google Drive — `MyDrive/GProject/weights`](https://drive.google.com/drive/folders/10LYKJKyyr7n67SKo56iT1xlULboQnCly); download the files required by your model and preserve their names under the local `weight/` directory. Google Drive access permissions still apply. The scripts can build the image splits, provenance and forensic features. Batch generation of the original evaluation reports is not included; the web demo below supports live semantic reports through Cloudflare Workers AI.

### Input files

Paths below are relative to `datasets/`. For evaluation, replace `<split>` with both `validation` and `test`. Only prepare the branches used by your model.

| Input | Path | Contents |
| --- | --- | --- |
| Split metadata | `raw/metadata/<split>.csv` | Image names, labels (0 = real, 1 = AI), sources and generators |
| S | `features/s/<split>/reports.jsonl` | One report per image, keyed by `image_name` |
| F | `features/f/<split>/features.npz` | SPAI features and logits. TEF also needs `srs_summary`. |
| P | `features/p/<split>.jsonl` | Controlled and natural provenance for the same images |
| S training | `features/s/train/reports.jsonl` | Reports keyed by `pair_id` and `image_column` |
| F training | `features/f/train/` | `manifest.json` and `chunks/*.npz` |

Keep each semantic `manifest.json` beside its reports. S training reads the train and validation manifests. P training generates controlled provenance per epoch.

By default, checkpoints live in `weight/` and reports in `experiments/`. To reuse an existing project, set `DETECT_AI_ROOT` or point `DETECT_AI_DATA_DIR`, `DETECT_AI_WEIGHT_DIR` and `DETECT_AI_EXPERIMENTS_DIR` at the corresponding directories.

## Web demo

The `web-demo` branch contains a standalone browser interface for RC inference on new images, using the S, F and P branches. The semantic report is generated in English using Gemma 4 26B A4B or Qwen 3.8 27B, supports streaming/thinking, and can be translated into Vietnamese for display without changing the classification input.

1. Use Python 3.11 and a PyTorch build suitable for your GPU. Clone this branch (`git clone --branch web-demo --single-branch https://github.com/TranTheHung2312332/evidences-fusion-for-ai-img-detection.git`) or use your existing `web-demo` checkout.
2. Install the demo dependencies from the repository root:

```bash
python -m pip install -r requirements.txt -r web_demo/requirements.txt sentencepiece "protobuf>=7.36.1,<8" accelerate
python -m pip install --no-deps git+https://github.com/openai/CLIP.git
python -m pip check
```

3. Download `s.pt`, `p.pt`, `spai.pth` and `rc/rc.pt` from the [checkpoint folder](https://drive.google.com/drive/folders/10LYKJKyyr7n67SKo56iT1xlULboQnCly) into `weight/`. Run `python web_demo/setup_spai.py` to set up the SPAI source and Hugging Face cache.
4. Deploy [`web_demo/worker.js`](web_demo/worker.js) to your Cloudflare account with a Workers AI binding named `AI`. Set `WORKER_URL` to the deployed URL, and `API_KEY` in the environment if you configure that secret on the Worker.
5. Run `python web_demo/app.py` and open http://127.0.0.1:8000.

See [the detailed web demo setup guide](web_demo/README.md) for Windows commands, the weight directory layout, Worker configuration, and seed/temperature settings. A dataset is not required for live inference on uploaded images.

## Evaluate saved checkpoints

For **RC**, supply the four checkpoints in the RC row below and the S, F and P inputs for validation and test. This path needs no training cache.

```bash
python scripts/baselines/rc_baseline.py --mode eval
```

Open `experiments/rc_eval/summary/test_metrics_by_seed.csv`. To compare accuracy with the table above, select `metric=accuracy` and `threshold_rule=fixed_0_5`, then multiply the value by 100. The `validation` rule uses a separate threshold for each provenance mode.

For other trained models, replace `--mode train` with `--mode eval` in the commands below.

| Model | Files under `weight/` | Additional notes |
| --- | --- | --- |
| S or P | `s.pt` or `p.pt` | Use the matching branch inputs. |
| SF | `sf.pt`, `s.pt` | Reads `features/f/train/manifest.json` even in evaluation. |
| SP | `sp.pt`, `s.pt`, `p.pt` | No forensic cache needed. |
| FP | `fp.pt` | Also supply `p.pt` if the P encoder is absent from the checkpoint. |
| SFP | `sfp.pt`, `s.pt`, `p.pt` | Reads the same F manifest as SF. |
| RC | `rc/rc.pt`, `sfp.pt`, `s.pt`, `p.pt` | The base and correction checkpoints must match. |
| JTP, SCCA or RCCA | `jtp.pt`, `scca.pt` or `rcca.pt` | SCCA requires the fusion stage to be complete. |

Evaluation writes to `experiments/<model>_eval/`, separate from training outputs. SCCA puts its final reports in `scca_eval/fusion/`. For models that use provenance, `test_predictions.csv` contains controlled predictions and `test_raw_predictions.csv` contains raw predictions.

For a single image, FP runs SPAI and **marks provenance as unavailable**. This example needs the SPAI dependencies below and `spai.pth` if the FP checkpoint omits the forensic weights.

```bash
python scripts/baselines/fp_baseline.py --mode infer --image path/to/image.jpg
```

## Train from prepared inputs

### 1. Build missing inputs

Skip any step whose outputs you already have. To rebuild the validation and test images and provenance, install ExifTool on your system and make sure `exiftool` is on your PATH. The dataset builder downloads large archives and may require `HF_TOKEN` for access.

```bash
python -m pip install datasets requests c2pa-python
python scripts/build_dataset.py all --output-dir datasets/raw
python scripts/provenance_augmentation.py --dataset-root datasets/raw --model-data-dir datasets
```

For SPAI extraction, install the additional packages used by the forensic notebooks. The F script reads images from `datasets/raw/<split>/` or `datasets/raw/<split>.zip`. It downloads COCO_AI separately for training.

```bash
python -m pip install pyarrow timm==0.9.16 yacs ftfy regex seaborn scipy einops
python -m pip install --no-deps git+https://github.com/openai/CLIP.git
python scripts/baselines/f_baseline.py --split validation --download-weights
python scripts/baselines/f_baseline.py --split test
python scripts/baselines/f_baseline.py --split train
```

F uses a frozen model. Validation and test write zero-shot metrics to `experiments/spai_zero_shot/<split>/`. The train command builds the feature cache and can regenerate chunks missing SRS for TEF.

### 2. Train the branches and fusion models

For the shortest path to RC, train S and P, then SFP, then RC. The pairwise models are independent comparisons.

```bash
python scripts/baselines/s_baseline.py --mode train
python scripts/baselines/p_baseline.py --mode train
python scripts/baselines/sfp_baseline.py --mode train
python scripts/baselines/rc_baseline.py --mode train
```

```bash
python scripts/baselines/sf_baseline.py --mode train
python scripts/baselines/sp_baseline.py --mode train
python scripts/baselines/fp_baseline.py --mode train
```

FP training reads both `weight/p.pt` and `experiments/p/run_config.json`. Keep both files in their original directories.

### 3. Run independent comparisons

Run any TEF model once the S reports, F features with SRS and evaluation provenance are available.

```bash
python scripts/tef/jtp_baseline.py --mode train
python scripts/tef/scca_baseline.py --mode train
python scripts/tef/rcca_baseline.py --mode train
```

The optional RC ablation runs seven configurations across ten seeds (70 runs). It reuses the frozen SFP model.

```bash
python scripts/baselines/rc_ablation.py --mode train
python scripts/baselines/rc_ablation.py --mode summary
```

RC and its ablation support `--mode summary` to aggregate existing training reports. Evaluation generates its own summary under the corresponding `_eval` directory.

S, P and the four MLP models resume training with `--resume`. RC, its ablation and TEF resume by default. Use `--no-resume` to start those runs again.

## Reproducibility limits

- **Hardware and software.** The original experiments ran on Google Colab. The S, F and SF notebooks record an NVIDIA T4. The RC and TEF notebooks record GPU runtimes without a specific model. Mixed precision, GPU kernels and batch sizes can change scores near the decision threshold.
- **Library versions.** The RC and TEF notebooks installed `transformers==4.48.3` and `tokenizers==0.21.4`. The Python project declares `transformers>=4.57` in [requirements.txt](requirements.txt). TEF calls internal ModernBERT functions, so check compatibility before a long run. The requirements file does not lock the original environment.
- **Semantic reports.** The original evaluation reports used `gemma-4-26b-a4b-it` through the Gemini API. Service updates and request batching can change the generated text even at temperature zero. Reuse the original JSONL files and verify their manifest hashes for a direct comparison.
- **Data and caches.** Keep the image split, provenance assignments, feature caches and checkpoints from the same experiment. When changing inputs or encoders, use fresh cache and output directories. For SCCA training, use a fresh `features/scca/` directory when the pooler changes.

## Code layout

- [scripts/baselines/](scripts/baselines/) contains the single-branch, late fusion and RC commands. [scripts/tef/](scripts/tef/) contains the three text fusion commands.
- [src/](src/) holds shared data loading, feature extraction, metrics and experiment logic. [fusion.py](src/models/fusion.py) defines the SFP model used by both [late fusion](src/mlp_fusion.py) and [residual correction](src/rc_common.py).
- [build_dataset.py](scripts/build_dataset.py) and [provenance_augmentation.py](scripts/provenance_augmentation.py) prepare the evaluation data.

## Citation

```bibtex
@misc{detect_ai_image,
  title = {Multi-Branch AI-Generated Image Detection with Residual Correction and Text Evidence Fusion},
  year = {2026},
  url = {https://github.com/TranTheHung2312332/evidences-fusion-for-ai-img-detection}
}
```