# Temi Surface Anomaly Detection

**End-to-end unsupervised visual floor inspection on an autonomous mobile robot—with real 1080p robotic telemetry, burst-aware anti-leakage splits, formal illumination confounding diagnostics, and deterministic audit scripts.**

[Preprint PDF](manuscript/main.pdf) · [Hugging Face Dataset (5,049 frames)](https://huggingface.co/datasets/Alex-rohega/Temi-anomaly-detection) · [Android Capture App (`temiinspector`)](https://github.com/alex-rohega/temiinspector) · [Audit & Verification](#audit-artifacts--verification)

---

## Highlights

- **Real Mobile-Robot Dataset (Public):** `5,049` native `1920×1080` RGB floor frames captured across 6 SLAM waypoints (`wp1`–`wp6`) on a **Temi Platform + Samsung Galaxy Tab A9+** with synchronized SLAM pose, ambient illuminance (`47–161 lux`), navigation state, and SHA-256 digests.
- **Anti-Leakage Protocol:** Strict `STATIC_STABILIZED` filtering and `2,000 ms` burst deduplication reduce `5,049` raw captures to `1,678` unique frames partitioned chronologically by burst with **0 shared bursts** and **0 shared SHA-256 hashes** across splits (`verify_audit.py`).
- **Deterministic Conv-AE Beats Adversarial f-AnoGAN:** Trained solely on normal `256×256` overlapping patches (`60` patches/frame) with frozen validation thresholds, **Conv-AE (`SSIM+L1`)** reaches **0.9934 AUROC / 0.9976 AUPRC / 0.9874 F1 / 0.9468 MCC** on `N = 624` held-out frames—significantly outperforming **f-AnoGAN** (`0.9780` $p_{99}$, DeLong $p = 0.0037$, exact McNemar $p = 2.10 \times 10^{-7}$; `0.9014` *izif*, $p = 4.05 \times 10^{-9}$) with **87.1% fewer false negatives** and **52.9% fewer false positives**.
- **Illumination Confounding Ruled Out:** Because normal and anomalous sessions were captured on separate days (`109` vs. `130 lux`), within-class Spearman correlations confirm brighter lighting *lowers* reconstruction error ($\rho = -0.442$ normal, $\rho = -0.207$ anomalous), and strict **1:1 nearest-neighbor lux matching ($\pm 2$ lux, $N = 246$)** collapses a lux-only baseline to chance (`0.5038` AUROC) while Conv-AE rises to **0.9997 AUROC** (`0` FN).
- **Scoped Real-Time GPU Throughput:** `44.01 ms` median (`22.72 frames/s`) per 60-patch full-HD batch on an RTX 3060 12 GB (pure GPU forward + residual kernel timing; see [Benchmark Scope](#held-out-evaluation-results-temi-dataset-seed-42)).

### Visual Highlights

![Conv-AE qualitative TP, FP, and FN gallery](manuscript/figures/fig_qualitative_convae.png)
*Qualitative localization on held-out 1080p Temi frames: (a) True Positive (`frame_0621_wp3`) isolating surface marks while suppressing overhead luminaire glare, (b) False Positive (`frame_01092_wp4`) along a diagonal grout joint, and (c) False Negative (`frame_0984_wp4`) from a tiny mark near a joint.*

![Illumination confounding diagnostics](manuscript/figures/fig_lux_diagnostics.png)
*Illumination confounding audit (`N = 624`): negative within-class lux correlations confirm brighter lighting lowers residuals rather than acting as a shortcut cue.*

---

## Overview

This repository implements an unsupervised surface anomaly detection and localization pipeline comparing a **Convolutional Autoencoder (`Conv-AE`, Level A baseline)** and **`f-AnoGAN` (Level B, Schlegl et al., 2019)** on `1920×1080` Temi robot inspection imagery, with Phase 0 validation support for **MVTec AD** (`tile`, `carpet`).

---

## Repository Structure

All pipeline source files live under [`dataset_temi/`](dataset_temi/):

| File | Description |
| :--- | :--- |
| [`config.py`](dataset_temi/config.py) | Centralized `ExperimentConfig` dataclass (dataset paths, patch grid, seeds, hyperparameters, morphological filter, and GPU benchmark settings). |
| [`models.py`](dataset_temi/models.py) | `ConvAutoencoder` (5-layer convolutional encoder/decoder, `z_dim=256`) and `FAnoGAN` (`Generator`, WGAN-GP `Discriminator` with `InstanceNorm2d`, `FastEncoder` with `z_dim=128`). |
| [`losses.py`](dataset_temi/losses.py) | Differentiable `SSIMLoss`, combined `SSIML1Loss`, WGAN-GP `compute_gradient_penalty`, and `izif_encoder_loss`. |
| [`dataset.py`](dataset_temi/dataset.py) | Optional camera undistortion (`cv2.undistort`) and ROI cropping, `256×256` overlapping patch grid extraction (`20%` overlap with 100% edge coverage), and dataset loaders for Temi and MVTec AD. |
| [`metrics.py`](dataset_temi/metrics.py) | Full-frame residual stitching, `StreamingPixelHistogram` (4096 bins for memory-efficient `tau*` calibration), 8-connected morphological filtering (`>= 25 px`), image/pixel evaluation metrics, qualitative TP/FP/FN gallery generation, and GPU latency benchmarking (50 warm-up + 200 timed iterations with `torch.cuda.synchronize`). |
| [`train_and_eval.py`](dataset_temi/train_and_eval.py) | Main CLI supporting `metadata.csv` filtering, normal-only training mode, full labeled validation/test evaluation, multi-seed comparison tables, and `--eval_checkpoint`. |
| [`merge_datasets.py`](dataset_temi/merge_datasets.py) | Merges multiple Temi capture sessions safely with sequential `frame_id` reindexing, optional SHA-256 verification/deduplication, and `nav_status` filtering. |
| [`split_dataset.py`](dataset_temi/split_dataset.py) | Burst-aware chronological dataset splitter (70/15/15 normal per `source_folder`, 0/30/70 anomalous) preventing consecutive burst leakage across splits. |
| [`requirements.txt`](dataset_temi/requirements.txt) | Python dependencies (`torch>=2.2.0`, `torchvision>=0.17.0`, `opencv-python>=4.9.0`, `numpy>=1.26.0`, `scikit-learn>=1.4.0`, `matplotlib>=3.8.0`, `tqdm>=4.66.0`, `Pillow>=10.2.0`). |

---

## Architectures & Training Setup

- **Patch Preprocessing**: Full `1920×1080` RGB frames are divided from origin `(y=0, x=0)` into `256×256` patches with a nominal `20%` overlap (`stride = 205 px`, snapping the final patch to the frame border with final steps of `4 px` in `y` and `24 px` in `x`, yielding `6×10 = 60` patches per frame) and normalized to `[-1, 1]`. Image-level anomaly scores compute the `99.0`th percentile (`p99`) on each individual `256×256` patch residual **before** stitching and take the maximum across the 60 patches (`infer_full_frame` in `metrics.py`). Separately, overlapping patch residuals are averaged into $R(u, v) = \text{mean}_{RGB}|x_{01} - \hat{x}_{01}| \in [0, 1]$ for visualization and auxiliary pixel analysis.
- **Level A — `Conv-AE` (`ConvAutoencoder`)**:
  - Architecture: `256 -> 128 -> 64 -> 32 -> 16 -> 8 -> z (256) -> 256` using nearest-neighbor `Upsample` + `3×3` convolutions to prevent checkerboard artifacts.
  - Loss & Training: `0.5 * (1 - SSIM) + 0.5 * L1`, `lr = 1e-4`, `batch_size = 32`, up to `100` epochs with early stopping (`patience = 15`).
- **Level B — `f-AnoGAN` (`FAnoGAN`)**:
  - Stage 1 (WGAN-GP): `Generator` + `Discriminator` (`InstanceNorm2d` to preserve the Lipschitz constraint), `z_dim = 128`, `n_critic = 5`, `lambda_gp = 10.0`, `100` epochs, `lr = 2e-4`.
  - Stage 2 (`FastEncoder`, *izif*): `||x - G(E(x))||_2^2 + kappa * ||f(x) - f(G(E(x)))||_2^2` with `kappa = 1.0`, `50` epochs, early stopping (`patience = 10`).
- **Post-Processing & Calibration**:
  - Pixel threshold `tau*` is calibrated strictly on `val/` (maximizing pixel F1 when pixel masks are present, or using the `99.9`th percentile of normal validation residuals otherwise).
  - Binary anomaly masks retain 8-connected components with area `>= 25 px`.

---

## Dataset Layout & Preparation

Expected directory structure under `dataset_temi/`:

```text
dataset_temi/
├── train/
│   └── normal/                  # 100% normal training frames (+ optional metadata.csv)
├── val/
│   ├── normal/                  # Normal validation frames (+ optional metadata.csv)
│   ├── anomalous/               # Anomalous validation frames (+ optional metadata.csv)
│   └── masks/                   # Optional binary ground-truth masks
└── test/
    ├── normal/                  # Held-out normal frames (+ optional metadata.csv)
    ├── anomalous/               # Held-out anomalous frames (+ optional metadata.csv)
    └── masks/                   # Optional binary ground-truth masks
```

### Burst-Aware Temi Dataset Split

Using `split_dataset.py` (`burst_window_ms = 2000`), **5,049** raw images across 6 waypoints (`wp1`–`wp6`) were partitioned chronologically without burst leakage across splits:

| Split | Raw Images | Bursts | Stabilized Deduplicated Frames |
| :--- | ---: | ---: | ---: |
| `train/normal` | 2,094 | 698 | 698 |
| `val/normal` | 450 | 150 | 150 |
| `val/anomalous` | 618 | 206 | 206 |
| `test/normal` | 447 | 149 | 149 |
| `test/anomalous` | 1,440 | 480 | 475 |

### Download Dataset (Hugging Face)

The full Temi image dataset (**5,049** frames + `metadata.csv`, ~3.8 GB) is hosted on Hugging Face so you can browse the splits online and download them directly into `dataset_temi/`:

- **Dataset Repository:** [`Alex-rohega/Temi-anomaly-detection`](https://huggingface.co/datasets/Alex-rohega/Temi-anomaly-detection)

**Option A — Hugging Face CLI (`huggingface_hub >= 1.0`):**

```bash
pip install -U huggingface_hub
hf download Alex-rohega/Temi-anomaly-detection --repo-type dataset --local-dir dataset_temi
```

**Option B — Python (`huggingface_hub`):**

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Alex-rohega/Temi-anomaly-detection",
    repo_type="dataset",
    local_dir="dataset_temi",
)
```

---

## Installation & Usage

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r dataset_temi/requirements.txt
pip install -U huggingface_hub

# Download the dataset into dataset_temi/
hf download Alex-rohega/Temi-anomaly-detection --repo-type dataset --local-dir dataset_temi
cd dataset_temi
```

### 2. Merge Capture Sessions (Optional)

```bash
python3 merge_datasets.py \
  --inputs /path/to/session_1 /path/to/session_2 \
  --output /path/to/merged_normal \
  --verify_sha256 \
  --deduplicate_sha256
```

### 3. Burst-Aware Chronological Split

```bash
python3 split_dataset.py --data_root . --burst_window_ms 2000
```

### 4. Phase 0 Verification on MVTec AD (`tile` or `carpet`)

```bash
python3 train_and_eval.py \
  --dataset_type mvtec \
  --data_root ./mvtec_ad \
  --mvtec_category tile \
  --output_dir ./outputs_mvtec_tile
```

### 5. Training & Evaluation on the Temi Dataset

Run both models (`conv_ae` and `f_anogan`) with stabilized, burst-deduplicated frames:

```bash
python3 train_and_eval.py \
  --dataset_type temi \
  --data_root . \
  --output_dir ./outputs_temi \
  --deduplicate_bursts \
  --only_stabilized
```

Train a single architecture or evaluate an existing checkpoint without retraining:

```bash
# Train only Conv-AE or only f-AnoGAN
python3 train_and_eval.py --dataset_type temi --data_root . --output_dir ./outputs_temi --only_conv_ae --deduplicate_bursts --only_stabilized
python3 train_and_eval.py --dataset_type temi --data_root . --output_dir ./outputs_temi --only_f_anogan --deduplicate_bursts --only_stabilized

# Evaluate an existing checkpoint on val/ and test/
python3 train_and_eval.py --dataset_type temi --data_root . --output_dir ./outputs_temi --eval_checkpoint ./outputs_temi/conv_ae/seed_42/best_conv_ae.pt
```

### Key CLI Flags (`train_and_eval.py`)

| Flag | Description |
| :--- | :--- |
| `--only_stabilized` | Keep only frames with `nav_status == STATIC_STABILIZED` (drops `STATIC_SETTLING` and `MOVING`). |
| `--deduplicate_bursts` | Keep one stabilized frame per waypoint burst (`2000 ms` window). |
| `--mode_filter` | Filter frames by the `mode` column in `metadata.csv` (e.g., `STATIC_SLAM_AUTO`). |
| `--min_lux` / `--max_lux` | Filter frames by ambient illuminance range (`lux`). |
| `--camera_calib_npz` | Path to `.npz` camera calibration file containing `K` and `dist_coeffs`. |
| `--roi_bbox X1 Y1 X2 Y2` | Optional region-of-interest crop coordinates on the `1920×1080` frame. |
| `--seeds` | Random seeds for multi-seed runs (default: `42 123 2024`). |
| `--max_patches_per_epoch` | Max random patches sampled per epoch (`0` uses 100% of patches; default: `10000`). |
| `--eval_checkpoint` | Path to a saved `best_*.pt` checkpoint to calibrate thresholds and evaluate without retraining. |

---

## Held-Out Evaluation Results (Temi Dataset, Seed 42)

Evaluated on **624** held-out test frames (`149` normal, `475` anomalous; `1920×1080` = `60` patches/frame) using `--deduplicate_bursts --only_stabilized`:

| Metric | `Conv-AE` | `f-AnoGAN` |
| :--- | ---: | ---: |
| **Image AUROC** | **0.9934** | 0.9780 (`izif`: 0.9014) |
| **Image AUPRC** | **0.9976** | 0.9935 (`izif`: 0.9613) |
| **Image F1-Score** (`tau_img*`) | **0.9874** | 0.9487 (`izif`: 0.9244) |
| **Image Precision** | **0.9833** | 0.9631 |
| **Image Recall** | **0.9916** | 0.9347 |
| **Image Specificity** (`tau_img*`) | **0.9463** | 0.8859 |
| **Normal Pixel FPR (`tau_px`, ≥25 px)** | **0.000475** (`146,802 / 308,966,400 px`) | 0.000501 (`154,643 / 308,966,400 px`) |
| **Pixel-Map Specificity (0 comp. ≥25 px)** | **0.0738** (`11 / 149`) | 0.0201 (`3 / 149`) |
| **GPU 60-Patch Batch Median Latency** | **44.01 ms** | 46.13 ms |
| **GPU 60-Patch Batch P95 Latency** | **44.44 ms** | 47.18 ms |
| **GPU 60-Patch Batch Throughput** | **22.72 frames/s** (`730.67 patches/s` single patch) | 21.68 frames/s (`701.87 patches/s` single patch) |

> **Notes:**
> - **GPU Benchmark Scope (`benchmark_gpu_latency`)**: Measures exclusively `model.reconstruct_and_residual()` on synthetic tensors resident in GPU VRAM (RTX 3060 12 GB; 50 warm-up + 200 timed iterations with `torch.cuda.synchronize()`). It reports `patches/s` for a single `256×256` patch and `frames/s` for a 60-patch batch, **excluding** camera capture, JPEG decoding, CPU cropping/preprocessing, CPU↔GPU transfers, residual stitching, `p99` scoring, `izif` discriminator passes, morphological filtering, and decision logic.
> - **Session & Protocol Scope**: Normal sessions (`FirstSession`, `FirstSession2`) were captured on Nov 25, 2026 and the anomalous session (`anomalous`, single mounting setup) on Nov 27, 2026 (test median illuminance `109` vs. `130` lux). Burst splitting (`2000 ms`) and SHA-256 checks verify zero shared bursts or exact hashes across splits, but do not isolate session/illuminance/mounting effects.
> - **Pixel-Level Ground Truth**: No manual pixel masks were provided (`has_pixel_masks = false`); therefore Pixel AUROC, Pixel AUPRC, Pixel F1, and Pixel IoU are `N/A`.

---

## Audit Artifacts & Verification

Self-contained audit records and verification scripts live under [`audit_artifacts/`](audit_artifacts/):

| Artifact | Description |
| :--- | :--- |
| [`audit_artifacts/split_manifest.json`](audit_artifacts/split_manifest.json) | Complete chronological burst-level split manifest (`5,049` raw captures → `1,678` stabilized deduplicated frames; zero shared SHA-256 hashes across splits). |
| [`audit_artifacts/frame_registry.csv`](audit_artifacts/frame_registry.csv) | Frame-level traceability registry linking all `1,678` valid frames (`split`, `label`, `session`, `capture_date`, `mounting_id`, `waypoint`, `filename`, `lux`, `sha256`). |
| [`audit_artifacts/predictions_test_seed42.csv`](audit_artifacts/predictions_test_seed42.csv) | Per-frame held-out test predictions (`N = 624`, seed `42`) with labels, `p99` and `izif` scores, frozen validation thresholds (`tau_img*`, `tau_izif*`, `tau_px`), and filtered mask pixel counts. |
| [`audit_artifacts/comparison_summary.json`](audit_artifacts/comparison_summary.json) | Full JSON benchmark and evaluation summary generated by `train_and_eval.py`. |
| [`audit_artifacts/verify_audit.py`](audit_artifacts/verify_audit.py) | Verification script reproducing dataset counts, session-class-partition cross-tabs, 60-patch grid coordinates, stratified metrics, and Table 3 results. |
| [`audit_artifacts/statistical_diagnostics.py`](audit_artifacts/statistical_diagnostics.py) | Statistical significance and illumination confounding suite: 10,000-resample stratified bootstrap 95% CIs, two-sided DeLong tests, exact McNemar tests, MCC, within-class lux Spearman correlations, and 1-to-1 nearest-neighbor lux matching ($\pm 2$ / $\pm 5$ lux). |
| [`audit_artifacts/statistical_diagnostics.json`](audit_artifacts/statistical_diagnostics.json) | Deterministic JSON output of `statistical_diagnostics.py` backing the manuscript tables and figures. |

Run the verification and statistical diagnostic scripts from the repository root:

```bash
python3 audit_artifacts/verify_audit.py
python3 audit_artifacts/statistical_diagnostics.py
# Or, when the dataset & checkpoints are downloaded locally, also verify the gallery frame_0621_wp3 score:
python3 audit_artifacts/verify_audit.py --check_gallery
```

---

## Preprint Manuscript

The full technical preprint—built from [`manuscript/main.tex`](manuscript/main.tex), [`manuscript/sections/`](manuscript/sections/), [`manuscript/references.bib`](manuscript/references.bib), and vector figures in [`manuscript/figures/`](manuscript/figures/)—is available directly in this repository:

- **Preprint PDF:** [`manuscript/main.pdf`](manuscript/main.pdf) (25 pp.)

To rebuild the PDF from [`manuscript/`](manuscript/):

```bash
cd manuscript
make            # compiles main.tex -> main.pdf
make clean      # removes LaTeX auxiliary files while keeping main.pdf
```

---

## Citation

If you use this codebase, audit protocol, or dataset in your work, please cite:

```bibtex
@misc{hernandez2026temi_ad,
  title  = {Unsupervised Visual Surface Anomaly Detection for Autonomous Mobile Floor Inspection: Patch-Level Reconstruction, Illumination Confounding Diagnostics, and Real-Time GPU Evaluation},
  author = {Hern{\'a}ndez Garc{\'i}a, Alex Roberto and Orellana, Gadi},
  year   = {2026},
  url    = {https://github.com/alex-rohega/temi_anomaly_detection}
}
```

