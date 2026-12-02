# Efficient Object Detection in Aerial Images for Resource-Limited Satellites

**B.Tech Project (BTP) — Indian Institute of Information Technology (IIIT) Sri City**  
**Authors:** Akshay Ellendula & Cheela Anvesh  
**Dataset:** [NWPU VHR-10 on Kaggle (`larbisck/nwpu-vhr-10`)](https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10) (650 positive images, 10 aerial classes, 3,896 ground-truth boxes; 550 train / 100 test split, `seed=42`)  
**Framework:** PyTorch + TorchVision (`transforms.v2`, `MeanAveragePrecision`)

---

## Overview & Problem Statement

Onboard satellite object detection (maritime vessel tracking, disaster mapping, infrastructure monitoring) operates under tight compute, memory, latency, and storage budgets. Heavy two-stage or ResNet-101 anchor-based detectors (`50.56M` params, `784.7` GFLOPs, `3.1` T4 FPS) exceed onboard satellite budgets.

This project systematically investigates **Cross-Head Knowledge Distillation (CrossKD, CVPR 2024)**, **dataset-specific K-means anchor optimization**, **anchor-free detection (FCOS)**, **foreground-masked edge distillation (FG-CrossKD)**, and introduces a **novel anchor-free CrossKD-FCOS architecture** that surpasses even the heavier RetinaNet-R50 teacher at **3.6x fewer GFLOPs** and **3.0x faster GPU inference**.

---

## Project Progression (Sem 6 -> Sem 7 Mid -> Sem 7 Final)

1. **Phase I — Semester 6 Baseline & Three-Pair RetinaNet Study:** Evaluated three teacher-student pairs (`R101->R50`, `R50->R18`, `R50->MobileNetV3-Small`) under default MS-COCO anchors, demonstrating where vanilla Feature MSE Normal KD fails and identifying anchor mismatch / background drowning as key bottlenecks.
2. **Phase II — Semester 7 Mid-Evaluation (K-Means Anchors, Ablations & Anchor-Free Discovery):** Computed dataset-specific K-means anchors (`sizes=(45, 72, 109, 199, 287)`, `ratios=(0.9, 1.54, 2.9)`), proved anchor consistency is mandatory for CrossKD (`0.3868` vs `0.1736` mAP), evaluated `ConvNeXt-Tiny` (`0.3110` mAP), and discovered that anchor-free **FCOS-R18** (`0.4581` mAP, `190.0` GFLOPs) beats RetinaNet-R18 (`0.4180` mAP, `624.7` GFLOPs).
3. **Phase III — Semester 7 Final (Novel CrossKD-FCOS, FG-CrossKD & Satellite Benchmarking):** Built **CrossKD-FCOS** (`0.4723` mAP / `85.66%` mAP@50, beating RetinaNet-R50 at 3.6x fewer GFLOPs), built **Foreground-Masked CrossKD (FG-CrossKD)** for `8.86M`-param `MobileNetV3-Small`, and benchmarked all 7 architectures at `800x800` on T4 GPU & CPU.

---

## Newly Created Architectures (Paper Contributions)

This repository introduces two **novel knowledge distillation architectures** tailored for anchor-free and ultra-lightweight satellite aerial object detection, extending [Wang et al., CrossKD (CVPR 2024)](docs/references/Wang_CrossKD_Cross-Head_Knowledge_Distillation_for_Object_Detection_CVPR_2024_paper.pdf):

### What Is New Beyond CVPR 2024 CrossKD?

| Component | Baseline CrossKD (CVPR 2024) | **Our Novel Extension (This Work)** | Code & Notebook |
| :--- | :--- | :--- | :--- |
| **Detector Paradigm** | Anchor-based RetinaNet / GFL | **Anchor-Free FCOS (`CrossKDFCOSModule`)** | [`src/crosskd_fcos.py`](src/crosskd_fcos.py) |
| **Head Tower Interception** | `[Conv2d, ReLU]` blocks | **TorchVision `FCOSHead` `[Conv2d, GroupNorm, ReLU]` hold post-GN, pre-ReLU (`hold_idx=3`)** | [`src/crosskd_fcos.py`](src/crosskd_fcos.py) |
| **Regression Distillation** | Anchor-based delta decode + GIoU | **`F.relu(bbox_reg)` + `BoxLinearCoder` decoding + FG-masked GIoU (`w = joint^2`)** | [`src/crosskd_fcos.py`](src/crosskd_fcos.py) |
| **3rd Output Branch** | None (2 branches only) | **Novel Centerness (`bbox_ctrness`) FG-masked BCE distillation** | [`01_crosskd_fcos_r50_to_r18_novel.ipynb`](notebooks/04_sem7_crosskd_fcos_novel/01_crosskd_fcos_r50_to_r18_novel.ipynb) |
| **Edge Small-Object Fix** | Unmasked dense QFL + conf GIoU | **FG-CrossKD: Candidate QFL + FG-masked GIoU (`fg_thresh=0.15`) against P3 BG drowning** | [`src/crosskd_retinanet.py`](src/crosskd_retinanet.py) |
| **Aerial Anchor Geometry** | MS-COCO `(32..512)`, `(0.5, 1, 2)` | **K-Means over 3,896 NWPU GT boxes -> `(45, 72, 109, 199, 287)`, `(0.9, 1.54, 2.9)`** | [`src/anchors_kmeans.py`](src/anchors_kmeans.py) |

### 1. Novel CrossKD-FCOS Framework (`src/crosskd_fcos.py`)

![Overall Framework of Our Novel CrossKD-FCOS](results/figures/arch_crosskd_fcos_novel.png)
*(Vector version for publication: [`arch_crosskd_fcos_novel.svg`](results/figures/arch_crosskd_fcos_novel.svg))*

1. **GroupNorm Tower Interception (`NOVEL #1`):** TorchVision's `FCOSHead` stores towers as flat `[Conv2d, GroupNorm, ReLU]` triplets rather than RetinaNet's `[Conv2d, ReLU]` blocks. `CrossKDFCOSModule.forward_head_with_hold` intercepts after `GroupNorm` (before `ReLU` at `hold_idx=3`), applies `1x1` channel adaptation + `align_scale`, and routes student features through the frozen teacher's remaining `FCOSHead` block.
2. **Anchor-Free `BoxLinearCoder` GIoU (`NOVEL #2`):** Decodes `F.relu(bbox_reg)` `ltrb` offsets against point anchors `(8, 16, 32, 64, 128)` via `teacher.head.box_coder.decode(...)` and computes foreground-masked GIoU weighted by `tea_joint^2`, where `tea_joint = sqrt(cls_max * centerness)`.
3. **Novel 3rd-Branch Centerness Distillation (`NOVEL #3`):** Distills FCOS's `bbox_ctrness` branch via foreground-masked BCE weighted by `tea_cls_max`, lifting `CrossKD-FCOS-R18` from `0.4581` -> **`0.4723` mAP** (`85.66%` mAP@50, `+3.37` pts `mAP@75`, `0.5781` `mAR@100`).

### 2. Foreground-Masked CrossKD — FG-CrossKD (`src/crosskd_retinanet.py`)

![FG-CrossKD and K-Means Anchors for Ultra-Lightweight Edge](results/figures/arch_fg_crosskd_retinanet.png)
*(Vector version for publication: [`arch_fg_crosskd_retinanet.svg`](results/figures/arch_fg_crosskd_retinanet.svg))*

Vanilla CrossKD on `RetinaNet-MobileNetV3-Small` (`8.86M` params, `33.9 MB`) suffers from P3's ~30k empty background anchors drowning tiny objects. **`ForegroundMaskedCrossKDModule`** replaces global mean QFL and unmasked regression with **Candidate-Focused QFL (`beta=2`)** and **Foreground-Masked GIoU** (`tea_conf > 0.15`, weighted by `tea_conf^2`).

---

## Key Results

### Unified 14-Experiment Study (NWPU VHR-10, 550 Train / 100 Test, `seed=42`)

| # | Model / Variant | Role | Params | mAP | mAP@50 | mAP@75 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | **FCOS-R50** | Anchor-Free Teacher | 32.08M | **0.5318** *(0.5343)* | **89.60%** | **56.58%** |
| 2 | **RetinaNet-R101** | Anchor-Based Teacher | 50.56M | 0.4780 | 86.63% | — |
| 3 | **CrossKD-FCOS-R18 (Ours)** | **Novel CrossKD-FCOS Student** | **19.11M** | **0.4723** | **85.66%** | **49.97%** |
| 4 | RetinaNet-R50 (v3) | Teacher (K-Means Anchors) | 31.62M | 0.4625 *(0.4633)* | 84.66% | 48.10% |
| 5 | FCOS-R18 | Anchor-Free Student Base | 19.11M | 0.4581 | 84.21% | 46.60% |
| 6 | RetinaNet-R18 | Anchor-Based Student Base | 18.59M | 0.4176 *(0.4180)* | 77.44% | 41.97% |
| 7 | CrossKD RetinaNet-R18 (`a=0.25`) | RetinaNet CrossKD Student | 18.59M | 0.3868 | 73.78% | 37.44% |
| 8 | RetinaNet-ConvNeXt-Tiny (SGD) | Modern Backbone Teacher | 35.93M | 0.3108 *(0.3110)* | 61.33% | — |
| 9 | RetinaNet-MobileNetV3-S Base | Edge Student Base (No KD) | 8.86M | 0.3076 | 62.68% | 25.23% |
| 10 | CrossKD RetinaNet-MNV3-S (`a=0.25`) | Edge CrossKD Student | 8.86M | 0.3036 | 62.70% | 24.46% |
| 11 | **FG-CrossKD RetinaNet-MNV3-S (`a=0.25`)** | **Foreground-Masked CrossKD** | 8.86M | 0.3011 | 61.97% | 23.76% |
| 12 | CrossKD RetinaNet-R18 (`a=1.0`) | High-Weight CrossKD | 18.59M | 0.2900 | 54.06% | 27.13% |
| 13 | CrossKD RetinaNet-R18 (Mismatch) | Mismatched Anchors Ablation | 18.59M | 0.1736 *(0.1740)* | 35.19% | 15.21% |
| 14 | Normal KD RetinaNet-R18 (`a=0.5`) | Feature MSE Baseline | 18.59M | 0.1600 | 29.41% | 17.33% |

### Satellite Hardware Efficiency Benchmark (`800x800` Input, NVIDIA T4 & CPU)

| Architecture | Params | FP32 Size | GFLOPs | GPU ms (FPS) | CPU ms (FPS) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RetinaNet-R101 | 50.56M | 193.7 MB | 784.7 | 319.77 ms (3.1 FPS) | 4580.6 ms (0.22 FPS) | 459.5 MB |
| RetinaNet-R50 | 31.62M | 121.0 MB | 690.0 | 284.99 ms (3.5 FPS) | 4254.9 ms (0.24 FPS) | 387.1 MB |
| RetinaNet-R18 | 18.59M | 71.0 MB | 624.7 | 256.83 ms (3.9 FPS) | 3401.2 ms (0.29 FPS) | 278.8 MB |
| RetinaNet-ConvNeXt-Tiny | 35.93M | 137.1 MB | 259.6 | 142.56 ms (7.0 FPS) | 1438.9 ms (0.69 FPS) | 308.2 MB |
| FCOS-R50 | 32.08M | 122.8 MB | 251.4 | 126.12 ms (7.9 FPS) | 1859.5 ms (0.54 FPS) | 318.0 MB |
| **FCOS-R18 / CrossKD-FCOS-R18** | **19.11M** | **73.0 MB** | **190.0** | **94.05 ms (10.6 FPS)** | **1092.4 ms (0.92 FPS)** | **217.3 MB** |
| **RetinaNet-MobileNetV3-Small** | **8.86M** | **33.9 MB** | **146.0** | **68.32 ms (14.6 FPS)** | **704.9 ms (1.42 FPS)** | **94.9 MB** |

---

## Visual Comparisons & Plots

### Architecture & KD Method Comparison / Pareto Frontier
![KD Method Comparison](results/figures/kd_comparison_bar.png)
![Accuracy vs Efficiency Pareto Frontier](results/figures/pareto_efficiency.png)

### Qualitative Aerial Detection Panels (`044.jpg`, `429.jpg`, `311.jpg`, `314.jpg`)
| Dense Airplanes (`044.jpg`) | Tiny Urban Vehicles (`429.jpg`) |
| :---: | :---: |
| ![Dense Airplanes](results/figures/vis_comparison_4.png) | ![Tiny Urban Vehicles](results/figures/vis_comparison_1.png) |

| Coastal Ships & Tanks (`311.jpg`) | Dense Storage Tank Clusters (`314.jpg`) |
| :---: | :---: |
| ![Coastal Ships and Tanks](results/figures/vis_comparison_3.png) | ![Dense Storage Tanks](results/figures/vis_comparison_2.png) |

---

## Repository Structure

```text
btp-aerial-crosskd-satellite/
├── README.md
├── EXPERIMENTS_MANIFEST.md             # Full Kaggle account/kernel/version traceability matrix
├── requirements.txt
├── .gitignore
├── docs/
│   ├── reports/                        # Final Word Report, IEEE Final PDF, Sem 6 Report & Results
│   │   ├── IEEE_BTP_Final_Project_Report.pdf
│   │   ├── BTP_Final_Evaluation_Report.docx
│   │   ├── BTP_SEM6_REPORT.pdf
│   │   └── BTP_SEM6_RESULTS.pdf
│   ├── latex/                          # Complete IEEEtran LaTeX source (main.tex)
│   ├── presentations/                  # Sem 6, Sem 7 Mid-Eval, and Sem 7 Final PPTs
│   │   ├── BTP_Final_Evaluation_PPT.pptx
│   │   ├── BTP_Mid_Evaluation_PPT.pptx
│   │   └── BTP_SEM6_PPT.pptx
│   └── references/                     # Wang et al. (CVPR 2024) & Li et al. (IEEE GRSL 2022)
├── src/
│   ├── dataset.py                      # NWPU VHR-10 loader, transforms.v2, seed=42 split
│   ├── anchors_kmeans.py               # 1D K-means anchor optimization
│   ├── models.py                       # All 7 RetinaNet & FCOS model builders
│   ├── kd_utils.py                     # Shared FeatureHook, align_scale, per_pair_giou
│   ├── crosskd_retinanet.py            # CrossKD + our Foreground-Masked CrossKD (FG-CrossKD)
│   └── crosskd_fcos.py                 # OUR NOVEL CrossKD-FCOS architecture
├── notebooks/
│   ├── 00_preprocessing_and_anchors/   # K-means anchor optimization (3,896 GT boxes)
│   ├── 01_sem6_baselines_and_kd/       # Phase I: 3-pair RetinaNet baselines, Normal KD, CrossKD
│   ├── 02_sem7_teachers_and_baselines/ # Phase II/III: 7 teachers & student baselines
│   ├── 03_sem7_retinanet_kd_ablations/ # Phase II/III: Normal KD, CrossKD ablations, FG-CrossKD
│   ├── 04_sem7_crosskd_fcos_novel/     # Phase III: Novel CrossKD-FCOS (0.4723 mAP)
│   └── 05_benchmarking_and_visuals/    # T4/CPU profiling, per-class AP, qualitative panels
├── scripts/
│   └── download_dataset.py             # Kaggle API script for larbisck/nwpu-vhr-10
└── results/
    ├── CHECKPOINTS.md                  # Kaggle Model slugs & GitHub Release instructions
    ├── tables/                         # CSVs for Sem 6, Sem 7 (14 exp), Hardware, Per-Class AP
    └── figures/                        # Bar chart, Pareto frontier, 4 qualitative panels
```

---

## Reproduction Guide

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Download NWPU VHR-10 via Kaggle API ([`larbisck/nwpu-vhr-10`](https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10)):**
   - Direct Dataset Link: https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10
   ```bash
   export KAGGLE_API_TOKEN=<your_kaggle_token>
   python scripts/download_dataset.py --output-dir data/raw/nwpu-vhr-10
   ```
3. **Train / Evaluate:**
   - Run `notebooks/02_sem7_teachers_and_baselines/01_fcos_r50_teacher.ipynb` to produce `fcos_r50_best.pth` (or fetch from Kaggle kernel outputs per `results/CHECKPOINTS.md`).
   - Run `notebooks/04_sem7_crosskd_fcos_novel/01_crosskd_fcos_r50_to_r18_novel.ipynb` to reproduce our novel **CrossKD-FCOS-R18** (`0.4723` mAP / `85.66%` mAP@50).
   - Run `notebooks/05_benchmarking_and_visuals/01_hardware_benchmark_and_visuals.ipynb` for hardware profiling and visualization panels.

---

## Citation

If you use this codebase, our **CrossKD-FCOS** implementation, or our NWPU VHR-10 benchmarks, please cite:

```bibtex
@misc{ellendula2026crosskdfcos,
  title  = {Efficient Object Detection in Aerial Images for Resource-Limited Satellites via Anchor-Free CrossKD-FCOS},
  author = {Akshay Ellendula and Cheela Anvesh},
  year   = {2026},
  school = {Indian Institute of Information Technology (IIIT) Sri City}
}
```
