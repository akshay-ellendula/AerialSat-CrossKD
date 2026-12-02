# Experiments Traceability Manifest

Complete provenance mapping every experiment reported in our BTP evaluations (**NWPU VHR-10**, 650 positive images, 550 train / 100 test split, `seed=42`) to its verified repository notebook, reusable `src/` module, and exact Kaggle account/kernel/version.

---

## 1. Preprocessing & Anchor Optimization

| Task | Repository Notebook | Reusable Module | Kaggle Source (Account / Kernel / Version) | Verified Output |
| :--- | :--- | :--- | :--- | :--- |
| K-Means Anchor Optimization | `notebooks/00_preprocessing_and_anchors/01_kmeans_anchor_optimization.ipynb` | `src/anchors_kmeans.py` | `anveshcheela/convnext` (`v1`, cell 0) | `sizes=(45, 72, 109, 199, 287)`, `aspect_ratios=(0.9, 1.54, 2.9)` across 3,896 GT boxes |

---

## 2. Phase I — Semester 6 Baseline & Three-Pair RetinaNet Study

All Phase I runs use default MS-COCO anchors `sizes=(32, 64, 128, 256, 512)` and `aspect_ratios=(0.5, 1.0, 2.0)`.

| Pair & Role | Repository Notebook | Kaggle Source (Account / Kernel / Version) | Logged mAP | Logged mAP@50 | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Pair 1: Teacher (`R101`) | `notebooks/01_sem6_baselines_and_kd/01_pair1_retinanet_r101_teacher.ipynb` | `ellendulaakshay/teacher` (`v2`) | 0.4698 | 0.8427 | Matches reported 0.470 / 0.843 |
| Pair 1: Student Base (`R50`) | `notebooks/01_sem6_baselines_and_kd/02_pair1_retinanet_r50_base.ipynb` | `akshayellendula/teacher-50` (`v8`) | 0.4655 | 0.8458 | Matches reported 0.466 / 0.846 |
| Pair 1: Normal KD (`R101->R50`) | `notebooks/01_sem6_baselines_and_kd/03_pair1_normal_kd_r101_to_r50.ipynb` | `ellendulaakshay/noraml-kd` (`v1`) | 0.4064 | 0.7628 | Matches reported 0.406 |
| Pair 2: Student Base (`R18`) | `notebooks/01_sem6_baselines_and_kd/04_pair2_retinanet_r18_base.ipynb` | `ellendulaakshay/resnet-18` (`v1`) | 0.3784 | 0.7089 | Matches reported 0.378 / 0.709 |
| Pair 2: Normal KD (`R50->R18`) | `notebooks/01_sem6_baselines_and_kd/05_pair2_normal_kd_r50_to_r18.ipynb` | `akshayellendula/normal-kd50-18` (`v4`) | 0.3356 | 0.6357 | Matches reported 0.336 |
| Pair 2: CrossKD (`R50->R18`) | `notebooks/01_sem6_baselines_and_kd/06_pair2_crosskd_r50_to_r18.ipynb` | `akshayellendula/crosskd-50-18` (`v4`) | 0.2407 | 0.4212 | Matches reported 0.241 |
| Pair 3: Student Base (`MNV3-S`) | `notebooks/01_sem6_baselines_and_kd/07_pair3_mobilenetv3_base.ipynb` | `akshayellendula/student-mnv3` (`v8`) | 0.3205 | 0.6856 | Matches reported 0.321 |
| Pair 3: Normal KD (`R50->MNV3-S`) | `notebooks/01_sem6_baselines_and_kd/08_pair3_normal_kd_r50_to_mnv3.ipynb` | `akshayellendula/noraml-kd-50-v3` (`v6`) | 0.2845 | 0.5961 | Matches reported 0.285 |
| Pair 3: CrossKD (`R50->MNV3-S`) | `notebooks/01_sem6_baselines_and_kd/09_pair3_crosskd_r50_to_mnv3.ipynb` | `akshayellendula/cross-kd-50-mv3` (`v2`) | 0.3092 | 0.6665 | `mAP_large = 0.3974` (matches 0.309 / 0.397) |

---

## 3. Phases II & III — Semester 7 Unified 14-Experiment Study

Unified recipe: `torchvision.transforms.v2` (`HFlip 0.5`, `VFlip 0.3`, `PhotometricDistort 0.5`), SGD (`lr=0.001`, momentum `0.9`, wd `5e-4`, 500-iter linear warmup, MultiStepLR `[15, 22]`, 25 epochs, batch size `4`, NVIDIA T4).

| # | Experiment | Repository Notebook | Kaggle Source (Kernel / Script / Version) | mAP | mAP@50 | mAP@75 | Params |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | FCOS-R50 (Teacher) | `notebooks/02_sem7_teachers_and_baselines/01_fcos_r50_teacher.ipynb` | `anveshcheela/crosskd-fcos` `v1` (`P2_5_fcos_baseline_r50.py`) | 0.5318 (`0.5343`) | 89.60% | 56.58% | 32.08M |
| 2 | RetinaNet-R101 (Teacher) | `notebooks/02_sem7_teachers_and_baselines/02_retinanet_r101_teacher.ipynb` | `anveshcheela/btp-1` `v1` | 0.4780 | 86.63% | — | 50.56M |
| 3 | **CrossKD-FCOS-R18 (Novel Ours)** | `notebooks/04_sem7_crosskd_fcos_novel/01_crosskd_fcos_r50_to_r18_novel.ipynb` | `anveshcheela/crosskd-fcos` `v1` (`P2_8_crosskd_fcos_r50_to_r18.py`) | **0.4723** | **85.66%** | **49.97%** | **19.11M** |
| 4 | RetinaNet-R50 (v3, K-means) | `notebooks/02_sem7_teachers_and_baselines/03_retinanet_r50_v3_kmeans.ipynb` | `anveshcheela/fg-crosskd-benchmark` `v3` (`btp-scripts/P2_1_teacher_r50.py`) | 0.4625 (`0.4633`) | 84.66% | 48.10% | 31.62M |
| 5 | FCOS-R18 (Baseline) | `notebooks/02_sem7_teachers_and_baselines/04_fcos_r18_baseline.ipynb` | `anveshcheela/fg-crosskd-benchmark` `v2` (`P2_6_fcos_baseline_r18.py`) | 0.4581 | 84.21% | 46.60% | 19.11M |
| 6 | RetinaNet-R18 (Baseline) | `notebooks/02_sem7_teachers_and_baselines/05_retinanet_r18_baseline.ipynb` | `anveshcheela/convnext` `v4` (`P2_2_baseline_r18.py`) | 0.4176 | 77.44% | 41.97% | 18.59M |
| 7 | CrossKD RetinaNet-R18 (`a=0.25`) | `notebooks/03_sem7_retinanet_kd_ablations/01_crosskd_r50_to_r18_alpha025.ipynb` | `anveshcheela/convnext` `v7` (`P2_4_crosskd_r50_to_r18.py`, `a=0.25`) | 0.3868 | 73.78% | 37.44% | 18.59M |
| 8 | RetinaNet-ConvNeXt-Tiny (SGD) | `notebooks/02_sem7_teachers_and_baselines/06_retinanet_convnext_tiny.ipynb` | `anveshcheela/convnext` `v1` (`P2_7_teacher_convnext.py`) | 0.3108 (`0.3117`) | 61.33% | — | 35.93M |
| 9 | RetinaNet-MNV3-S Base | `notebooks/02_sem7_teachers_and_baselines/07_retinanet_mobilenetv3_base.ipynb` | `anveshcheela/fg-crosskd-benchmark` `v2` (`P2_2_baseline_mobilenetv3.py`) | 0.3076 | 62.68% | 25.23% | 8.86M |
| 10 | CrossKD RetinaNet-MNV3-S (`a=0.25`) | `notebooks/03_sem7_retinanet_kd_ablations/02_crosskd_r50_to_mnv3_alpha025.ipynb` | `anveshcheela/fg-crosskd-benchmark` `v2` (`P2_4_crosskd_r50_to_mobilenetv3.py`, `a=0.25`) | 0.3036 | 62.70% | 24.46% | 8.86M |
| 11 | **FG-CrossKD RetinaNet-MNV3-S (`a=0.25`)** | `notebooks/03_sem7_retinanet_kd_ablations/03_fg_crosskd_r50_to_mnv3_alpha025.ipynb` | `anveshcheela/fg-crosskd-benchmark` `v3` (`P2_5_crosskd_fg_masked_mobilenetv3.py`) | 0.3011 | 61.97% | 23.76% | 8.86M |
| 12 | CrossKD RetinaNet-R18 (`a=1.0`) | `notebooks/03_sem7_retinanet_kd_ablations/04_crosskd_r50_to_r18_alpha100.ipynb` | `anveshcheela/convnext` `v6` (`P2_4_crosskd_r50_to_r18.py`, `a=1.0`) | 0.2900 | 54.06% | 27.13% | 18.59M |
| 13 | CrossKD RetinaNet-R18 (Mismatch) | `notebooks/03_sem7_retinanet_kd_ablations/05_crosskd_r50_to_r18_mismatch.ipynb` | `anveshcheela/convnext` `v3` (COCO teacher vs K-means student) | 0.1736 | 35.19% | 15.21% | 18.59M |
| 14 | Normal KD RetinaNet-R18 (`a=0.5`) | `notebooks/03_sem7_retinanet_kd_ablations/06_normal_kd_r50_to_r18_alpha05.ipynb` | `anveshcheela/convnext` `v8` (`P2_3_normal_kd_r50_to_r18.py`) | 0.1600 | 29.41% | 17.33% | 18.59M |

---

## 4. Benchmarking, Per-Class AP & Qualitative Visuals

| Artifact | Repository Path | Kaggle Source |
| :--- | :--- | :--- |
| Benchmark & Visuals Notebook | `notebooks/05_benchmarking_and_visuals/01_hardware_benchmark_and_visuals.ipynb` | `anveshcheela/crosskd-fcos` `v1` (`benchmark_and_visualize.py`) |
| Hardware Efficiency Table | `results/tables/hardware_efficiency_benchmark.csv` | `anveshcheela/crosskd-fcos` `v1` (`efficiency_benchmark.csv`) |
| Per-Class AP Summary | `results/tables/per_class_ap_summary.csv` | `anveshcheela/crosskd-fcos` `v1` & `fg-crosskd-benchmark` `v3` logs |
| Pareto Frontier Plot | `results/figures/pareto_efficiency.png` | `anveshcheela/crosskd-fcos` `v1` |
| KD Method Comparison Bar | `results/figures/kd_comparison_bar.png` | `docs/presentations/BTP_Final_Evaluation_PPT.pptx` (Slide 9) |
| Qualitative Panels (`429`, `314`, `311`, `044`) | `results/figures/vis_comparison_1.png` .. `vis_comparison_4.png` | `anveshcheela/crosskd-fcos` `v1` (`1=429.jpg`, `2=314.jpg`, `3=311.jpg`, `4=044.jpg`) |
