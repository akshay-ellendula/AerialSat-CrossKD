# Model Checkpoints & Artifacts Guide

Raw `.pth` model weights (`34 MB` – `606 MB`) are excluded from Git history via `.gitignore` to respect GitHub's 100 MB file limit.

## 1. Existing Kaggle Sources

### Benchmark Dataset
- **NWPU VHR-10:** [https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10](https://www.kaggle.com/datasets/larbisck/nwpu-vhr-10) (`larbisck/nwpu-vhr-10`)

### Kaggle Models
- **ResNet-101 RetinaNet Teacher:** [https://www.kaggle.com/models/ellendulaakshay/resnet101-retinanet](https://www.kaggle.com/models/ellendulaakshay/resnet101-retinanet) (`ellendulaakshay/resnet101-retinanet`)
- **ResNet-50 RetinaNet Teacher:** [https://www.kaggle.com/models/akshayellendula/resnet50-retinanet](https://www.kaggle.com/models/akshayellendula/resnet50-retinanet) (`akshayellendula/resnet50-retinanet`)
- **Teacher Checkpoint Bundle:** [https://www.kaggle.com/models/akshayellendula/tecaher](https://www.kaggle.com/models/akshayellendula/tecaher) (`akshayellendula/tecaher`)

### Kaggle Kernel Outputs (Saved `.pth` Checkpoints)
- **Novel CrossKD-FCOS-R18 & FCOS-R50 Teacher:** [anveshcheela/crosskd-fcos (`v1`)](https://www.kaggle.com/code/anveshcheela/crosskd-fcos) -> `crosskd_fcos_r18_best.pth`, `fcos_r50_best.pth`
- **FG-CrossKD MobileNetV3-Small & RetinaNet-R50 Teacher:** [anveshcheela/fg-crosskd-benchmark (`v3`)](https://www.kaggle.com/code/anveshcheela/fg-crosskd-benchmark) -> `crosskd_fg_mobilenetv3s_best.pth`, `retinanet_r50_teacher_best.pth`
- **RetinaNet-R101 Teacher (Sem 7):** [anveshcheela/btp-1 (`v1`)](https://www.kaggle.com/code/anveshcheela/btp-1)
- **RetinaNet-R18 & CrossKD Ablations:** [anveshcheela/convnext (`v1`–`v8`)](https://www.kaggle.com/code/anveshcheela/convnext)

### Kaggle Script Datasets
- [https://www.kaggle.com/datasets/anveshcheela/btp-final-scripts](https://www.kaggle.com/datasets/anveshcheela/btp-final-scripts) (`anveshcheela/btp-final-scripts`)
- [https://www.kaggle.com/datasets/anveshcheela/btp-scripts](https://www.kaggle.com/datasets/anveshcheela/btp-scripts) (`anveshcheela/btp-scripts`)
- [https://www.kaggle.com/datasets/anveshcheela/btp-scripts-v2](https://www.kaggle.com/datasets/anveshcheela/btp-scripts-v2) (`anveshcheela/btp-scripts-v2`)

## 2. Publishing Weights as GitHub Release Assets (Recommended)

After pushing this repository to GitHub, you can download the winning `.pth` files from the Kaggle kernel outputs above and attach them to a GitHub Release (`v1.0.0`):

```bash
# Pull winning checkpoints from Kaggle (example for CrossKD-FCOS)
kaggle kernels output anveshcheela/crosskd-fcos/1 -p ./checkpoints --file-pattern "\.pth$"
kaggle kernels output anveshcheela/fg-crosskd-benchmark/3 -p ./checkpoints --file-pattern "\.pth$"

# Upload to GitHub Release (requires gh CLI)
gh release create v1.0.0 ./checkpoints/*.pth --title "v1.0.0 — Verified NWPU VHR-10 Checkpoints"
```
