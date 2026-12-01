"""BTP Aerial Object Detection with Cross-Head Knowledge Distillation (NWPU VHR-10)."""

from .anchors_kmeans import NWPU_ANCHOR_RATIOS, NWPU_ANCHOR_SIZES, compute_kmeans_anchors
from .crosskd_fcos import CrossKDFCOSModule
from .crosskd_retinanet import CrossKDRetinaNetModule, ForegroundMaskedCrossKDModule
from .dataset import NWPU_CLASSES, NWPU_VHR10_Dataset, collate_fn, create_train_test_loaders, get_train_transforms
from .models import (
    build_fcos_resnet,
    build_retinanet_convnext,
    build_retinanet_mobilenetv3,
    build_retinanet_resnet,
)

__all__ = [
    "NWPU_CLASSES",
    "NWPU_ANCHOR_SIZES",
    "NWPU_ANCHOR_RATIOS",
    "NWPU_VHR10_Dataset",
    "collate_fn",
    "get_train_transforms",
    "create_train_test_loaders",
    "compute_kmeans_anchors",
    "build_retinanet_resnet",
    "build_retinanet_mobilenetv3",
    "build_retinanet_convnext",
    "build_fcos_resnet",
    "CrossKDRetinaNetModule",
    "ForegroundMaskedCrossKDModule",
    "CrossKDFCOSModule",
]
