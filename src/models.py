"""Model builders for all 7 benchmarked RetinaNet and FCOS architectures."""

from torchvision.models import convnext_tiny, mobilenet_v3_small, ConvNeXt_Tiny_Weights, MobileNet_V3_Small_Weights
from torchvision.models.detection import FCOS, RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import BackboneWithFPN, resnet_fpn_backbone
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

from .anchors_kmeans import NWPU_ANCHOR_RATIOS, NWPU_ANCHOR_SIZES


def _nwpu_retinanet_anchors(use_kmeans=True):
    if use_kmeans:
        return AnchorGenerator(sizes=NWPU_ANCHOR_SIZES, aspect_ratios=NWPU_ANCHOR_RATIOS)
    return AnchorGenerator(sizes=((32,), (64,), (128,), (256,), (512,)), aspect_ratios=((0.5, 1.0, 2.0),) * 5)


def build_retinanet_resnet(backbone_name="resnet50", num_classes=10, pretrained_backbone=True, use_kmeans=True):
    """Build RetinaNet with ResNet-18, ResNet-50, or ResNet-101 FPN backbone."""
    weights = "DEFAULT" if pretrained_backbone else None
    backbone = resnet_fpn_backbone(backbone_name=backbone_name, weights=weights, trainable_layers=4)
    return RetinaNet(backbone, num_classes=num_classes, anchor_generator=_nwpu_retinanet_anchors(use_kmeans))


def build_retinanet_mobilenetv3(num_classes=10, pretrained_backbone=True, use_kmeans=True):
    """Build ultra-lightweight RetinaNet with MobileNetV3-Small FPN (8.86M params)."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained_backbone else None
    mob = mobilenet_v3_small(weights=weights)
    backbone = BackboneWithFPN(
        backbone=mob.features,
        return_layers={"3": "0", "8": "1", "12": "2"},
        in_channels_list=[24, 48, 576],
        out_channels=256,
        extra_blocks=LastLevelP6P7(256, 256),
    )
    return RetinaNet(backbone, num_classes=num_classes, anchor_generator=_nwpu_retinanet_anchors(use_kmeans))


def build_retinanet_convnext(num_classes=10, pretrained_backbone=True, use_kmeans=True):
    """Build RetinaNet with ConvNeXt-Tiny FPN (35.93M params)."""
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained_backbone else None
    cnx = convnext_tiny(weights=weights)
    backbone = BackboneWithFPN(
        backbone=cnx.features,
        return_layers={"3": "0", "5": "1", "7": "2"},
        in_channels_list=[192, 384, 768],
        out_channels=256,
        extra_blocks=LastLevelP6P7(256, 256),
    )
    return RetinaNet(backbone, num_classes=num_classes, anchor_generator=_nwpu_retinanet_anchors(use_kmeans))


def build_fcos_resnet(backbone_name="resnet50", num_classes=10, pretrained_backbone=True):
    """Build anchor-free FCOS with ResNet-50 or ResNet-18 FPN backbone."""
    weights = "DEFAULT" if pretrained_backbone else None
    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=weights,
        trainable_layers=4,
        returned_layers=[2, 3, 4],
        extra_blocks=LastLevelP6P7(256, 256),
    )
    anchor_gen = AnchorGenerator(sizes=((8,), (16,), (32,), (64,), (128,)), aspect_ratios=((1.0,),) * 5)
    return FCOS(backbone=backbone, num_classes=num_classes, anchor_generator=anchor_gen)
