"""Shared Cross-Head Knowledge Distillation primitives (hooks, scale alignment, GIoU)."""

import torch


class FeatureHook:
    """Forward hook capturing intermediate FPN feature maps without modifying torchvision backbones."""

    def __init__(self, module):
        self.features = {}
        self._handle = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, inputs, output):
        self.features = {k: v for k, v in output.items()}

    def remove(self):
        self._handle.remove()


def align_scale(stu_feat, tea_feat):
    """Channel-wise mean/std alignment of student head features to teacher statistics."""
    n, c, h, w = stu_feat.size()
    stu_flat = stu_feat.permute(1, 0, 2, 3).reshape(c, -1)
    stu_norm = (stu_flat - stu_flat.mean(dim=-1, keepdim=True)) / (stu_flat.std(dim=-1, keepdim=True) + 1e-6)
    tea_flat = tea_feat.permute(1, 0, 2, 3).reshape(c, -1)
    aligned = stu_norm * tea_flat.std(dim=-1, keepdim=True) + tea_flat.mean(dim=-1, keepdim=True)
    return aligned.reshape(c, n, h, w).permute(1, 0, 2, 3)


def per_pair_giou(pred_boxes, target_boxes):
    """Compute element-wise (1 - GIoU) between matched xyxy box pairs."""
    inter_x1 = torch.max(pred_boxes[:, 0], target_boxes[:, 0])
    inter_y1 = torch.max(pred_boxes[:, 1], target_boxes[:, 1])
    inter_x2 = torch.min(pred_boxes[:, 2], target_boxes[:, 2])
    inter_y2 = torch.min(pred_boxes[:, 3], target_boxes[:, 3])
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_t = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)
    union = area_p + area_t - inter_area
    iou = inter_area / union.clamp(min=1e-6)
    enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
    enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
    enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
    enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
    enc_area = (enc_x2 - enc_x1).clamp(min=0) * (enc_y2 - enc_y1).clamp(min=0)
    giou = iou - (enc_area - union) / enc_area.clamp(min=1e-6)
    return 1.0 - giou
