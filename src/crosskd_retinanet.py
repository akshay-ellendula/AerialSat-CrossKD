"""
CrossKD & Foreground-Masked CrossKD (FG-CrossKD) for Anchor-Based RetinaNet.

FG-CrossKD (our diagnostic refinement over vanilla CrossKD for MobileNetV3-Small)
replaces dense background-diluted KD with:
  1. Candidate-focused QFL (beta=2) normalized by active candidate anchors.
  2. Foreground-masked GIoU regression KD (teacher confidence > fg_thresh=0.15).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kd_utils import FeatureHook, align_scale, per_pair_giou


def decode_box_deltas(deltas, anchors):
    """Decode RetinaNet anchor-relative deltas (dx, dy, dw, dh) to xyxy boxes."""
    widths = anchors[:, 2] - anchors[:, 0]
    heights = anchors[:, 3] - anchors[:, 1]
    ctr_x = anchors[:, 0] + 0.5 * widths
    ctr_y = anchors[:, 1] + 0.5 * heights
    dw = deltas[:, 2].clamp(max=4.135)
    dh = deltas[:, 3].clamp(max=4.135)
    pred_ctr_x = deltas[:, 0] * widths + ctr_x
    pred_ctr_y = deltas[:, 1] * heights + ctr_y
    pred_w = torch.exp(dw) * widths
    pred_h = torch.exp(dh) * heights
    return torch.stack([
        pred_ctr_x - 0.5 * pred_w,
        pred_ctr_y - 0.5 * pred_h,
        pred_ctr_x + 0.5 * pred_w,
        pred_ctr_y + 0.5 * pred_h,
    ], dim=-1)


class CrossKDRetinaNetModule(nn.Module):
    """Standard Cross-Head Knowledge Distillation for TorchVision RetinaNet."""

    def __init__(self, teacher, student, num_classes, reused_head_idx=3, cls_kd_weight=0.25, reg_kd_weight=0.25):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.num_classes = num_classes
        self.reused_head_idx = reused_head_idx
        self.cls_kd_weight = cls_kd_weight
        self.reg_kd_weight = reg_kd_weight
        self.num_anchors_per_loc = 3

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        s_ch = student.head.classification_head.conv[0][0].in_channels
        t_ch = teacher.head.classification_head.conv[0][0].in_channels
        self.cls_adapter = nn.Conv2d(s_ch, t_ch, 1) if s_ch != t_ch else nn.Identity()
        self.reg_adapter = nn.Conv2d(s_ch, t_ch, 1) if s_ch != t_ch else nn.Identity()

    def forward_head_with_hold(self, fpn_feat, head, hold_idx):
        cls_feat, reg_feat = fpn_feat, fpn_feat
        cls_hold, reg_hold = fpn_feat, fpn_feat
        cls_convs = head.classification_head.conv
        reg_convs = head.regression_head.conv
        for i in range(len(cls_convs) // 2):
            cls_feat = cls_convs[2 * i](cls_feat)
            if i + 1 == hold_idx:
                cls_hold = cls_feat
            cls_feat = cls_convs[2 * i + 1](cls_feat)

            reg_feat = reg_convs[2 * i](reg_feat)
            if i + 1 == hold_idx:
                reg_hold = reg_feat
            reg_feat = reg_convs[2 * i + 1](reg_feat)
        return (
            head.classification_head.cls_logits(cls_feat),
            head.regression_head.bbox_reg(reg_feat),
            cls_hold,
            reg_hold,
        )

    def reuse_teacher_head(self, tea_cls_hold, tea_reg_hold, stu_cls_hold, stu_reg_hold):
        reused_cls = align_scale(self.cls_adapter(stu_cls_hold), tea_cls_hold)
        reused_reg = align_scale(self.reg_adapter(stu_reg_hold), tea_reg_hold)
        if self.reused_head_idx != 0:
            reused_cls = F.relu(reused_cls)
            reused_reg = F.relu(reused_reg)
        t_head = self.teacher.head
        cls_convs = t_head.classification_head.conv
        reg_convs = t_head.regression_head.conv
        for i in range(self.reused_head_idx, len(cls_convs) // 2):
            reused_cls = cls_convs[2 * i + 1](cls_convs[2 * i](reused_cls))
            reused_reg = reg_convs[2 * i + 1](reg_convs[2 * i](reused_reg))
        return t_head.classification_head.cls_logits(reused_cls), t_head.regression_head.bbox_reg(reused_reg)

    def _get_level_anchors(self, fpn_feats, img_h, img_w, device):
        grid_sizes = [f.shape[-2:] for f in fpn_feats]
        strides = [(int(round(img_h / g[0])), int(round(img_w / g[1]))) for g in grid_sizes]
        return [a.to(device) for a in self.teacher.anchor_generator.grid_anchors(grid_sizes, strides)]

    def _reshape_reg_to_boxes(self, reg_pred, anchors):
        b, _, h, w = reg_pred.shape
        deltas = reg_pred.reshape(b, self.num_anchors_per_loc, 4, h, w).permute(0, 3, 4, 1, 2).reshape(-1, 4)
        return decode_box_deltas(deltas, anchors.unsqueeze(0).expand(b, -1, -1).reshape(-1, 4))

    def compute_kd_losses(self, images, targets):
        stu_hook = FeatureHook(self.student.backbone)
        self.student.train()
        det_loss = sum(self.student(images, targets).values())
        stu_fpn = stu_hook.features
        stu_hook.remove()

        tea_hook = FeatureHook(self.teacher.backbone)
        with torch.no_grad():
            self.teacher(images)
        tea_fpn = tea_hook.features
        tea_hook.remove()

        device = images[0].device
        cls_kd = torch.tensor(0.0, device=device)
        reg_kd = torch.tensor(0.0, device=device)
        stu_keys, tea_keys = sorted(stu_fpn.keys()), sorted(tea_fpn.keys())
        n_levels = min(len(stu_keys), len(tea_keys))

        with torch.no_grad():
            self.teacher.eval()
            img_list = self.teacher.transform(images, None)[0]
            img_h, img_w = img_list.tensors.shape[-2:]
        level_anchors = self._get_level_anchors([tea_fpn[tea_keys[i]] for i in range(n_levels)], img_h, img_w, device)

        for li in range(n_levels):
            stu_feat, tea_feat = stu_fpn[stu_keys[li]], tea_fpn[tea_keys[li]]
            if stu_feat.shape[2:] != tea_feat.shape[2:]:
                stu_feat = F.interpolate(stu_feat, size=tea_feat.shape[2:], mode="bilinear", align_corners=False)
            with torch.no_grad():
                tea_cls, tea_reg, tea_ch, tea_rh = self.forward_head_with_hold(tea_feat, self.teacher.head, self.reused_head_idx)
            _, _, stu_ch, stu_rh = self.forward_head_with_hold(stu_feat, self.student.head, self.reused_head_idx)
            reused_cls, reused_reg = self.reuse_teacher_head(tea_ch.detach(), tea_rh.detach(), stu_ch, stu_rh)

            cls_kd = cls_kd + self._cls_loss(reused_cls, tea_cls)
            reg_kd = reg_kd + self._reg_loss(reused_cls, reused_reg, tea_cls, tea_reg, level_anchors[li])

        return det_loss, cls_kd / max(n_levels, 1), reg_kd / max(n_levels, 1)

    def _cls_loss(self, reused_cls, tea_cls):
        tea_prob = tea_cls.detach().sigmoid()
        bce = F.binary_cross_entropy_with_logits(reused_cls, tea_prob, reduction="none")
        return (bce * (reused_cls.sigmoid() - tea_prob).abs().pow(2.0)).mean()

    def _reg_loss(self, reused_cls, reused_reg, tea_cls, tea_reg, anchors):
        b, _, h, w = tea_cls.shape
        a = self.num_anchors_per_loc
        num_cls = tea_cls.shape[1] // a
        tea_prob = tea_cls.detach().sigmoid()
        weights = tea_prob.reshape(b, a, num_cls, h, w).max(dim=2)[0].permute(0, 2, 3, 1).reshape(-1)
        cross_boxes = self._reshape_reg_to_boxes(reused_reg, anchors)
        with torch.no_grad():
            tea_boxes = self._reshape_reg_to_boxes(tea_reg, anchors)
        return (per_pair_giou(cross_boxes, tea_boxes) * weights).sum() / weights.sum().clamp(min=1e-6)


class ForegroundMaskedCrossKDModule(CrossKDRetinaNetModule):
    """FG-CrossKD: Candidate-focused QFL + foreground-masked GIoU (fg_thresh=0.15)."""

    def __init__(self, *args, fg_thresh=0.15, **kwargs):
        super().__init__(*args, **kwargs)
        self.fg_thresh = fg_thresh

    def _cls_loss(self, reused_cls, tea_cls):
        b, _, h, w = tea_cls.shape
        a = self.num_anchors_per_loc
        num_cls = tea_cls.shape[1] // a
        tea_prob = tea_cls.detach().sigmoid()
        reused_prob = reused_cls.sigmoid()
        bce = F.binary_cross_entropy_with_logits(reused_cls, tea_prob, reduction="none")
        focal = (reused_prob - tea_prob).abs().pow(2.0)
        tea_max = tea_prob.reshape(b, a, num_cls, h, w).max(dim=2)[0]
        stu_max = reused_prob.detach().reshape(b, a, num_cls, h, w).max(dim=2)[0]
        cand_mask = (tea_max > 0.05) | (stu_max > 0.15)
        if not cand_mask.any():
            return tea_cls.new_zeros(())
        qfl_5d = (bce * focal).reshape(b, a, num_cls, h, w)
        return (qfl_5d * cand_mask.unsqueeze(2).float()).sum() / cand_mask.sum().clamp(min=1.0)

    def _reg_loss(self, reused_cls, reused_reg, tea_cls, tea_reg, anchors):
        b, _, h, w = tea_cls.shape
        a = self.num_anchors_per_loc
        num_cls = tea_cls.shape[1] // a
        tea_max = tea_cls.detach().sigmoid().reshape(b, a, num_cls, h, w).max(dim=2)[0]
        tea_flat = tea_max.permute(0, 2, 3, 1).reshape(-1)
        fg_mask = tea_flat > self.fg_thresh
        if not fg_mask.any():
            return tea_cls.new_zeros(())
        cross_boxes = self._reshape_reg_to_boxes(reused_reg, anchors)
        with torch.no_grad():
            tea_boxes = self._reshape_reg_to_boxes(tea_reg, anchors)
        w_reg = tea_flat[fg_mask].pow(2)
        return (per_pair_giou(cross_boxes[fg_mask], tea_boxes[fg_mask]) * w_reg).sum() / w_reg.sum().clamp(min=1e-6)
