"""
Novel CrossKD-FCOS Architecture (Anchor-Free Cross-Head Knowledge Distillation).

Created in Phase III beyond CVPR 2024 CrossKD (which only targeted RetinaNet/GFL):
  1. FCOSHead GroupNorm Tower Interception: Intercepts TorchVision's flat
     [Conv2d, GroupNorm, ReLU] blocks after GroupNorm and before ReLU (hold_idx=3).
  2. Anchor-Free BoxLinearCoder + F.relu(bbox_reg) GIoU Distillation: Decodes
     cross-head and teacher ltrb offsets and distills foreground locations
     (sqrt(cls_max * ctr) > 0.15) weighted by joint confidence squared.
  3. Novel 3rd-Branch Centerness Distillation: Distills FCOS's bbox_ctrness
     branch via foreground-masked BCE weighted by teacher classification confidence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kd_utils import FeatureHook, align_scale, per_pair_giou


class CrossKDFCOSModule(nn.Module):
    """Cross-Head Knowledge Distillation adapted to anchor-free TorchVision FCOS."""

    def __init__(
        self,
        teacher,
        student,
        num_classes,
        reused_head_idx=3,
        cls_kd_weight=0.25,
        reg_kd_weight=0.25,
        ctr_kd_weight=0.25,
        fg_thresh=0.15,
    ):
        super().__init__()
        self.teacher = teacher
        self.student = student
        self.num_classes = num_classes
        self.reused_head_idx = reused_head_idx
        self.cls_kd_weight = cls_kd_weight
        self.reg_kd_weight = reg_kd_weight
        self.ctr_kd_weight = ctr_kd_weight
        self.fg_thresh = fg_thresh

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        s_ch = student.head.classification_head.conv[0].in_channels
        t_ch = teacher.head.classification_head.conv[0].in_channels
        self.cls_adapter = nn.Conv2d(s_ch, t_ch, 1) if s_ch != t_ch else nn.Identity()
        self.reg_adapter = nn.Conv2d(s_ch, t_ch, 1) if s_ch != t_ch else nn.Identity()

    def forward_head_with_hold(self, fpn_feat, head, hold_idx):
        """Run FCOS [Conv2d, GroupNorm, ReLU] towers, holding after GroupNorm."""
        cls_feat, reg_feat = fpn_feat, fpn_feat
        cls_hold, reg_hold = fpn_feat, fpn_feat
        cls_convs = head.classification_head.conv
        reg_convs = head.regression_head.conv
        num_blocks = len(cls_convs) // 3

        for i in range(num_blocks):
            cls_feat = cls_convs[3 * i + 1](cls_convs[3 * i](cls_feat))
            if i + 1 == hold_idx:
                cls_hold = cls_feat
            cls_feat = cls_convs[3 * i + 2](cls_feat)

            reg_feat = reg_convs[3 * i + 1](reg_convs[3 * i](reg_feat))
            if i + 1 == hold_idx:
                reg_hold = reg_feat
            reg_feat = reg_convs[3 * i + 2](reg_feat)

        return (
            head.classification_head.cls_logits(cls_feat),
            F.relu(head.regression_head.bbox_reg(reg_feat)),
            head.regression_head.bbox_ctrness(reg_feat),
            cls_hold,
            reg_hold,
        )

    def reuse_teacher_head(self, tea_cls_hold, tea_reg_hold, stu_cls_hold, stu_reg_hold):
        """Align student intermediate features and pass through remaining teacher FCOS blocks."""
        reused_cls = align_scale(self.cls_adapter(stu_cls_hold), tea_cls_hold)
        reused_reg = align_scale(self.reg_adapter(stu_reg_hold), tea_reg_hold)
        if self.reused_head_idx != 0:
            reused_cls = F.relu(reused_cls)
            reused_reg = F.relu(reused_reg)

        t_head = self.teacher.head
        cls_convs = t_head.classification_head.conv
        reg_convs = t_head.regression_head.conv
        for i in range(self.reused_head_idx, len(cls_convs) // 3):
            reused_cls = cls_convs[3 * i + 2](cls_convs[3 * i + 1](cls_convs[3 * i](reused_cls)))
            reused_reg = reg_convs[3 * i + 2](reg_convs[3 * i + 1](reg_convs[3 * i](reused_reg)))

        return (
            t_head.classification_head.cls_logits(reused_cls),
            F.relu(t_head.regression_head.bbox_reg(reused_reg)),
            t_head.regression_head.bbox_ctrness(reused_reg),
        )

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
        ctr_kd = torch.tensor(0.0, device=device)

        stu_keys, tea_keys = sorted(stu_fpn.keys()), sorted(tea_fpn.keys())
        n_levels = min(len(stu_keys), len(tea_keys))
        tea_feats_list = [tea_fpn[tea_keys[li]] for li in range(n_levels)]
        num_anchors_per_level = [f.size(2) * f.size(3) for f in tea_feats_list]

        with torch.no_grad():
            self.teacher.eval()
            img_list, _ = self.teacher.transform(images, None)
            all_anchors = self.teacher.anchor_generator(img_list, tea_feats_list)
        split_per_img = [list(a.split(num_anchors_per_level)) for a in all_anchors]
        level_anchors = [
            torch.stack([split_per_img[b][li] for b in range(len(images))], dim=0)
            for li in range(n_levels)
        ]

        active_cls, active_reg, active_ctr = 0, 0, 0
        for li in range(n_levels):
            stu_feat, tea_feat = stu_fpn[stu_keys[li]], tea_fpn[tea_keys[li]]
            if stu_feat.shape[2:] != tea_feat.shape[2:]:
                stu_feat = F.interpolate(stu_feat, size=tea_feat.shape[2:], mode="bilinear", align_corners=False)

            with torch.no_grad():
                tea_cls, tea_reg, tea_ctr, tea_ch, tea_rh = self.forward_head_with_hold(
                    tea_feat, self.teacher.head, self.reused_head_idx
                )
            _, _, _, stu_ch, stu_rh = self.forward_head_with_hold(
                stu_feat, self.student.head, self.reused_head_idx
            )
            reused_cls, reused_reg, reused_ctr = self.reuse_teacher_head(
                tea_ch.detach(), tea_rh.detach(), stu_ch, stu_rh
            )

            b = tea_cls.shape[0]
            tea_cls_prob = tea_cls.detach().sigmoid()
            tea_ctr_prob = tea_ctr.detach().sigmoid()
            tea_cls_max = tea_cls_prob.max(dim=1)[0]
            tea_joint = torch.sqrt(tea_cls_max * tea_ctr_prob.squeeze(1))

            reused_cls_prob = reused_cls.sigmoid()
            bce = F.binary_cross_entropy_with_logits(reused_cls, tea_cls_prob, reduction="none")
            focal = (reused_cls_prob - tea_cls_prob).abs().pow(2.0)
            cand_mask = (tea_cls_max > 0.05) | (reused_cls_prob.detach().max(dim=1)[0] > 0.15)
            if cand_mask.any():
                cls_kd = cls_kd + (bce * focal * cand_mask.unsqueeze(1).float()).sum() / cand_mask.sum().clamp(min=1.0)
                active_cls += 1

            tea_joint_flat = tea_joint.reshape(-1)
            fg_mask = tea_joint_flat > self.fg_thresh
            if fg_mask.any():
                anchors_li = level_anchors[li]
                reused_seq = reused_reg.permute(0, 2, 3, 1).reshape(b, -1, 4)
                cross_boxes = self.teacher.head.box_coder.decode(reused_seq, anchors_li).reshape(-1, 4)
                with torch.no_grad():
                    tea_seq = tea_reg.permute(0, 2, 3, 1).reshape(b, -1, 4)
                    tea_boxes = self.teacher.head.box_coder.decode(tea_seq, anchors_li).reshape(-1, 4)

                w_reg = tea_joint_flat[fg_mask].pow(2)
                reg_kd = reg_kd + (per_pair_giou(cross_boxes[fg_mask], tea_boxes[fg_mask]) * w_reg).sum() / w_reg.sum().clamp(min=1e-6)
                active_reg += 1

                ctr_bce = F.binary_cross_entropy_with_logits(
                    reused_ctr.reshape(-1)[fg_mask], tea_ctr_prob.reshape(-1)[fg_mask], reduction="none"
                )
                w_ctr = tea_cls_max.reshape(-1)[fg_mask]
                ctr_kd = ctr_kd + (ctr_bce * w_ctr).sum() / w_ctr.sum().clamp(min=1e-6)
                active_ctr += 1

        return (
            det_loss,
            cls_kd / max(active_cls, 1),
            reg_kd / max(active_reg, 1),
            ctr_kd / max(active_ctr, 1),
        )
