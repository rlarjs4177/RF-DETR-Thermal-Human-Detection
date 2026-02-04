# engine/criterion.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class SetCriterion(nn.Module):
    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses

        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    # ---------------- CE LOSS ----------------
    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]  # [B,Q,classes]

        B, Q, _ = src_logits.shape
        idx = self._get_src_permutation_idx(indices)

        target_classes = torch.full(
            (B, Q),
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device
        )

        for b, (src, tgt) in enumerate(indices):
            target_classes[b, src] = targets[b]["labels"][tgt]

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2),
            target_classes,
            weight=self.empty_weight
        )
        return {"loss_ce": loss_ce}

    # ---------------- BBOX LOSS ----------------
    def loss_boxes(self, outputs, targets, indices):
        idx = self._get_src_permutation_idx(indices)

        src_boxes = outputs["pred_boxes"][idx]
        tgt_boxes = torch.cat(
            [targets[b]["boxes"][i] for b, (_, i) in enumerate(indices)],
            dim=0
        )

        loss_bbox = F.l1_loss(src_boxes, tgt_boxes, reduction="none").sum() / src_boxes.size(0)

        # giou
        src_xyxy = box_cxcywh_to_xyxy(src_boxes)
        tgt_xyxy = box_cxcywh_to_xyxy(tgt_boxes)
        giou = generalized_box_iou(src_xyxy, tgt_xyxy)
        loss_giou = 1 - torch.diag(giou).mean()

        return {
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou
        }

    # -----------------------------------------------------------
    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    # -----------------------------------------------------------
    def forward(self, outputs, targets):
        indices = self.matcher(outputs, targets)

        losses = {}
        for loss in self.losses:
            losses.update(getattr(self, "loss_" + loss)(outputs, targets, indices))

        return losses
