# engine/matcher.py
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou


class HungarianMatcher(torch.nn.Module):
    """
    Hungarian matcher for RF-DETR.
    """

    def __init__(self, class_cost=2.0, bbox_cost=5.0, giou_cost=2.0):
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost = bbox_cost
        self.giou_cost = giou_cost

    @torch.no_grad()
    def forward(self, outputs, targets):
        """
        outputs:
            pred_logits: [B, Q, num_classes+1]
            pred_boxes : [B, Q, 4]
        """

        bs, num_queries = outputs["pred_logits"].shape[:2]

        out_prob = outputs["pred_logits"].softmax(-1)  # [B,Q,C]
        out_bbox = outputs["pred_boxes"]                # [B,Q,4]

        indices = []

        for b in range(bs):
            tgt_ids = targets[b]["labels"]
            tgt_box = targets[b]["boxes"]  # cxcywh

            if tgt_box.numel() == 0:
                # no GT in this image
                indices.append((torch.empty(0, dtype=torch.int64),
                                torch.empty(0, dtype=torch.int64)))
                continue

            # cost class (only positive class scores)
            cost_class = -out_prob[b][:, tgt_ids]

            # cost bbox L1
            cost_bbox = torch.cdist(out_bbox[b], tgt_box, p=1)

            # cost giou
            out_xyxy = box_cxcywh_to_xyxy(out_bbox[b])
            tgt_xyxy = box_cxcywh_to_xyxy(tgt_box)
            cost_giou = -generalized_box_iou(out_xyxy, tgt_xyxy)

            C = (
                self.class_cost * cost_class +
                self.bbox_cost * cost_bbox +
                self.giou_cost * cost_giou
            )
            C = C.cpu()

            row, col = linear_sum_assignment(C)
            indices.append(
                (torch.as_tensor(row, dtype=torch.int64),
                 torch.as_tensor(col, dtype=torch.int64))
            )

        return indices
