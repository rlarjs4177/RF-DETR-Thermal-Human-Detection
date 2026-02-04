# models/rfdetr_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.rfdetr_backbone import build_backbone
from models.rfdetr_transformer import build_transformer
from models.rfdetr_head import RFDETRHead
from models.thermal_primitives import ThermalPrimitiveExtractor


class RFDETR(nn.Module):
    def __init__(
        self,
        num_classes=1,
        num_queries=300,
        backbone_name="convnext_tiny",
    ):
        super().__init__()

        # ---------------- Backbone ----------------
        self.backbone, backbone_dim = build_backbone(backbone_name)

        # ConvNeXt output -> transformer dim
        self.input_proj = nn.Conv2d(backbone_dim, 256, kernel_size=1)

        # ---------------- Thermal Primitives ----------------
        self.thermal_extractor = ThermalPrimitiveExtractor()

        # ---------------- Transformer ----------------
        self.query_embed = nn.Embedding(num_queries, 256)
        self.transformer = build_transformer()

        # ---------------- Detection Head ----------------
        self.head = RFDETRHead(hidden_dim=256, num_classes=num_classes)

    def forward(self, x):
        """
        x: [B, C, H, W]  (palette thermal image)
        """

        # =================================================
        # 1. Backbone feature
        # =================================================
        feats = self.backbone(x)
        src = self.input_proj(feats)   # [B,256,Hf,Wf]

        # =================================================
        # 2. Thermal primitive extraction (structure)
        # =================================================
        core, diff, decay = self.thermal_extractor(x)

        # feature resolution으로 resize
        core = F.interpolate(core, size=src.shape[-2:], mode="bilinear", align_corners=False)
        diff = F.interpolate(diff, size=src.shape[-2:], mode="bilinear", align_corners=False)
        decay = F.interpolate(decay, size=src.shape[-2:], mode="bilinear", align_corners=False)

        # 구조 기반 spatial weight
        thermal_weight = torch.sigmoid(
            self.thermal_extractor.alpha * core +
            self.thermal_extractor.beta  * diff +
            self.thermal_extractor.gamma * decay
        )  # [B,1,Hf,Wf]

        # =================================================
        # 3. Feature importance (feature re-weighting)
        # =================================================
        src = src * (1.0 + thermal_weight)

        # =================================================
        # 4. Spatial bias for attention & query-key
        # =================================================
        B, _, Hf, Wf = thermal_weight.shape
        spatial_bias = thermal_weight.view(B, 1, Hf * Wf)  # [B,1,HW]

        # =================================================
        # 5. Transformer (attention + query–key 반영)
        # =================================================
        hs, memory = self.transformer(
            src,
            self.query_embed.weight,
            spatial_bias=spatial_bias
        )

        # =================================================
        # 6. Detection head
        # =================================================
        outputs_class, outputs_coord = self.head(hs)

        out = {
            "pred_logits": outputs_class[-1],   # [B,Q,num_classes+1]
            "pred_boxes":  outputs_coord[-1],   # [B,Q,4]
            "thermal_weight": thermal_weight,   # 🔥 로그/분석용
        }

        # auxiliary outputs
        aux = []
        for i in range(outputs_class.shape[0] - 1):
            aux.append({
                "pred_logits": outputs_class[i],
                "pred_boxes":  outputs_coord[i],
            })
        out["aux_outputs"] = aux

        return out


def build_rfdetr_model(
    num_classes=1,
    backbone_name="convnext_tiny",
    num_queries=300
):
    return RFDETR(
        num_classes=num_classes,
        backbone_name=backbone_name,
        num_queries=num_queries
    )
