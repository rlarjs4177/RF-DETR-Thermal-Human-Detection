# models/rfdetr_backbone.py
import torch
import torch.nn as nn
import torchvision

class Backbone(nn.Module):
    """
    ConvNeXt-Tiny backbone (COCO pretrained, official RF-DETR style)
    Returns the last feature map (stride 32)
    """
    def __init__(self, name="convnext_tiny"):
        super().__init__()

        # Load ConvNeXt pretrained on ImageNet
        if name == "convnext_tiny":
            self.backbone = torchvision.models.convnext_tiny(weights="DEFAULT")
            embed_dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {name}")

        # remove classifier head
        self.backbone.classifier = nn.Identity()

        # RF-DETR uses only final stage feature map
        self.out_channels = embed_dim

    def forward(self, x):
        """
        x: [B, 3, H, W]
        output: [B, C(768), H/32, W/32]
        """
        # ConvNeXt feature extraction
        x = self.backbone.features(x)  # [B, 768, H/32, W/32]
        return x


def build_backbone(name="convnext_tiny"):
    backbone = Backbone(name=name)
    return backbone, backbone.out_channels
