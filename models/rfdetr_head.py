# models/rfdetr_head.py
import torch
import torch.nn as nn

class RFDETRHead(nn.Module):
    def __init__(self, hidden_dim=256, num_classes=1):
        super().__init__()

        # Classification branch
        self.class_embed = nn.Linear(hidden_dim, num_classes + 1)

        # BBox branch
        self.bbox_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, hs):
        """
        hs: [L,B,Q,C]
        """
        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid()

        return outputs_class, outputs_coord
