# models/rfdetr_transformer.py
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------------------------------------
# Utility
# -------------------------------------------------------
def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


# -------------------------------------------------------
# Encoder Layer (Spatial Attention Bias 반영)
# -------------------------------------------------------
class RFEncoderLayer(nn.Module):
    def __init__(self, d_model=256, nhead=8):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        # depthwise conv
        self.dwconv = nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model)
        self.pwconv = nn.Conv2d(d_model, d_model, 1)

        self.norm = nn.LayerNorm(d_model)

        # QKV projection
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

        # learnable scale for spatial bias
        self.spatial_scale = nn.Parameter(torch.tensor(1.0))

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, src, spatial_bias=None):
        """
        src: [B, C, H, W]
        spatial_bias: [B, 1, HW] or None
        """

        B, C, H, W = src.shape
        HW = H * W

        # ---------------- Conv branch ----------------
        conv = self.dwconv(src)
        conv = self.pwconv(conv)

        # ---------------- Attention branch ----------------
        x = src.flatten(2).permute(0, 2, 1)  # [B,HW,C]
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, HW, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, HW, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, HW, self.nhead, self.head_dim).transpose(1, 2)

        attn_score = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 🔥 Spatial Attention Bias 반영
        if spatial_bias is not None:
            bias = spatial_bias.view(B, 1, 1, HW)
            attn_score = attn_score + self.spatial_scale * bias

        attn = attn_score.softmax(dim=-1)
        attn_out = (attn @ v).transpose(1, 2).reshape(B, HW, C)
        attn_out = self.out_proj(attn_out)
        attn_out = attn_out.permute(0, 2, 1).reshape(B, C, H, W)

        out = src + conv + attn_out

        # ---------------- FFN ----------------
        normed = self.norm(out.permute(0, 2, 3, 1))
        normed = normed + self.ffn(normed)
        out = normed.permute(0, 3, 1, 2)

        return out


# -------------------------------------------------------
# Decoder Layer (Query–Key Bias 반영)
# -------------------------------------------------------
class RFDecoderLayer(nn.Module):
    def __init__(self, d_model=256, nhead=8):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=0.1)

        # cross-attention QKV
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.query_scale = nn.Parameter(torch.tensor(1.0))

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, tgt, memory, query_pos, spatial_bias=None):
        """
        tgt: [Q, B, C]
        memory: [HW, B, C]
        query_pos: [Q, B, C]
        spatial_bias: [B, 1, HW] or None
        """

        Q, B, C = tgt.shape
        HW = memory.shape[0]

        # ---------------- Self-attention ----------------
        q = k = tgt + query_pos
        tgt2 = self.self_attn(q, k, tgt)[0]
        tgt = self.norm1(tgt + tgt2)

        # ---------------- Cross-attention ----------------
        q = self.q_proj(tgt + query_pos).permute(1, 0, 2)    # [B,Q,C]
        k = self.k_proj(memory.permute(1, 0, 2))            # [B,HW,C]
        v = self.v_proj(memory.permute(1, 0, 2))            # [B,HW,C]

        q = q.view(B, Q, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, HW, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, HW, self.nhead, self.head_dim).transpose(1, 2)

        attn_score = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # 🔥 Query–Key Interaction Bias
        if spatial_bias is not None:
            bias = spatial_bias.view(B, 1, 1, HW)
            attn_score = attn_score + self.query_scale * bias

        attn = attn_score.softmax(dim=-1)
        tgt2 = (attn @ v).transpose(1, 2).reshape(B, Q, C)
        tgt2 = self.out_proj(tgt2).permute(1, 0, 2)

        tgt = self.norm2(tgt + tgt2)

        # ---------------- FFN ----------------
        tgt2 = self.ffn(tgt.permute(1, 0, 2))
        tgt = self.norm3(tgt + tgt2.permute(1, 0, 2))

        return tgt


# -------------------------------------------------------
# Full Transformer
# -------------------------------------------------------
class RFTransformer(nn.Module):
    def __init__(self, d_model=256, num_encoder_layers=4, num_decoder_layers=6):
        super().__init__()

        self.encoder_layers = _get_clones(
            RFEncoderLayer(d_model), num_encoder_layers
        )
        self.decoder_layers = _get_clones(
            RFDecoderLayer(d_model), num_decoder_layers
        )

    def forward(self, src, query_embed, spatial_bias=None, query_bias=None):
        """
        src: [B, C, H, W]
        spatial_bias: [B,1,HW]
        """

        B, C, H, W = src.shape

        # ---------------- Encoder ----------------
        memory = src
        for layer in self.encoder_layers:
            memory = layer(memory, spatial_bias=spatial_bias)

        memory = memory.flatten(2).permute(2, 0, 1)  # [HW,B,C]

        # ---------------- Decoder ----------------
        q = query_embed.unsqueeze(1).repeat(1, B, 1)  # [Q,B,C]
        tgt = torch.zeros_like(q)

        hs = []
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, q, spatial_bias=spatial_bias)
            hs.append(tgt)

        hs = torch.stack(hs).permute(0, 2, 1, 3)  # [L,B,Q,C]

        return hs, memory


def build_transformer():
    return RFTransformer(d_model=256, num_encoder_layers=4, num_decoder_layers=6)
