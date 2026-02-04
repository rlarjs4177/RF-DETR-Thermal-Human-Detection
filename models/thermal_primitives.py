# models/thermal_primitives.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThermalPrimitiveExtractor(nn.Module):
    """
    Thermal Primitive Extractor

    목적:
    - 열화상 영상을 '공간 함수'로 해석
    - 열 분포 구조를 명시적인 primitive map으로 분해

    생성되는 구조 요소:
    1) Heat Core       : 상대적 열 집중 영역
    2) Thermal Diffusion : 공간적 열 변화 양상
    3) Thermal Decay   : 경계 완만성 (boundary softness)

    입력:
        x : [B, C, H, W] (palette thermal image, C=3)
    출력:
        core  : [B, 1, H, W]
        diff  : [B, 1, H, W]
        decay : [B, 1, H, W]
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        self.kernel_size = kernel_size

        # 구조 중요도 조절용 학습 파라미터
        # (모델에서 조합 시 사용)
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta  = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        """
        x: [B, C, H, W]
        """

        # -------------------------------------------------
        # 0. Channel aggregation (구조 해석용 집계)
        # -------------------------------------------------
        # 팔레트를 제거하는 것이 아니라,
        # 열 분포를 하나의 공간 함수로 해석하기 위한 집계


        x_agg = x.mean(dim=1, keepdim=True)  # [B,1,H,W]

        # -------------------------------------------------
        # 1. Heat Core Map
        #    - 국소 평균 대비 상대적 열 집중
        # -------------------------------------------------


        local_mean = F.avg_pool2d(
            x_agg,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.kernel_size // 2
        )

        core = F.relu(x_agg - local_mean)

        # -------------------------------------------------
        # 2. Thermal Diffusion Map
        #    - 공간적 변화율 (gradient magnitude)
        # -------------------------------------------------

        
        gx = x_agg[:, :, :, 1:] - x_agg[:, :, :, :-1]
        gy = x_agg[:, :, 1:, :] - x_agg[:, :, :-1, :]

        diff = torch.sqrt(
            F.pad(gx ** 2, (0, 1, 0, 0)) +
            F.pad(gy ** 2, (0, 0, 0, 1)) +
            1e-6
        )

        # -------------------------------------------------
        # 3. Thermal Decay Map
        #    - 경계 완만성 (inverse gradient)
        # -------------------------------------------------

        
        decay = torch.exp(-diff)

        # -------------------------------------------------
        # 반환: 구조 primitive (판단 기준 후보)
        # -------------------------------------------------
        return core, diff, decay
