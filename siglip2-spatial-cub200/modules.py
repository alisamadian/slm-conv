"""Trainable spatial branch (Branch B): Multi-Layer 2-Scale Residual Conv2d + CBAM Spatial Pyramid."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat((avg, mx), dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel attention followed by 7x7 spatial attention."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class ResidualConvBlock(nn.Module):
    """Translation-equivariant residual block: Conv3x3-BN-GELU-Conv3x3-BN-(CBAM) + skip -> GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, use_cbam: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()
        self.act_out = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.cbam(self.bn2(self.conv2(out)))
        return self.act_out(out + self.skip(x))


class MultiLayerPatchFusion(nn.Module):
    """Normalize each tapped ViT layer's patch grid per token and fuse via learned softmax weights."""

    def __init__(self, channels: int, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(num_layers)])
        self.logits = nn.Parameter(torch.zeros(num_layers, dtype=torch.float32))

    def layer_weights(self) -> torch.Tensor:
        return torch.softmax(self.logits.float(), dim=0)

    def forward(self, grids: torch.Tensor) -> torch.Tensor:
        if grids.dim() != 5 or grids.size(1) != self.num_layers:
            raise ValueError(f"Expected (B, {self.num_layers}, C, H, W), got {tuple(grids.shape)}")
        weights = self.layer_weights()
        fused = None
        for k, norm in enumerate(self.norms):
            g = norm(grids[:, k].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            term = weights[k].to(dtype=g.dtype, device=g.device) * g
            fused = term if fused is None else (fused + term)
        return fused


class SpatialPyramidBranch(nn.Module):
    """Multi-scale Conv2d + CBAM spatial adapter over frozen ViT patch grids.

    Input : ``(B, in_dim, H, W)`` (single layer) or ``(B, 3, in_dim, H, W)`` (multi-layer).
    Output: L2-normalised ``(B, embed_dim)`` FP32 embedding.
    """

    def __init__(self, in_dim: int = 1152, embed_dim: int = 1152, width: int = 256,
                 token_dropout: float = 0.15, head_dropout: float = 0.4, num_layers: int = 3,
                 use_cbam: bool = True, pyramid_scales: int = 2):
        super().__init__()
        if pyramid_scales not in (1, 2):
            raise ValueError(f"pyramid_scales must be 1 or 2, got {pyramid_scales!r}")
        self.num_layers = num_layers
        self.use_cbam = use_cbam
        self.pyramid_scales = pyramid_scales

        self.layer_fusion = MultiLayerPatchFusion(in_dim, num_layers) if num_layers > 1 else None
        self.token_drop = nn.Dropout2d(token_dropout) if token_dropout > 0 else nn.Identity()
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, width, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            CBAM(width) if use_cbam else nn.Identity(),
        )
        self.stage1 = ResidualConvBlock(width, width, stride=1, use_cbam=use_cbam)
        self.stage2 = ResidualConvBlock(width, width, stride=(2 if pyramid_scales == 2 else 1), use_cbam=use_cbam)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        feat_dim = width * 4  # concatenated (avg + max) from stage1 and stage2
        self.norm = nn.LayerNorm(feat_dim)
        self.dropout = nn.Dropout(head_dropout)
        self.proj = nn.Linear(feat_dim, embed_dim)

    def _pool(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.avg_pool(feat), self.max_pool(feat)), dim=1).flatten(1)

    def forward(self, patch_grid: torch.Tensor) -> torch.Tensor:
        if self.layer_fusion is not None:
            patch_grid = self.layer_fusion(patch_grid)
        x = self.stem(self.token_drop(patch_grid))
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        pyramid = torch.cat((self._pool(f1), self._pool(f2)), dim=1)
        out = self.proj(self.dropout(self.norm(pyramid)))
        return F.normalize(out.float(), dim=-1)
