"""Trainable spatial branch (Branch B): CoordConv + CBAM residual pyramid."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordConv2d(nn.Module):
    """Conv2d over the input concatenated with 3 coordinate channels (xx, yy, rr).

    Coordinates are generated on the fly on ``x.device`` with ``x.dtype`` so the layer
    works for any resolution and under AMP.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 3, out_channels, kernel_size,
                              stride=stride, padding=padding, bias=bias)

    @staticmethod
    def _coords(x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        rr = torch.sqrt(xx * xx + yy * yy)
        coords = torch.stack((xx, yy, rr), dim=0).unsqueeze(0)  # (1, 3, H, W)
        return coords.expand(b, -1, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat((x, self._coords(x)), dim=1))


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
    """Convolutional Block Attention Module: channel attention then spatial attention."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


class CoordConvBlock(nn.Module):
    """Residual block: CoordConv-BN-GELU-CoordConv-BN-CBAM (+ projected skip) -> GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = CoordConv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.GELU()
        self.conv2 = CoordConv2d(out_ch, out_ch, 3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.cbam = CBAM(out_ch)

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


class SpatialPyramidBranch(nn.Module):
    """(B, 3, 384, 384) -> L2-normalised (B, embed_dim) FP32 embedding."""

    def __init__(self, embed_dim: int = 1152):
        super().__init__()
        # Stage 1 stem: (B, 64, 96, 96)
        self.stem = nn.Sequential(
            CoordConv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            CBAM(64),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage2 = CoordConvBlock(64, 128, stride=2)   # (B, 128, 48, 48)
        self.stage3 = CoordConvBlock(128, 256, stride=2)  # (B, 256, 24, 24)
        self.stage4 = CoordConvBlock(256, 512, stride=2)  # (B, 512, 12, 12)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.norm = nn.LayerNorm(1024)
        self.dropout = nn.Dropout(0.2)
        self.proj = nn.Linear(1024, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = torch.cat((self.avg_pool(x), self.max_pool(x)), dim=1).flatten(1)  # (B, 1024)
        x = self.proj(self.dropout(self.norm(x)))
        return F.normalize(x.float(), dim=-1)
