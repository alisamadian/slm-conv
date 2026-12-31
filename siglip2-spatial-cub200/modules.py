"""Trainable spatial branch (Branch B): configurable CoordConv + CBAM residual pyramid."""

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


def _make_conv(in_channels: int, out_channels: int, kernel_size: int,
               stride: int = 1, padding: int = 0, bias: bool = False,
               use_coordconv: bool = True) -> nn.Module:
    if use_coordconv:
        return CoordConv2d(in_channels, out_channels, kernel_size,
                           stride=stride, padding=padding, bias=bias)
    return nn.Conv2d(in_channels, out_channels, kernel_size,
                     stride=stride, padding=padding, bias=bias)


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
    """Residual block: (Coord)Conv-BN-GELU-(Coord)Conv-BN-(CBAM) (+ projected skip) -> GELU."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2,
                 use_coordconv: bool = True, use_cbam: bool = True):
        super().__init__()
        self.conv1 = _make_conv(in_ch, out_ch, 3, stride=stride, padding=1, use_coordconv=use_coordconv)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.GELU()
        self.conv2 = _make_conv(out_ch, out_ch, 3, stride=1, padding=1, use_coordconv=use_coordconv)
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
    """Normalize each ViT layer's patch grid per token and fuse via learned softmax weights."""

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


class SpatialTokenDropout(nn.Module):
    """Drop entire 2D spatial patch tokens ``(B, 1, H, W)`` during training (inverted dropout).

    Unlike ``nn.Dropout2d``—which masks whole feature channels ``(B, C, 1, 1)`` while leaving all
    ``H x W`` spatial patches visible—this masks ``p`` of spatial patch positions across all channels
    so Branch B cannot memorize a single localized patch per training class.
    """

    def __init__(self, p: float = 0.15):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"SpatialTokenDropout probability must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep_prob = 1.0 - self.p
        mask = torch.empty((x.size(0), 1, x.size(2), x.size(3)), device=x.device, dtype=x.dtype)
        mask.bernoulli_(keep_prob)
        return x * mask.div_(keep_prob)


class SpatialPyramidBranch(nn.Module):
    """Multi-scale (Coord)Conv + (CBAM) spatial adapter over frozen ViT patch grids.

    Input : ``(B, in_dim, H, W)`` (single layer) or ``(B, K, in_dim, H, W)`` (multi-layer).
    Output: L2-normalised ``(B, embed_dim)`` FP32 embedding.

    When ``pyramid_scales == 2`` (default), Stage 1 operates at full grid ``H x W`` and Stage 2
    downsamples (`stride=2`) to ``H/2 x W/2`` for multi-scale part layout. When ``pyramid_scales == 1``
    (single-scale ablation), Stage 2 uses ``stride=1`` to keep identical 2-block depth and head width
    without multi-scale spatial downsampling.
    """

    def __init__(self, in_dim: int = 1152, embed_dim: int = 1152, width: int = 256,
                 token_dropout: float = 0.15, head_dropout: float = 0.4, num_layers: int = 1,
                 use_coordconv: bool = True, use_cbam: bool = True, pyramid_scales: int = 2,
                 spatial_token_drop: bool = False):
        super().__init__()
        if pyramid_scales not in (1, 2):
            raise ValueError(f"pyramid_scales must be 1 or 2, got {pyramid_scales!r}")
        self.num_layers = num_layers
        self.use_coordconv = use_coordconv
        self.use_cbam = use_cbam
        self.pyramid_scales = pyramid_scales
        self.spatial_token_drop = spatial_token_drop

        self.layer_fusion = MultiLayerPatchFusion(in_dim, num_layers) if num_layers > 1 else None
        if token_dropout > 0:
            self.token_drop = SpatialTokenDropout(token_dropout) if spatial_token_drop else nn.Dropout2d(token_dropout)
        else:
            self.token_drop = nn.Identity()
        self.stem = nn.Sequential(
            _make_conv(in_dim, width, kernel_size=1, stride=1, padding=0, use_coordconv=use_coordconv),
            nn.BatchNorm2d(width),
            nn.GELU(),
            CBAM(width) if use_cbam else nn.Identity(),
        )
        self.stage1 = CoordConvBlock(width, width, stride=1,
                                     use_coordconv=use_coordconv, use_cbam=use_cbam)
        stage2_stride = 2 if pyramid_scales == 2 else 1
        self.stage2 = CoordConvBlock(width, width, stride=stage2_stride,
                                     use_coordconv=use_coordconv, use_cbam=use_cbam)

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
