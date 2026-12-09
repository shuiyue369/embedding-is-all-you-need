"""Response-map convolutional backbone with shape-adaptive head.

Resolution chain for the baseline (f=31):
    31 -> 16 -> 8 -> 4 -> pixel_shuffle(4) -> 16x16

For s1=16 (f=16) the same stage stack sees:
    16 -> 8 -> 4 -> 2 -> pixel_shuffle(8) -> 16x16

The head width is always r*r where r = n // final_res, never hard-coded.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _down_res(r: int) -> int:
    # Conv2d(k=3, stride=2, padding=1): floor((r + 2 - 3)/2) + 1
    return (r - 1) // 2 + 1


def _lcn(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none":
        return x
    mean = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    if mode == "subtract_only":
        return x - mean
    assert mode == "full", mode
    var = F.avg_pool2d(x * x, 3, stride=1, padding=1, count_include_pad=False) - mean * mean
    std = (var.clamp_min(0.0) + 1e-5).sqrt()
    return (x - mean) / std


class MBBlock(nn.Module):
    """Inverted residual block, expansion e=2, all conv biases False."""

    def __init__(self, channels: int, kernel: int, e: int = 2):
        super().__init__()
        assert channels % 8 == 0, f"GroupNorm(8) needs channels%8==0, got {channels}"
        hidden = channels * e
        assert hidden % 8 == 0, hidden
        self.pw1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.norm1 = nn.GroupNorm(8, hidden)
        self.dw = nn.Conv2d(
            hidden, hidden, kernel, padding=kernel // 2, groups=hidden, bias=False
        )
        self.norm2 = nn.GroupNorm(8, hidden)
        self.pw2 = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw1(x)
        h = F.gelu(self.norm1(h))
        h = self.dw(h)
        h = F.gelu(self.norm2(h))
        h = self.pw2(h)
        return x + h


class AdditiveBlock(nn.Module):
    """A3 block: depthwise conv + GN + GELU + residual, no pointwise mixing."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        assert channels % 8 == 0
        self.dw = nn.Conv2d(
            channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False
        )
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + F.gelu(self.norm(self.dw(x)))


class Down(nn.Module):
    """Baseline downsampling: DW3x3(stride2) or maxpool -> 1x1 -> GN -> GELU."""

    def __init__(self, c_in: int, c_out: int, use_maxpool: bool = False):
        super().__init__()
        assert c_in % 8 == 0 and c_out % 8 == 0
        if use_maxpool:
            self.dw = nn.MaxPool2d(3, stride=2, padding=1)
        else:
            self.dw = nn.Conv2d(
                c_in, c_in, 3, stride=2, padding=1, groups=c_in, bias=False
            )
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.norm = nn.GroupNorm(8, c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.pw(self.dw(x))))


class DownAdditive(nn.Module):
    """A3 downsampling: depthwise 3x3 stride 2 or maxpool, no channel change."""

    def __init__(self, channels: int, use_maxpool: bool = False):
        super().__init__()
        assert channels % 8 == 0
        if use_maxpool:
            self.dw = nn.MaxPool2d(3, stride=2, padding=1)
        else:
            self.dw = nn.Conv2d(
                channels, channels, 3, stride=2, padding=1, groups=channels, bias=False
            )
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.dw(x)))


class ResponseProcessor(nn.Module):
    def __init__(
        self,
        c_in: int,
        n: int,
        f: int,
        lcn_mode: str = "full",
        variant: str = "baseline",
        stage_channels: Sequence[int] = (32, 48, 64, 64),
        depths: Sequence[int] = (2, 3, 4, 2),
        kernels: Sequence[int] = (3, 3, 7, 7),
        lcn_affine: bool = False,
        slot_gain_bias: bool = False,
        nms_sharpen: bool = False,
        down_maxpool: bool = False,
    ):
        super().__init__()
        assert c_in > 0 and n > 0 and f > 0
        assert lcn_mode in ("full", "subtract_only", "none")
        assert variant in ("baseline", "additive")
        assert len(stage_channels) == len(depths) == len(kernels) == 4
        self.c_in = int(c_in)
        self.n = int(n)
        self.f = int(f)
        self.lcn_mode = lcn_mode
        self.variant = variant
        self.lcn_affine = bool(lcn_affine)
        self.slot_gain_bias = bool(slot_gain_bias)
        self.nms_sharpen = bool(nms_sharpen)
        self.down_maxpool = bool(down_maxpool)

        res_a = f
        res_b = _down_res(res_a)
        res_c = _down_res(res_b)
        res_d = _down_res(res_c)
        self.resolutions = (res_a, res_b, res_c, res_d)
        assert min(self.resolutions) >= 1, self.resolutions
        assert n % res_d == 0, (
            f"n={n} is not divisible by final_res={res_d}; cannot pixel_shuffle"
        )
        self.upscale = n // res_d
        self.head_channels = self.upscale * self.upscale

        channels = list(stage_channels)
        if variant == "additive":
            # Channel count stays at the response-map width (16) throughout.
            channels = [c_in, c_in, c_in, c_in]
            assert all(c == c_in for c in channels)
        assert all(c % 8 == 0 for c in channels), channels

        if variant == "baseline":
            self.stem = nn.Sequential(
                nn.Conv2d(c_in, channels[0], 1, bias=False),
                nn.GroupNorm(8, channels[0]),
                nn.GELU(),
            )
            self.stage_a = self._make_stage(channels[0], depths[0], kernels[0], variant)
            self.down1 = Down(channels[0], channels[1], use_maxpool=down_maxpool)
            self.stage_b = self._make_stage(channels[1], depths[1], kernels[1], variant)
            self.down2 = Down(channels[1], channels[2], use_maxpool=down_maxpool)
            self.stage_c = self._make_stage(channels[2], depths[2], kernels[2], variant)
            self.down3 = Down(channels[2], channels[3], use_maxpool=down_maxpool)
            self.stage_d = self._make_stage(channels[3], depths[3], kernels[3], variant)
        else:
            self.stem = nn.Sequential(nn.GroupNorm(8, c_in), nn.GELU())
            self.stage_a = self._make_stage(channels[0], depths[0], kernels[0], variant)
            self.down1 = DownAdditive(channels[0], use_maxpool=down_maxpool)
            self.stage_b = self._make_stage(channels[1], depths[1], kernels[1], variant)
            self.down2 = DownAdditive(channels[1], use_maxpool=down_maxpool)
            self.stage_c = self._make_stage(channels[2], depths[2], kernels[2], variant)
            self.down3 = DownAdditive(channels[2], use_maxpool=down_maxpool)
            self.stage_d = self._make_stage(channels[3], depths[3], kernels[3], variant)

        head_in = channels[3]
        self.head_pw = nn.Conv2d(head_in, self.head_channels, 1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(self.upscale)
        self.stage_channels = tuple(channels)

        if self.lcn_affine:
            self.lcn_gamma = nn.Parameter(torch.ones(1, c_in, 1, 1))
            self.lcn_beta = nn.Parameter(torch.zeros(1, c_in, 1, 1))
        if self.slot_gain_bias:
            res_d = self.resolutions[3]
            self.slot_gain = nn.Parameter(torch.ones(1, channels[3], res_d, res_d))
            self.slot_bias = nn.Parameter(
                torch.full((1, channels[3], res_d, res_d), -2.19)
            )

    @staticmethod
    def _make_stage(channels: int, depth: int, kernel: int, variant: str) -> nn.Sequential:
        block = MBBlock if variant == "baseline" else AdditiveBlock
        return nn.Sequential(*[block(channels, kernel) for _ in range(depth)])

    def forward_features(self, r: torch.Tensor) -> torch.Tensor:
        assert r.dim() == 4, r.shape
        bt, c, h, w = r.shape
        assert c == self.c_in and h == self.f and w == self.f, (
            f"expected [BT,{self.c_in},{self.f},{self.f}], got {tuple(r.shape)}"
        )
        assert bt > 0
        r = _lcn(r, self.lcn_mode)
        if self.lcn_affine:
            r = r * self.lcn_gamma + self.lcn_beta
        if self.nms_sharpen:
            local_max = F.max_pool2d(r, 3, stride=1, padding=1)
            r = r * (local_max == r).to(r.dtype)
        h = self.stem(r)
        h = self.stage_a(h)
        assert h.shape[-2:] == (self.resolutions[0], self.resolutions[0]), h.shape
        h = self.down1(h)
        assert h.shape[-2:] == (self.resolutions[1], self.resolutions[1]), h.shape
        h = self.stage_b(h)
        h = self.down2(h)
        assert h.shape[-2:] == (self.resolutions[2], self.resolutions[2]), h.shape
        h = self.stage_c(h)
        h = self.down3(h)
        assert h.shape[-2:] == (self.resolutions[3], self.resolutions[3]), h.shape
        h = self.stage_d(h)
        assert h.shape[1] == self.stage_channels[3], h.shape
        if self.slot_gain_bias:
            h = F.gelu(h - self.slot_bias) * self.slot_gain
        return h

    def head(self, h: torch.Tensor) -> torch.Tensor:
        y = self.pixel_shuffle(self.head_pw(h))
        assert y.shape[1] == 1 and y.shape[-2:] == (self.n, self.n), y.shape
        return y

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(r))
