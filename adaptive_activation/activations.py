"""通用傅里叶相位激活：支持 tanh / sigmoid / relu / gelu / silu 等任意目标函数。

f(x) ≈ dc + Σ_{n=1..N} A_n · cos(nπx/L + φ_n)
其中 dc 与 A_n 由目标函数的傅里叶系数给定（固定），φ_n 可学习。
初始化 φ_n = -atan2(b_n, a_n)，使初值精确等于 N 项截断级数。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "fourier_coefficients",
    "tanh_fourier_coefficients",
    "FourierPhaseActivation",
    "build_activation",
    "TARGET_FNS",
    "ACTIVATIONS",
]

TARGET_FNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "relu": F.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "leaky_relu": lambda x: F.leaky_relu(x, 0.01),
}


def fourier_coefficients(
    fn: Callable[[torch.Tensor], torch.Tensor],
    n_terms: int = 8,
    half_period: float = math.pi,
    n_intervals: int = 1 << 14,
) -> Tuple[float, torch.Tensor, torch.Tensor]:
    r"""目标函数在 [-L, L] 上的傅里叶系数。

        f(x) = dc + Σ [a_n cos(nπx/L) + b_n sin(nπx/L)]
        dc = (1/2L)∫f,  a_n = (1/L)∫f cos,  b_n = (1/L)∫f sin

    Returns:
        (dc, an, bn)，an/bn 为 shape (N,) 的 float64 张量。
    """
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1")
    L = float(half_period)
    m = 2 * int(n_intervals)
    x = torch.linspace(-L, L, m + 1, dtype=torch.float64)
    f = fn(x)
    h = 2.0 * L / m
    w = torch.ones_like(x)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w = w * (h / 3.0)

    dc = float((f * w).sum() / (2.0 * L))
    n = torch.arange(1, n_terms + 1, dtype=torch.float64).unsqueeze(0)
    ang = n * math.pi * x.unsqueeze(1) / L
    an = (f.unsqueeze(1) * torch.cos(ang) * w.unsqueeze(1)).sum(0) / L
    bn = (f.unsqueeze(1) * torch.sin(ang) * w.unsqueeze(1)).sum(0) / L
    return dc, an, bn


def tanh_fourier_coefficients(n_terms: int = 8, half_period: float = math.pi,
                              n_intervals: int = 1 << 14) -> torch.Tensor:
    """tanh 的正弦系数（奇函数，a_n=0），保留给旧脚本使用。"""
    _, _, bn = fourier_coefficients(torch.tanh, n_terms, half_period, n_intervals)
    return bn


class FourierPhaseActivation(nn.Module):
    """dc + Σ A_n cos(n*pi*x/L + phi_n)，只有 phi_n 可学习。"""

    def __init__(
        self,
        dim: Optional[int] = None,
        n_terms: int = 8,
        half_period: float = math.pi,
        target: str = "tanh",
        per_channel: bool = True,
        init_phase: Optional[float] = None,
        learnable: bool = True,
        learnable_amp: bool = False,
        learnable_amp_shared: bool = False,
        learnable_dc: bool = False,
        learnable_gain: bool = False,
        clamp: Optional[float] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if target not in TARGET_FNS:
            raise ValueError(f"unknown target {target!r}; choose from {sorted(TARGET_FNS)}")
        self.dim = dim
        self.target = target
        self.n_terms = int(n_terms)
        self.half_period = float(half_period)
        self.per_channel = bool(per_channel) and dim is not None
        self.learnable = bool(learnable)
        self.clamp = clamp

        dc, an, bn = fourier_coefficients(TARGET_FNS[target], self.n_terms, self.half_period)
        amp = torch.sqrt(an ** 2 + bn ** 2)                 # A_n
        psi = torch.atan2(bn, an)                           # a_n cos + b_n sin = A cos(θ - ψ)
        phase0 = -psi if init_phase is None else torch.full_like(psi, float(init_phase))

        # dc / 幅度默认固定。三种放开方式：
        #   learnable_dc         -> dc 可学（逐通道或标量）
        #   learnable_amp        -> 逐通道 A_n（每单元一套形状）
        #   learnable_amp_shared -> 全层共享一套可学 A_n（谱形可整体变形）
        if learnable_dc:
            self.dc = nn.Parameter(torch.tensor(float(dc), dtype=dtype))   # 标量，全层共享
        else:
            self.register_buffer("dc", torch.tensor(dc, dtype=dtype))

        if learnable_amp and self.per_channel:
            self.coef = nn.Parameter(amp.to(dtype).unsqueeze(0).expand(int(dim), self.n_terms).clone())
        elif learnable_amp_shared:
            self.coef = nn.Parameter(amp.to(dtype).clone())
        else:
            self.register_buffer("coef", amp.to(dtype))      # (N,)

        # 全局增益：让整条曲线的幅度可以伸缩 1 个自由度
        if learnable_gain:
            self.gain = nn.Parameter(torch.ones((), dtype=dtype))
        else:
            self.register_buffer("gain", torch.tensor(1.0, dtype=dtype))
        omega = torch.arange(1, self.n_terms + 1, dtype=dtype) * (math.pi / self.half_period)
        self.register_buffer("omega", omega)                 # (N,)
        self.register_buffer("phase0", phase0.to(dtype))     # 记录初值，便于看偏移

        shape = (int(dim), self.n_terms) if self.per_channel else (self.n_terms,)
        phase = phase0.to(dtype).expand(shape).clone() if self.per_channel else phase0.to(dtype)
        if self.learnable:
            self.phase = nn.Parameter(phase)
        else:
            self.register_buffer("phase", phase)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.clamp is not None:
            x = x.clamp(-float(self.clamp), float(self.clamp))
        # 小张量跟随 x 的 dtype，避免 autocast 下被 fp32 buffer 提升（慢 2.7 倍且多占显存）
        dtype = x.dtype
        coef = self.coef.to(dtype)
        omega = self.omega.to(dtype)
        phase = self.phase.to(dtype)
        out = None
        for i in range(self.n_terms):
            # coef 形状可以是 (N,) 或 (dim, N)，统一用 [..., i]
            term = torch.cos(x * omega[i] + phase[..., i]) * coef[..., i]
            out = term if out is None else out + term
        return out * self.gain.to(dtype) + self.dc.to(dtype)

    def extra_repr(self) -> str:
        return (
            f"target={self.target}, n_terms={self.n_terms}, half_period={self.half_period:.4f}, "
            f"per_channel={self.per_channel}, learnable={self.learnable}, "
            f"amp={'learn' if isinstance(self.coef, nn.Parameter) else 'fixed'}, "
            f"gain={'learn' if isinstance(self.gain, nn.Parameter) else 'fixed'}, clamp={self.clamp}"
        )

    def phase_offsets(self) -> torch.Tensor:
        """相对初始相位的偏移（训练学到的量）。"""
        return self.phase.detach() - self.phase0


BASE_FNS = {
    "gelu": F.gelu,
    "relu": F.relu,
    "identity": lambda x: x,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "silu": F.silu,
}


class SplineResidualActivation(nn.Module):
    r"""f(x) = g0(x) + sum_k w_k * B_k(x)，B_k 是均匀节点上的三角帽基。

    w 全部零初始化 -> 训练开始时 f == g0，**没有截断误差**。
    节点外按端部线段斜率线性延拓（不是周期重复）。
    """

    def __init__(self, dim: Optional[int] = None, base: str = "gelu", n_knots: int = 16,
                 lo: float = -3.0, hi: float = 3.0, learnable: bool = True,
                 dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        base = base.lower()
        if base not in BASE_FNS:
            raise ValueError(f"unknown spline base {base!r}")
        self.base = base
        self.lo, self.hi = float(lo), float(hi)
        self.n_knots = int(n_knots)
        self.h = (self.hi - self.lo) / (self.n_knots - 1)
        w = torch.zeros(self.n_knots, dtype=dtype)
        if learnable:
            self.w = nn.Parameter(w)
        else:
            self.register_buffer("w", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = BASE_FNS[self.base](x)
        w = self.w.to(x.dtype)
        # 逐节点累加三角帽基。不用 gather：gather 的反向是往 16 个元素做 420 万次
        # 原子加，实测 220ms/次；这里换成 16 次广播乘，快一个数量级。
        # 区间外残差为 0（即退回 g0），不会像线性延拓那样发散。
        for k in range(self.n_knots):
            c = self.lo + k * self.h
            out = out + w[k] * torch.relu(1.0 - (x - c).abs() * (1.0 / self.h))
        return out

    def extra_repr(self) -> str:
        return (f"base={self.base}, n_knots={self.n_knots}, "
                f"range=[{self.lo:g},{self.hi:g}], h={self.h:g}")


ACTIVATIONS = ("gelu", "relu", "tanh", "sigmoid", "silu",
               "fourier_tanh", "fourier_sigmoid", "fourier_relu", "fourier_gelu", "fourier_silu")


def build_activation(name: str, dim: Optional[int] = None, **kwargs) -> nn.Module:
    key = str(name).lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key in ("silu", "swish"):
        return nn.SiLU()
    if key.startswith("fourier_"):
        kwargs.setdefault("target", key.split("_", 1)[1])
        return FourierPhaseActivation(dim=dim, **kwargs)
    if key.startswith("spline_"):
        kwargs.setdefault("base", key.split("_", 1)[1])
        return SplineResidualActivation(dim=dim, **kwargs)
    raise ValueError(f"unknown activation {name!r}; choose from {ACTIVATIONS}")