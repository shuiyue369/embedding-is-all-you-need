"""Overlapping cosine scan of a learned memory matrix.

The activation code a is the convolution kernel and the memory matrix M1 is
the input. Channels of M1 are convolution groups so that M1 is never expanded
over the batch/token dimension.

The window norm is recomputed with autograd in every forward pass. It is not
detached, cached or EMA'd: detaching the denominator changes the optimisation
problem and encourages ||M1|| to grow without bound.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CosineScan(nn.Module):
    def __init__(
        self,
        C: int,
        m: int,
        n: int,
        s1: int,
        tau_max_mult: float = 4.0,
        output_activation: str = "none",
        partial_cos: bool = False,
    ):
        super().__init__()
        assert C > 0 and m > n > 0 and s1 > 0
        assert output_activation in ("none", "gelu")
        assert (m - n) % s1 == 0, f"m-n must be divisible by s1: {m}-{n} vs {s1}"
        self.C = int(C)
        self.m = int(m)
        self.n = int(n)
        self.s1 = int(s1)
        self.f = (m - n) // s1 + 1
        self.tau_max_mult = float(tau_max_mult)
        self.output_activation = output_activation
        self.partial_cos = bool(partial_cos)
        if self.partial_cos:
            self.tau_norm = nn.Parameter(torch.tensor(0.5))

        # Memory is a single [C,m,m] tensor for the whole forward pass.
        self.m1 = nn.Parameter(torch.empty(C, m, m))
        nn.init.normal_(self.m1, mean=0.0, std=0.02)

        # per-channel temperature; softplus(theta) == n at init
        theta0 = math.log(math.expm1(float(n)))
        self.theta = nn.Parameter(torch.full((C,), theta0))

    def tau(self) -> torch.Tensor:
        """Positive per-channel temperature, clamped to [1e-3, tau_max_mult*n]."""
        return F.softplus(self.theta).clamp(1e-3, self.tau_max_mult * self.n)

    def forward(
        self,
        a: torch.Tensor,
        return_aux: bool = False,
        tau_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """a: [BT,n,n] -> r: [BT,C,f,f].

        The channel layout is critical:
            w = a.unsqueeze(0).expand(C, BT, n, n).reshape(C*BT, 1, n, n)
        gives output channel index c*BT+b, hence view(C, BT, ...). Reversing
        the expand order silently scrambles batch and channel.
        """
        if a.dim() != 3:
            raise ValueError(f"a must be [BT,n,n], got {tuple(a.shape)}")
        BT, n, n2 = a.shape
        assert n == self.n and n2 == self.n, (n, n2, self.n)
        assert BT > 0
        f = self.f

        w = a.unsqueeze(0).expand(self.C, BT, n, n).reshape(self.C * BT, 1, n, n)
        num = F.conv2d(self.m1.unsqueeze(0), w, stride=self.s1, groups=self.C)
        num = num.view(self.C, BT, f, f).permute(1, 0, 2, 3)
        assert num.shape == (BT, self.C, f, f), num.shape

        # Denominator in fp32 even under bf16 autocast.
        den_a = a.float().flatten(1).norm(dim=-1).clamp_min(1e-8)
        ones = torch.ones(
            self.C, 1, n, n, device=self.m1.device, dtype=torch.float32
        )
        # Explicitly disable autocast for the window norm: this is the
        # gradient-sensitive denominator and must stay fp32.
        with torch.autocast(device_type=self.m1.device.type, enabled=False):
            m1_f = self.m1.float()
            win_sq = F.conv2d(
                m1_f.pow(2).unsqueeze(0), ones, stride=self.s1, groups=self.C
            )
            win_norm = (win_sq + 1e-8).sqrt()
        assert win_norm.shape == (1, self.C, f, f), win_norm.shape

        if self.partial_cos:
            tau_norm = self.tau_norm.clamp(0.0, 1.0)
            den_k = win_norm.pow(tau_norm)
        else:
            den_k = win_norm
        cos = num.float() / (den_a[:, None, None, None] * den_k)
        tau = self.tau().to(dtype=cos.dtype)
        r = cos * tau.view(1, self.C, 1, 1) * float(tau_scale)
        if self.output_activation == "gelu":
            r = F.gelu(r)

        if return_aux:
            return r, {
                "num": num,
                "cos": cos,
                "den_a": den_a,
                "win_norm": win_norm,
                "tau": tau,
            }
        return r, None

    @torch.no_grad()
    def tau_values(self) -> torch.Tensor:
        return self.tau().detach().clone()
