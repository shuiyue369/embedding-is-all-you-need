# -*- coding: utf-8 -*-
"""从零训练小模型：SiLU 基线 vs SiLU+可学习(线性项+4正弦)。同 seed、同数据顺序、同 token 预算。"""
import argparse, json, math, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smallmodel import SmallLM
from official_train import eval_docs, PAD, IGN, VOCAB
from act_probe import SineAct

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


def _mlp_with(self, x, _act):
    h = self.n2(x)
    y = torch.einsum("btjd,ijd->btid", h, self.B)
    if self.mlp_bias:
        g = _act(self.gate_proj(y) + self.bg) * (self.up_proj(y) + self.bu)
        return self.down_proj(g) + self.bd
    g = _act(self.gate_proj(y)) * self.up_proj(y)
    return self.down_proj(g)


class AffineAct(nn.Module):
    """对照：只有 s*x+b，没有正弦。用来判断增益来自"波"还是来自"偏置/斜率"。"""
    def __init__(self, width=None):
        super().__init__()
        self.s = nn.Parameter(torch.zeros(1))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        return (F.silu(xf) + self.s * xf + self.b).to(dt)

    def state(self):
        return {"s": self.s.detach().cpu().tolist(), "b": self.b.detach().cpu().tolist()}


class SoftMixAct(nn.Module):
    """逐通道 4 选 1（凸组合）：pi = softmax(theta)，sum(pi)=1。
       a_j(x) = pi_j0*SiLU + pi_j1*tanh + pi_j2*GELU + pi_j3*ReLU"""
    NAMES = ("silu", "tanh", "gelu", "relu")

    def __init__(self, width, init="silu"):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(width, 4))
        if init == "silu":
            with torch.no_grad():
                self.theta[:, 0] = 6.0     # 初始几乎全选 SiLU
        # init="uniform" -> theta=0 -> pi 各 0.25，所有激活从第 0 步就有梯度

    def pi(self):
        return torch.softmax(self.theta, -1)

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        p = self.pi()
        out = (p[:, 0] * F.silu(xf) + p[:, 1] * torch.tanh(xf)
               + p[:, 2] * F.gelu(xf) + p[:, 3] * torch.relu(xf))
        return out.to(dt)

    def stats(self):
        with torch.no_grad():
            p = self.pi().float().cpu().numpy()
            ent = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1).mean()
            arg = p.argmax(1)
            hist = [int((arg == k).sum()) for k in range(4)]
            return {"entropy": float(ent), "argmax_hist": hist, "n": int(p.shape[0]),
                    "frac_silu": float(p[:, 0].mean()), "p_mean": p.mean(0).round(4).tolist()}

    def state(self):
        return {"theta": self.theta.detach().float().cpu().tolist()}


class RBFAct(nn.Module):
    """局部基激活：a(x) = sum_k A_k * exp(-(x-mu_k)^2 / (2 sigma_k^2))
    每个基只在一个区间非零 -> 可以"只激活某段输入、其余忽略"。
    A 用最小二乘拟合 SiLU 初始化，所以第 0 步 ≈ 基线。"""
    def __init__(self, width=None, K=8, lo=-5.5, hi=3.5, sigma=0.6):
        super().__init__()
        mu = torch.linspace(lo, hi, K)
        self.mu = nn.Parameter(mu)
        self.logs = nn.Parameter(torch.full((K,), math.log(sigma)))
        g = torch.linspace(lo - 1.0, hi + 1.0, 1201)
        M = torch.exp(-(g[None, :] - mu[:, None]) ** 2 / (2 * sigma ** 2))     # (K, G)
        y = (g * torch.sigmoid(g)).unsqueeze(1)
        A = torch.linalg.lstsq(M.t(), y).solution.squeeze(1)
        self.A = nn.Parameter(A)

    def forward(self, x):
        # 逐项累加，不构造 (...,K) 的大张量：显存降到 1/K
        dt = x.dtype
        xf = x.float()
        s = torch.exp(self.logs)
        out = None
        for k in range(self.mu.numel()):
            d = (xf - self.mu[k]) / s[k]
            t = torch.exp(-0.5 * d * d) * self.A[k]
            out = t if out is None else out + t
        return out.to(dt)

    def state(self):
        return {"mu": self.mu.detach().cpu().tolist(),
                "sigma": torch.exp(self.logs).detach().cpu().tolist(),
                "A": self.A.detach().cpu().tolist()}


class RBFActPC(nn.Module):
    """逐通道局部基激活：每个通道一套 (mu, sigma, A)，共 3*K 个数/通道。
       算力和"每层一套"完全一样（都是 K 次 exp/元素），只是参数和梯度分开了。"""
    def __init__(self, width, K=8, lo=-5.5, hi=3.5, sigma=0.6):
        super().__init__()
        mu1 = torch.linspace(lo, hi, K)
        self.mu = nn.Parameter(mu1.unsqueeze(0).repeat(width, 1).contiguous())      # (W,K)
        self.logs = nn.Parameter(torch.full((width, K), math.log(sigma)))
        g = torch.linspace(lo - 1.0, hi + 1.0, 1201)
        M = torch.exp(-(g[None, :] - mu1[:, None]) ** 2 / (2 * sigma ** 2))         # (K,G)
        y = (g * torch.sigmoid(g)).unsqueeze(1)
        A = torch.linalg.lstsq(M.t(), y).solution.squeeze(1)                        # (K,)
        self.A = nn.Parameter(A.unsqueeze(0).repeat(width, 1).contiguous())

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        s = torch.exp(self.logs)
        out = None
        for k in range(self.mu.shape[1]):
            d = (xf - self.mu[:, k]) / s[:, k]
            t = torch.exp(-0.5 * d * d) * self.A[:, k]
            out = t if out is None else out + t
        return out.to(dt)

    def stats(self):
        with torch.no_grad():
            A = self.A.detach().float()
            mu = self.mu.detach().float()
            return {"A_abs_mean": float(A.abs().mean()),
                    "A_std_between_channels": float(A.std(0).mean()),
                    "mu_std_between_channels": float(mu.std(0).mean()),
                    "zero_channels": int((A.abs().sum(1) < 1e-3).sum())}

    def state(self):
        return {"mu": self.mu.detach().float().cpu().tolist(),
                "sigma": torch.exp(self.logs).detach().float().cpu().tolist(),
                "A": self.A.detach().float().cpu().tolist()}


class LinSineSpike(nn.Module):
    """a(x) = c*x + d + sum_k A_k sin(w_k x + phi_k) + sum_j B_j exp(-(x-nu_j)^2/(2 tau_j^2))

    线性项保证 |x| 很大时严格线性 —— 不会出现"基只铺到 5.5，外面没有可学参数"的问题。
    初值仍用最小二乘拟合 SiLU（所以和之前几条臂可比），但尾巴由 c*x 承担。"""
    def __init__(self, width=None, ns=2, nb=2, w=(1.0, 2.0), nu=(-1.0, 1.0), tau=1.2,
                 lo=-6.0, hi=6.0, c_mode="sym", cap=0.0):
        super().__init__()
        g = torch.linspace(lo, hi, 1201)
        cols = [g, torch.ones_like(g)]
        for k in range(ns):
            cols += [torch.sin(w[k] * g), torch.cos(w[k] * g)]
        for j in range(nb):
            cols.append(torch.exp(-0.5 * ((g - nu[j]) / tau) ** 2))
        M = torch.stack(cols, 1)
        y = g * torch.sigmoid(g)
        coef = torch.linalg.lstsq(M, y.unsqueeze(1)).solution.squeeze(1)
        # 斜率限制在 (0,1]：sigmoid 保证不超过 1（即"不放大"）
        c0 = float(coef[0].clamp(0.02, 0.98))
        self.c_mode = c_mode
        if c_mode == "sym":
            self.raw_c = nn.Parameter(torch.tensor(math.log(c0 / (1 - c0))))
        else:
            self.raw_cpos = nn.Parameter(torch.tensor(math.log(0.9 / 0.1)))
            self.raw_cneg = nn.Parameter(torch.tensor(math.log(0.05 / 0.95)))
        self.c0 = c0
        self.cap = cap
        self.d = nn.Parameter(coef[1].clone())
        As, ph = [], []
        for k in range(ns):
            aa, bb = coef[2 + 2 * k], coef[3 + 2 * k]
            As.append((aa ** 2 + bb ** 2).sqrt()); ph.append(torch.atan2(bb, aa))
        self.As = nn.Parameter(torch.stack(As))
        self.phis = nn.Parameter(torch.stack(ph))
        self.B = nn.Parameter(coef[2 + 2 * ns:2 + 2 * ns + nb].clone())
        self.nu = nn.Parameter(torch.tensor(nu, dtype=torch.float32))
        self.logtau = nn.Parameter(torch.full((nb,), math.log(tau)))
        self.register_buffer("w", torch.tensor(w, dtype=torch.float32))
        self.lo, self.hi = lo, hi

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        if self.c_mode == "sym":
            out = torch.sigmoid(self.raw_c) * xf + self.d
        else:
            cp = torch.sigmoid(self.raw_cpos)
            cn = torch.sigmoid(self.raw_cneg)
            out = torch.where(xf > 0, cp, cn) * xf + self.d
        for k in range(self.w.numel()):
            out = out + self.As[k] * torch.sin(self.w[k] * xf + self.phis[k])
        for j in range(self.B.numel()):
            tau = torch.exp(self.logtau[j])
            out = out + self.B[j] * torch.exp(-0.5 * ((xf - self.nu[j]) / tau) ** 2)
        if self.cap > 0:
            # 光滑上界：y = raw - softplus(raw - cap)，恒 < cap，且在 raw<<cap 处 ≈ raw
            out = out - torch.nn.functional.softplus(out - self.cap)
        return out.to(dt)

    def state(self):
        cval = (float(torch.sigmoid(self.raw_c)) if self.c_mode == "sym"
                else (float(torch.sigmoid(self.raw_cpos)), float(torch.sigmoid(self.raw_cneg))))
        return {"c": cval, "d": float(self.d),
                "A": self.As.detach().cpu().tolist(), "phi": self.phis.detach().cpu().tolist(),
                "B": self.B.detach().cpu().tolist(), "nu": self.nu.detach().cpu().tolist(),
                "tau": torch.exp(self.logtau).detach().cpu().tolist(), "w": self.w.tolist()}


class WinResFourier(nn.Module):
    """加窗残差傅里叶（Kimi 建议的形式）：
        a(x) = SiLU(x) + w(x) * sum_{k=1..K} [a_k cos(k w0 z) + b_k sin(k w0 z)]
        z = (x - mu)/s
        w(x) = exp(1 - 1/(1 - q^2))  for |q|<1,  q=(x-muw)/sw；窗外恒 0
    系数零初始化 -> 第 0 步**逐位等于 SiLU**；窗外严格退回 SiLU（右尾无界线性）。"""
    def __init__(self, width=None, K=4, w0=math.pi, mu=-0.86, s=1.38,
                 win=True, muw=-0.5, sw=5.5, init="equal", val=0.05):
        super().__init__()
        self.K, self.w0, self.mu, self.s = K, w0, mu, s
        self.win, self.muw, self.sw = win, muw, sw
        # init:
        #   zero    -> 全 0，初始严格 = SiLU
        #   equal   -> 每个系数同一个非零值（均分）
        #   project -> 先定义同一个初始残差函数 r0(x)=val*Σ[cos+sin]（不加窗），
        #              再用最小二乘投影到"当前窗口"的基上，保证函数空间里初值一致
        with torch.no_grad():
            if init == "project":
                g = torch.linspace(-8.0, 7.0, 601)
                zz = (g - mu) / s
                tgt = torch.zeros_like(g)
                for k in range(1, K + 1):
                    tgt = tgt + val * (torch.cos(k * w0 * zz) + torch.sin(k * w0 * zz))
                cols = []
                for k in range(1, K + 1):
                    cols += [torch.cos(k * w0 * zz), torch.sin(k * w0 * zz)]
                Bm = torch.stack(cols, 1)                       # (G, 2K)
                if win:
                    q = (g - muw) / sw
                    qq = (q * q).clamp(max=1.0 - 1e-6)
                    ww = torch.exp(1.0 - 1.0 / (1.0 - qq)) * (q.abs() < 1).float()
                    Bm = Bm * ww[:, None]
                co = torch.linalg.lstsq(Bm, tgt.unsqueeze(1)).solution.squeeze(1)
                a0, b0 = co[:K], co[K:]
            elif init == "equal":
                a0 = torch.full((K,), val); b0 = torch.full((K,), val)
            else:
                a0 = torch.zeros(K); b0 = torch.zeros(K)
            self.a = nn.Parameter(a0.clone())
            self.b = nn.Parameter(b0.clone())

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        z = (xf - self.mu) / self.s
        corr = 0.0
        for k in range(1, self.K + 1):
            arg = k * self.w0 * z
            corr = corr + self.a[k - 1] * torch.cos(arg) + self.b[k - 1] * torch.sin(arg)
        if self.win:
            q = (xf - self.muw) / self.sw
            qq = (q * q).clamp(max=1.0 - 1e-6)
            w = torch.exp(1.0 - 1.0 / (1.0 - qq)) * (q.abs() < 1).float()
            corr = w * corr
        return (torch.nn.functional.silu(xf) + corr).to(dt)

    def state(self):
        return {"a": self.a.detach().cpu().tolist(), "b": self.b.detach().cpu().tolist(),
                "K": self.K, "w0": self.w0, "mu": self.mu, "s": self.s,
                "win": self.win, "muw": self.muw, "sw": self.sw}


class FrozenBasePlusHat(nn.Module):
    """E1：冻结的平滑底座（傅里叶 D 的曲线）+ 可学习的帽子基残差 LUT。
        a(x) = a_D(x) + r(x),  a_D 完全冻结,  r = 帽子基插值(v), 区间外 r≡0"""
    def __init__(self, width=None, K=64, lo=-6.0, hi=3.0, v0=0.0):
        super().__init__()
        self.lo, self.hi, self.K = lo, hi, K
        self.register_buffer("knots", torch.linspace(lo, hi, K))
        # 底座参数（稍后由 --load-acts 填入）
        self.register_buffer("a", torch.zeros(4))
        self.register_buffer("b", torch.zeros(4))
        self.register_buffer("w0", torch.tensor(math.pi))
        self.register_buffer("mu", torch.tensor(-0.86))
        self.register_buffer("sg", torch.tensor(1.38))
        self.register_buffer("muw", torch.tensor(-0.5))
        self.register_buffer("sw", torch.tensor(5.5))
        self.win = True
        if v0:
            _t = torch.linspace(0.0, 1.0, K)
            self.v = nn.Parameter(float(v0) * torch.sin(math.pi * _t))   # 平滑拱形，两端为 0
        else:
            self.v = nn.Parameter(torch.zeros(K))

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        z = (xf - self.mu) / self.sg
        corr = 0.0
        for k in range(1, self.a.numel() + 1):
            arg = k * self.w0 * z
            corr = corr + self.a[k - 1] * torch.cos(arg) + self.b[k - 1] * torch.sin(arg)
        if self.win:
            q = (xf - self.muw) / self.sw
            qq = (q * q).clamp(max=1.0 - 1e-6)
            corr = torch.exp(1.0 - 1.0 / (1.0 - qq)) * (q.abs() < 1).float() * corr
        base = torch.nn.functional.silu(xf) + corr
        # 帽子基残差：结点均匀 -> 用算术索引，避免 searchsorted（那是主要瓶颈）
        pos = (xf - self.lo) * ((self.K - 1) / (self.hi - self.lo))
        idx = pos.floor().clamp_(0, self.K - 2).long()
        t = pos - idx.float()
        vv = self.v.float()
        r = vv[idx] * (1.0 - t) + vv[idx + 1] * t
        r = r * ((xf > self.lo) & (xf < self.hi)).float()
        return (base + r).to(dt)

    def state(self):
        return {"v": self.v.detach().cpu().tolist(), "a": self.a.tolist(), "b": self.b.tolist()}


class PerChannelLUT(nn.Module):
    """逐通道查表：结点 xk 共享，y 值是 (K, W)，每个通道一张表。无可学参数。"""
    def __init__(self, xk, yk):
        super().__init__()
        self.register_buffer("xk", xk.clone().float())
        self.register_buffer("yk", yk.clone().float())      # (K, W)

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        shp = xf.shape
        x2 = xf.reshape(-1, shp[-1])
        idx = torch.searchsorted(self.xk, x2) - 1
        idx = idx.clamp(0, self.xk.numel() - 2)
        col = torch.arange(shp[-1], device=xf.device)[None, :]
        x0 = self.xk[idx]; x1 = self.xk[idx + 1]
        y0 = self.yk[idx, col]; y1 = self.yk[idx + 1, col]
        out = y0 + (x2 - x0) / (x1 - x0) * (y1 - y0)
        return out.reshape(shp).to(dt)


class FixedLUT(nn.Module):
    """把任何 1-D 曲线烘焙成的分段线性查表（无可学参数）。"""
    def __init__(self, xk, yk):
        super().__init__()
        self.register_buffer("xk", xk.clone().float())
        self.register_buffer("yk", yk.clone().float())

    def forward(self, x):
        dt = x.dtype
        xf = x.contiguous().float()
        idx = torch.searchsorted(self.xk, xf) - 1
        idx = idx.clamp(0, self.xk.numel() - 2)
        x0 = self.xk[idx]; x1 = self.xk[idx + 1]
        y0 = self.yk[idx]; y1 = self.yk[idx + 1]
        return (y0 + (xf - x0) / (x1 - x0) * (y1 - y0)).to(dt)

    def state(self):
        return {"lut_xk": self.xk.cpu().tolist(), "lut_yk": self.yk.cpu().tolist()}


def rbf_curve(mu, sg, A, x):
    import numpy as _np
    out = _np.zeros_like(x)
    for k in range(len(mu)):
        out = out + A[k] * _np.exp(-0.5 * ((x - mu[k]) / sg[k]) ** 2)
    return out


def attach(m, inter, nharm, w0, per_channel=False, variant="sine", mix_init="silu", c_mode="sym", cap=0.0, win=True, win_mu=-0.5, win_s=5.5, fin="equal", v0=0.0):
    n_par = 0
    dev = next(m.parameters()).device
    for blk in m.blocks:
        if variant == "affine":
            act = AffineAct()
        elif variant == "mix":
            act = SoftMixAct(inter, init=mix_init)
        elif variant == "rbf":
            act = RBFAct()
        elif variant == "rbfpc":
            act = RBFActPC(inter)
        elif variant == "lss":
            act = LinSineSpike(c_mode=c_mode, cap=cap)
        elif variant == "hatd":
            act = FrozenBasePlusHat(K=nharm, v0=v0)
        elif variant == "fourier":
            act = WinResFourier(K=nharm, win=win, muw=win_mu, sw=win_s, init=fin  )
        else:
            act = SineAct(inter, nharm=nharm, w0=w0, per_channel=per_channel)
        act = act.to(dev)
        blk.act = act
        n_par += sum(p.numel() for p in act.parameters())
        blk.mlp = types.MethodType(lambda self, x, _a=act: _mlp_with(self, x, _a), blk)
    return n_par


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="silu", choices=["silu", "sine", "affine", "mix", "rbf", "rbfpc", "lss", "fourier", "hatd"])
    ap.add_argument("--mix-init", default="silu", choices=["silu", "uniform"])
    ap.add_argument("--cap", type=float, default=0.0, help="激活输出上界（0=不限）")
    ap.add_argument("--win", type=int, default=1, help="残差傅里叶是否加窗（1=加窗，0=全局）")
    ap.add_argument("--win-mu", type=float, default=-0.5, help="窗口中心")
    ap.add_argument("--win-s", type=float, default=5.5, help="窗口半宽")
    ap.add_argument("--fourier-init", default="equal", choices=["zero", "equal", "project"])
    ap.add_argument("--load-acts", default="", help="从 act_train.jsonl 里读某个 tag 的激活参数当初始值")
    ap.add_argument("--freeze-act", type=int, default=0, help="1 = 冻结激活参数（不再学习）")
    ap.add_argument("--v0", type=float, default=0.0, help="E1 帽子残差的初始幅度（0=全零）")
    ap.add_argument("--lut-from", default="", help="从某个 tag 的 RBF 曲线烘焙固定 LUT")
    ap.add_argument("--lut-k", type=int, default=32)
    ap.add_argument("--lut-lo", type=float, default=-6.0)
    ap.add_argument("--lut-hi", type=float, default=3.0)
    ap.add_argument("--c-mode", default="sym", choices=["sym", "asym"],
                    help="线性项斜率：sym 一个（<=1）；asym 左右各一个（都 <=1）")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--inter", type=int, default=704)
    ap.add_argument("--mlp-bias", action="store_true")
    ap.add_argument("--nharm", type=int, default=4)
    ap.add_argument("--w0", type=float, default=1.0)
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1, help="梯度累积步数（有效批 = batch*accum）")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-batches", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--dump-every", type=int, default=0, help="每 N 步把激活参数写进 dump 文件")
    ap.add_argument("--dump-file", default="results\\act_dump.jsonl")
    ap.add_argument("--freeze-after", type=int, default=0, help="第 N 步之后冻结激活参数（梯度置空，Adam 状态不动）")
    ap.add_argument("--save-every", type=int, default=0, help="每 N 步存断点（防驱动崩溃丢进度）")
    ap.add_argument("--resume-from", default="", help="从断点继续")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tr = np.load(os.path.join(DATA, "docs_mini.npy"), mmap_mode="r")
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    L = tr.shape[1]

    m = SmallLM(VOCAB, d=args.d, r=1, n_blocks=args.blocks, n_heads=args.heads, n_kv=2,
                hd=64, inter=args.inter, readout="res", mlp_bias=args.mlp_bias).to(dev)
    n_act = 0
    if args.variant in ("sine", "affine", "mix", "rbf", "rbfpc", "lss", "fourier", "hatd"):
        n_act = attach(m, args.inter, args.nharm, args.w0, args.per_channel, args.variant, args.mix_init, args.c_mode, args.cap, args.win, args.win_mu, args.win_s, args.fourier_init, args.v0)
    if args.load_acts:
        _rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "act_train.jsonl"),
                                             encoding="utf-8-sig") if l.strip()]
        _hit = [r for r in _rows if r["tag"] == args.load_acts]
        if _hit:
            _rec = _hit[-1]
            with torch.no_grad():
                for _blk, _st in zip(m.blocks, _rec["acts"]):
                    _blk.act.a.copy_(torch.tensor(_st["a"], dtype=torch.float32).view_as(_blk.act.a))
                    _blk.act.b.copy_(torch.tensor(_st["b"], dtype=torch.float32).view_as(_blk.act.b))
                    if "muw" in _st:
                        try:
                            _blk.act.muw, _blk.act.sw, _blk.act.win = _st["muw"], _st["sw"], _st["win"]
                        except Exception as _e:
                            print("  [load] 窗口参数跳过:", _e, flush=True)
            print("[load] 激活参数取自 %s（final val %.4f）" % (args.load_acts, _rec["evals"][-1]["val"]), flush=True)
            if args.freeze_act:
                for _blk in m.blocks:
                    _blk.act.a.requires_grad_(False)
                    _blk.act.b.requires_grad_(False)
                print("[freeze] 激活已冻结，只剩权重在学", flush=True)
        else:
            print("[load] 找不到 tag=%s" % args.load_acts, flush=True)
    if args.lut_from:
        import numpy as _np
        _rows = [json.loads(l) for l in open(os.path.join(HERE, "..", "results", "act_train.jsonl"),
                                             encoding="utf-8-sig") if l.strip()]
        _hit = [r for r in _rows if r["tag"] == args.lut_from]
        _rec = _hit[-1]
        _xs = _np.linspace(args.lut_lo, args.lut_hi, args.lut_k)
        _xt = torch.tensor(_xs, dtype=torch.float32)
        _dev = next(m.parameters()).device
        for _blk, _st in zip(m.blocks, _rec["acts"]):
            _mu = _np.array(_st["mu"]); _sg = _np.array(_st["sigma"]); _A = _np.array(_st["A"])
            if _mu.ndim == 2:                      # 逐通道： (W, K)
                _yk = _np.stack([rbf_curve(_mu[w], _sg[w], _A[w], _xs) for w in range(_mu.shape[0])], 1)
                _lut = PerChannelLUT(_xt, torch.tensor(_yk, dtype=torch.float32)).to(_dev)
            else:                                  # 每层一套
                _y = rbf_curve(_mu, _sg, _A, _xs)
                _lut = FixedLUT(_xt, torch.tensor(_y, dtype=torch.float32)).to(_dev)
            _blk.act = _lut
            _blk.mlp = types.MethodType(lambda self, x, _a=_lut: _mlp_with(self, x, _a), _blk)
        print("[lut] 从 %s 烘焙 %d 结 LUT，区间 [%.1f, %.1f]（无可学参数）"
              % (args.lut_from, args.lut_k, args.lut_lo, args.lut_hi), flush=True)
    n_par = sum(p.numel() for p in m.parameters())
    print("tag=%s variant=%s params=%s act_params=%d d=%d blocks=%d inter=%d B=%d L=%d" % (
        args.tag, args.variant, format(n_par, ","), n_act, args.d, args.blocks, args.inter,
        args.batch, L), flush=True)

    act_params = [p for blk in m.blocks if hasattr(blk, "act") for p in blk.act.parameters()]
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, fused=(dev == "cuda"))

    if args.bench:
        m.train()
        ids = torch.as_tensor(np.asarray(tr[:args.batch]), dtype=torch.long).to(dev)
        lab = ids.clone(); lab[ids == PAD] = IGN
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                l = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
            l.backward()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(args.bench):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                l = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
            l.backward(); opt.step()
        torch.cuda.synchronize()
        dt = (time.time() - t0) / args.bench
        print("  %.3f s/step  %.0f tok/s  peak %.2f GB  (1.1M tok = %.1f min)" % (
            dt, args.batch * (L - 1) / dt, torch.cuda.max_memory_allocated() / 2**30,
            1.1e6 / (args.batch * (L - 1) / dt) / 60), flush=True)
        return

    start = 0
    if args.resume_from and os.path.exists(args.resume_from):
        ck2 = torch.load(args.resume_from, map_location=dev, weights_only=False)
        m.load_state_dict(ck2["model"])
        opt.load_state_dict(ck2["opt"])
        start = int(ck2.get("step", 0))
        print("[resume] 从第 %d 步继续" % start, flush=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    rec = {"tag": args.tag, "variant": args.variant, "params": n_par, "act_params": n_act,
           "d": args.d, "blocks": args.blocks, "inter": args.inter, "batch": args.batch,
           "steps": args.steps, "lr": args.lr, "seed": args.seed, "evals": []}
    for st in range(start + 1, args.steps + 1):
        if st <= args.warmup:
            lr = args.lr * st / args.warmup
        else:
            p = (st - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _a in range(args.accum):
            idx = rng.integers(0, len(tr), args.batch)
            ids = torch.as_tensor(np.asarray(tr[idx]), dtype=torch.long).to(dev)
            lab = ids.clone(); lab[ids == PAD] = IGN
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                loss = F.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
            (loss / args.accum).backward()
        if args.freeze_after and st > args.freeze_after:
            for p in act_params:
                p.grad = None
        torch.nn.utils.clip_grad_norm_(m.parameters(), args.clip)
        opt.step()
        if args.freeze_after and st == args.freeze_after:
            print("  [freeze] 第 %d 步冻结激活参数（%d 个）" % (st, len(act_params)), flush=True)
        if args.save_every and st % args.save_every == 0:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "step": st},
                       os.path.join(HERE, "..", "results", "_ckpt_%s.pt" % args.tag))
        if args.dump_every and st % args.dump_every == 0 and act_params:
            with open(args.dump_file, "a", encoding="utf-8") as fd:
                fd.write(json.dumps({"tag": args.tag, "step": st, "acts": [blk.act.state() for blk in m.blocks]}) + chr(10))
        if st % args.eval_every == 0 or st == args.steps:
            vl, t1, t5, nb = eval_docs(m, va, dev, maxb=args.eval_batches)
            rec["evals"].append({"step": st, "tokens": st * args.batch * args.accum * (L - 1),
                                 "val": vl, "ppl": math.exp(min(vl, 20)),
                                 "top1": t1, "top5": t5, "secs": time.time() - t0})
            print("  step %5d  %6.1fM tok  val %.4f  ppl %.3f  top1 %.2f%%  (%.1f min)" % (
                st, st * args.batch * args.accum * (L - 1) / 1e6, vl, math.exp(min(vl, 20)), t1 * 100,
                (time.time() - t0) / 60), flush=True)
            if args.variant == "mix":
                for li, blk in enumerate(m.blocks):
                    sm = blk.act.stats()
                    print("      mix L%d 熵 %.3f  argmax %s  mean_p_silu %.2f  mean_p %s" % (
                        li, sm["entropy"], sm["argmax_hist"], sm["frac_silu"], sm["p_mean"]), flush=True)
            m.train()
    if args.variant in ("sine", "affine", "mix", "rbf", "rbfpc", "lss", "fourier"):
        rec["acts"] = [blk.act.state() for blk in m.blocks]
        if args.variant == "rbfpc":
            rec["stats"] = [blk.act.stats() for blk in m.blocks]
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + chr(10))
    print("DONE tag=%s final val %.4f ppl %.3f  (%.1f min)" % (
        args.tag, rec["evals"][-1]["val"], rec["evals"][-1]["ppl"], (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
