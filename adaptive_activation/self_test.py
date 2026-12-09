"""CPU 上的正确性自检（不训练、不占显存、几十秒内跑完）。

检查：
  1. 初始化时 FourierPhaseActivation 逐点等于 tanh 的 8 项傅里叶截断
  2. 模型前向/反向可跑通，loss 有限，相位有梯度
  3. 每个 config 的参数量与 README 一致
  4. data/train.bin 能被正确读取成 batch
"""

from __future__ import annotations

import json
import math
import os

import torch

from activations import FourierPhaseActivation, build_activation, tanh_fourier_coefficients
from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        raise SystemExit(1)


def test_identity() -> None:
    act = FourierPhaseActivation(dim=16, n_terms=8, half_period=math.pi)
    x = torch.linspace(-3.0, 3.0, 1001, dtype=torch.float64)
    xx = x.unsqueeze(-1).repeat(1, 16)
    with torch.no_grad():
        y = act(xx)[:, 0]
    b = tanh_fourier_coefficients(8, math.pi)
    ref = sum(float(b[i - 1]) * torch.sin(i * x) for i in range(1, 9))
    err = (y - ref).abs().max().item()
    check("init == 8-term Fourier truncation", err < 1e-5, f"max|diff|={err:.2e}")
    check("odd symmetry", abs(y[500].item()) < 1e-6, f"y(0)={y[500].item():.2e}")
    # 注意：不同谐波的初相本来就不同（-atan2(b_n, a_n)），只需检查"各通道之间"一致
    spread = (act.phase - act.phase[0]).abs().max().item()
    check("all channels identical at init", spread == 0.0, f"channel spread={spread:.1e}")


def test_model(act_name: str, kw: dict) -> None:
    cfg = GPTConfig(block_size=16, vocab_size=65, n_layer=2, n_head=2, n_embd=32,
                    act=act_name, act_kwargs=kw)
    model = GPT(cfg)
    idx = torch.randint(0, 65, (2, 16))
    tgt = torch.randint(0, 65, (2, 16))
    logits, loss = model(idx, tgt)
    loss.backward()
    check(f"{act_name}: forward shape", tuple(logits.shape) == (2, 16, 65), str(tuple(logits.shape)))
    check(f"{act_name}: loss finite", torch.isfinite(loss).item(), f"{loss.item():.4f}")
    if act_name == "fourier_tanh":
        ph = [p for n, p in model.named_parameters() if n.endswith("phase")]
        g = torch.cat([p.grad.reshape(-1) for p in ph]) if ph else torch.zeros(1)
        check("phase receives gradient", g.abs().sum().item() > 0, f"sum|g|={g.abs().sum().item():.3e}")


def test_configs() -> None:
    expected = {
        "small_gelu": 828672, "small_tanh": 828672, "small_fourier": 845056,
        "small_fourier_shared": 828704, "enhanced_fourier": 10818816,
    }
    for name, want in expected.items():
        with open(os.path.join(HERE, "configs", name + ".json"), encoding="utf-8") as f:
            raw = json.load(f)
        m = GPT(GPTConfig(**raw["model"]))
        got = m.num_parameters()
        check(f"params {name}", got == want, f"{got:,}")
        del m


def test_data() -> None:
    import numpy as np
    tr = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
    va = np.memmap(os.path.join(HERE, "data", "val.bin"), dtype=np.uint16, mode="r")
    check("train/val size", (len(tr), len(va)) == (1003854, 111540), f"{len(tr):,}/{len(va):,}")
    check("token range", int(tr[:1000].max()) < 65, f"max={int(tr[:1000].max())}")


if __name__ == "__main__":
    test_identity()
    test_model("gelu", {})
    test_model("fourier_tanh", {"n_terms": 8, "half_period": math.pi, "per_channel": True})
    test_configs()
    test_data()
    print("\nall checks passed")
