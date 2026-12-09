"""反向传播正确性检验：自动求导 vs 解析梯度 / 中心差分。

检查项
  1. dy/dx    : autograd 与解析式 -sum b_n*w_n*sin(w_n x + phi_n) 对比
  2. dy/dphi  : autograd 与解析式 -sum b_n*sin(...) 对比，含 (B,T,d) 广播累加
  3. gradcheck: torch.autograd.gradcheck 对输入 x 做严格数值校验（float64）
  4. 端到端   : 整个 GPT 的 loss 对 phase / c_fc 权重做中心差分
  5. 真实配置 : 4 层 d=128，真实 batch，检查每一层相位梯度是否非零
  6. AMP      : bf16 autocast 下的梯度与 fp32 是否一致（GPU）

不训练、不更新参数，只做前向 + 反向。
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch

from activations import FourierPhaseActivation, tanh_fourier_coefficients
from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def report(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<38} {detail}")
    if not ok:
        FAILS.append(name)


# --------------------------------------------------------------------------- #
# 1 + 2. 解析梯度
# --------------------------------------------------------------------------- #
def test_analytic_gradients() -> None:
    torch.manual_seed(0)
    d, N = 7, 8
    act = FourierPhaseActivation(dim=d, n_terms=N, half_period=math.pi).double()
    with torch.no_grad():  # 相位打散，避免 init 时的特殊结构
        act.phase.uniform_(-math.pi, math.pi)

    x = (torch.randn(3, 5, d, dtype=torch.float64) * 1.5).requires_grad_(True)
    R = torch.randn(3, 5, d, dtype=torch.float64)  # 随机上游梯度

    y = act(x)
    (y * R).sum().backward()

    coef = act.coef                              # (N,)
    omega = act.omega                            # (N,)
    phase = act.phase                            # (d, N)

    # dy/dx = -sum_n b_n * w_n * sin(w_n x + phi_n)
    s = torch.sin(x.unsqueeze(-1) * omega + phase)
    dx_analytic = -(coef * omega * s).sum(-1)
    err_x = (x.grad - R * dx_analytic).abs().max().item()
    report("dL/dx: autograd vs analytic", err_x < 1e-10, f"max|err|={err_x:.2e}")

    # dL/dphi_{c,n} = sum_{b,t} R * (-b_n sin(w_n x + phi_n))
    dphi_analytic = -(R.unsqueeze(-1) * coef * s).sum(dim=(0, 1))   # (d, N)
    err_p = (act.phase.grad - dphi_analytic).abs().max().item()
    report("dL/dphi: autograd vs analytic", err_p < 1e-10, f"max|err|={err_p:.2e}")
    report("dL/dphi non-zero", act.phase.grad.abs().max().item() > 1e-3,
           f"max={act.phase.grad.abs().max().item():.3e}")

    # 独立第三路：module 输出的中心差分 vs autograd（不依赖上面的解析式）
    xx = torch.linspace(-2.0, 2.0, 41, dtype=torch.float64).unsqueeze(-1).repeat(1, d)
    xx = xx.requires_grad_(True)
    act(xx).sum().backward()
    h = 1e-6
    with torch.no_grad():
        fd = (act(xx.detach() + h) - act(xx.detach() - h)) / (2 * h)
    err_fd = (xx.grad - fd).abs().max().item()
    report("dy/dx: autograd vs finite diff", err_fd < 1e-8, f"max|err|={err_fd:.2e}")


# --------------------------------------------------------------------------- #
# 3. gradcheck（输入 x）
# --------------------------------------------------------------------------- #
def test_gradcheck() -> None:
    torch.manual_seed(1)
    act = FourierPhaseActivation(dim=4, n_terms=8, half_period=math.pi).double()
    with torch.no_grad():
        act.phase.uniform_(-1.0, 1.0)
    x = (torch.randn(2, 3, 4, dtype=torch.float64) * 1.2).requires_grad_(True)
    ok = torch.autograd.gradcheck(act, (x,), eps=1e-6, atol=1e-5, rtol=1e-4, raise_exception=False)
    report("torch.autograd.gradcheck (x)", bool(ok), "float64, eps=1e-6")

    # 共享相位（1D）分支同样要过
    act2 = FourierPhaseActivation(dim=4, n_terms=8, half_period=math.pi, per_channel=False).double()
    x2 = (torch.randn(2, 3, 4, dtype=torch.float64) * 1.2).requires_grad_(True)
    ok2 = torch.autograd.gradcheck(act2, (x2,), eps=1e-6, atol=1e-5, rtol=1e-4, raise_exception=False)
    report("gradcheck (shared-phase branch)", bool(ok2), "float64")


# --------------------------------------------------------------------------- #
# 4. 端到端中心差分
# --------------------------------------------------------------------------- #
def test_end_to_end_fd() -> None:
    torch.manual_seed(2)
    cfg = GPTConfig(block_size=8, vocab_size=11, n_layer=2, n_head=2, n_embd=8,
                    act="fourier_tanh",
                    act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True})
    model = GPT(cfg).double()
    model.eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    tgt = torch.randint(0, cfg.vocab_size, (2, 8))

    _, loss = model(idx, tgt)
    loss.backward()

    def fd(param: torch.Tensor, flat_idx: int, eps: float = 1e-5) -> float:
        with torch.no_grad():
            orig = param.view(-1)[flat_idx].item()
            param.view(-1)[flat_idx] = orig + eps
            lp = model(idx, tgt)[1].item()
            param.view(-1)[flat_idx] = orig - eps
            lm = model(idx, tgt)[1].item()
            param.view(-1)[flat_idx] = orig
        return (lp - lm) / (2 * eps)

    # (a) 第一层 MLP 的相位，逐元素全查
    phase0 = model.transformer.h[0].mlp.act.phase
    g = phase0.grad.view(-1)
    errs = [abs(fd(phase0, i) - g[i].item()) for i in range(phase0.numel())]
    rel = max(errs) / max(g.abs().max().item(), 1e-12)
    report("end-to-end dL/dphase (all 32 elems)", rel < 1e-6, f"max rel err={rel:.2e}")

    # (b) c_fc 权重（梯度要能穿过激活继续往回走）
    w = model.transformer.h[0].mlp.c_fc.weight
    gw = w.grad.view(-1)
    errs = [abs(fd(w, i) - gw[i].item()) for i in range(0, min(16, w.numel()))]
    rel = max(errs) / max(gw.abs().max().item(), 1e-12)
    report("end-to-end dL/dc_fc.weight", rel < 1e-6, f"max rel err={rel:.2e}")

    # (c) 第一层 attention 的 qkv 权重（梯度要走完整个 block）
    w2 = model.transformer.h[0].attn.c_attn.weight
    gw2 = w2.grad.view(-1)
    errs = [abs(fd(w2, i) - gw2[i].item()) for i in range(0, 8)]
    rel = max(errs) / max(gw2.abs().max().item(), 1e-12)
    report("end-to-end dL/dc_attn.weight", rel < 1e-6, f"max rel err={rel:.2e}")


# --------------------------------------------------------------------------- #
# 5. 真实配置：相位梯度是否逐层非零、幅度是否合理
# --------------------------------------------------------------------------- #
def test_real_config() -> None:
    torch.manual_seed(3)
    with open(os.path.join(HERE, "configs", "small_fourier.json"), encoding="utf-8") as f:
        import json
        raw = json.load(f)
    model = GPT(GPTConfig(**raw["model"]))
    model.train()

    data = np.memmap(os.path.join(HERE, "data", "train.bin"), dtype=np.uint16, mode="r")
    ix = np.random.randint(0, len(data) - 256 - 1, size=4)
    x = torch.stack([torch.from_numpy(data[i:i + 256].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + 256].astype(np.int64)) for i in ix])

    _, loss = model(x, y)
    loss.backward()

    print(f"    real-config loss={loss.item():.4f}, tokens={x.numel():,}")
    all_finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    report("all gradients finite", bool(all_finite), "float32, B=4")

    norms = []
    for i, blk in enumerate(model.transformer.h):
        g = blk.mlp.act.phase.grad
        n = g.norm().item()
        frac = (g.abs() > 1e-12).float().mean().item()
        norms.append(n)
        report(f"layer {i} phase grad non-zero", n > 1e-8,
               f"|g|={n:.3e}, active={frac:.0%}")

    # 相位梯度与同层 c_fc 权重的梯度量级对比（防止"相位被淹没"）
    g_phase = model.transformer.h[0].mlp.act.phase.grad
    g_w = model.transformer.h[0].mlp.c_fc.weight.grad
    ratio = (g_phase.abs().mean() / g_w.abs().mean()).item()
    report("phase grad scale is sane", 0.01 < ratio < 100, f"|g_phase|/|g_w| = {ratio:.3f}")

    # 相位经过 Adam 一步后函数形状确实变了（端到端可学）
    before = model.transformer.h[0].mlp.act.phase.clone()
    opt = torch.optim.AdamW([model.transformer.h[0].mlp.act.phase], lr=1e-2)
    opt.step()
    delta = (model.transformer.h[0].mlp.act.phase - before).abs().max().item()
    report("optimizer step moves phase", delta > 0, f"max|dphi|={delta:.3e} rad")

    # 缓冲不应可训练
    act0 = model.transformer.h[0].mlp.act
    report("coef/omega are buffers", (not act0.coef.requires_grad) and (not act0.omega.requires_grad), "")


# --------------------------------------------------------------------------- #
# 6. AMP
# --------------------------------------------------------------------------- #
def test_amp() -> None:
    if not torch.cuda.is_available():
        print("[SKIP] AMP (cuda unavailable)")
        return
    torch.manual_seed(4)
    cfg = GPTConfig(block_size=16, vocab_size=65, n_layer=2, n_head=2, n_embd=32,
                    act="fourier_tanh",
                    act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True})
    idx = torch.randint(0, 65, (2, 16), device="cuda")
    tgt = torch.randint(0, 65, (2, 16), device="cuda")

    grads = {}
    for tag, amp in (("fp32", False), ("bf16", True)):
        torch.manual_seed(4)
        m = GPT(cfg).cuda()
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if amp else torch.autocast("cuda", enabled=False)
        with ctx:
            _, loss = m(idx, tgt)
        loss.backward()
        grads[tag] = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
        del m
        torch.cuda.empty_cache()

    ok_finite = all(torch.isfinite(g).all().item() for g in grads["bf16"].values())
    report("bf16 grads finite", bool(ok_finite), "2L/d=32, B=2")

    cos = torch.nn.functional.cosine_similarity
    sims = []
    for n in grads["fp32"]:
        sims.append(cos(grads["fp32"][n].flatten(), grads["bf16"][n].flatten(), dim=0).item())
    report("bf16 ~ fp32 direction", float(np.mean(sims)) > 0.99, f"mean cos={np.mean(sims):.4f}")

    ph = [n for n in grads["fp32"] if n.endswith("phase")]
    nz = all(grads["bf16"][n].abs().max().item() > 0 for n in ph)
    report("bf16 phase grads non-zero", bool(nz), f"{len(ph)} phase tensors")

    # 数值范围：bf16 下是否有 inf/nan 的中间梯度
    mx = max(g.abs().max().item() for g in grads["bf16"].values())
    report("bf16 grad magnitude bounded", mx < 1e3, f"max={mx:.3f}")


if __name__ == "__main__":
    print("=" * 78)
    test_analytic_gradients()
    print("-" * 78)
    test_gradcheck()
    print("-" * 78)
    test_end_to_end_fd()
    print("-" * 78)
    test_real_config()
    print("-" * 78)
    test_amp()
    print("=" * 78)
    if FAILS:
        print(f"FAILED: {FAILS}")
        sys.exit(1)
    print("all gradient checks passed")
