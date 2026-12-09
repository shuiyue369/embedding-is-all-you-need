# -*- coding: utf-8 -*-
"""规范独立复现 & 交叉验证（只读审查用）。

这个文件是**从规范**独立写出来的参考前向，不 import 也不参考 model_matrix_loop.py 的
实现细节，只在 main() 里把对方模块当作"被测对象"实例化取 state_dict。

规范复述（§1.2–§1.4）：
    h_t      = wte[x_t] + wpe[t]
    a        = 1 + write_bias                      (r,)
    H^(-1)   = R                                   (r,d)
    U^(k)    = H^(k-1) + λ_k·a^T h_t + γ_k·N(H_(t-1)^(k-1)),   H_(-1)=0
    H^(k)    = U^(k) + η_k·(F(U^(k)) - U^(k))
    λ_0=1, η_0=1, γ_0=0；k>=1 用 lam/eta/gamma_extra[k-1]
    z_t      = H_0 + Σ_{i=1}^{r-1} ω_i (H_i - H_{i-1})
    logits   = LayerNorm(z) @ wte^T

    MDA: Q=X W_Q + b_Q（W 跨行共享、偏置逐行）；每个 (i,j) 一张 softmax_s；
         Ȳ_i = (1/r) Σ_j Y_{i,j}；拼头后 W_O + b_O
    MLP: GELU_tanh(X W1 + b1) W2 + b2（权重共享、偏置逐行）
    Norm: 逐行 LayerNorm / 逐行 RMSNorm(scale=s_i)
"""
import sys

import torch
import torch.nn.functional as F

LN_EPS = 1e-5
RMS_EPS = 1e-6


def _row_ln(x, g, b):
    """x: (..., r, d)，g/b: (r, d)。逐行（每个位置、每一行）在 d 维上归一化。"""
    y = F.layer_norm(x, (x.shape[-1],), None, None, LN_EPS)
    return y * g + b


def _row_rms(x, s):
    """x: (..., r, d)，s: (r,)。只沿 d 维归一化，行间互不影响。"""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + RMS_EPS)
    return (y * s.view(1, 1, -1, 1)).to(x.dtype)


def _shift(x):
    """沿 token 轴右移一位，位置 0 补 0。"""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


def _mda(x, p, B, T, r, d, H, hd):
    """多维注意力。"""
    qkv = F.linear(_row_ln(x, p["blocks.0.ln1.g"], p["blocks.0.ln1.b"]),
                   p["blocks.0.attn.Wqkv.weight"])            # (B,T,r,3d)
    q, k, v = qkv.split(d, dim=-1)
    q = (q + p["blocks.0.attn.bq"]).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    k = (k + p["blocks.0.attn.bk"]).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    v = (v + p["blocks.0.attn.bv"]).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
    # (B,H,r,T,hd)

    outs = []
    for i in range(r):
        qi = q[:, :, i].contiguous()
        acc = None
        for j in range(r):
            o = F.scaled_dot_product_attention(qi, k[:, :, j].contiguous(),
                                               v[:, :, j].contiguous(), is_causal=True)
            acc = o if acc is None else acc + o
        outs.append(acc / r)                                   # (1/r) Σ_j
    y = torch.stack(outs, dim=2)                               # (B,H,r,T,hd)
    y = y.permute(0, 3, 2, 1, 4).reshape(B, T, r, d)
    return F.linear(y, p["blocks.0.attn.Wo.weight"]) + p["blocks.0.attn.bo"]


def _mlp(x, p):
    h = _row_ln(x, p["blocks.0.ln2.g"], p["blocks.0.ln2.b"])
    h = F.gelu(F.linear(h, p["blocks.0.mlp.W1.weight"]) + p["blocks.0.mlp.b1"])
    return F.linear(h, p["blocks.0.mlp.W2.weight"]) + p["blocks.0.mlp.b2"]


def _block(x, p, B, T, r, d, H, hd):
    x = x + _mda(x, p, B, T, r, d, H, hd)
    return x + _mlp(x, p)


def ref_forward(p, idx, n_rounds=2, n_head=2):
    """规范复现：idx (B,T) -> logits (B,T,V)。p 是 state_dict 风格的参数字典。"""
    B, T = idx.shape
    V, d = p["wte.weight"].shape
    r = p["row_base"].shape[0]
    hd = d // n_head

    pos = torch.arange(T, device=idx.device)
    h = p["wte.weight"][idx] + p["wpe.weight"][pos]            # (B,T,d)
    a = 1.0 + p["write_bias"]                                   # (r,)
    write = torch.einsum("r,btd->btrd", a, h)                   # (B,T,r,d)

    H = p["row_base"].view(1, 1, r, d).expand(B, T, r, d)
    for k in range(n_rounds):
        if k == 0:
            lam = torch.ones((), device=idx.device)
            eta = torch.ones((), device=idx.device)
            gam = torch.zeros((), device=idx.device)
        else:
            lam, eta, gam = p["lam_extra"][k - 1], p["eta_extra"][k - 1], p["gamma_extra"][k - 1]

        U = H + lam * write
        if k > 0:
            U = U + gam * _row_rms(_shift(H), p["feedback_norm.scale"])
        Fout = _block(U, p, B, T, r, d, n_head, hd)
        H = U + eta * (Fout - U)

    z = H[..., 0, :]
    for i in range(1, r):
        z = z + p["gates"][i - 1] * (H[..., i, :] - H[..., i - 1, :])
    z = F.layer_norm(z, (d,), p["ln_f.weight"], p["ln_f.bias"], LN_EPS)
    return z @ p["wte.weight"].t()


def main():
    """多组随机扰动权重 × (K, B, T) 交叉验证。"""
    from model_matrix_loop import MatrixLoopConfig, MatrixLoopLM

    cases = [
        # (K, B, T, 权重扰动幅度)
        (2, 2, 12, 0.0),      # 原始初始化
        (2, 2, 12, 0.10),     # 全参数扰动（打破初始化带来的对称）
        (2, 1, 1, 0.10),      # 单 token：位移边界
        (2, 3, 7, 0.30),      # 更强扰动
        (3, 2, 9, 0.10),      # K=3，检验 lam/eta/gamma_extra[1]
    ]
    worst = 0.0
    for ci, (K, B, T, noise) in enumerate(cases):
        torch.manual_seed(100 + ci)
        cfg = MatrixLoopConfig(vocab_size=97, block_size=16, d=16, r=2,
                               n_layer=1, n_head=2, n_rounds=K, final_norm=True)
        m = MatrixLoopLM(cfg).eval()
        sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if noise > 0:
            sd = {k: v + noise * torch.randn_like(v) for k, v in sd.items()}
            missing = m.load_state_dict(sd, strict=True)
        p = sd
        idx = torch.randint(0, 97, (B, T))
        with torch.no_grad():
            got = m(idx)["logits"]
            ref = ref_forward(p, idx, n_rounds=K, n_head=cfg.n_head)
        d = (ref - got).abs().max().item()
        worst = max(worst, d)
        print(f"  case{ci}: K={K} B={B} T={T} noise={noise:<4} "
              f"max|diff|={d:.3e}  shape={tuple(got.shape)}")

    # 追加：初始化时 γ=λ=η=0，反馈项恒为 0，上面的用例可能掩盖这条通路。
    # 这里强制打开，确认规范里的 H_(t-1) 反馈项被实现且一致。
    torch.manual_seed(7)
    cfg = MatrixLoopConfig(vocab_size=97, block_size=16, d=16, r=2,
                           n_layer=1, n_head=2, n_rounds=2, final_norm=True)
    m = MatrixLoopLM(cfg).eval()
    p = {k: v.detach().clone() for k, v in m.state_dict().items()}
    p["gamma_extra"] = torch.tensor([0.8])
    p["lam_extra"] = torch.tensor([0.7])
    p["eta_extra"] = torch.tensor([0.9])
    m.load_state_dict(p, strict=True)
    idx = torch.randint(0, 97, (2, 10))
    with torch.no_grad():
        got = m(idx)["logits"]
        ref = ref_forward(p, idx, n_rounds=2, n_head=2)
        # 同参数把 γ 归零，确认这条通路对输出确实有影响（防止空测）
        ref_off = ref_forward({**p, "gamma_extra": torch.tensor([0.0])}, idx,
                              n_rounds=2, n_head=2)
    d = (ref - got).abs().max().item()
    live = (ref_off - ref).abs().max().item()
    worst = max(worst, d)
    print(f"  case5: 强制 γ=0.8 λ=0.7 η=0.9  max|diff|={d:.3e}  "
          f"(γ 归零后差 {live:.3e}，说明反馈通路确实被测到)")

    ok = worst < 1e-5
    print(f"WORST max|diff| = {worst:.3e}")
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
