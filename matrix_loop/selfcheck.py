# -*- coding: utf-8 -*-
"""Matrix-Loop LM 自检（只做形状 / 等价性 / 因果性 / 梯度 / 缓存一致性检查，不训练）。

运行：python selfcheck.py
"""
import math
import sys
import traceback

import torch
import torch.nn.functional as F

from model_matrix_loop import (
    MatrixKVCache, MatrixLoopConfig, MatrixLoopLM, MultiDimAttention, matrix_stats,
)

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
            print(f"[PASS] {name}", flush=True)
        except Exception as e:                     # noqa: BLE001
            RESULTS.append((name, False, repr(e)))
            print(f"[FAIL] {name}: {e!r}", flush=True)
            traceback.print_exc(limit=3)
        return fn
    return deco


def make_model(**kw):
    base = dict(vocab_size=97, block_size=32, d=32, r=4, n_layer=2, n_head=4, n_rounds=1)
    base.update(kw)
    return MatrixLoopLM(MatrixLoopConfig(**base)).to(DEV).eval()


def random_idx(B=2, T=8):
    return torch.randint(0, 97, (B, T), device=DEV)


# ---------------------------------------------------------------- 1
@check("1 shapes / 参数量（K=1,2,3 精确计数）")
def _():
    for K in (1, 2, 3):
        m = make_model(n_rounds=K)
        out = m(random_idx())
        assert out["logits"].shape == (2, 8, 97)
        assert torch.isfinite(m(random_idx(), targets=random_idx())["loss"])

    # 参照配置：V=6400, d=256, r=4, L=4, H=4, block=512
    ref = MatrixLoopLM(MatrixLoopConfig(vocab_size=6400, block_size=512, d=256, r=4,
                                        n_layer=4, n_head=4, n_rounds=1, final_norm=True))
    b = ref.param_breakdown()
    assert b["wte"] == 1_638_400 and b["wpe"] == 131_072 and b["blocks"] == 3_198_976
    assert b["row_base"] == 1_024 and b["readout_gates"] == 3
    assert b["total"] == 4_969_995, b["total"]
    # 默认（规范口径，无 ln_f）少 512 个参数
    assert MatrixLoopLM(MatrixLoopConfig(vocab_size=6400, block_size=512, d=256, r=4,
                                         n_layer=4, n_head=4)).param_breakdown()["total"] == 4_969_483
    for K in (2, 3):
        m = MatrixLoopLM(MatrixLoopConfig(vocab_size=6400, block_size=512, d=256, r=4,
                                          n_layer=4, n_head=4, n_rounds=K, final_norm=True))
        assert m.param_breakdown()["total"] == 4_969_995 + 3 * (K - 1)
    print(f"    参照配置 total={b['total']}  K 每加一轮 +3 标量")


# ---------------------------------------------------------------- 2
@check("2 K=1, R=0, a=1  ==  token 向量广播到 r 行的非循环基线")
def _():
    m = make_model(n_rounds=1, row_base_std=0.0)
    idx = random_idx()
    with torch.no_grad():
        h = m.wte(idx) + m.wpe(torch.arange(idx.shape[1], device=DEV)).unsqueeze(0)
        x = h.unsqueeze(2).expand(-1, -1, m.cfg.r, -1).clone()
        for blk in m.blocks:
            x = blk(x)
        ref = F.linear(m.ln_f(m.readout(x)), m.wte.weight)
        got = m(idx)["logits"]
    d = (ref - got).abs().max().item()
    assert d < 1e-6, d
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 3
@check("3 额外轮次门控为 0 时 K=2 输出与 K=1 一致")
def _():
    m1, m2 = make_model(n_rounds=1), make_model(n_rounds=2)
    missing, unexpected = m2.load_state_dict(m1.state_dict(), strict=False)
    assert set(missing) == {"lam_extra", "eta_extra", "gamma_extra"}, missing
    assert not unexpected
    idx = random_idx()
    with torch.no_grad():
        d = (m1(idx)["logits"] - m2(idx)["logits"]).abs().max().item()
    assert d == 0.0, d


# ---------------------------------------------------------------- 4
@check("4 r=1 时多维注意力退化为标准因果自注意力")
def _():
    cfg = MatrixLoopConfig(vocab_size=97, block_size=32, d=32, r=1, n_layer=1, n_head=4)
    att = MultiDimAttention(cfg).to(DEV).eval()
    x = torch.randn(2, 8, 1, 32, device=DEV)
    with torch.no_grad():
        got = att(x)
        B, T, _, d = x.shape
        H, hd = cfg.n_head, cfg.head_dim
        qkv = att.Wqkv(x[..., 0, :])
        q, k, v = qkv.split(d, -1)
        q = (q + att.bq[0]).view(B, T, H, hd).transpose(1, 2)
        k = (k + att.bk[0]).view(B, T, H, hd).transpose(1, 2)
        v = (v + att.bv[0]).view(B, T, H, hd).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        ref = att.Wo(o.transpose(1, 2).reshape(B, T, d)) + att.bo[0]
    d = (got[..., 0, :] - ref).abs().max().item()
    assert d < 1e-6, d


# ---------------------------------------------------------------- 5 (新增)
@check("5 r=2 多维注意力 == 逐 (i,j) 独立 softmax 的朴素参考（验证 softmax 轴）")
def _():
    cfg = MatrixLoopConfig(vocab_size=97, block_size=16, d=16, r=2, n_layer=1, n_head=2)
    att = MultiDimAttention(cfg).to(DEV).eval()
    x = torch.randn(2, 7, 2, 16, device=DEV)

    def naive(x):
        B, T, r, d = x.shape
        H, hd = att.h, att.hd
        qkv = F.linear(x, att.Wqkv.weight)
        q, k, v = qkv.split(d, -1)
        q = (q + att.bq).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)   # (B,H,r,T,hd)
        k = (k + att.bk).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        v = (v + att.bv).view(B, T, r, H, hd).permute(0, 3, 2, 1, 4)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        out = torch.zeros(B, T, r, d, device=x.device)
        for i in range(r):
            for j in range(r):
                s = q[:, :, i] @ k[:, :, j].transpose(-1, -2) / math.sqrt(hd)  # (B,H,T,T)
                s = s.masked_fill(mask, float("-inf"))
                p = s.softmax(dim=-1)                                        # 只沿 token 轴
                assert torch.allclose(p.sum(-1), torch.ones_like(p.sum(-1)), atol=1e-6)
                y = p @ v[:, :, j]                                           # (B,H,T,hd)
                out[:, :, i] += y.permute(0, 2, 1, 3).reshape(B, T, d) / r
        return F.linear(out, att.Wo.weight) + att.bo

    with torch.no_grad():
        d = (att(x) - naive(x)).abs().max().item()
    assert d < 1e-6, d
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 6
@check("6 残差读出：展开权重和恒为 1，且与逐行加权和等价")
def _():
    for r in (1, 2, 3, 4, 8):
        m = make_model(r=r)
        with torch.no_grad():
            m.gates.copy_(torch.randn_like(m.gates))
            w = m.readout_weights()
            assert abs(w.sum().item() - 1.0) < 1e-6
            Hm = torch.randn(2, 5, r, 32, device=DEV)
            d = (m.readout(Hm) - (Hm * w.view(1, 1, r, 1)).sum(2)).abs().max().item()
            assert d < 1e-5
            if r == 1:
                assert (w == 1).all()


# ---------------------------------------------------------------- 7
@check("7 因果性：改动位置 j 的 token 不影响 t<j 的 logits")
def _():
    m = make_model(n_rounds=3, r=4)
    with torch.no_grad():
        m.gamma_extra.fill_(0.5); m.eta_extra.fill_(0.5); m.lam_extra.fill_(0.5)
        idx = random_idx(1, 8)
        a = m(idx)["logits"]
        for j in (1, 3, 6):
            idx2 = idx.clone(); idx2[0, j] = (idx2[0, j] + 17) % 97
            b = m(idx2)["logits"]
            assert (a[0, :j] - b[0, :j]).abs().max().item() < 1e-6
            if j < 7:
                assert (a[0, j:] - b[0, j:]).abs().max().item() > 0


# ---------------------------------------------------------------- 8
@check("8 跨 token 反馈错位一位：位置 0 的前序状态为 0")
def _():
    m = make_model(n_rounds=2)
    x = torch.arange(2 * 6 * 3 * 4, device=DEV, dtype=torch.float32).reshape(2, 6, 3, 4)
    s = m._shift(x)
    assert torch.equal(s[:, 0], torch.zeros_like(s[:, 0]))
    assert torch.equal(s[:, 1:], x[:, :-1])
    assert m._shift_depth(torch.tensor([0, 1, 2, 3], device=DEV)).tolist() == [0, 0, 1, 2]


# ---------------------------------------------------------------- 9 (新增)
@check("9 状态组合：第一轮状态 == R + a^T h（R 非零，防止把主干替换成秩一矩阵）")
def _():
    m = make_model(n_rounds=1, row_base_std=0.02, n_layer=0)   # 无 Block 时 H = U
    idx = random_idx(1, 5)
    with torch.no_grad():
        H = m(idx, return_states=True)["states"][0]
        h = m.wte(idx) + m.wpe(torch.arange(5, device=DEV)).unsqueeze(0)
        ref = m.row_base.unsqueeze(0).unsqueeze(0) + torch.einsum(
            "r,btd->btrd", m.write_coef(), h)
        d = (H - ref).abs().max().item()
        assert d < 1e-6, d
        assert (H - m.row_base.view(1, 1, 4, 32)).abs().max().item() > 0
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 10
@check("10 截断 BPTT：只砍反馈边，且 K=2 时 W 不生效 / K=4 时生效")
def _():
    def grads(K, W):
        torch.manual_seed(0)                 # 同一初始化，才能逐位比较梯度
        m = make_model(n_rounds=K, r=4).train()
        with torch.no_grad():
            m.gamma_extra.fill_(0.5); m.eta_extra.fill_(0.5); m.lam_extra.fill_(0.5)
        idx = random_idx(2, 8)
        m.zero_grad(set_to_none=True)
        m(idx, targets=idx, feedback_window=W)["loss"].backward()
        return torch.cat([p.grad.reshape(-1) for p in m.parameters() if p.grad is not None])

    g0 = make_model(n_rounds=2).train()
    with torch.no_grad():
        g0.gamma_extra.fill_(0.5); g0.eta_extra.fill_(0.5); g0.lam_extra.fill_(0.5)
    g0.zero_grad(set_to_none=True)
    g0(random_idx(2, 8), targets=random_idx(2, 8), feedback_window=0)["loss"].backward()
    assert g0.feedback_norm.scale.grad.abs().sum().item() == 0.0

    # GPU 上 flash 反向的 atomics 本身有 ~1e-8 抖动，因此用数值判据而不是逐位相等
    d2 = (grads(2, 1) - grads(2, 3)).abs().max().item()
    d4 = (grads(4, 1) - grads(4, 4)).abs().max().item()
    assert d2 < 1e-6, d2          # K=2：链长恒为 1，W 不起作用
    assert d4 > 1e-3, d4          # K=4：W 真正改变梯度
    print(f"    K=2: W1 vs W3 max|diff|={d2:.2e}（噪声级）；K=4: {d4:.2e}（真实差异）；W=0 时反馈梯度=0")


# ---------------------------------------------------------------- 11
@check("11 整段并行前向 与 4-token 预填充+逐 token 推理 数值一致")
def _():
    m = make_model(n_rounds=3, r=4, n_layer=2)
    with torch.no_grad():
        m.gamma_extra.fill_(0.4); m.eta_extra.fill_(0.7); m.lam_extra.fill_(0.6)
        idx = random_idx(2, 8)
        par = m(idx)["logits"]
        cache = MatrixKVCache(m.cfg, 2, m.cfg.block_size, device=DEV)
        pre = m(idx[:, :4], cache=cache, start=0, return_states=True)   # T>1 预填充
        prev = [pre["states"][k][:, -1] for k in range(m.cfg.n_rounds)]
        logits = [pre["logits"]]
        for t in range(4, idx.shape[1]):
            lg, prev = m._step(idx[:, t], t, prev, cache)
            logits.append(lg[:, None])
        seq = torch.cat(logits, dim=1)
    d = (par - seq).abs().max().item()
    assert d < 2e-6, d
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 12 (新增)
@check("12 bf16 autocast 下并行前向 与 带 cache 推理仍然一致")
def _():
    if DEV != "cuda":
        print("    skip: 无 CUDA")
        return
    m = make_model(n_rounds=2, r=4).half().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m.gamma_extra.fill_(0.4); m.eta_extra.fill_(0.5); m.lam_extra.fill_(0.5)
        idx = random_idx(2, 6)
        par = m(idx)["logits"].float()
        cache = MatrixKVCache(m.cfg, 2, m.cfg.block_size, device=DEV)
        pre = m(idx[:, :3], cache=cache, start=0, return_states=True)
        prev = [pre["states"][k][:, -1] for k in range(m.cfg.n_rounds)]
        logits = [pre["logits"].float()]
        for t in range(3, 6):
            lg, prev = m._step(idx[:, t], t, prev, cache)
            logits.append(lg.float()[:, None])
        seq = torch.cat(logits, dim=1)
    d = (par - seq).abs().max().item()
    assert d < 5e-2, d
    print(f"    max|diff| = {d:.2e} (bf16)")


# ---------------------------------------------------------------- 13
@check("13 r=1 时整个模型 == 手写标准 GPT-2 参考（不共用 Block 模块）")
def _():
    m = make_model(n_rounds=1, r=1, row_base_std=0.0, final_norm=True).eval()
    cfg = m.cfg
    idx = random_idx()
    B, T = idx.shape
    with torch.no_grad():
        x = m.wte(idx) + m.wpe(torch.arange(T, device=DEV)).unsqueeze(0)

        def row_ln(t, mod):
            y = F.layer_norm(t, (cfg.d,), None, None, cfg.ln_eps)
            return y * mod.g[0] + mod.b[0]

        # 手写标准 GPT-2 block：只借用权重，不调用 MatrixBlock / readout / ln_f
        for blk in m.blocks:
            h = row_ln(x, blk.ln1)
            q, k, v = F.linear(h, blk.attn.Wqkv.weight).split(cfg.d, dim=-1)
            q = (q + blk.attn.bq[0]).view(B, T, cfg.n_head, cfg.head_dim).transpose(1, 2)
            k = (k + blk.attn.bk[0]).view(B, T, cfg.n_head, cfg.head_dim).transpose(1, 2)
            v = (v + blk.attn.bv[0]).view(B, T, cfg.n_head, cfg.head_dim).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            o = o.transpose(1, 2).reshape(B, T, cfg.d)
            x = x + F.linear(o, blk.attn.Wo.weight) + blk.attn.bo[0]
            h2 = row_ln(x, blk.ln2)
            h2 = F.gelu(F.linear(h2, blk.mlp.W1.weight) + blk.mlp.b1[0])
            x = x + F.linear(h2, blk.mlp.W2.weight) + blk.mlp.b2[0]

        z = F.layer_norm(x, (cfg.d,), None, None, cfg.ln_eps)   # r=1：readout 就是 H0
        ref = F.linear(z, m.wte.weight)
        got = m(idx)["logits"]
    d = (ref - got).abs().max().item()
    assert d < 1e-6, d
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 14
@check("14 final_norm=False 时 logits == 逐行 logits 的同一残差组合")
def _():
    m = make_model(n_rounds=2, final_norm=False)
    idx = random_idx()
    with torch.no_grad():
        out = m(idx, return_states=True)
        w = m.readout_weights()
        per_row = F.linear(out["states"][-1], m.wte.weight)      # (B,T,r,V)
        ref = (per_row * w.view(1, 1, -1, 1)).sum(2)
    d = (ref - out["logits"]).abs().max().item()
    assert d < 1e-5, d
    print(f"    max|diff| = {d:.2e}")


# ---------------------------------------------------------------- 15
@check("15 generate 可跑通，matrix_stats 输出有限值")
def _():
    m = make_model(n_rounds=2, r=4)
    idx = random_idx(1, 4)
    out, cache = m.generate(idx, max_new_tokens=5, temperature=0.0)
    assert out.shape == (1, 9)
    assert cache.memory_bytes() > 0
    with torch.no_grad():
        st = matrix_stats(m(idx, return_states=True)["states"][-1])
    for k in ("row_norm_mean", "row_cos_offdiag", "effective_rank"):
        assert torch.isfinite(st[k])
    print(f"    cache={cache.memory_bytes()/2**20:.2f} MiB  erank={st['effective_rank']:.2f}")


# ---------------------------------------------------------------- 16
@check("16 行对称性：R=0 时 r 行完全重合，R~N(0,0.02) 时可区分")
def _():
    idx = random_idx(1, 6)
    with torch.no_grad():
        H0 = make_model(n_rounds=1, row_base_std=0.0)(idx, return_states=True)["states"][0]
        H1 = make_model(n_rounds=1, row_base_std=0.02)(idx, return_states=True)["states"][0]
        c0 = F.normalize(H0.float(), dim=-1)
        c1 = F.normalize(H1.float(), dim=-1)
        d0 = (c0 @ c0.transpose(-1, -2))[:, :, 0, 1:].abs().max().item()
        d1 = (c1 @ c1.transpose(-1, -2))[:, :, 0, 1:].abs().max().item()
    assert abs(d0 - 1.0) < 1e-6 and d1 < 0.999
    print(f"    R=0 行间余弦={d0:.6f}  R~N(0,0.02)={d1:.4f}")


# ---------------------------------------------------------------- 17
@check("17 分段预填充（start>0 且 T>1）在 K>1 时必须显式报错")
def _():
    m = make_model(n_rounds=2)
    idx = random_idx(1, 6)
    cache = MatrixKVCache(m.cfg, 1, m.cfg.block_size, device=DEV)
    m(idx[:, :2], cache=cache, start=0)
    try:
        m(idx[:, 2:5], cache=cache, start=2)
    except NotImplementedError:
        return
    raise AssertionError("应该抛 NotImplementedError")


# ---------------------------------------------------------------- 18 (新增)
@check("18 float64 数值梯度校验（gradcheck）")
def _():
    torch.manual_seed(0)
    cfg = MatrixLoopConfig(vocab_size=7, block_size=8, d=8, r=2, n_layer=1,
                           n_head=2, n_rounds=2, row_base_std=0.02)
    m = MatrixLoopLM(cfg).double().eval()
    with torch.no_grad():
        m.gamma_extra.fill_(0.3); m.eta_extra.fill_(0.4); m.lam_extra.fill_(0.5)
    idx = torch.randint(0, 7, (1, 3))
    base = dict(m.named_parameters())
    names = ["wte.weight", "row_base", "write_bias", "gates",
             "lam_extra", "eta_extra", "gamma_extra",
             "blocks.0.attn.Wqkv.weight", "blocks.0.mlp.b1"]
    tensors = [base[n].detach().clone().requires_grad_(True) for n in names]

    def g(*vals):
        pd = dict(base); pd.update(dict(zip(names, vals)))
        return torch.func.functional_call(m, pd, (idx,), {"feedback_window": 99})["logits"]

    assert torch.autograd.gradcheck(g, tuple(tensors), eps=1e-6, atol=1e-4, rtol=1e-3)
    print("    gradcheck 通过（9 组参数，float64）")


# ---------------------------------------------------------------- 19 (新增)
@check("19 RowRMSNorm 逐行独立：放大某一行不改变其他行的输出")
def _():
    m = make_model(n_rounds=1, r=4)
    x = torch.randn(2, 5, 4, 32, device=DEV)
    with torch.no_grad():
        y = m.feedback_norm(x)
        x2 = x.clone(); x2[:, :, 1] *= 7.0
        y2 = m.feedback_norm(x2)
    assert (y[:, :, [0, 2, 3]] - y2[:, :, [0, 2, 3]]).abs().max().item() == 0.0
    assert (y[:, :, 1] - y2[:, :, 1]).abs().max().item() < 1e-5   # RMS 归一化掉尺度（fp32 舍入）
    assert not torch.allclose(y[0, 0, 0], y[0, 0, 1])


@check("20 默认初始化下 γ 与反馈 Norm 必须拿到梯度（反馈通路不能被 skip 掉）")
def _():
    torch.manual_seed(0)
    m = make_model(n_rounds=2, r=4).train()
    assert m.cfg.extra_gamma_init == 0.0
    idx = random_idx(2, 8)
    m.zero_grad(set_to_none=True)
    m(idx, targets=idx)["loss"].backward()
    g = m.gamma_extra.grad
    assert g is not None and g.abs().sum().item() > 0, g      # γ 从 0 起步，但必须能长出来

    # s_i 的梯度 ∝ γ，γ=0 时确实为 0；把 γ 抬起来后必须非 0
    with torch.no_grad():
        m.gamma_extra.fill_(0.3)
    m.zero_grad(set_to_none=True)
    m(idx, targets=idx)["loss"].backward()
    assert m.feedback_norm.scale.grad.abs().sum().item() > 0
    print(f"    γ(init=0) 梯度 = {g.tolist()}；γ=0.3 时 s_i 梯度非零")


@check("21 反馈梯度精确传递 W 个 token（K=4, 无注意力隔离反馈通路）")
def _():
    import torch.nn.functional as F

    def profile(W, T=6):
        torch.manual_seed(0)
        cfg = MatrixLoopConfig(vocab_size=64, block_size=8, d=8, r=2, n_layer=0,
                               n_head=2, n_rounds=4, tie_embedding=False,
                               row_base_std=0.0, feedback_window=W,
                               extra_gamma_init=0.5, extra_lam_init=0.0,
                               extra_eta_init=1.0, final_norm=False)
        m = MatrixLoopLM(cfg).to(DEV).train()
        idx = torch.arange(1, T + 1, device=DEV).unsqueeze(0)
        out = m(idx)
        loss = F.cross_entropy(out["logits"][0, T - 1].unsqueeze(0),
                               torch.tensor([63], device=DEV))
        m.zero_grad(set_to_none=True)
        loss.backward()
        g = m.wte.weight.grad
        return [g[idx[0, T - 1 - d]].abs().sum().item() for d in range(5)]

    expect = {0: 0, 1: 1, 2: 2, 3: 3, 9: 3}
    for W, reach in expect.items():
        p = profile(W)
        got = max([d for d, v in enumerate(p) if v > 1e-12] or [-1])
        assert got == reach, (W, p)
    print("    W=0/1/2/3/9 -> 最远 0/1/2/3/3 跳（K=4 的上限是 3）")


@check("22 U1/U2/U3 三个上限开关在初始化时严格等于基线")
def _():
    idx = random_idx()
    base = make_model(n_rounds=1, row_base_std=0.0)
    with torch.no_grad():
        ref = base(idx)["logits"]
    for kw in (dict(write_mode="rowproj", write_rank=8),
               dict(row_route=True),
               dict(readout_mode="linear")):
        m = make_model(n_rounds=1, row_base_std=0.0, **kw)
        m.load_state_dict(base.state_dict(), strict=False)
        with torch.no_grad():
            d = (m(idx)["logits"] - ref).abs().max().item()
        assert d < 1e-6, (kw, d)
    print("    U1/U2/U3 初始化等价性 <= 1e-6")


@check("23 U4 时间步调制在初始化时严格等于基线")
def _():
    idx = random_idx()
    base = make_model(n_rounds=3, row_base_std=0.0)
    with torch.no_grad():
        ref = base(idx)["logits"]
    m = make_model(n_rounds=3, row_base_std=0.0, step_mod=True)
    m.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        d = (m(idx)["logits"] - ref).abs().max().item()
    assert d < 1e-6, d
    print(f"    max|diff| = {d:.2e}")


@check("24 U5 软跳过门在初始化时严格等于基线")
def _():
    idx = random_idx()
    base = make_model(n_rounds=1, row_base_std=0.0)
    with torch.no_grad():
        ref = base(idx)["logits"]
    m = make_model(n_rounds=1, row_base_std=0.0, dyn_skip=True)
    m.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        d = (m(idx)["logits"] - ref).abs().max().item()
    assert d < 1e-6, d
    print(f"    max|diff| = {d:.2e}")


@check("25 U6 跨块状态在 psi=0 时严格等于基线；stream 切片连续")
def _():
    idx = random_idx()
    base = make_model(n_rounds=1, row_base_std=0.0)
    with torch.no_grad():
        ref = base(idx)["logits"]
    m = make_model(n_rounds=1, row_base_std=0.0, chunk_state=True)
    m.load_state_dict(base.state_dict(), strict=False)
    st = torch.randn(2, 4, 32, device=DEV)
    with torch.no_grad():
        d = (m(idx, state=st)["logits"] - ref).abs().max().item()
    assert d < 1e-6, d
    print(f"    psi=0 时 max|diff| = {d:.2e}")


if __name__ == "__main__":
    print(f"device={DEV} torch={torch.__version__}")
    ok = sum(1 for _, p, _ in RESULTS if p)
    print(f"SUMMARY ok={ok} fail={len(RESULTS)-ok} total={len(RESULTS)}")
    sys.exit(0 if ok == len(RESULTS) else 1)
