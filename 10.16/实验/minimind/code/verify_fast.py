# -*- coding: utf-8 -*-
"""验证两处等价化简是否**数学精确**（fp32 下应为 1e-6 级误差），并测速。

优化 1（读出层）：
  原  lg=einsum("blrd,vd->blrv"); out=lg.mean(2)+einsum(lg差分,gate)
  新  w=s.mean(2)+einsum(s差分,gate); out=w@E
      —— 先在 d 维组合再做一次 d×V 投影，FLOPs ÷r，不产生 (B,L,r,V)

优化 2（注意力）：
  原  for i in range(r): SDPA(...)  → r 次调用，每次 r 个"head"
  新  一次 SDPA，把 (i,j) 展平成 r² 个 head
      —— 同样的 r² 张图、同样的 softmax，只是批到一起
"""
import os
import time

import torch
import torch.nn.functional as F

import smallmodel as sm

VOCAB = 6400
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))
dev = "cuda"

# ---------------------------------------------------------------- 新实现
def attn_fast(self, x, causal=True):
    import math
    Bn, L, r, d = x.shape
    H, G, hd = self.n_heads, self.n_kv, self.hd
    h = self.n1(x)
    q = (self.Wq(h) + self.bq).view(Bn, L, r, H, hd)
    k = (self.Wk(h) + self.bk).view(Bn, L, r, G, hd)
    v = (self.Wv(h) + self.bv).view(Bn, L, r, G, hd)
    cos, sin = sm.rope_tables(L, hd, x.device, q.dtype)
    q = sm.apply_rope(q, cos, sin, L)
    k = sm.apply_rope(k, cos, sin, L)
    k = k.index_select(3, self.kv_idx)
    v = v.index_select(3, self.kv_idx)
    q_ = q.permute(0, 3, 2, 1, 4)          # (B,H,r,L,hd)
    k_ = k.permute(0, 3, 2, 1, 4)
    v_ = v.permute(0, 3, 2, 1, 4)
    # 把 (i,j) 展平成 r*r 个 head：head 序号 = i*r + j
    qf = q_.reshape(Bn * H, r, 1, L, hd).expand(Bn * H, r, r, L, hd).reshape(
        Bn * H, r * r, L, hd).contiguous()
    kf = k_.reshape(Bn * H, r, L, hd).unsqueeze(1).expand(
        Bn * H, r, r, L, hd).reshape(Bn * H, r * r, L, hd).contiguous()
    vf = v_.reshape(Bn * H, r, L, hd).unsqueeze(1).expand(
        Bn * H, r, r, L, hd).reshape(Bn * H, r * r, L, hd).contiguous()
    o = F.scaled_dot_product_attention(qf, kf, vf, is_causal=causal,
                                       scale=hd ** -0.5)      # (B*H, r*r, L, hd)
    o = o.reshape(Bn * H, r, r, L, hd).sum(dim=2)             # 对 j 求和
    o = o.reshape(Bn, H, r, L, hd).permute(0, 3, 2, 1, 4).reshape(Bn, L, r, d)
    if r > 1 and self.j_mode == "div_r":
        o = o / r
    elif r > 1 and self.j_mode == "sqrt":
        o = o / math.sqrt(r)
    return o


def forward_fast(self, ids, return_logits_each=False):
    x = self.tok(ids)[:, :, None, :] + self.row_emb[None, None]
    for b in self.blocks:
        x = b(x)
    s = self.nf(x)                                  # (B,L,r,d)
    E = self.tok.weight
    if self.readout == "mean" or self.r == 1:
        out = F.linear(s.mean(2), E)
        return (out, None) if return_logits_each else out
    w = s.mean(2)
    diff = s[:, :, 1:, :] - s[:, :, :-1, :]          # (B,L,r-1,d)
    w = w + torch.einsum("blrd,r->bld", diff, self.gate)
    out = F.linear(w, E)                            # (B,L,V) 只做一次
    return (out, None) if return_logits_each else out


def load(run_fast):
    if run_fast:
        sm.Block.attn = attn_fast
        sm.SmallLM.forward = forward_fast
    ck = torch.load(os.path.join(B, "ckpt", "r4_round2.pt"), map_location="cpu",
                    weights_only=False)
    st = ck["model"]
    r = st["row_emb"].shape[0]
    nb = len([k for k in st if k.endswith(".Wq.weight")])
    m = sm.SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                   inter=1408, readout="res" if "gate" in st else "mean",
                   mlp_bias=any(k.endswith(".bg") for k in st)).to(dev)
    m.load_state_dict(st)
    m.eval()
    return m, ck


def bench(fn, n=6, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def main():
    Bt, L = 16, 340
    ids = torch.randint(3, VOCAB, (Bt, L), device=dev)

    print("  === 精度验证（fp32，关闭 autocast）===")
    m_old, _ = load(False)
    with torch.no_grad():
        o_old = m_old(ids)
    m_new, _ = load(True)
    with torch.no_grad():
        o_new = m_new(ids)
    d = (o_old - o_new).abs()
    print("    logits 最大绝对误差 {:.3e}   相对 {:.3e}".format(
        d.max().item(), (d / (o_old.abs() + 1e-6)).max().item()))
    print("    结论: {}".format("✅ 数值等价（fp32 精度内）" if d.max().item() < 1e-3
                                else "❌ 不等价，需检查"))

    print("\n  === 前向耗时（bf16 autocast，无 compile）===")
    res = {}
    for tag, fast in (("原实现", False), ("优化版", True)):
        m, _ = load(fast)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            t = bench(lambda: m(ids))
        res[tag] = t
        print("    {:<8} {:8.1f} ms".format(tag, t))
        del m
        torch.cuda.empty_cache()
    print("    加速 {:.2f}×".format(res["原实现"] / res["优化版"]))

    print("\n  === fwd+bwd 耗时（训练实际路径，无 compile）===")
    res2 = {}
    for tag, fast in (("原实现", False), ("优化版", True)):
        m, _ = load(fast)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)

        def step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(ids[:, :-1])
                loss = F.cross_entropy(o.reshape(-1, VOCAB).float(),
                                       ids[:, 1:].reshape(-1))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        t = bench(step, n=4, warm=2)
        res2[tag] = t
        print("    {:<8} {:8.1f} ms  -> 8×accum ≈ {:.2f} s/step".format(tag, t, t * 8 / 1000))
        del m, opt
        torch.cuda.empty_cache()
    print("    加速 {:.2f}×".format(res2["原实现"] / res2["优化版"]))

    print("\n  === 显存峰值 ===")
    for tag, fast in (("原实现", False), ("优化版", True)):
        m, _ = load(fast)
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids)
            loss = F.cross_entropy(o.reshape(-1, VOCAB).float(), ids.reshape(-1))
        loss.backward()
        print("    {:<8} {:.2f} GB".format(tag, torch.cuda.max_memory_allocated() / 1e9))
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
