# -*- coding: utf-8 -*-
"""定位 r=4 的时间去向，并验证读出层的等价代数化简。

重点验证：
  原实现  lg = einsum("blrd,vd->blrv", s, E)        -> (B,L,r,V) 巨型张量
          out = lg.mean(2) + einsum(diff, gate)
  等价式  w  = s.mean(2) + Σ_r gate_r (s_r - s_{r-1})   -> (B,L,d)
          out = w @ E                                -> (B,L,V)
  两者数学**完全相等**，但后者 FLOPs ÷r、显存从 557MB 降到 0。
"""
import os
import time

import torch
import torch.nn.functional as F

from smallmodel import SmallLM

VOCAB = 6400
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))
dev = "cuda"


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in s else "mean",
                mlp_bias=any(k.endswith(".bg") for k in s)).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck, r, nb


def bench(fn, n=8, warm=4):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n * 1000


def readout_old(m, s):
    E = m.tok.weight
    lg = torch.einsum("blrd,vd->blrv", s, E)
    if m.readout == "mean" or m.r == 1:
        return lg.mean(2)
    base = lg.mean(2)
    diff = lg[:, :, 1:, :] - lg[:, :, :-1, :]
    return base + torch.einsum("blrv,r->blv", diff, m.gate)


def readout_new(m, s):
    """等价化简：先在 d 维组合，再做一次 d×V 投影。"""
    E = m.tok.weight
    r = m.r
    if m.readout == "mean" or r == 1:
        return F.linear(s.mean(2), E)
    w = s.mean(2).clone()
    if r > 1:
        d = s[:, :, 1:, :] - s[:, :, :-1, :]                  # (B,L,r-1,d)
        w = w + torch.einsum("blrd,r->bld", d, m.gate)
    return F.linear(w, E)


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    m, ck, r, nb = load(os.path.join(B, "ckpt", "r4_round2.pt"))
    print("  r={} blocks={} step={}".format(r, nb, ck["opt_step"]))
    Bt, L = 16, 340
    ids = torch.randint(3, VOCAB, (Bt, L), device=dev)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t_all = bench(lambda: m(ids))
        print("\n  === 前向耗时分解（B={}, L={}, r={}, 无 compile）===".format(Bt, L, r))
        print("    整模型                        {:8.1f} ms".format(t_all))

        x = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
        t_tok = bench(lambda: m.tok(ids))
        print("      embedding                 {:8.1f} ms".format(t_tok))

        blk = m.blocks[0]
        t_blk = bench(lambda: blk(x))
        print("      单 block ×{}              {:8.1f} ms  (合计 {:.1f})".format(
            nb, t_blk, t_blk * nb))

        h = blk.n1(x)
        t_attn = bench(lambda: blk.attn(h))
        print("        其中 attn               {:8.1f} ms  (合计 {:.1f})".format(
            t_attn, t_attn * nb))
        y = blk.n2(x)
        t_mlp = bench(lambda: blk.mlp(y))
        print("        其中 mlp                {:8.1f} ms  (合计 {:.1f})".format(
            t_mlp, t_mlp * nb))
        zo = torch.zeros(Bt, L, r, 512, device=dev, dtype=torch.bfloat16)
        t_B = bench(lambda: torch.einsum("btjd,ijd->btid", zo, blk.B))
        t_n2 = bench(lambda: blk.n2(x))
        print("        其中 n2(RMS+混行)       {:8.1f} ms  (合计 {:.1f})".format(
            t_n2, t_n2 * nb))
        print("           └ 仅 B 混行           {:8.1f} ms  (合计 {:.1f})".format(
            t_B, t_B * nb))

        s = m.nf(m.blocks[-1](m.blocks[0](x)))
        t_old = bench(lambda: readout_old(m, s))
        t_new = bench(lambda: readout_new(m, s))
        print("\n      readout 原实现            {:8.1f} ms".format(t_old))
        print("      readout 等价化简          {:8.1f} ms   （快 {:.1f}×）".format(
            t_new, t_old / t_new))

        o1 = readout_old(m, s)
        o2 = readout_new(m, s)
        print("      两者最大绝对误差          {:.3e}  （应≈0）".format(
            (o1.float() - o2.float()).abs().max().item()))

        lg = m(ids)
        t_ce = bench(lambda: F.cross_entropy(lg.reshape(-1, VOCAB).float(),
                                             ids.reshape(-1)))
        print("\n      仅 cross_entropy          {:8.1f} ms".format(t_ce))

        # 读出层的显存流量
        torch.cuda.reset_peak_memory_stats()
        readout_old(m, s)
        p_old = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        readout_new(m, s)
        p_new = torch.cuda.max_memory_allocated() / 1e9
        print("      readout 显存峰值 原/新    {:.2f} / {:.2f} GB".format(p_old, p_new))

    # fwd+bwd
    def fb_old():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            loss = F.cross_entropy(o.reshape(-1, VOCAB).float(), ids[:, 1:].reshape(-1))
        loss.backward()
        m.zero_grad(set_to_none=True)

    t = bench(fb_old, n=4, warm=2)
    print("\n    单次 fwd+bwd（原）            {:8.1f} ms  -> 8×accum = {:.2f} s/step".format(
        t, t * 8 / 1000))
    print("    （实测训练 3.31 s/step，compile 已开）")


if __name__ == "__main__":
    main()
