# -*- coding: utf-8 -*-
"""A/B 基准：在原实现与 fast 实现之间对比（**必须分进程跑**，否则类级 patch 会串味）。

用法:
  python bench_ab.py            # 原实现
  python bench_ab.py --fast     # 优化版
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

VOCAB = 6400
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.abspath(os.path.join(HERE, ".."))


def bench(fn, n=5, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length", type=int, default=340)
    args = ap.parse_args()

    if args.fast:
        import smallmodel_fast as mod
        tag = "fast"
    else:
        import smallmodel as mod
        tag = "orig"

    ck = torch.load(os.path.join(B, "ckpt", "r4_round2.pt"), map_location="cpu",
                    weights_only=False)
    st = ck["model"]
    r = st["row_emb"].shape[0]
    nb = len([k for k in st if k.endswith(".Wq.weight")])
    m = mod.SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                    inter=1408, readout="res" if "gate" in st else "mean",
                    mlp_bias=any(k.endswith(".bg") for k in st)).cuda()
    m.load_state_dict(st)
    m.eval()

    Bt, L = args.batch, args.length
    ids = torch.randint(3, VOCAB, (Bt, L), device="cuda")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)

    def fwd():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(ids)

    def fb():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            loss = F.cross_entropy(o.reshape(-1, VOCAB).float(),
                                   ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        m(ids)
    mem_f = torch.cuda.max_memory_allocated() / 1e9

    t_f = bench(fwd)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_fb = bench(fb, n=3, warm=1)
    mem_fb = torch.cuda.max_memory_allocated() / 1e9

    toks = Bt * L
    print("  [{}] B={} L={} | 前向 {:.1f} ms ({:.0f} tok/s) | fwd+bwd {:.1f} ms ({:.0f} tok/s) | 显存 fwd {:.2f} / fwd+bwd {:.2f} GB".format(
        tag, Bt, L, t_f * 1000, toks / t_f, t_fb * 1000, toks * 0.997 / t_fb, mem_f, mem_fb))


if __name__ == "__main__":
    main()
