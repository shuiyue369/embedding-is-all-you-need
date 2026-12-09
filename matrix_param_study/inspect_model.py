# -*- coding: utf-8 -*-
"""
不训练，只做结构检查：
  python inspect_model.py --config configs/matrix_4l128.py
  python inspect_model.py --config configs/matrix_4l128.py --smoke      # 前向+反向一次（CPU，2x32 token）

输出：参数量、det(W) 初始化统计、初始 logits/loss、各矩阵位置的梯度是否非零。
"""

import argparse
import os
import runpy
import sys

import torch

from model import GPT, GPTConfig, MatrixLinear, MatrixEmbedding, MatrixLayerNorm, det2

BASE = os.path.dirname(os.path.abspath(__file__))


def load_cfg(path):
    ns = runpy.run_path(path)
    return dict(ns["CONFIG"])


def build(cfg_dict, vocab_size):
    keys = dict(block_size=256, n_layer=4, n_head=4, n_embd=128, dropout=0.0, bias=False,
                matrix=True, init="iid", init_std=0.02, readout_scale="sqrt_d")
    keys.update({k: cfg_dict[k] for k in list(keys) if k in cfg_dict})
    return GPT(GPTConfig(vocab_size=vocab_size, **keys))


def describe_params(model):
    print("\n--- parameters ---")
    total = 0
    for name, p in model.named_parameters():
        total += p.numel()
    print("total: {:,d} ({:.3f}M)".format(total, total / 1e6))
    groups = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        groups[top] = groups.get(top, 0) + p.numel()
    for k in sorted(groups):
        print("  {:<10s} {:,d}".format(k, groups[k]))


def describe_init(model):
    print("\n--- effective weights det(W) at init ---")
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, MatrixLinear):
                w = mod.effective_weight()
                q = torch.quantile(w.flatten(), torch.tensor([0.01, 0.5, 0.99]))
                print("  %-28s mean %+0.4f std %.4f p1 %+0.3f p50 %+0.3f p99 %+0.3f"
                      % (name, w.mean(), w.std(), q[0], q[1], q[2]))
                if name.count(".") >= 3:
                    break
        if isinstance(model.tok_emb, MatrixEmbedding):
            w = det2(model.tok_emb.weight)
            print("  tok_emb(det)               mean %+0.4f std %.4f" % (w.mean(), w.std()))
        if isinstance(model.ln_f, MatrixLayerNorm):
            g = det2(model.ln_f.weight)
            print("  ln_f gain(det)             mean %+0.4f std %.4f min %.4f max %.4f"
                  % (g.mean(), g.std(), g.min(), g.max()))


def smoke(model, vocab_size, device="cpu"):
    print("\n--- smoke test (forward/backward, no training loop) ---")
    torch.manual_seed(0)
    x = torch.randint(0, vocab_size, (2, 32), device=device)
    y = torch.randint(0, vocab_size, (2, 32), device=device)
    model.train()
    logits, loss = model(x, y)
    print("logits: shape %s  mean %+0.4f  std %.4f  |max| %.4f"
          % (tuple(logits.shape), logits.mean(), logits.std(), logits.abs().max()))
    print("loss: %.4f  (ln(65)=%.4f)" % (loss.item(), torch.log(torch.tensor(float(vocab_size)))))
    assert torch.isfinite(loss), "non-finite loss"

    loss.backward()
    if isinstance(model.blocks[0].attn.c_attn, MatrixLinear):
        g = model.blocks[0].attn.c_attn.weight.grad
        print("c_attn grad std per matrix position:")
        for i in range(2):
            for j in range(2):
                print("   [%d,%d] %.3e" % (i, j, g[..., i, j].std()))
        assert g.abs().sum() > 0, "zero gradient"

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.step()
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        _, loss2 = model(x, y)
    print("loss after one AdamW step: %.4f" % loss2.item())
    assert torch.isfinite(loss2), "non-finite loss after step"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(BASE, "configs", "matrix_4l128.py"))
    ap.add_argument("--vocab-size", type=int, default=65)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compare", default=None, help="another config to compare parameter counts")
    ap.add_argument("--set", action="append", default=[], metavar="K=V", help="override config entries")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if v.lower() in ("true", "false"):
            v = v.lower() == "true"
        else:
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
        cfg[k] = v
    print("config:", args.config)
    for k in sorted(cfg):
        print("  %-14s %r" % (k, cfg[k]))

    model = build(cfg, args.vocab_size)
    describe_params(model)
    describe_init(model)

    if args.compare:
        other = build(load_cfg(args.compare), args.vocab_size)
        a, b = model.num_parameters(), other.num_parameters()
        print("\n--- compare ---")
        print("{}: {:,d}".format(args.config, a))
        print("{}: {:,d}  (ratio {:.2f}x)".format(args.compare, b, b / a))

    if args.smoke:
        smoke(model.to(args.device), args.vocab_size, device=args.device)


if __name__ == "__main__":
    main()
