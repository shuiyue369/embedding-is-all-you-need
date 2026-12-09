# -*- coding: utf-8 -*-
"""评测 MiniMind2-Small 官方检查点，在**与训练完全相同**的验证集上算 ppl。

为什么要自己写前向：本机没有 transformers，只有 torch+safetensors。
这里按 Llama 的结构手工实现（与官方 config 逐项对应）：
    hidden 512 · 8 层 · 8 头 · GQA(2 KV) · head_dim 64
    SwiGLU(1408) · RMSNorm(eps 1e-5) · RoPE(theta 1e6) · 词嵌入权重绑定

用法:
    python eval_baseline.py                 # 全量 823K token（GPU 更合适）
    python eval_baseline.py --limit 50000   # 只测前 5 万 token（CPU 快速核对）
    python eval_baseline.py --threads 2     # 限制 CPU 线程，避免影响用户
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
MDL = os.path.join(DATA, "minimind2_small_baseline")

D = 512
NL = 8
NH = 8
NKV = 2
HD = 64
INTER = 1408
VOCAB = 6400
EPS = 1e-5
THETA = 1e6


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope_cos_sin(T, dev, dtype):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    t = torch.arange(T, device=dev).float()
    freqs = torch.outer(t, inv)                 # (T, HD/2)
    emb = torch.cat([freqs, freqs], dim=-1)     # (T, HD)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return torch.cat([-x2, x1], dim=-1)


def qk_rope(q, k, cos, sin):
    """q,k: (B, H, L, HD)"""
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


def forward(ids, W, causal=True):
    B, L = ids.shape
    x = W["model.embed_tokens.weight"][ids]          # (B,L,D)
    cos, sin = rope_cos_sin(L, ids.device, x.dtype)
    for i in range(NL):
        p = "model.layers.{}.".format(i)
        h = rms(x, W[p + "input_layernorm.weight"])
        q = F.linear(h, W[p + "self_attn.q_proj.weight"]).view(B, L, NH, HD).transpose(1, 2)
        k = F.linear(h, W[p + "self_attn.k_proj.weight"]).view(B, L, NKV, HD).transpose(1, 2)
        v = F.linear(h, W[p + "self_attn.v_proj.weight"]).view(B, L, NKV, HD).transpose(1, 2)
        q, k = qk_rope(q, k, cos, sin)
        rep = NH // NKV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        o = o.transpose(1, 2).reshape(B, L, D)
        x = x + F.linear(o, W[p + "self_attn.o_proj.weight"])
        h = rms(x, W[p + "post_attention_layernorm.weight"])
        g = F.silu(F.linear(h, W[p + "mlp.gate_proj.weight"])) * \
            F.linear(h, W[p + "mlp.up_proj.weight"])
        x = x + F.linear(g, W[p + "mlp.down_proj.weight"])
    x = rms(x, W["model.norm.weight"])
    head = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
    return F.linear(x, head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--save", default=os.path.join(DATA, "baseline_scores.json"))
    ap.add_argument("--pth", default=os.path.join(DATA, "pretrain_512.pth"))
    ap.add_argument("--tag", default="MiniMind2-Small pretrain_512")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    va = torch.as_tensor(np.load(os.path.join(DATA, "mm_val2.npy")), dtype=torch.long)
    if args.limit:
        va = va[: args.limit]
    print("  验证 token {:,}  device={}  threads={}".format(
        len(va), args.dev, args.threads), flush=True)

    if args.pth:
        sd = torch.load(args.pth, map_location="cpu", weights_only=False)
        if "model" in sd and not hasattr(next(iter(sd.values())), "shape"):
            sd = sd["model"]
    else:
        sd = load_file(os.path.join(MDL, "model.safetensors"))
    W = {k: v.to(args.dev).float() for k, v in sd.items()}
    print("  键数 {}  lm_head 独立: {}".format(len(W), "lm_head.weight" in W), flush=True)
    tot = sum(v.numel() for v in W.values())
    print("  官方检查点参数 {:,}  张量 {}".format(tot, len(W)), flush=True)

    n = (len(va) - 1) // args.block
    fwd = {"cpu": forward}
    ce, a1, a5, nb = 0.0, 0, 0, 0
    with torch.no_grad():
        for s in range(0, n, args.batch):
            idx = [torch.arange(i * args.block, i * args.block + args.block + 1)
                   for i in range(s, min(s + args.batch, n))]
            xb = torch.stack([va[i] for i in idx]).to(args.dev)
            o = forward(xb[:, :-1], W)
            y = xb[:, 1:]
            ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                        reduction="sum"))
            top = o.topk(5, dim=-1).indices
            a1 += int((top[..., 0] == y).sum())
            a5 += int((top == y[..., None]).any(-1).sum())
            nb += y.numel()
            if (s // args.batch) % 20 == 0:
                print("    {:,}/{:,} tokens  running ppl {:.3f}".format(
                    nb, n * args.block, math.exp(min(ce / max(1, nb), 20))),
                    flush=True)

    res = {"model": args.tag, "params": tot,
           "tokens": nb, "val_loss": ce / nb,
           "ppl": math.exp(min(ce / nb, 20)),
           "top1": a1 / nb, "top5": a5 / nb,
           "val_file": "mm_val2.npy", "limit": args.limit}
    print("\n  === 官方基线 ===")
    print("  val_loss {:.4f}   ppl {:.2f}   top1 {:.2f}%   top5 {:.2f}%".format(
        res["val_loss"], res["ppl"], res["top1"] * 100, res["top5"] * 100))
    with open(args.save, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("  已保存 ->", args.save)


if __name__ == "__main__":
    main()
