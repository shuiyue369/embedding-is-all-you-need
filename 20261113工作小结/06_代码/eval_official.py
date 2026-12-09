# -*- coding: utf-8 -*-
"""用**官方评测口径**测 ppl：单篇、BOS+EOS、补 pad 到 340、pad 位不参与。

为什么必须重测：之前的 20.25 是用"拼接长流 + L=128 + 每个 token 都算"的协议测的，
和官方口径（单篇 + L=340 + 忽略 pad）不是同一个指标，不能直接比。

用法：
    python eval_official.py --which official        # 官方 pretrain_512.pth
    python eval_official.py --which ours --ckpt ../ckpt/xxx.pt
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smallmodel import SmallLM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
VOCAB = 6400
PAD, IGN = 0, -100

D = 512; NL = 8; NH = 8; NKV = 2; HD = 64; INTER = 1408; EPS = 1e-5; THETA = 1e6


# ---------------- 官方 Llama 前向（手工实现，无 transformers） ----------------
def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(T, dev, dtype):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    f = torch.outer(torch.arange(T, device=dev).float(), inv)
    emb = torch.cat([f, f], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rot_half(x):
    a, b = x[..., : HD // 2], x[..., HD // 2:]
    return torch.cat([-b, a], -1)


def official_forward(ids, W):
    B, L = ids.shape
    x = W["model.embed_tokens.weight"][ids]
    cos, sin = rope(L, ids.device, x.dtype)
    for i in range(NL):
        p = "model.layers.{}.".format(i)
        h = rms(x, W[p + "input_layernorm.weight"])
        q = F.linear(h, W[p + "self_attn.q_proj.weight"]).view(B, L, NH, HD).transpose(1, 2)
        k = F.linear(h, W[p + "self_attn.k_proj.weight"]).view(B, L, NKV, HD).transpose(1, 2)
        v = F.linear(h, W[p + "self_attn.v_proj.weight"]).view(B, L, NKV, HD).transpose(1, 2)
        c, s = cos[None, None], sin[None, None]
        q = q * c + rot_half(q) * s
        k = k * c + rot_half(k) * s
        k = k.repeat_interleave(NH // NKV, dim=1)
        v = v.repeat_interleave(NH // NKV, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(o.transpose(1, 2).reshape(B, L, D), W[p + "self_attn.o_proj.weight"])
        h = rms(x, W[p + "post_attention_layernorm.weight"])
        g = F.silu(F.linear(h, W[p + "mlp.gate_proj.weight"])) * \
            F.linear(h, W[p + "mlp.up_proj.weight"])
        x = x + F.linear(g, W[p + "mlp.down_proj.weight"])
    x = rms(x, W["model.norm.weight"])
    head = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
    return F.linear(x, head)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="official", choices=["official", "ours"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    if args.limit:
        va = va[: args.limit]
    print("  验证文档 {} 篇，非 pad token {:,}，L={}".format(
        len(va), int((va != PAD).sum()), va.shape[1]), flush=True)

    if args.which == "official":
        sd = torch.load(os.path.join(DATA, "pretrain_512.pth"),
                        map_location="cpu", weights_only=False)
        W = {k: v.to(args.dev).float() for k, v in sd.items()}
        fwd = lambda ids: official_forward(ids, W)
        params = 25829888
        tag = args.tag or "官方 pretrain_512（官方口径）"
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        s = ck["model"]
        r = s["row_emb"].shape[0]
        nb = len([k for k in s if k.endswith(".Wq.weight")])
        mb = any(k.endswith(".bg") for k in s)
        ro = "res" if "gate" in s else "mean"
        m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                    inter=INTER, readout=ro, mlp_bias=mb).to(args.dev)
        m.load_state_dict(s)
        m.eval()
        fwd = lambda ids: m(ids)
        params = sum(p.numel() for p in m.parameters())
        tag = args.tag or os.path.basename(args.ckpt)
        print("  ckpt step={} r={} blocks={} mlp_bias={} readout={} 参数 {:,}".format(
            ck.get("step") or ck.get("opt_step"), r, nb, mb, ro, params), flush=True)

    ce = a1 = a5 = nb = 0
    with torch.no_grad():
        for s in range(0, len(va), args.batch):
            ids = torch.as_tensor(np.asarray(va[s:s + args.batch]), dtype=torch.long).to(args.dev)
            lab = ids.clone()
            lab[ids == PAD] = IGN
            o = fwd(ids[:, :-1]).float()
            y = lab[:, 1:]
            ce += float(F.cross_entropy(o.reshape(-1, VOCAB), y.reshape(-1),
                                        ignore_index=IGN, reduction="sum"))
            keep = y != IGN
            top = o.topk(5, dim=-1).indices
            a1 += int(((top[..., 0] == y) & keep).sum())
            a5 += int((((top == y[..., None]).any(-1)) & keep).sum())
            nb += int(keep.sum())

    res = {"model": tag, "params": params, "tokens": nb, "val_loss": ce / nb,
           "ppl": math.exp(min(ce / nb, 20)), "top1": a1 / nb, "top5": a5 / nb,
           "val_file": "docs_mini_val.npy", "protocol": "official (per-doc, L=340, ignore pad)"}
    print("\n  === {} ===".format(tag))
    print("  val_loss {:.4f}   ppl {:.2f}   top1 {:.2f}%   top5 {:.2f}%   （{} token）".format(
        res["val_loss"], res["ppl"], res["top1"] * 100, res["top5"] * 100, nb))
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("  已保存 ->", args.save)


if __name__ == "__main__":
    main()
