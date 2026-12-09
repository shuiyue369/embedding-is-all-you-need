# -*- coding: utf-8 -*-
"""纯贪心解码的退化统计：r=4 vs r=1，N 个提示。

方法说明（为什么只用贪心）：
  · 这个模型是纯 next-token 预训练，从没针对温度/top_k 校准过；
    采样只是给它加随机噪声，衡量的是噪声而非能力。
  · 贪心解码是确定性映射：同提示 → 唯一输出，两模型严格配对，
    没有抽样方差。要提升统计功效只能**加提示数量**，不是加采样次数。

度量（都在 token 序列上算，避免中文字符/字节干扰）：
  · max_rep   最长重复片段的 token 数（degeneration 的直接指标）
  · dedup     5-gram 去重率（1.0 = 完全不重复）
  · eos       是否自然收尾
  · ntok      生成长度
  · loop20    max_rep >= 20 视为"退化成循环"

用法: python gen_greedy_stat.py --n 500
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from smallmodel import SmallLM

VOCAB, PAD, EOS = 6400, 0, 2
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
TOK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in s else "mean",
                mlp_bias=any(k.endswith(".bg") for k in s)).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck


@torch.no_grad()
def greedy(m, ids, max_new, dev):
    x = ids
    out = []
    eos = False
    for _ in range(max_new):
        nxt = m(x[:, -340:]).float()[:, -1, :].argmax(-1, keepdim=True)
        t = int(nxt[0, 0])
        if t == EOS:
            eos = True
            break
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
    return out, eos


def max_rep_tokens(seq):
    """最长重复片段（token 级，二分 + 集合）。"""
    n = len(seq)
    if n < 4:
        return 0
    lo, hi, best = 2, n // 2, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        seen = set()
        hit = False
        for i in range(n - mid + 1):
            sub = tuple(seq[i:i + mid])
            if sub in seen:
                hit = True
                break
            seen.add(sub)
        if hit:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def dedup5(seq):
    g = [tuple(seq[i:i + 5]) for i in range(max(0, len(seq) - 4))]
    return len(set(g)) / max(1, len(g))


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    z = (min(w, l) + 0.5 - n / 2) / math.sqrt(n / 4)
    return max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gen_greedy.json"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    n = min(args.n, len(va))
    m4, ck4 = load_model(os.path.join(HERE, "..", "ckpt", "r4_aligned.pt"), dev)
    m1, ck1 = load_model(os.path.join(HERE, "..", "ckpt", "r1_aligned.pt"), dev)

    rows = []
    t0 = time.time()
    for i in range(n):
        toks = [int(t) for t in va[i] if t != PAD]
        ids = torch.tensor([toks[: args.prompt_len]], dtype=torch.long, device=dev)
        o4, e4 = greedy(m4, ids, args.max_new, dev)
        o1, e1 = greedy(m1, ids, args.max_new, dev)
        rows.append({"i": i, "r4": [len(o4), max_rep_tokens(o4), dedup5(o4), int(e4)],
                                  "r1": [len(o1), max_rep_tokens(o1), dedup5(o1), int(e1)]})
        if (i + 1) % 50 == 0:
            print("  {}/{} （{:.0f} 秒）".format(i + 1, n, time.time() - t0), flush=True)

    keys = ("ntok", "max_rep", "dedup", "eos")
    print("\n  === 贪心解码 · {} 个提示（完全确定性，两模型严格配对）===".format(n))
    print("  {:<10}{:>10}{:>10}{:>10}{:>12}{:>10}".format(
        "指标", "r=4", "r=1", "差", "r4胜:负", "p值"))
    out = {"n": n, "keys": list(keys), "rows": rows}
    for j, k in enumerate(keys):
        v4 = [r["r4"][j] for r in rows]
        v1 = [r["r1"][j] for r in rows]
        w = l = 0
        for a, b in zip(v4, v1):
            if a == b:
                continue
            better_high = (k != "max_rep")
            if (a > b) == better_high:
                w += 1
            else:
                l += 1
        p = sign_p(w, l)
        print("  {:<10}{:>10.3f}{:>10.3f}{:>+10.3f}{:>9}:{:<3}{:>10.4f}".format(
            k, np.mean(v4), np.mean(v1), np.mean(v4) - np.mean(v1), w, l, p))
        out[k] = {"r4": float(np.mean(v4)), "r1": float(np.mean(v1)),
                  "win": w, "lose": l, "p": p}
    # 退化率
    loop4 = np.mean([1 if r["r4"][1] >= 20 else 0 for r in rows])
    loop1 = np.mean([1 if r["r1"][1] >= 20 else 0 for r in rows])
    print("\n  退化成循环（最长重复 >= 20 token）比例: r=4 {:.1%}   r=1 {:.1%}".format(loop4, loop1))
    out["loop20"] = {"r4": float(loop4), "r1": float(loop1)}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n  已保存 ->", args.out)


if __name__ == "__main__":
    main()
