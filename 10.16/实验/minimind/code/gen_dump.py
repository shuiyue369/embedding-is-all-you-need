# -*- coding: utf-8 -*-
"""直接导出原始生成文本：r=4 vs r=1，同一提示，两种解码。

只做"摆事实"，不算任何指标 —— 由人眼判断。

用法:
  python gen_dump.py --n 10 --max-new 100
"""
import argparse
import os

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
def generate(m, ids, max_new, T, K, gen, dev):
    x = ids
    out = []
    eos = False
    for _ in range(max_new):
        logits = m(x[:, -340:]).float()[:, -1, :]
        if T <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            lg = logits / T
            if K:
                v, _ = torch.topk(lg, K)
                lg[lg < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(lg, -1), 1, generator=gen)
        t = int(nxt[0, 0])
        if t == EOS:
            eos = True
            break
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
    return out, eos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gen_raw.txt"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    m4, ck4 = load_model(os.path.join(HERE, "..", "ckpt", "r4_aligned.pt"), dev)
    m1, ck1 = load_model(os.path.join(HERE, "..", "ckpt", "r1_aligned.pt"), dev)

    L = []
    L.append("r=4 step={} ppl={:.3f}   |   r=1 step={} ppl={:.3f}".format(
        ck4["opt_step"], float(np.exp(min(ck4["best"], 20))),
        ck1["opt_step"], float(np.exp(min(ck1["best"], 20)))))
    L.append("同一提示、同一解码、同一随机种子；续写 {} token\n".format(args.max_new))

    for mode, (T, K) in (("贪心 T=0", (0.0, 0)), ("采样 T=0.9 top_k=50", (0.9, 50))):
        L.append("#" * 78)
        L.append("#  解码方式：" + mode)
        L.append("#" * 78)
        for i in range(args.n):
            toks = [int(t) for t in va[i] if t != PAD]
            prompt = toks[: args.prompt_len]
            ids = torch.tensor([prompt], dtype=torch.long, device=dev)
            g = None
            if T > 0:
                g = torch.Generator(device=dev); g.manual_seed(args.seed + i)
            o4, e4 = generate(m4, ids, args.max_new, T, K, g, dev)
            if T > 0:
                g = torch.Generator(device=dev); g.manual_seed(args.seed + i)
            o1, e1 = generate(m1, ids, args.max_new, T, K, g, dev)
            L.append("-" * 78)
            L.append("【提示 {}】{}".format(i + 1, tk.decode(prompt)))
            L.append("")
            L.append("▸ r=4（{} token{}）".format(len(o4), "，EOS 收尾" if e4 else ""))
            L.append(tk.decode(o4))
            L.append("")
            L.append("▸ r=1（{} token{}）".format(len(o1), "，EOS 收尾" if e1 else ""))
            L.append(tk.decode(o1))
            L.append("")

    txt = "\n".join(L)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
