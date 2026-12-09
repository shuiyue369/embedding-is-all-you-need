# -*- coding: utf-8 -*-
"""从**全量语料**（pretrain_t2t.jsonl, 8.3 GB）尾部分出一份"谁都没训过"的评测集。

为什么需要：mini 集那份文件，官方模型是当整份训练用的，
所以 `docs_mini_val.npy` 到底是"它见过"还是"没见过"无法证明。
而全量语料是另一份更大的文件（mini 只是它的一小部分来源），
官方 26M 只用 mini 训练过（train_pretrain.py 的默认 data_path 就是 mini），
所以**全量语料的文档对官方和我们都是没见过**。

产出：docs_full_val.npy  (N, 340) uint16，官方口径（BOS+EOS+pad）
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
TK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")
SRC = os.path.join(DATA, "pretrain_t2t.jsonl")
BOS, EOS, PAD = 1, 2, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=os.path.join(DATA, "docs_full_val.npy"))
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--maxlen", type=int, default=340)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TK)

    # 先数总行数，取最后 n 篇
    total = 0
    with open(args.src, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            total += b.count(b"\n")
    print("  全量语料共 {:,} 行，取最后 {} 篇".format(total, args.n), flush=True)

    docs = []
    start = max(0, total - args.n)
    with open(args.src, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line).get("text") or ""
            except Exception:
                continue
            ids = tk.encode(t, add_special_tokens=False).ids[: args.maxlen - 2]
            toks = [BOS] + ids + [EOS]
            row = np.zeros(args.maxlen, dtype=np.uint16)
            row[: len(toks)] = toks
            docs.append(row)
    arr = np.stack(docs)
    np.save(args.out, arr)
    print("  已保存 {}  形状 {}  非 pad {:,}（{:.1f}%）".format(
        os.path.basename(args.out), arr.shape, int((arr != PAD).sum()),
        (arr != PAD).mean() * 100))
    print("  样例：", docs[0][:20].tolist())


if __name__ == "__main__":
    main()
