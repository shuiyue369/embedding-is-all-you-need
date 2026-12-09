# -*- coding: utf-8 -*-
"""用 MiniMind 官方分词器把 pretrain_t2t_mini.jsonl 编码成 token 数组。

产出（全部落在 ../data/）：
    mm_train.npy    训练 token（uint16，vocab 6400 够用）
    mm_val.npy      验证 token（最后 N 篇，独立拼接）
    mm_val_texts.jsonl  验证集原文（用于在**完全相同的文本**上评测 MiniMind 官方模型）

设计要点：
  · 用官方 tokenizer.json（BPE-6400），与 MiniMind2-Small 完全同一分词
    => ppl 可以直接比，不需要换算 BPC
  · 篇间用 eos(2) 分隔，模拟"多篇拼接"的语言模型训练
  · 验证集取**最后** N 篇（与训练不重叠），并单独存原文
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
TK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")
SRC = os.path.join(DATA, "pretrain_t2t_mini.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-docs", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 篇（调试用）")
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--prefix", default="mm")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TK)
    V = tk.get_vocab_size()
    eos = 2
    print("  分词器 vocab={}  eos_id={}".format(V, eos), flush=True)

    docs = []
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line).get("text") or ""
            except Exception:
                continue
            if t:
                docs.append(t)
            if args.limit and len(docs) >= args.limit:
                break
    print("  读入 {:,} 篇，总字符 {:,}".format(
        len(docs), sum(len(d) for d in docs)), flush=True)

    val_docs = docs[-args.val_docs:]
    tr_docs = docs[:-args.val_docs]

    def encode_all(texts, tag):
        out = []
        t0 = time.time()
        B = 20000
        for i in range(0, len(texts), B):
            batch = texts[i:i + B]
            encs = tk.encode_batch(batch)
            for e in encs:
                out.append(np.asarray(e.ids, dtype=np.uint16))
                out.append(np.asarray([eos], dtype=np.uint16))
            if (i // B) % 10 == 0:
                print("    {} {:,}/{:,}  {:.0f}s".format(
                    tag, i, len(texts), time.time() - t0), flush=True)
        return np.concatenate(out) if out else np.zeros(0, np.uint16)

    tr = encode_all(tr_docs, "train")
    va = encode_all(val_docs, "val")
    print("  训练 token {:,}".format(len(tr)))
    print("  验证 token {:,}".format(len(va)))

    np.save(os.path.join(DATA, args.prefix + "_train.npy"), tr)
    np.save(os.path.join(DATA, args.prefix + "_val.npy"), va)
    with open(os.path.join(DATA, args.prefix + "_val_texts.jsonl"), "w", encoding="utf-8") as f:
        for t in val_docs:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    print("\n  已保存:")
    for n in (args.prefix + "_train.npy", args.prefix + "_val.npy", args.prefix + "_val_texts.jsonl"):
        p = os.path.join(DATA, n)
        print("    {:<24} {:.1f} MB".format(n, os.path.getsize(p) / 1e6))


if __name__ == "__main__":
    main()
