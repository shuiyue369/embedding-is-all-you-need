# -*- coding: utf-8 -*-
"""流式把大 jsonl 编码成 token 二进制（低内存、匀速）。

和 build_tokens.py 的区别：
  · 不把所有文本读进内存（原版在 846 万篇时占 10.9 GB 且碎片化严重，速度掉 30 倍）
  · 不攒 numpy 小数组列表，每批直接 tofile 追加
  · 验证集取**最后 N 篇**：先数一遍总行数，再按行号分流
  · 输出 .bin（uint16 原始字节），训练侧用 np.memmap 打开

用法:
    python build_tokens_stream.py --src ../data/pretrain_t2t.jsonl --prefix full --val-docs 4000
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

EOS = 2
BATCH = 20000


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            n += b.count(b"\n")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--prefix", default="full")
    ap.add_argument("--val-docs", type=int, default=4000)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TK)
    print("  分词器 vocab={}  (RAYON_NUM_THREADS={})".format(
        tk.get_vocab_size(), os.environ.get("RAYON_NUM_THREADS", "默认")), flush=True)

    t0 = time.time()
    total = count_lines(args.src)
    print("  总行数 {:,}  （计数用 {:.0f}s）".format(total, time.time() - t0), flush=True)
    n_train = total - args.val_docs

    tr_path = os.path.join(DATA, args.prefix + "_train.bin")
    va_path = os.path.join(DATA, args.prefix + "_val.bin")
    ftr = open(tr_path, "wb")
    fva = open(va_path, "wb")
    n_tr = n_va = 0
    n_chars = 0

    batch, idx = [], 0

    def flush(batch, idx, is_va):
        nonlocal n_tr, n_va
        encs = tk.encode_batch(batch)
        arr = []
        for e in encs:
            arr.append(np.asarray(e.ids, dtype=np.uint16))
            arr.append(np.asarray([EOS], dtype=np.uint16))
        buf = np.concatenate(arr) if arr else np.zeros(0, np.uint16)
        if is_va:
            buf.tofile(fva)
            n_va += len(buf)
        else:
            buf.tofile(ftr)
            n_tr += len(buf)

    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                t = json.loads(line).get("text") or ""
            except Exception:
                idx += 1
                continue
            n_chars += len(t)
            batch.append(t)
            idx += 1
            if len(batch) >= BATCH:
                flush(batch, idx, idx > n_train)
                batch = []
                print("    {:,}/{:,} 篇  train {:,} val {:,} token  {:.0f}s".format(
                    idx, total, n_tr, n_va, time.time() - t0), flush=True)
            if idx >= total:
                break
    if batch:
        flush(batch, idx, idx > n_train)
    ftr.close()
    fva.close()

    print("\n  完成 {:.0f} 分钟".format((time.time() - t0) / 60))
    print("  字符 {:,}".format(n_chars))
    print("  训练 token {:,}   {:.1f} MB".format(n_tr, os.path.getsize(tr_path) / 1e6))
    print("  验证 token {:,}   {:.1f} MB".format(n_va, os.path.getsize(va_path) / 1e6))
    with open(os.path.join(DATA, args.prefix + "_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"docs": total, "chars": n_chars, "train_tokens": n_tr,
                   "val_tokens": n_va, "val_docs": args.val_docs,
                   "src": os.path.basename(args.src)}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
