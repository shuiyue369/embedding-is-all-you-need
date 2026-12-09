# -*- coding: utf-8 -*-
"""THUCNews 大语料加载器（与 corpora.py 接口兼容，便于直接替换）。

THUCNews 每条是 {"id","title","content"}，把 title + content 拼成一篇。
与诗歌语料的差别：
  · 字符集不同：THUCNews 约 4,500 个不同字（诗歌语料 9,729 个，古诗用字更生僻）
  · THUCNews 是整段新闻，句子长、跨句依赖强，理论上需要更深的层数才能建模

用法：
    from corpora_thuc import load_thucnews, build_char_vocab, encode_stream, make_lm_batches
"""
import glob
import json
import os
import random

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THUC_DIR = os.path.join(ROOT, "data", "THUCNews")


def load_thucnews(max_docs=None, seed=0):
    """返回 list[str]，每篇 = title + 换行 + content"""
    files = sorted(glob.glob(os.path.join(THUC_DIR, "*.jsonl")))
    if not files:
        raise FileNotFoundError(f"没找到 {THUC_DIR}/*.jsonl")
    docs = []
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                t = (o.get("title") or "").strip()
                c = (o.get("content") or "").strip()
                if not c:
                    continue
                docs.append((t + "\n" + c) if t else c)
                if max_docs and len(docs) >= max_docs:
                    return docs
    return docs


def build_char_vocab(docs, max_vocab=None, min_freq=2):
    from collections import Counter
    c = Counter()
    for d in docs:
        c.update(d)
    items = [(ch, n) for ch, n in c.items() if n >= min_freq]
    items.sort(key=lambda z: -z[1])
    if max_vocab:
        items = items[:max_vocab]
    itos = ["<pad>", "<unk>"] + [ch for ch, _ in items]
    stoi = {ch: i for i, ch in enumerate(itos)}
    return stoi, itos


def encode_stream(docs, stoi, unk=1, sep="\n"):
    """把多篇文章连成一条长流，篇间用 sep（映射到它自己的 id）"""
    arr = []
    sep_id = stoi.get(sep)
    for d in docs:
        arr.extend(stoi.get(ch, unk) for ch in d)
        if sep_id is not None:
            arr.append(sep_id)
    return np.asarray(arr, dtype=np.int32)


def make_lm_batches(ids, block, batch, steps, seed=0):
    rng = random.Random(seed)
    n = len(ids)
    for _ in range(steps):
        starts = [rng.randrange(0, n - block - 1) for _ in range(batch)]
        x = np.stack([ids[s:s + block] for s in starts])
        y = np.stack([ids[s + 1:s + 1 + block] for s in starts])
        yield (torch.from_numpy(x).long(), torch.from_numpy(y).long())


if __name__ == "__main__":
    docs = load_thucnews()
    stoi, itos = build_char_vocab(docs, max_vocab=4000)
    arr = encode_stream(docs, stoi)
    unk = int((arr == 1).sum())
    print(f"篇数 {len(docs):,}")
    print(f"总字符 {sum(len(d) for d in docs):,}")
    print(f"编码后 token {len(arr):,}")
    print(f"词表 {len(itos):,}   <unk> 占 {unk/len(arr)*100:.2f}%")
    print(f"平均每篇 {sum(len(d) for d in docs)/len(docs):.1f} 字")
