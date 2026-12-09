# -*- coding: utf-8 -*-
"""MiniMind 语料 -> uint16 token 流（顺序切片版）

规则（与「随机窗口采样」相对）：
  1. 按文件行序（= 文档顺序）逐条编码，文档之间插入 <|endoftext|>（id=0）；
  2. 全部 token 按顺序拼成一条连续流，不打乱、不重排；
  3. 验证集 = 流的**最后** val_tokens 个 token（顺序切出来的尾部），其余为训练集；
  4. 训练时从流头开始，按 (block_size+1) 顺序切块，不重叠、不随机跳窗口。

输出：
  tokens.bin   小端 uint16，长度 = n_tokens
  meta.json    {n_tokens, n_train, n_val, eos_id, vocab_size, tokenizer, source, workers}

用法：
  python prepare_data.py --src /root/minimind/dataset/pretrain_t2t.jsonl \
      --out /root/minimind/data/pretrain_full --workers 8 --val-tokens 2000000
"""
import argparse
import array
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import orjson
from tokenizers import Tokenizer

EOS_ID = 0


def find_chunk_bounds(path: str, n_chunks: int):
    """按行边界把文件切成 n_chunks 段，返回 [(start, end), ...]。"""
    size = os.path.getsize(path)
    bounds = [0]
    with open(path, "rb") as f:
        for i in range(1, n_chunks):
            f.seek(size * i // n_chunks)
            f.readline()                       # 丢掉半行
            pos = f.tell()
            if pos < size:
                bounds.append(pos)
    bounds.append(size)
    bounds = sorted(set(bounds))
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _encode_chunk(job):
    path, start, end, tok_path, idx, tmpdir = job
    tok = Tokenizer.from_file(tok_path)
    buf = array.array("H")
    n_docs = 0
    n_bad = 0
    with open(path, "rb") as f:
        f.seek(start)
        pos = start
        while pos < end:
            line = f.readline()
            if not line:
                break
            pos += len(line)
            if not line.strip():
                continue
            try:
                text = orjson.loads(line)["text"]
            except Exception:
                n_bad += 1
                continue
            buf.extend(tok.encode(text, add_special_tokens=False).ids)
            buf.append(EOS_ID)
            n_docs += 1
    arr = np.frombuffer(buf, dtype=np.uint16).copy()
    out = os.path.join(tmpdir, f"part_{idx:05d}.npy")
    np.save(out, arr)
    return idx, out, int(arr.size), n_docs, n_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--tokenizer", default="/root/minimind/tokenizer/tokenizer.json")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--tmp", default="/root/minimind/data/_parts")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.tmp, exist_ok=True)
    for stale in ("meta.json", "meta.json.tmp"):
        p = os.path.join(args.out, stale)
        if os.path.exists(p):
            os.remove(p)
    t0 = time.time()

    bounds = find_chunk_bounds(args.src, args.workers)
    jobs = [(args.src, s, e, args.tokenizer, i, args.tmp)
            for i, (s, e) in enumerate(bounds)]
    print(f"[prep] src={args.src} size={os.path.getsize(args.src)/1e9:.2f}GB "
          f"chunks={len(jobs)} workers={args.workers}", flush=True)

    with Pool(min(args.workers, len(jobs))) as pool:
        results = []
        for r in pool.imap_unordered(_encode_chunk, jobs):
            results.append(r)
            print(f"[prep] chunk {r[0]} tokens={r[2]/1e6:.1f}M docs={r[3]} "
                  f"bad={r[4]} elapsed={time.time()-t0:.0f}s", flush=True)
    results.sort(key=lambda r: r[0])           # 用 chunk 编号排序 -> 严格保持文档顺序

    total = sum(r[2] for r in results)
    n_docs = sum(r[3] for r in results)
    n_bad = sum(r[4] for r in results)
    if total == 0:
        raise RuntimeError("没有编码出任何 token：语料字段不是 {'text': ...}？")
    if n_bad > 0.01 * max(1, n_docs + n_bad):
        raise RuntimeError(f"坏行比例过高：bad={n_bad} docs={n_docs}")
    n_val = min(args.val_tokens, max(1, total // 20))
    n_train = total - n_val
    print(f"[prep] docs={n_docs} bad={n_bad} val={n_val/1e6:.2f}M "
          f"(requested {args.val_tokens/1e6:.2f}M)", flush=True)

    bin_path = os.path.join(args.out, "tokens.bin")
    with open(bin_path, "wb") as fo:
        for _, p, n, _, _ in results:
            arr = np.load(p, mmap_mode="r")
            arr.tofile(fo)
            os.remove(p)

    meta = {
        "n_tokens": total,
        "n_train": n_train,
        "n_val": n_val,
        "eos_id": EOS_ID,
        "vocab_size": 6400,
        "tokenizer": args.tokenizer,
        "source": args.src,
        "order": "sequential",                 # 顺序切片：文档顺序 -> 连续 token 流
        "val_position": "tail",
        "workers": args.workers,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = os.path.join(args.out, "meta.json")
    with open(meta_path + ".tmp", "w") as f:      # 原子替换，避免 meta 与 bin 错配
        json.dump(meta, f, indent=2, ensure_ascii=False)
    os.replace(meta_path + ".tmp", meta_path)

    print(f"[prep] done tokens={total/1e6:.1f}M train={n_train/1e6:.1f}M "
          f"val={n_val/1e6:.1f}M size={os.path.getsize(bin_path)/1e9:.2f}GB "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
