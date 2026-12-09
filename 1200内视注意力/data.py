# -*- coding: utf-8 -*-
"""顺序切片数据读取：前 1B token 训练，1B 之后的固定 10M 做验证。"""
import json
import os

import numpy as np

HEADER = 512          # 每个分片前 512 个 uint16 是头部（1024 字节）


class SeqBins:
    """把多个 .bin 分片按文件名字典序拼成一个逻辑 token 流。

    global token t  →  (shard, offset)
    严格顺序：分片从前往后，片内从前往后，同一 token 只出现一次。
    """

    def __init__(self, files):
        self.files = sorted(files)
        self.lens = []
        for f in self.files:
            n = (os.path.getsize(f) - HEADER * 2) // 2
            self.lens.append(n)
        self.offsets = np.cumsum([0] + self.lens)
        self.total = int(self.offsets[-1])
        self.arrs = [np.memmap(f, dtype=np.uint16, mode="r", offset=HEADER * 2) for f in self.files]

    def get(self, start, n, ctx=1024):
        """取 [start, start+n) 这段 token，reshape 成 (n//ctx, ctx)。"""
        assert start + n <= self.total
        rows = n // ctx
        out = np.empty(rows * ctx, dtype=np.int64)
        p = 0
        t = start
        while p < rows * ctx:
            si = int(np.searchsorted(self.offsets, t, side="right") - 1)
            loc = t - int(self.offsets[si])
            take = min(rows * ctx - p, self.lens[si] - loc)
            out[p:p + take] = self.arrs[si][loc:loc + take]
            p += take
            t += take
        return out.reshape(rows, ctx)


def build_index(data_dir, n_train_tokens, n_val_tokens, ctx=1024, val_file=None):
    """返回 (train_seq, val_seq, manifest)。"""
    files = sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir)
                   if f.startswith("fineweb_train_") and f.endswith(".bin"))
    assert files, f"{data_dir} 下没有 fineweb_train_*.bin"
    tr = SeqBins(files)
    # 训练只用前 n_train_tokens
    assert tr.total >= n_train_tokens, f"训练分片总量 {tr.total:,} < 要求 {n_train_tokens:,}"

    if val_file is None:
        val_file = os.path.join(data_dir, "fineweb_val_000000.bin")
    va = SeqBins([val_file])
    assert va.total >= n_val_tokens

    manifest = {
        "data_dir": data_dir,
        "shards": [os.path.basename(f) for f in files],
        "shard_tokens": tr.lens,
        "total_tokens_available": tr.total,
        "train_tokens": n_train_tokens,
        "train_steps_if_batch_524288": n_train_tokens // 524288,
        "val_file": os.path.basename(val_file),
        "val_tokens": n_val_tokens,
        "dtype": "uint16",
        "header_uint16": HEADER,
    }
    return tr, va, manifest
