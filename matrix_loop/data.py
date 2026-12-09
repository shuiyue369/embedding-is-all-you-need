# -*- coding: utf-8 -*-
"""顺序切片的数据加载器（不做随机窗口采样）。

用法：
    ds = SequentialSlicer("/root/minimind/data/pretrain_full",
                          block_size=512, batch_size=8, split="train")
    for step in range(n_steps):
        x, y = ds.next_batch()          # x,y: (B, T) int64
        ...
        ds.state_dict()                 # 断点续训时可精确恢复

语义：
    * 训练集从 token 流头开始，按 (T+1) 长度顺序切块；一个 epoch 内第 j 个 batch
      永远是 [j*B*(T+1), (j+1)*B*(T+1)) 这一段，和进程、机器、重启次数无关。
    * 读完尾部不足一批时丢弃，回到 0 开始下一个 epoch（epoch 计数 +1）。
    * 验证集取流尾固定一段（meta 里的 n_val），同样顺序切，不 wrap。
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple

import numpy as np
import torch


class SequentialSlicer:
    def __init__(self, root: str, block_size: int, batch_size: int,
                 split: str = "train", start_step: int = 0, device="cpu"):
        with open(os.path.join(root, "meta.json")) as f:
            self.meta = json.load(f)
        assert split in ("train", "val")
        self.split = split
        self.T = int(block_size)
        self.B = int(batch_size)
        self.device = device

        if split == "train":
            self.offset, self.n = 0, int(self.meta["n_train"])
        else:
            self.offset, self.n = int(self.meta["n_train"]), int(self.meta["n_val"])

        self.span = self.B * (self.T + 1)                 # 一个 batch 覆盖的 token 数
        self.n_batches = self.n // self.span               # 尾部不足一批 -> 丢弃
        if self.n_batches <= 0:
            raise ValueError(f"{split} 集太小（{self.n} tokens < {self.span}）")

        self.data = np.memmap(os.path.join(root, "tokens.bin"), dtype=np.uint16,
                              mode="r", offset=self.offset * 2, shape=(self.n,))
        self.step = 0
        self.epoch = 0
        self.set_step(start_step)

    # ---------------- 顺序切片 ----------------
    def set_step(self, step: int):
        """把读取位置精确设到第 step 个 batch（用于断点续训）。"""
        self.step = int(step)
        self.epoch, self.pos = divmod(self.step, self.n_batches)
        self.ptr = self.pos * self.span

    def limit(self, n_tokens: int):
        """把训练集截断到前 n_tokens（用于「小数据 + 多 epoch」的过拟合实验）。"""
        self.n = min(self.n, int(n_tokens))
        self.n_batches = self.n // self.span
        if self.n_batches <= 0:
            raise ValueError(f"limit={n_tokens} 太小，不足一个 batch")
        self.set_step(0)

    def state_dict(self) -> dict:
        return {"step": self.step, "epoch": self.epoch, "pos": self.pos,
                "block_size": self.T, "batch_size": self.B, "split": self.split,
                "n": self.n}

    def load_state_dict(self, st: dict):
        if "n" in st and st["n"] != self.n:
            raise ValueError(f"数据长度不一致：ckpt={st['n']} 当前={self.n}")
        cur = {"block_size": self.T, "batch_size": self.B}
        for k in ("block_size", "batch_size"):
            if k in st and st[k] != cur[k]:
                raise ValueError(f"{k} 不一致：ckpt={st[k]} 当前={cur[k]}")
        self.set_step(st["step"])

    def next_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.split == "train" and self.pos >= self.n_batches:
            self.epoch += 1
            self.pos = 0
            self.ptr = 0
        if self.split == "val" and self.pos >= self.n_batches:
            raise StopIteration("val 集已经读完一遍")

        start = self.ptr
        chunk = np.asarray(self.data[start:start + self.span], dtype=np.int64)
        chunk = chunk.reshape(self.B, self.T + 1)
        x = torch.from_numpy(chunk[:, :self.T].copy())
        y = torch.from_numpy(chunk[:, 1:].copy())
        self.step += 1
        self.pos += 1
        self.ptr += self.span
        if self.device != "cpu":
            x, y = x.to(self.device), y.to(self.device)
        return x, y

    def __iter__(self):
        while True:
            if self.split == "val" and self.pos >= self.n_batches:
                return
            yield self.next_batch()




class StreamSlicer:
    """每行一条**连续** token 流（U6 跨块记忆用）。

    与 SequentialSlicer 的区别：第 s 步第 r 行的窗口是 [r*per + s*T, +T+1)，
    即同一行在相邻步之间是连续的 512 token，状态可以跨步传递。
    """

    def __init__(self, root: str, block_size: int, batch_size: int,
                 split: str = "train", device="cpu"):
        with open(os.path.join(root, "meta.json")) as f:
            self.meta = json.load(f)
        self.T = int(block_size)
        self.B = int(batch_size)
        self.device = device
        self.split = split
        if split == "train":
            self.offset, self.n = 0, int(self.meta["n_train"])
        else:
            self.offset, self.n = int(self.meta["n_train"]), int(self.meta["n_val"])
        self.per = self.n // self.B                       # 每行的连续长度
        self.n_windows = (self.per - 1) // self.T         # 每行能取多少个窗口
        self.data = np.memmap(os.path.join(root, "tokens.bin"), dtype=np.uint16,
                              mode="r", offset=self.offset * 2, shape=(self.n,))
        self.step = 0

    def set_step(self, step: int):
        self.step = int(step)

    def state_dict(self):
        return {"stream_step": self.step, "row_len": self.per}

    def load_state_dict(self, st):
        self.set_step(st.get("stream_step", 0))

    def next_batch(self):
        T, B = self.T, self.B
        x = np.empty((B, T), dtype=np.int64)
        y = np.empty((B, T), dtype=np.int64)
        s = self.step % self.n_windows
        for r in range(B):
            start = r * self.per + s * T
            seg = np.asarray(self.data[start:start + T + 1], dtype=np.int64)
            x[r] = seg[:T]
            y[r] = seg[1:]
        self.step += 1
        xt = torch.from_numpy(x)
        yt = torch.from_numpy(y)
        if self.device != "cpu":
            xt, yt = xt.to(self.device), yt.to(self.device)
        return xt, yt


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/root/minimind/data/pretrain_mini")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    ds = SequentialSlicer(a.root, a.block, a.batch)
    print(json.dumps(ds.meta, indent=2, ensure_ascii=False))
    for i in range(3):
        x, y = ds.next_batch()
        print(i, tuple(x.shape), x[0, :6].tolist(), y[0, :6].tolist(), "ptr=", ds.ptr)
    ds2 = SequentialSlicer(a.root, a.block, a.batch)
    ds2.set_step(2)
    x2, _ = ds2.next_batch()
    ds3 = SequentialSlicer(a.root, a.block, a.batch)
    ds3.next_batch(); ds3.next_batch()
    x3, _ = ds3.next_batch()
    print("resume@step2 == 顺序读到第3个batch:", torch.equal(x2, x3))