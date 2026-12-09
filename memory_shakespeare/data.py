# -*- coding: utf-8 -*-
"""Character-level tokenizer and TinyShakespeare data pipeline."""

import json
import os

import torch


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class CharTokenizer:
    """chars = sorted(list(set(text))), exactly as specified."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text):
        return cls(sorted(list(set(text))))

    @classmethod
    def from_json(cls, obj):
        return cls(obj["chars"])

    def to_json(self):
        return {"chars": self.chars, "vocab_size": self.vocab_size}

    def encode(self, s):
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


def load_dataset(path, block_size=64, split_ratio=0.9):
    """Return (tokenizer, train_ids, val_ids) with a contiguous 90/10 split."""
    text = read_text(path)
    tok = CharTokenizer.from_text(text)
    ids = torch.tensor(tok.encode(text), dtype=torch.int64)
    n_train = int(len(ids) * split_ratio)
    train_ids = ids[:n_train]
    val_ids = ids[n_train:]
    if len(train_ids) <= block_size + 1 or len(val_ids) <= block_size + 1:
        raise ValueError("dataset too small for block_size=%d" % block_size)
    return tok, train_ids, val_ids


class ByteTokenizer:
    """Byte-level tokenizer for enwik8: every byte 0..255 is one token."""

    vocab_size = 256

    def __init__(self):
        self.chars = [chr(i) for i in range(256)]

    def encode(self, s):
        return list(s.encode("latin-1"))

    def decode(self, ids):
        return bytes(int(i) for i in ids).decode("latin-1")

    def to_json(self):
        return {"kind": "bytes", "vocab_size": 256}


def load_byte_dataset(path, train_bytes=20_000_000, val_offset=90_000_000,
                      val_bytes=5_000_000):
    """Read enwik8 as raw bytes; train on the first N bytes, validate on a fixed slice."""
    with open(path, "rb") as f:
        raw = f.read()
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
    if len(data) < val_offset + val_bytes:
        raise ValueError("file is only %d bytes, expected at least %d"
                         % (len(data), val_offset + val_bytes))
    train_ids = data[:train_bytes]
    val_ids = data[val_offset:val_offset + val_bytes]
    return ByteTokenizer(), train_ids, val_ids


def load_byte_pair(train_path, val_path):
    """Two raw byte files (e.g. MiniPile train/val) -> byte-level tensors."""
    with open(train_path, "rb") as f:
        raw_train = f.read()
    with open(val_path, "rb") as f:
        raw_val = f.read()
    train_ids = torch.frombuffer(bytearray(raw_train), dtype=torch.uint8).clone()
    val_ids = torch.frombuffer(bytearray(raw_val), dtype=torch.uint8).clone()
    return ByteTokenizer(), train_ids, val_ids


class Gpt2Tokenizer:
    """Metadata-only tokenizer for GPT-2 BPE data (ids are already on disk)."""

    vocab_size = 50257

    def encode(self, text):
        import tiktoken
        return tiktoken.get_encoding("gpt2").encode_ordinary(text)

    def decode(self, ids):
        import tiktoken
        return tiktoken.get_encoding("gpt2").decode(list(ids))


class SequentialFineweb:
    """Sequential, disjoint slices of the concatenated shard stream (for DDP + 1 epoch).

    Rank r starts at token r*T and advances by world_size*T each call, so every
    rank sees a contiguous, non-overlapping slice in document order.  Windows that
    would straddle a shard boundary are skipped.
    """

    def __init__(self, data_dir, block_size, rank=0, world_size=1, val=False, offset_tokens=0):
        import numpy as np
        prefix = "fineweb_val_" if val else "fineweb_train_"
        files = sorted(f for f in os.listdir(data_dir)
                       if f.startswith(prefix) and f.endswith(".bin"))
        if not files:
            raise SystemExit("no %s shards under %s" % (prefix, data_dir))
        self.arrays = [np.memmap(os.path.join(data_dir, f), dtype=np.uint16, mode="r")
                       for f in files]
        self.block_size = block_size
        self.world = world_size
        self.n_tokens = sum(len(a) for a in self.arrays)
        self.pos = offset_tokens + rank * block_size
        self.skip = 16          # each shard starts with a small non-text header
        self.stride = world_size * block_size
        self.np = np

    def _read(self, pos, n):
        """Read n+1 consecutive tokens starting at global position pos."""
        np = self.np
        T = self.block_size
        out = np.empty(T + 1, dtype=np.int64)
        filled = 0
        idx = 0
        pos = max(pos, 0)
        # locate shard by cumulative lengths
        cum = 0
        for i, a in enumerate(self.arrays):
            if pos < cum + len(a):
                idx, off = i, pos - cum
                if off < self.skip:
                    off = self.skip
                break
            cum += len(a)
        else:
            return None
        take = min(T + 1 - filled, len(self.arrays[idx]) - off)
        out[:take] = self.arrays[idx][off:off + take]
        filled += take
        while filled < T + 1:
            idx += 1
            if idx >= len(self.arrays):
                return None
            start = self.skip            # never read the next shard's header
            take = min(T + 1 - filled, len(self.arrays[idx]) - start)
            out[filled:filled + take] = self.arrays[idx][start:start + take]
            filled += take
        return out

    def sample(self, batch_size):
        np = self.np
        T = self.block_size
        xs = np.empty((batch_size, T), dtype=np.int64)
        ys = np.empty((batch_size, T), dtype=np.int64)
        for b in range(batch_size):
            chunk = self._read(self.pos, T)
            if chunk is None or self.pos + self.stride + T + 1 >= self.n_tokens:
                return None
            self.pos += self.stride
            xs[b] = chunk[:T]
            ys[b] = chunk[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


class FinewebData:
    """Random windows from the GPT-2 BPE FineWeb shards (uint16, vocab 50257)."""

    def __init__(self, data_dir, block_size, val=False):
        import numpy as np
        if val:
            files = [f for f in sorted(os.listdir(data_dir))
                     if f.startswith("fineweb_val_") and f.endswith(".bin")]
        else:
            files = [f for f in sorted(os.listdir(data_dir))
                     if f.startswith("fineweb_train_") and f.endswith(".bin")]
        if not files:
            raise SystemExit("no fineweb shards under %s" % data_dir)
        self.arrays = [np.memmap(os.path.join(data_dir, f), dtype=np.uint16, mode="r")
                       for f in files]
        self.block_size = block_size
        self.n_tokens = sum(len(a) for a in self.arrays)
        self.np = np
        print("[fineweb] %d shards, %.2fB tokens%s"
              % (len(self.arrays), self.n_tokens / 1e9, " (val)" if val else ""), flush=True)

    def sample(self, generator, batch_size):
        np = self.np
        T = self.block_size
        shard_ids = torch.randint(0, len(self.arrays), (batch_size,), generator=generator)
        x = np.empty((batch_size, T), dtype=np.int64)
        y = np.empty((batch_size, T), dtype=np.int64)
        for b in range(batch_size):
            a = self.arrays[int(shard_ids[b])]
            off = int(torch.randint(16, len(a) - T - 2, (1,), generator=generator))
            x[b] = a[off:off + T]
            y[b] = a[off + 1:off + 1 + T]
        return torch.from_numpy(x), torch.from_numpy(y)


def sample_starts(data_len, block_size, batch_size, generator):
    """Uniform random start indices such that data[i:i+block_size+1] is valid."""
    high = data_len - block_size
    if high <= 0:
        raise ValueError("sequence too short")
    return torch.randint(0, high, (batch_size,), generator=generator, dtype=torch.long)


def make_batch(data, starts, block_size):
    """x = data[i:i+T], y = data[i+1:i+1+T]; both int64, shape [B, T]."""
    xs = []
    ys = []
    for i in starts:
        i = int(i)
        xs.append(data[i:i + block_size])
        ys.append(data[i + 1:i + 1 + block_size])
    x = torch.stack(xs).to(torch.int64)
    y = torch.stack(ys).to(torch.int64)
    return x, y
