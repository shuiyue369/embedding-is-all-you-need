# -*- coding: utf-8 -*-
"""Streaming MiniMind JSONL tokenization, deterministic split and fixed-length packing."""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer


DTYPE_MAP = {"uint16": np.uint16, "uint32": np.uint32}
ARRAY_CODE = {"uint16": "H", "uint32": "I"}


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_tokenizer_path(path: str) -> Path:
    p = Path(path)
    if p.is_dir():
        for name in ("tokenizer.json", "tokenizer_config.json"):
            cand = p / name
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"no tokenizer.json found under {p}")
    if not p.is_file():
        raise FileNotFoundError(f"tokenizer not found: {p}")
    return p


def resolve_data_path(path: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    # MiniMind old/new naming compatibility.
    if p.name == "pretrain_t2t.jsonl":
        alt = p.with_name("pretrain_hq.jsonl")
    elif p.name == "pretrain_hq.jsonl":
        alt = p.with_name("pretrain_t2t.jsonl")
    else:
        alt = None
    if alt is not None and alt.is_file():
        print(f"[data] {p} not found; using legacy fallback {alt}", flush=True)
        return alt
    raise FileNotFoundError(f"data file not found: {p}")


def load_tokenizer(path: str) -> Tuple[Tokenizer, Path]:
    p = resolve_tokenizer_path(path)
    tok = Tokenizer.from_file(str(p))
    return tok, p


def special_ids(tok: Tokenizer) -> Tuple[int, int, str, str]:
    candidates = ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
    bos = eos = None
    bos_name = eos_name = ""
    for name in candidates:
        tid = tok.token_to_id(name)
        if tid is not None:
            bos = eos = tid
            bos_name = eos_name = name
            break
    if bos is None:
        bos = eos = 0
        bos_name = eos_name = "<id:0>"
    return int(bos), int(eos), bos_name, eos_name


def _flush(fh, buf: array.array) -> None:
    if len(buf):
        fh.write(buf.tobytes())
        del buf[:]


def prepare(args: argparse.Namespace) -> None:
    data_path = resolve_data_path(args.data_path)
    tok, tok_path = load_tokenizer(args.tokenizer_path)
    vocab_size = tok.get_vocab_size()
    dtype_name = "uint16" if vocab_size <= 65535 else "uint32"
    dtype = DTYPE_MAP[dtype_name]
    code = ARRAY_CODE[dtype_name]
    bos, eos, bos_name, eos_name = special_ids(tok)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_train = out_dir / "train.raw"
    tmp_val = out_dir / "val.raw"
    print(f"[prepare] data={data_path} ({data_path.stat().st_size/1e9:.3f} GB)", flush=True)
    print(f"[prepare] tokenizer={tok_path} vocab={vocab_size} dtype={dtype_name} "
          f"BOS={bos}({bos_name}) EOS={eos}({eos_name})", flush=True)
    print(f"[prepare] split rule: sample_index % {args.val_every} == 0 -> validation", flush=True)

    counters = {"train": 0, "val": 0}
    samples = {"train": 0, "val": 0}
    train_buf = array.array(code)
    val_buf = array.array(code)
    val_indices: List[int] = []
    pending: List[Tuple[bool, str]] = []
    t0 = time.perf_counter()

    with open(data_path, "r", encoding="utf-8") as src, \
            open(tmp_train, "wb") as ftrain, open(tmp_val, "wb") as fval:
        line_idx = 0
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("text", "")
            if text is None:
                text = ""
            is_val = (line_idx % args.val_every) == 0
            if is_val:
                val_indices.append(line_idx)
            pending.append((is_val, str(text)))
            line_idx += 1
            if len(pending) >= args.tokenize_batch:
                _encode_and_write(pending, tok, bos, eos, is_val=None,
                                  train_buf=train_buf, val_buf=val_buf,
                                  ftrain=ftrain, fval=fval,
                                  counters=counters, samples=samples)
                pending.clear()
                if line_idx % (args.tokenize_batch * 20) == 0:
                    print(f"[prepare] samples={line_idx:,} train_tokens={counters['train']:,} "
                          f"val_tokens={counters['val']:,} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if pending:
            _encode_and_write(pending, tok, bos, eos, is_val=None,
                              train_buf=train_buf, val_buf=val_buf,
                              ftrain=ftrain, fval=fval,
                              counters=counters, samples=samples)
        _flush(ftrain, train_buf)
        _flush(fval, val_buf)

    if counters["val"] < args.min_val_tokens:
        raise SystemExit(
            f"validation split has {counters['val']:,} tokens < min {args.min_val_tokens:,}; "
            f"rerun with a smaller --val_every (e.g. 50)"
        )

    # Fixed-length packing: the stream is contiguous; drop the final short block.
    block = args.context_length + 1
    n_train_blocks = counters["train"] // block
    n_val_blocks = counters["val"] // block
    train_tokens = n_train_blocks * block
    val_tokens = n_val_blocks * block
    if n_train_blocks == 0 or n_val_blocks == 0:
        raise SystemExit("not enough tokens to build one packed block")

    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    os.replace(tmp_train, train_bin)
    os.replace(tmp_val, val_bin)
    os.truncate(train_bin, train_tokens * dtype().itemsize)
    os.truncate(val_bin, val_tokens * dtype().itemsize)

    train_sha = sha256_file(train_bin)
    val_sha = sha256_file(val_bin)
    tok_sha = sha256_file(tok_path)
    data_sha = sha256_file(data_path)
    meta = {
        "version": 1,
        "data_path": str(data_path.resolve()),
        "data_sha256": data_sha,
        "tokenizer_path": str(tok_path.resolve()),
        "tokenizer_sha256": tok_sha,
        "vocab_size": int(vocab_size),
        "dtype": dtype_name,
        "context_length": int(args.context_length),
        "block_tokens": int(block),
        "bos_id": bos,
        "eos_id": eos,
        "bos_token": bos_name,
        "eos_token": eos_name,
        "val_every": int(args.val_every),
        "split_rule": f"sample_index % {args.val_every} == 0 -> validation",
        "packing": "BOS+text+EOS per sample, concatenated stream, fixed blocks of context_length+1, final partial block dropped",
        "train_samples": int(samples["train"]),
        "val_samples": int(samples["val"]),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "train_blocks": int(n_train_blocks),
        "val_blocks": int(n_val_blocks),
        "train_bin": "train.bin",
        "val_bin": "val.bin",
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "prepared_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prepare_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(meta, out_dir / "meta.json")
    manifest = {
        "total_samples": int(samples["train"] + samples["val"]),
        "train_samples": int(samples["train"]),
        "val_samples": int(samples["val"]),
        "val_every": int(args.val_every),
        "rule": f"sample_index % {args.val_every} == 0 -> validation",
        "val_sample_indices": val_indices,
        "data_sha256": data_sha,
        "tokenizer_sha256": tok_sha,
    }
    manifest_path = out_dir / "split_manifest.json"
    atomic_json(manifest, manifest_path)
    manifest_sha = sha256_file(manifest_path)
    meta["split_manifest"] = "split_manifest.json"
    meta["split_manifest_sha256"] = manifest_sha
    atomic_json(meta, out_dir / "meta.json")
    checks = {
        "train_sha256": train_sha,
        "val_sha256": val_sha,
        "tokenizer_sha256": tok_sha,
        "data_sha256": data_sha,
    }
    atomic_json(checks, out_dir / "checksums.json")
    print(f"[prepare] done in {meta['prepare_seconds']}s", flush=True)
    print(f"[prepare] train {train_tokens:,} tokens / {n_train_blocks:,} blocks; "
          f"val {val_tokens:,} tokens / {n_val_blocks:,} blocks", flush=True)
    print(f"[prepare] train_sha256={train_sha}", flush=True)
    print(f"[prepare] val_sha256={val_sha}", flush=True)


def _encode_and_write(pending, tok, bos, eos, is_val, train_buf, val_buf, ftrain, fval, counters, samples):
    texts = [t for _, t in pending]
    encodings = tok.encode_batch(texts, add_special_tokens=False)
    for (is_val_sample, _), enc in zip(pending, encodings):
        ids = [bos]
        ids.extend(enc.ids)
        ids.append(eos)
        if is_val_sample:
            val_buf.extend(ids)
            counters["val"] += len(ids)
            samples["val"] += 1
            if len(val_buf) > 1_000_000:
                _flush(fval, val_buf)
        else:
            train_buf.extend(ids)
            counters["train"] += len(ids)
            samples["train"] += 1
            if len(train_buf) > 1_000_000:
                _flush(ftrain, train_buf)


def atomic_json(obj: Dict, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def verify(prepared_dir: str, full_hash: bool = True) -> Dict:
    d = Path(prepared_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    dtype = DTYPE_MAP[meta["dtype"]]
    block = meta["block_tokens"]
    expected_train = meta["train_blocks"] * block * dtype().itemsize
    expected_val = meta["val_blocks"] * block * dtype().itemsize
    for name, size in (("train.bin", expected_train), ("val.bin", expected_val)):
        p = d / name
        if not p.is_file():
            raise FileNotFoundError(p)
        if p.stat().st_size != size:
            raise ValueError(f"{p} size {p.stat().st_size} != expected {size}")
    if full_hash:
        if sha256_file(d / "train.bin") != meta["train_sha256"]:
            raise ValueError("train.bin SHA256 mismatch")
        if sha256_file(d / "val.bin") != meta["val_sha256"]:
            raise ValueError("val.bin SHA256 mismatch")
        if sha256_file(Path(meta["tokenizer_path"])) != meta["tokenizer_sha256"]:
            raise ValueError("tokenizer SHA256 mismatch")
    print(f"[verify] OK {d} train={meta['train_tokens']:,} val={meta['val_tokens']:,} "
          f"vocab={meta['vocab_size']} dtype={meta['dtype']} blocks={meta['train_blocks']:,}/"
          f"{meta['val_blocks']:,}", flush=True)
    return meta


class PreparedData:
    def __init__(self, prepared_dir: str, context_length: int, verify_hashes: bool = True):
        self.dir = Path(prepared_dir)
        self.meta = verify(prepared_dir, full_hash=verify_hashes) if verify_hashes else \
            json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        if int(self.meta["context_length"]) != int(context_length):
            raise ValueError(
                f"prepared context_length={self.meta['context_length']} != requested {context_length}"
            )
        self.context_length = int(context_length)
        self.block = self.context_length + 1
        self.dtype = DTYPE_MAP[self.meta["dtype"]]
        self.train = np.memmap(self.dir / self.meta["train_bin"], dtype=self.dtype, mode="r",
                               shape=(self.meta["train_blocks"], self.block))
        self.val = np.memmap(self.dir / self.meta["val_bin"], dtype=self.dtype, mode="r",
                             shape=(self.meta["val_blocks"], self.block))
        self.vocab_size = int(self.meta["vocab_size"])
        self.checksums = {
            "train_sha256": self.meta["train_sha256"],
            "val_sha256": self.meta["val_sha256"],
            "tokenizer_sha256": self.meta["tokenizer_sha256"],
            "data_sha256": self.meta["data_sha256"],
        }

    def _blocks_to_xy(self, blocks: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.from_numpy(np.array(blocks, copy=True)).long()
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    def train_micro_batches(self, step: int, sequences: int = 16, micro_batch_size: int = 4):
        if sequences % micro_batch_size != 0:
            raise ValueError("sequences must be divisible by micro_batch_size")
        start = step * sequences
        end = start + sequences
        if end > self.meta["train_blocks"]:
            raise IndexError(
                f"step {step} needs blocks [{start},{end}) but only "
                f"{self.meta['train_blocks']:,} training blocks exist"
            )
        x, y = self._blocks_to_xy(self.train[start:end])
        out = []
        for i in range(0, sequences, micro_batch_size):
            out.append((x[i:i + micro_batch_size], y[i:i + micro_batch_size]))
        return out

    def val_batches(self, eval_blocks: int, batch_size: int = 4):
        n = int(self.meta["val_blocks"])
        k = min(int(eval_blocks), n)
        idx = np.linspace(0, n - 1, k).round().astype(np.int64)
        idx = np.unique(idx)
        batches = []
        for i in range(0, len(idx), batch_size):
            j = idx[i:i + batch_size]
            x, y = self._blocks_to_xy(self.val[j])
            batches.append((x, y))
        return batches

    @property
    def tokens_per_sequence(self) -> int:
        return self.context_length


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniMind JSONL -> packed uint16/uint32 bins")
    sub = p.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data_path", default="./dataset/pretrain_t2t.jsonl")
    prep.add_argument("--tokenizer_path", default="./data/tokenizer.json")
    prep.add_argument("--out_dir", default="./data/prepared")
    prep.add_argument("--context_length", type=int, default=1024)
    prep.add_argument("--val_every", type=int, default=100,
                      help="every Nth raw sample becomes validation")
    prep.add_argument("--min_val_tokens", type=int, default=500_000)
    prep.add_argument("--tokenize_batch", type=int, default=512)
    ver = sub.add_parser("verify")
    ver.add_argument("--prepared_dir", default="./data/prepared")
    ver.add_argument("--no_full_hash", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "verify":
        verify(args.prepared_dir, full_hash=not args.no_full_hash)


if __name__ == "__main__":
    main()
