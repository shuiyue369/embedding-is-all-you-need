# -*- coding: utf-8 -*-
"""构建扩展语料编码（用冻结的 4002 词表，验证集保持不变）。

必须在 snapshot_vocab.py 之后、新类别下载完成之后运行。

产出: ext_train_ids.npy   = 原训练集 + 新增类别（同一 stoi 编码）
      ext_stats.json      = 统计信息
验证集直接用 val_ids.npy（不变，保证与之前实验可比）。
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "train"))
import corpora_thuc  # noqa: E402

THUC = corpora_thuc.THUC_DIR
CHUNK = 20_000_000          # 每次向量化转换 20M 字符，控制内存


def load_docs_from(files):
    docs = []
    for fp in files:
        n0 = len(docs)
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
        print("  {}: {} 篇".format(os.path.basename(fp), len(docs) - n0), flush=True)
    return docs


def encode_fast(docs, stoi, sep="\n"):
    """向量化编码：把字符码点映射成 id（比逐字符 dict 快 ~50 倍）。

    注意两点（第一版踩过的坑）：
      1. 词表里有 <pad>/<unk> 这类多字符串，ord() 只接受长度 1，必须跳过
      2. lut 默认值必须填 unk 的 id（不能是 0，0 是 <pad>）
      3. 篇间分隔符要在同一缓冲里逐篇追加，不能按 chunk 追加
    """
    unk = stoi.get("<unk>", 1)
    lut = np.full(0x110000, unk, dtype=np.int32)
    for ch, i in stoi.items():
        if len(ch) == 1:
            lut[ord(ch)] = i
    sep_id = stoi.get(sep, None)
    out, buf, nbuf = [], [], 0

    def flush():
        nonlocal buf, nbuf
        if not buf:
            return
        text = "".join(buf)
        cp = np.frombuffer(text.encode("utf-32-le", "surrogatepass"),
                           dtype=np.uint32)
        cp = np.minimum(cp, 0x10FFFF)
        out.append(lut[cp].astype(np.int32))
        buf, nbuf = [], 0

    for d in docs:
        s = d + sep if sep_id is not None else d
        buf.append(s)
        nbuf += len(s)
        if nbuf >= CHUNK:
            flush()
    flush()
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int32)


def main():
    with open(os.path.join(HERE, "vocab.json"), encoding="utf-8") as f:
        v = json.load(f)
    stoi, itos = v["stoi"], v["itos"]
    with open(os.path.join(HERE, "orig_files.json"), encoding="utf-8") as f:
        orig = set(json.load(f))

    all_files = sorted(glob.glob(os.path.join(THUC, "*.jsonl")))
    new_files = [p for p in all_files if os.path.basename(p) not in orig]
    print("原语料文件: {}".format(sorted(orig)))
    print("新增文件 {} 个:".format(len(new_files)))
    for p in new_files:
        print("  {}  {:.1f} MB".format(os.path.basename(p),
                                       os.path.getsize(p) / 1e6))
    if not new_files:
        print("没有新增文件，退出")
        return

    t0 = time.time()
    new_docs = load_docs_from(new_files)
    nchar = sum(len(d) for d in new_docs)
    print("\n新增篇数 {:,}   新增字符 {:,}   耗时 {:.1f}s".format(
        len(new_docs), nchar, time.time() - t0), flush=True)

    t1 = time.time()
    new_ids = encode_fast(new_docs, stoi)
    print("编码完成 {:,} token   耗时 {:.1f}s".format(
        len(new_ids), time.time() - t1), flush=True)

    old_ids = np.load(os.path.join(HERE, "train_ids.npy"))
    all_ids = np.concatenate([old_ids, new_ids])
    unk = int((new_ids == 1).sum())
    print("\n原训练 token {:,}".format(len(old_ids)))
    print("新增 token     {:,}   <unk> 占 {:.3f}%".format(
        len(new_ids), unk / max(1, len(new_ids)) * 100))
    print("合计           {:,}".format(len(all_ids)))

    np.save(os.path.join(HERE, "ext_train_ids.npy"), all_ids)
    stats = {
        "old_tokens": int(len(old_ids)),
        "new_tokens": int(len(new_ids)),
        "total_tokens": int(len(all_ids)),
        "new_docs": len(new_docs),
        "new_chars": int(nchar),
        "vocab": len(itos),
        "new_files": [os.path.basename(p) for p in new_files],
        "unk_pct_new": unk / max(1, len(new_ids)) * 100,
    }
    with open(os.path.join(HERE, "ext_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("\n已保存 ext_train_ids.npy ({:.1f} MB) 与 ext_stats.json".format(
        os.path.getsize(os.path.join(HERE, "ext_train_ids.npy")) / 1e6))


if __name__ == "__main__":
    main()
