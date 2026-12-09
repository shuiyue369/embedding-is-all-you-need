# -*- coding: utf-8 -*-
"""下载 MiniMind 的官方预训练数据与 26M 基线模型（可断点续传）。

用法:
    python dl_minimind.py --what data     # 只下 pretrain_t2t_mini.jsonl（1.24 GB）
    python dl_minimind.py --what model    # 只下 MiniMind2-Small（26M 基线 + 官方分词器）
    python dl_minimind.py --what all

目的：让"同数据、同分词、同参数量"的对照成立。
  数据   : jingyaogong/minimind_dataset / pretrain_t2t_mini.jsonl
  基线   : jingyaogong/MiniMind2-Small （model.safetensors 51.7 MB ≈ 25.9M 参数）
  分词器 : 同一个仓库里的 tokenizer.json（0.4 MB），两边共用
"""
import argparse
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
MODEL = os.path.join(DATA, "minimind2_small_baseline")

HF = "https://hf-mirror.com"
DATASET = "jingyaogong/minimind_dataset"
MODELREPO = "jingyaogong/MiniMind2-Small"

MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json"]


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "{:.1f} {}".format(n, u)
        n /= 1024
    return "{:.1f} TB".format(n)


def download(url, out, chunk=1 << 20, retries=50):
    """带 Range 断点续传的下载。"""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    part = out + ".part"
    for attempt in range(retries):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": "Mozilla/5.0", "Range": "bytes={}-".format(done)}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                total = r.headers.get("Content-Range")
                total = int(total.split("/")[-1]) if total else None
                mode = "ab" if done else "wb"
                t0, n0 = time.time(), done
                with open(part, mode) as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        done += len(b)
                        if total and done % (32 << 20) < chunk:
                            sp = (done - n0) / max(1e-9, time.time() - t0) / 1e6
                            eta = (total - done) / max(1e-9, sp * 1e6) / 60
                            print("  {:>10} / {}  {:.2f} MB/s  ETA {:.1f} min".format(
                                human(done), human(total), sp, eta), flush=True)
            if os.path.exists(out):
                os.remove(out)
            os.rename(part, out)
            print("  完成 {}  ({})".format(os.path.basename(out), human(
                os.path.getsize(out))), flush=True)
            return True
        except Exception as e:
            print("  第 {} 次失败: {} {}（{}s 后重试）".format(
                attempt + 1, type(e).__name__, str(e)[:80], min(30, 5 + attempt)),
                flush=True)
            time.sleep(min(30, 5 + attempt))
    return False


def get_json(url, tries=5):
    import json
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception:
            time.sleep(2)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", default="all", choices=["data", "model", "all"])
    args = ap.parse_args()

    if args.what in ("model", "all"):
        print("=== 下载 MiniMind2-Small（26M 基线 + 官方分词器）===")
        for fn in MODEL_FILES:
            url = "{}/{}/resolve/main/{}".format(HF, MODELREPO, fn)
            out = os.path.join(MODEL, fn)
            if os.path.exists(out):
                print("  已存在，跳过", fn)
                continue
            print("  ->", fn, flush=True)
            download(url, out)
        cfg = get_json("{}/api/models/{}".format(HF, MODELREPO))
        if cfg:
            print("  基线 config:")
            for k, v in (cfg.get("config") or {}).items():
                if k in ("architectures", "model_type"):
                    print("    {}: {}".format(k, v))

    if args.what in ("data", "all"):
        print("=== 下载 pretrain_t2t_mini.jsonl（1.24 GB）===")
        url = "{}/{}/resolve/main/pretrain_t2t_mini.jsonl".format(HF, DATASET)
        out = os.path.join(DATA, "pretrain_t2t_mini.jsonl")
        if os.path.exists(out):
            print("  已存在，跳过")
        else:
            download(url, out)

    print("\n目录:")
    for d in (DATA, MODEL):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p):
                    print("  {:<50} {}".format(
                        os.path.relpath(p, ROOT), human(os.path.getsize(p))))


if __name__ == "__main__":
    main()
