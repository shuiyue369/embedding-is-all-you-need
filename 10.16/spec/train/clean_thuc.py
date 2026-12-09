# -*- coding: utf-8 -*-
"""把 THUCNews 的 .part（下载中断）文件也利用起来：逐行解析，跳过最后那行残缺的。

输出统一格式的 jsonl（只留 content，去掉 title 可选），供 corpora_thuc 加载。
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "data", "THUCNews")
OUT = os.path.join(ROOT, "data", "thuc_clean.jsonl")


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.jsonl"))) + \
        sorted(glob.glob(os.path.join(SRC, "*.jsonl.part")))
    # 优先用完整文件；.part 只补充未完成的类别
    done_cats = {os.path.basename(f).replace(".jsonl", "")
                 for f in glob.glob(os.path.join(SRC, "*.jsonl"))}
    n = 0
    chars = 0
    per = {}
    with open(OUT, "w", encoding="utf-8") as w:
        for f in files:
            base = os.path.basename(f)
            cat = base.replace(".jsonl.part", "").replace(".jsonl", "")
            if base.endswith(".part") and cat in done_cats:
                continue                      # 该类别已有完整文件，跳过 .part
            bad = 0
            cnt = 0
            # .part 文件末尾可能截断在多字节字符中间，用 errors="replace" 容错
            with open(f, encoding="utf-8", errors="replace") as r:
                for line in r:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        o = json.loads(line)
                    except Exception:
                        bad += 1
                        continue
                    c = (o.get("content") or "").strip()
                    if len(c) < 20:
                        continue
                    w.write(json.dumps({"cat": cat, "content": c},
                                       ensure_ascii=False) + "\n")
                    n += 1
                    cnt += 1
                    chars += len(c)
            per[cat] = (cnt, bad)
            print(f"  {base:<28} 有效 {cnt:>7,} 条  残缺行 {bad}", flush=True)
    print(f"\n合计 {n:,} 篇 / {chars:,} 字  ->  {OUT}")
    print(f"约为诗歌语料的 {chars/14_341_836:.1f} 倍")
    print("\n各类别：")
    for k, (c, b) in sorted(per.items()):
        print(f"  {k:<10} {c:>7,} 条")


if __name__ == "__main__":
    main()
