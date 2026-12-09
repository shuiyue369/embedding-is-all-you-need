# -*- coding: utf-8 -*-
"""列出 10.16 里所有 r=4 的记录，看有没有 d=128 的现成基线。"""
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

print("=== 10.16/results 里所有 r=4 的记录 ===")
for f in sorted(glob.glob(os.path.join(RES, "*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        try:
            z = json.loads(l)
        except Exception:
            continue
        if z.get("r") == 4:
            print(f"  {os.path.basename(f):26s} d={z.get('d')} "
                  f"blocks={z.get('blocks')} val={z.get('val_loss')} "
                  f"top1={z.get('val_acc')} top5={z.get('val_acc_top5')} "
                  f"readout={z.get('readout')} {z.get('config','')} "
                  f"tok={z.get('tokens_seen')}")

print()
print("=== 10.16/results 里所有 d=128 的记录 ===")
n = 0
for f in sorted(glob.glob(os.path.join(RES, "*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        try:
            z = json.loads(l)
        except Exception:
            continue
        if z.get("d") == 128:
            n += 1
            print(f"  {os.path.basename(f)} r={z.get('r')} {z}")
if n == 0:
    print("  （没有）")

print()
print("=== 旧工作区（上一轮项目）里有没有 d=64/128 的语言模型数据 ===")
old = os.path.join(os.path.dirname(ROOT), "results")
if os.path.isdir(old):
    for f in sorted(glob.glob(os.path.join(old, "*.json"))):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, list) and d and isinstance(d[0], dict):
            ks = set()
            for z in d:
                ks |= set(z.keys())
            if "d" in ks or "r" in ks:
                print(f"  {os.path.basename(f)}: "
                      f"{[(z.get('r'), z.get('d'), z.get('val_loss')) for z in d][:6]}")
