# -*- coding: utf-8 -*-
"""补齐旧检查点里缺失的 args 字段（r / n_class / task / readout_scale）。

原因：train_cls.py 第一版保存的是 argparse 的 vars(args)，而 r 是循环变量、
不在 args 里，n_class 也是在保存之后才写进去的。这只补齐元数据，
**不改动任何权重**。原文件先备份到 checkpoints/_bak_args/。
"""
import os
import shutil
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    bak = os.path.join(ROOT, "checkpoints", "_bak_args")
    os.makedirs(bak, exist_ok=True)
    pats = [os.path.join(ROOT, "checkpoints"), os.path.join(ROOT, "logs")]
    n = 0
    for d in pats:
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not (name.startswith("ckpt_cls_") and name.endswith(".pt")):
                continue
            p = os.path.join(d, name)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            a = ck.get("args", {})
            rec = ck.get("rec", {})
            before = dict(a)
            a["r"] = a.get("r", rec.get("r"))
            a["n_class"] = a.get("n_class", 2)
            a["task"] = a.get("task", rec.get("task"))
            a["readout_scale"] = a.get("readout_scale", "inv_r")
            a.setdefault("mlp_ratio", 4.0)
            a.setdefault("qk_norm", True)
            a.setdefault("row_scale", 0.02)
            a.setdefault("heads", 4)
            if a == before:
                print(f"  {name}: 已有全部字段，跳过")
                continue
            shutil.copy2(p, os.path.join(bak, name))
            ck["args"] = a
            torch.save(ck, p)
            print(f"  {name}: r={a['r']} n_class={a['n_class']} task={a['task']} "
                  f"readout={a['readout_scale']}  (原文件已备份)")
            n += 1
    print(f"补齐 {n} 个检查点。备份目录 {bak}")


if __name__ == "__main__":
    main()
