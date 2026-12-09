# -*- coding: utf-8 -*-
"""决定性检验：clsfull_senti_matsingle_d64.pt 里【实际存着的】best_state
在测试集上到底得多少分？

背景（来自日志）：
  第一片 epoch1..10，epoch5 val_acc=0.8763 -> best_epoch=5，测试 0.8301
  第二片从 epoch10 续跑 epoch11..15，epoch11 val_acc=0.8763 -> 再次平分
        -> 测试 0.8430
  两次都声称评估的是同一个 best_state（epoch5 权重），却差 1.29pp。
  本脚本直接量出磁盘上检查点里的 best_state 的真实成绩。
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CKPT = os.path.join(os.path.dirname(HERE), "checkpoints",
                    "ckpt_full_senti_matsingle_d64.pt")

from cls_understanding import CLSModel, TASKS, build_vocab, encode  # noqa


def evaluate(model, X, M, Y, device="cpu", batch=64):
    model.eval()
    correct = total = 0
    tot_loss = 0.0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x, m, y = X[i:i + batch].to(device), M[i:i + batch].to(device), \
                Y[i:i + batch].to(device)
            logits = model(x, m)
            tot_loss += F.cross_entropy(logits.float(), y).item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            total += len(y)
    return tot_loss / total, correct / total


ck = torch.load(CKPT, map_location="cpu", weights_only=False)
arch, vocab = ck["arch"], ck["vocab"]
print(f"ckpt: best_epoch={ck['best_epoch']} best_val={ck['best_val']:.4f} "
      f"epoch(最后训练轮)={ck['epoch']} step={ck['step']}")
print(f"arch: {arch}")

loader, n_classes, _ = TASKS["senti"]
train_rows, val_rows, test_rows = loader()
print(f"split: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")

Xtr, Mtr = encode([t for t, _ in train_rows], vocab, 128)
Xva, Mva = encode([t for t, _ in val_rows], vocab, 128)
Xte, Mte = encode([t for t, _ in test_rows], vocab, 128)
Ytr = torch.tensor([y for _, y in train_rows])
Yva = torch.tensor([y for _, y in val_rows])
Yte = torch.tensor([y for _, y in test_rows])


def build():
    m = CLSModel(len(vocab), n_classes, arch["model"], emb_rank=arch["emb_rank"],
                 dropout=arch["dropout"], max_len=arch["max_len"],
                 heads=arch["heads"], norm=arch["norm"], mlp=arch["mlp"],
                 n_blocks=arch["blocks"], shape=tuple(arch["shape"]),
                 maps=arch["maps"], linear=arch["linear"],
                 learn_temp=arch.get("temp", False))
    return m


for tag, sd in (("best_state（文档声称的评估对象）", ck["best_state"]),
                ("model（最后训练轮权重）", ck["model"])):
    m = build()
    m.load_state_dict({k: v.clone() for k, v in sd.items()})
    vl, va = evaluate(m, Xva, Mva, Yva)
    tl, ta = evaluate(m, Xte, Mte, Yte)
    print(f"\n{tag}")
    print(f"   val  loss={vl:.4f} acc={va*100:.2f}%   "
          f"(日志 epoch5 val_acc=87.63% / epoch15=87.24%)")
    print(f"   test loss={tl:.4f} acc={ta*100:.2f}%   "
          f"(日志 RESULT=83.01% 或 84.30%)")
