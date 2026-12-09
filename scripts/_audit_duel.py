# -*- coding: utf-8 -*-
"""独立复算全量对决：直接把两个检查点里存的权重跑一遍，不依赖日志。

同时输出【最后训练轮权重】的成绩，用于判断"按 val 选最优轮"是否必要。
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CK = os.path.join(os.path.dirname(HERE), "checkpoints")
from cls_understanding import CLSModel, TASKS, build_vocab, encode  # noqa


def evaluate(model, X, M, Y, batch=64):
    model.eval()
    correct = total = 0
    tot = 0.0
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = model(X[i:i + batch], M[i:i + batch])
            y = Y[i:i + batch]
            tot += F.cross_entropy(logits.float(), y).item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            total += len(y)
    return tot / total, correct / total


def run(name, task):
    ck = torch.load(os.path.join(CK, name), map_location="cpu", weights_only=False)
    arch = ck.get("arch")
    loader = TASKS[task][0]
    train_rows, val_rows, test_rows = loader()
    if arch is None or "vocab" not in ck:      # 旧断点：反推
        sd = ck["model"]
        arch = {"model": "std" if "blocks.0.qkv.weight" in sd else "matrix",
                "heads": 4, "norm": "slot", "mlp": "bilinear",
                "emb_rank": sd["emb_u.weight"].shape[1], "dropout": 0.1,
                "max_len": sd["pos.weight"].shape[0], "blocks": 2,
                "shape": [32, 32], "maps": 12, "linear": "bilinear",
                "temp": False}
        vocab = build_vocab([t for tr, _ in train_rows
                             for t in (tr if isinstance(tr, tuple) else [tr])])
        ck["vocab"] = vocab
    vocab = ck["vocab"]
    n_classes = ck["model"]["head.weight"].shape[0]

    Xva, Mva = encode([t for t, _ in val_rows], vocab, 128)
    Xte, Mte = encode([t for t, _ in test_rows], vocab, 128)
    Yva = torch.tensor([y for _, y in val_rows])
    Yte = torch.tensor([y for _, y in test_rows])

    def build():
        return CLSModel(len(vocab), n_classes, arch["model"],
                        emb_rank=arch["emb_rank"], dropout=arch["dropout"],
                        max_len=arch["max_len"], heads=arch.get("heads", 4),
                        norm=arch.get("norm", "slot"),
                        mlp=arch.get("mlp", "bilinear"),
                        n_blocks=arch.get("blocks", 2),
                        shape=tuple(arch.get("shape", [32, 32])),
                        maps=arch.get("maps", 12),
                        linear=arch.get("linear", "bilinear"),
                        learn_temp=arch.get("temp", False))

    print("=" * 74)
    print(f"{name}   task={task}   best_epoch={ck.get('best_epoch')} "
          f"best_val={ck.get('best_val')}")
    out = {}
    for tag, sd in (("best_state", ck.get("best_state")), ("model(末轮)", ck.get("model"))):
        if sd is None:
            continue
        m = build()
        m.load_state_dict({k: v.clone() for k, v in sd.items()})
        vl, va = evaluate(m, Xva, Mva, Yva)
        tl, ta = evaluate(m, Xte, Mte, Yte)
        out[tag] = (va, ta)
        print(f"   {tag:14} val {va*100:6.2f}%   test {ta*100:6.2f}%   "
              f"test_loss {tl:.4f}")
    return out


print("全量对决的独立复算（直接从检查点权重重跑，不看日志）")
r = {}
r["senti matrix single d64"] = run("ckpt_full_senti_matsingle_d64.pt", "senti")
r["senti std"] = run("ckpt_full_senti_std.pt", "senti")
r["lcqmc matrix single d64"] = run("ckpt_full_lcqmc_matsingle_d64.pt", "lcqmc")
r["lcqmc std"] = run("ckpt_full_lcqmc_std.pt", "lcqmc")

print()
print("=" * 74)
print("汇总")
print("=" * 74)
for task, mname, sname in (("senti", "senti matrix single d64", "senti std"),
                           ("lcqmc", "lcqmc matrix single d64", "lcqmc std")):
    a = r[mname].get("best_state")
    b = r[sname].get("best_state")
    if a and b:
        print(f"{task:6} matrix {a[1]*100:6.2f}%  vs  std {b[1]*100:6.2f}%  "
              f"-> 差 {(a[1]-b[1])*100:+5.2f}pp")
