# -*- coding: utf-8 -*-
"""修正读出尺度之后，重跑"多种子 + 加长训练"的 LCQMC 对照。

要回答的问题：上一轮观察到的"行塌缩"主要是 √r 尺度 bug 造成的；
那么在**尺度修正、行能保持分化**之后，加 r 到底有没有收益？

协议：LCQMC，r=1/4/8，种子 0/1/2，2000 步（8.19M token），
读出 = 行平均（sum/mean，尺度已修正）。
另加两个"显式用行"的对照（perrow / attn）在 r=8 上，看会不会不一样。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
import exp_final_cls as C  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lcqmc", choices=["senti", "lcqmc"])
    ap.add_argument("--r-list", default="1,4,8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--vocab", type=int, default=3000)
    ap.add_argument("--readout", default="mean")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cls_seeds_fixed.jsonl"))
    args = ap.parse_args()

    if args.task == "senti":
        rows = corpora.load_senti()
        splits = corpora.split(rows, seed=42, frac=(0.8, 0.1, 0.1))
    else:
        rows = corpora.load_lcqmc()
        splits = corpora.split(rows, seed=42, frac=(0.7, 0.15, 0.15))
    stoi, itos = corpora.build_char_vocab([t for t, _ in splits[0]],
                                          max_vocab=args.vocab)
    if args.task == "lcqmc" and "<sep>" not in stoi:
        stoi["<sep>"] = len(itos)
        itos.append("<sep>")

    class A:
        pass
    a = A()
    a.d, a.n_class, a.blocks, a.heads = 256, 2, 2, 4
    a.mlp_ratio, a.dropout, a.qk_norm = 4.0, 0.1, True
    a.lr, a.wd, a.batch, a.block = 1.5e-3, 0.1, 32, 128
    a.steps, a.eval_every = args.steps, max(100, args.steps // 8)
    a.out_dir = os.path.join(ROOT, "logs")
    a.readout = args.readout
    print(f"task={args.task} steps={args.steps} readout={args.readout} "
          f"r={args.r_list} seeds={args.seeds}", flush=True)
    print(f"{'r':>3}{'seed':>5}{'测试(末轮)':>12}{'测试(选优)':>12}{'验证(末轮)':>12}"
          f"{'best_ep':>9}{'秒':>7}", flush=True)
    for r in [int(z) for z in args.r_list.split(",")]:
        for seed in [int(z) for z in args.seeds.split(",")]:
            a.seed = seed
            rec = C.run_one(a, r, False, args.task, splits, stoi, a.out_dir)
            rec["readout"] = args.readout
            print(f"{r:>3}{seed:>5}{rec['test_acc_last']*100:>11.2f}%"
                  f"{rec.get('test_acc_best',0)*100:>11.2f}%"
                  f"{rec['val_acc_last']*100:>11.2f}%{rec['best_epoch']:>9}"
                  f"{rec['secs']:>7.0f}", flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
