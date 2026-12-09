# -*- coding: utf-8 -*-
"""按你认可的两件事补做实验：
  1. 多随机种子（每个配置重复跑，量化运行间波动）
  2. 加长训练（分类任务从 600 步加到 2000 步；之前 LCQMC 的最优轮就是最后一轮，没收敛）

任务：LCQMC 句对匹配（上一轮 r 的趋势最明显），r = 1 / 4 / 8，种子 = 0 / 1 / 2。
指标：测试准确率（最后一轮）、验证准确率（最后一轮）、逐行各自准确率。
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
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cls_seeds.jsonl"))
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
    print(f"task={args.task} steps={args.steps} r={args.r_list} seeds={args.seeds}",
          flush=True)
    print(f"{'r':>3}{'seed':>5}{'测试(末轮)':>12}{'测试(选优)':>12}{'验证(末轮)':>12}"
          f"{'best_ep':>9}{'逐行acc':>10}{'秒':>7}", flush=True)
    for r in [int(z) for z in args.r_list.split(",")]:
        for seed in [int(z) for z in args.seeds.split(",")]:
            a.seed = seed
            rec = C.run_one(a, r, False, args.task, splits, stoi, a.out_dir)
            print(f"{r:>3}{seed:>5}{rec['test_acc_last']*100:>11.2f}%"
                  f"{rec.get('test_acc_best',0)*100:>11.2f}%"
                  f"{rec['val_acc_last']*100:>11.2f}%{rec['best_epoch']:>9}"
                  f"{str(rec.get('rowwise_test_acc'))[:9]:>10}{rec['secs']:>7.0f}",
                  flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
