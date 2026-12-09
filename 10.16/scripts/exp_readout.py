# -*- coding: utf-8 -*-
"""读出头消融：把 r 行压回一个 d 维向量这一步，到底损失了什么？

四种读出方式（参数量都只差 O(r·d) 或 O(d)，block 参数完全不变）：
  sum     : 行求和 × 1/√r            ← 你的原话"输出拼起来"，也是之前所有实验的默认
  mean    : 行平均
  learned : 每行一个可学标量权重      （r 个参数）
  attn    : 用可学 query 对 r 行做注意力池化，行权重随内容变（d 个参数）
            —— 这是唯一"非线性地用行"的读出，重点测它

对照组：r=1（没有行可压，是下界基线）。
指标：val_loss、行有效秩、行间余弦、逐行 logit 差异占比、耗时。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp_final_lm as E  # noqa

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="1")
    ap.add_argument("--readouts", default="sum,mean,learned,attn")
    ap.add_argument("--tokens", type=int, default=6000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "readout_ablation.jsonl"))
    args = ap.parse_args()
    print(f"device={E.DEV} tokens={args.tokens}", flush=True)
    print(f"{'r':>3}{'读出方式':>10}{'参数量':>11}{'train':>9}{'val':>9}{'ppl':>9}"
          f"{'acc':>8}{'行有效秩':>10}{'行间余弦':>10}{'逐行logit比':>13}{'秒':>7}",
          flush=True)
    for r in [int(z) for z in args.r_list.split(",")]:
        for ro in args.readouts.split(","):
            rec = E.run(r, False, args.tokens, args.vocab, 0, readout=ro)
            print(f"{r:>3}{ro:>10}{rec['params']:>11,}{rec['train_loss']:>9.4f}"
                  f"{rec['val_loss']:>9.4f}{rec['val_ppl']:>9.2f}"
                  f"{rec['val_acc']*100:>7.2f}%{rec.get('row_eff_rank','-'):>10}"
                  f"{rec.get('row_abs_cos','-'):>10}{rec.get('row_logit_ratio','-'):>13}"
                  f"{rec['secs']:>7.0f}", flush=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
