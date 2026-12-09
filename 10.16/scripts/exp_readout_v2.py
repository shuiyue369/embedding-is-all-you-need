# -*- coding: utf-8 -*-
"""读出头消融 v2：给读出加"行身份"项，看行差异能不能进入输出。

上一版发现（logs/_readout_r8.txt、logs/_verify_readout.txt）：
  sum / mean / learned / attn 四种读出在 r=8 上训练 732 步后**数字一模一样**，
  因为：
    · sum 与 mean 只差一个常数因子；
    · learned 的 row_w 初值 1/r 完全均匀，梯度是噪声，训练后仍是 [0.125]*8；
    · attn 的 query 在初值时给 r 行几乎相同的分数（权重 0.121–0.129，均匀是 0.125）。
  也就是说四种读出在初值上都≈"行平均"，而"行平均"是**线性**算子，
  行差异被平均掉（实测逐行 logit 差异只占 1.7%–12.8%，且随 r 按 1/√r 掉）。

本版：给读出权重加一个**行身份偏置** row_bias（r 个参数），
让"取哪一行"这件事在初值上就不是均匀的，训练才有可能把行分开。

对比：
  sum                 基线（= 你原话的"输出拼起来"）
  attn  row_init=0    上一版（会退化成均匀）
  attn  row_init=0.5  行身份弱
  attn  row_init=2.0  行身份强
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp_final_lm as E  # noqa

CFGS = [("sum", "sum", 0.0),
        ("attn(init0)", "attn", 0.0),
        ("attn(init0.5)", "attn", 0.5),
        ("attn(init2)", "attn", 2.0),
        ("learned(init0.5)", "learned", 0.5)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="8")
    ap.add_argument("--tokens", type=int, default=3000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "readout_v2.jsonl"))
    args = ap.parse_args()
    print(f"device={E.DEV} tokens={args.tokens}", flush=True)
    print(f"{'r':>3}{'读出方式':>18}{'seed':>5}{'参数量':>11}{'train':>9}{'val':>9}"
          f"{'ppl':>9}{'acc':>8}{'行有效秩':>10}{'行间余弦':>10}"
          f"{'逐行logit比':>13}{'秒':>7}", flush=True)
    for r in [int(z) for z in args.r_list.split(",")]:
        for seed in [int(z) for z in args.seeds.split(",")]:
            for name, ro, ri in CFGS:
                rec = E.run(r, False, args.tokens, args.vocab, 0, seed=seed,
                            readout=ro, readout_row_init=ri)
                rec.update({"config": name, "readout_row_init": ri})
                print(f"{r:>3}{name:>18}{seed:>5}{rec['params']:>11,}"
                      f"{rec['train_loss']:>9.4f}{rec['val_loss']:>9.4f}"
                      f"{rec['val_ppl']:>9.2f}{rec['val_acc']*100:>7.2f}%"
                      f"{rec.get('row_eff_rank','-'):>10}"
                      f"{rec.get('row_abs_cos','-'):>10}"
                      f"{rec.get('row_logit_ratio','-'):>13}{rec['secs']:>7.0f}",
                      flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
