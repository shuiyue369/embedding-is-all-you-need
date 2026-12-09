# -*- coding: utf-8 -*-
"""读出头对照实验：r×d 的语义矩阵怎么变成词表上的概率？

先钉死一个恒等式（logs/_readout_design.txt 已数值验证）：
    logits = Σ_i (x_i @ Eᵀ)  ≡  (Σ_i x_i) @ Eᵀ
即"逐行投影后相加" **恒等于** "先平均再投影" ——
矩阵 r 行里只有"行平均"一个方向进入了词表，剩下 r−1 个自由度被丢掉。

所以下面每个方案都在回答同一个问题：**换一个不是"对行求和"的读出头，行能不能被用上？**

  sum           逐行投影后相加（现状，≡ 平均）
  flatten_lowr  把 r×d 摊平，用一个 (r·d)→d 的矩阵压回 d 维，再投影（r·d² 参数）
  perrow        每行各自一个 d→d 小投影（r·d² 参数），各自投影到词表后相加

对照：r=1（此时三者都退化成标准 transformer，数字必须一致，用来验证实现没写错）。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp_final_lm as E  # noqa

CFGS = [("mean", "mean"), ("max", "max"), ("maxabs", "maxabs"),
        ("flatten_lowr", "flatten_lowrank"), ("perrow", "perrow")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="1")
    ap.add_argument("--tokens", type=int, default=6000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "readout_v3.jsonl"))
    args = ap.parse_args()
    print(f"device={E.DEV} tokens={args.tokens}", flush=True)
    print(f"{'r':>3}{'读出方式':>15}{'seed':>5}{'参数量':>11}{'train':>9}{'val':>9}"
          f"{'ppl':>9}{'acc':>8}{'行有效秩':>10}{'行间余弦':>10}{'秒':>7}", flush=True)
    for r in [int(z) for z in args.r_list.split(",")]:
        for seed in [int(z) for z in args.seeds.split(",")]:
            for name, ro in CFGS:
                rec = E.run(r, False, args.tokens, args.vocab, 0, seed=seed,
                            readout=ro)
                rec.update({"config": name})
                print(f"{r:>3}{name:>15}{seed:>5}{rec['params']:>11,}"
                      f"{rec['train_loss']:>9.4f}{rec['val_loss']:>9.4f}"
                      f"{rec['val_ppl']:>9.2f}{rec['val_acc']*100:>7.2f}%"
                      f"{rec.get('row_eff_rank','-'):>10}"
                      f"{rec.get('row_abs_cos','-'):>10}{rec['secs']:>7.0f}",
                      flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
