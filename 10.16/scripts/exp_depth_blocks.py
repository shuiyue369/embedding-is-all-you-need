# -*- coding: utf-8 -*-
"""深度对照实验：block 数 = 2/3/4 × r = 1/4/8。

动机（用户的原始假设）：过深的层数会让语义融合成一坨（特征坍缩），
而"增加语义维度（r 行）"应该能缓解这种坍缩。

协议：
  · d=256 锁死、每行 4 头、词表 1000、batch 32 x 长度 128、种子 0
  · **token 预算固定**（每个配置跑同样多 token），所以"深"不占便宜
  · 指标：
      val_loss / ppl / **top-1 准确率** / **top-5 准确率**
      **逐层的行健康度**：行有效秩（占 r 的比例）、行间余弦、行间差异
    后者是这次的主角 —— 看"行分化程度随层数怎么衰减"，
    以及"r 越大衰减是否越慢"。
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp_final_lm as E  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-list", default="1,4,8")
    ap.add_argument("--blocks-list", default="2,3,4")
    ap.add_argument("--tokens", type=int, default=5000000)
    ap.add_argument("--vocab", type=int, default=1000)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "depth_blocks.jsonl"))
    args = ap.parse_args()
    print(f"device={E.DEV} tokens={args.tokens} vocab={args.vocab}", flush=True)
    print(f"{'blocks':>7}{'r':>3}{'参数量':>11}{'tok:par':>9}{'train':>9}{'val':>9}"
          f"{'ppl':>9}{'top1':>8}{'top5':>8}{'末层行秩':>9}{'占r比':>7}"
          f"{'末层余弦':>9}{'秒':>7}", flush=True)
    for nb in [int(z) for z in args.blocks_list.split(",")]:
        for r in [int(z) for z in args.r_list.split(",")]:
            for seed in [int(z) for z in args.seeds.split(",")]:
                rec = E.run(r, False, args.tokens, args.vocab, 0, seed=seed,
                            n_blocks=nb)
                rec["exp"] = "depth"
                pl = rec.get("per_layer", [])
                ranks = [z.get("row_eff_rank") for z in pl]
                coss = [z.get("row_abs_cos") for z in pl]
                print(f"{nb:>7}{r:>3}{rec['params']:>11,}"
                      f"{rec['token_param_ratio']:>8.1f}:{rec['train_loss']:>9.4f}"
                      f"{rec['val_loss']:>9.4f}{rec['val_ppl']:>9.2f}"
                      f"{rec['val_acc']*100:>7.2f}%{rec['val_acc_top5']*100:>7.2f}%"
                      f"{str(rec.get('row_eff_rank','-')):>9}"
                      f"{str(rec.get('row_eff_rank_norm','-')):>7}"
                      f"{str(rec.get('row_abs_cos','-')):>9}{rec['secs']:>7.0f}",
                      flush=True)
                print(f"        逐层行有效秩: {ranks}")
                print(f"        逐层行间余弦: {coss}")
                print(f"        逐层行间差异: "
                      f"{[z.get('spread') for z in pl]}", flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
