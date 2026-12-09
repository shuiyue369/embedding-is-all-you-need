# -*- coding: utf-8 -*-
"""训练流程自检：先算出"数据本身"能做到多好，再判断 ppl 76 是模型问题还是数据问题。

三个基线：
  均匀分布      ppl = V
  一元分布      ppl = exp(交叉熵 of 每个位置都用训练集的字符频率去猜)   <- 最重要的下界
  二元分布      ppl = exp(交叉熵 of 用 (前一个字 -> 下一个字) 的频率去猜)
另外量 <unk> 占比、以及"把 <unk> 都猜对"能降多少。
"""
import math
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpora  # noqa


def main():
    pl = corpora.load_poems(0)
    tr_p, va_p = pl[:-1000], pl[-1000:]
    for vocab in (1000, 2000, 4000):
        stoi, itos = corpora.build_char_vocab(tr_p, max_vocab=vocab)
        tr = corpora.encode_stream(tr_p, stoi)
        va = corpora.encode_stream(va_p, stoi)
        V = len(itos)
        unk = sum(1 for i in va if i == 1)
        print(f"=== vocab={V}  (验证集 {len(va)} token, <unk> 占 {unk/len(va)*100:.2f}%) ===")

        # 一元（字符频率）
        cnt = Counter(tr)
        tot = sum(cnt.values())
        p = {k: v / tot for k, v in cnt.items()}
        p_unk = 1e-9
        loss1 = 0.0
        for i in va:
            loss1 -= math.log(p.get(i, p_unk))
        loss1 /= len(va)
        print(f"  均匀分布      ppl = {V:8.2f}")
        print(f"  一元分布      ppl = {math.exp(loss1):8.2f}   (交叉熵 {loss1:.4f})")

        # 二元（前一个字 -> 下一个字）
        big = defaultdict(Counter)
        for a, b in zip(tr, tr[1:]):
            big[a][b] += 1
        # 用训练集的二元频率预测；未见过的退回到一元
        loss2 = 0.0
        for a, b in zip(va, va[1:]):
            c = big.get(a)
            if c:
                t = sum(c.values())
                pr = c.get(b, 0) / t
                if pr == 0:
                    pr = p.get(b, 1e-9) * 1e-3
            else:
                pr = p.get(b, 1e-9)
            loss2 -= math.log(max(pr, 1e-12))
        loss2 /= (len(va) - 1)
        print(f"  二元分布      ppl = {math.exp(loss2):8.2f}   (交叉熵 {loss2:.4f})")
        # 去掉 <unk> 后的二元（上界：如果 <unk> 都能猜对）
        pairs = [(a, b) for a, b in zip(va, va[1:]) if b != 1]
        loss3 = 0.0
        for a, b in pairs:
            c = big.get(a)
            if c:
                t = sum(c.values())
                pr = c.get(b, 0) / t or p.get(b, 1e-9) * 1e-3
            else:
                pr = p.get(b, 1e-9)
            loss3 -= math.log(max(pr, 1e-12))
        loss3 /= len(pairs)
        print(f"  二元(排除<unk>) ppl = {math.exp(loss3):8.2f}   <- 模型不可能超过这个数")
        print()


if __name__ == "__main__":
    main()
