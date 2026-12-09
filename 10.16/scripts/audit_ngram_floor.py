# -*- coding: utf-8 -*-
"""数据本身能做到多好？——用一元/二元频率统计当作下界。

如果模型 ppl 72 比二元基线还差很多，说明模型/训练有问题；
如果接近，说明是数据（词表太小导致 <unk> 太多）的问题。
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
        # 一元
        cnt = Counter(tr)
        tot = sum(cnt.values())
        p1 = {k: v / tot for k, v in cnt.items()}
        loss1 = -sum(math.log(p1.get(i, 1e-9)) for i in va) / len(va)
        # 二元
        big = defaultdict(Counter)
        for a, b in zip(tr, tr[1:]):
            big[a][b] += 1
        loss2 = 0.0
        for a, b in zip(va, va[1:]):
            c = big.get(a)
            if c:
                t = sum(c.values())
                pr = c.get(b, 0) / t
                if pr == 0:
                    pr = p1.get(b, 1e-9) * 1e-3
            else:
                pr = p1.get(b, 1e-9)
            loss2 -= math.log(max(pr, 1e-12))
        loss2 /= (len(va) - 1)
        # 三元
        tri = defaultdict(Counter)
        for a, b, c3 in zip(tr, tr[1:], tr[2:]):
            tri[(a, b)][c3] += 1
        loss3 = 0.0
        for a, b, c3 in zip(va, va[1:], va[2:]):
            cc = tri.get((a, b))
            if cc:
                t = sum(cc.values())
                pr = cc.get(c3, 0) / t
            else:
                pr = 0.0
            if pr == 0:
                # 退回二元/一元
                cb = big.get(b)
                if cb:
                    t = sum(cb.values())
                    pr = cb.get(c3, 0) / t
                if pr == 0:
                    pr = p1.get(c3, 1e-9) * 1e-3
            loss3 -= math.log(max(pr, 1e-12))
        loss3 /= (len(va) - 2)
        print(f"vocab={V:5d}  <unk> {unk/len(va)*100:5.2f}%   "
              f"一元 ppl {math.exp(loss1):8.2f}   "
              f"二元 ppl {math.exp(loss2):8.2f}   "
              f"三元 ppl {math.exp(loss3):8.2f}")
    print()
    print("对照：本次实验 std 模型 val ppl = 71.99，矩阵版 76.6~90.6")


if __name__ == "__main__":
    main()
