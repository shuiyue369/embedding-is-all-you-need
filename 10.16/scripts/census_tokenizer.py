# -*- coding: utf-8 -*-
"""分词器说明 + token 预算普查。

回答两个问题：
  1. 分词器是怎么分词的？
  2. 诗词语料够不够 token 去喂一个更深的模型？
"""
import sys
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpora  # noqa


def main():
    print("=" * 70)
    print("一、分词器是什么：代码事实")
    print("=" * 70)
    print("  corpora.encode_stream 的核心两行：")
    print("      ids.extend(stoi.get(ch, UNK) for ch in t)   # 逐【字符】查表")
    print("      ids.append(stoi.get(sep, UNK))              # 每首末尾加换行符")
    print("  corpora.build_char_vocab：")
    print("      Counter 统计字符频次 -> 丢掉频次<2 的 -> 按频次降序取前 max_vocab 个")
    print("      表头固定两项：<pad>=0, <unk>=1")
    print()
    print("  所以是【字符级、单字为单位】的分词器：")
    print("    - 不做 BPE / WordPiece / unigram，没有任何子词合并")
    print("    - 不做中文分词（jieba 之类），一个汉字 = 一个 token")
    print("    - 标点（逗号句号感叹号问号等）各自也是一个 token")
    print("    - 诗与诗之间用一个换行符 token 分隔")
    print()

    print("=" * 70)
    print("二、实际词表与 token 量")
    print("=" * 70)
    poems = corpora.load_poems()          # min_len=8，不设上限
    nchar = sum(len(t) for t in poems)
    print(f"  诗词行数（长度>=8 的）: {len(poems):,}")
    print(f"  总字符数（约等于 token 数，另加每首一个换行）: {nchar:,}")
    val_chars = sum(len(t) for t in poems[-1000:])
    for mv in (1000, 2000, 4000, 8000):
        stoi, itos = corpora.build_char_vocab(poems, max_vocab=mv)
        ids = corpora.encode_stream(poems, stoi)
        unk = sum(1 for i in ids if i == 1)
        print(f"  vocab={len(itos):>5}  token 流长度={len(ids):>11,}  "
              f"<unk> 占比={unk/len(ids)*100:6.3f}%  "
              f"训练集(去掉最后1000首)={len(ids)-val_chars-1000:,}")
    print()
    print(f"  一批 = 32 条 x 128 字 = 4,096 token/step")
    print(f"  整个语料 {nchar:,} token 相当于 {nchar/4096:,.0f} 个 step")
    print(f"  也就是说：一份语料跑 1 个 epoch = 约 3,500 step")

    print()
    print("=" * 70)
    print("三、语料里有多少'可学的东西'（判断会不会背完）")
    print("=" * 70)
    allchars = Counter()
    for t in poems:
        allchars.update(t)
    tot = sum(allchars.values())
    top = sum(v for k, v in allchars.most_common(1000))
    print(f"  单字表：{len(allchars):,} 个字；前 1000 字覆盖 {top/tot*100:.2f}%")
    big = Counter()
    for t in poems:
        big.update(zip(t, t[1:]))
    print(f"  二元组（相邻两字）：{len(big):,} 种；出现>=2 次的 "
          f"{sum(1 for v in big.values() if v >= 2):,}；出现>=5 次的 "
          f"{sum(1 for v in big.values() if v >= 5):,}")
    tri = Counter()
    for t in poems:
        tri.update(zip(t, t[1:], t[2:]))
    print(f"  三元组（相邻三字）：{len(tri):,} 种；出现>=2 次的 "
          f"{sum(1 for v in tri.values() if v >= 2):,}")
    print()
    print("  参考量级：本机同配置换随机种子的 val_loss 波动约 0.02-0.05 nats。")

    print()
    print("=" * 70)
    print("四、参数预算对照：每个配置在 14.3M token 下最多能跑几个 epoch")
    print("=" * 70)
    print(f"  {'d':>4}{'block':>7}{'参数量':>11}{'20:1 需要的 token':>20}"
          f"{'语料只够':>10}{'1 epoch 步数':>13}")
    for d in (128, 192, 256):
        for L in (2, 4, 6, 8):
            qkvo = 4 * d * d
            mlp = 2 * 4 * d * d
            blk = (qkvo + mlp + 2 * d) * L
            emb = 1000 * d
            row = 16 * d
            p = blk + emb + row + 2 * d
            need = 20 * p
            ep = nchar / need
            steps = nchar / 4096
            print(f"  {d:>4}{L:>7}{p:>11,}{need:>20,}{ep:>9.2f}遍{steps:>13,.0f}")


if __name__ == "__main__":
    main()
