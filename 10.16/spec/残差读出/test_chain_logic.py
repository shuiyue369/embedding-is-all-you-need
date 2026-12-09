# -*- coding: utf-8 -*-
"""对接力器（chain_ext.py）的关键判定逻辑做离线单元测试。

风险点：如果「段结束」和「早停」的识别写错，会导致
  · 识别不到结束 → 接力器永远等下去（GPU 空转）
  · 把正常结束误认成早停 → 提前终止整条链
所以这两个判定必须在真实日志格式上验证。

不启动训练、不写 ckpt，只测纯函数。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# 直接借用 chain_ext 里的实现，避免"测的是副本"
import chain_ext  # noqa: E402

TMP = os.path.join(HERE, "_chain_test.log")


def write(text):
    with open(TMP, "w", encoding="utf-8") as f:
        f.write(text)


# resread.py 真实会打印的行（见 resread.py 第 373-390 行）
HEADER = """data=ext  训练 token 783,111,584  预算 2,000,000,000  =>  约 2.55 遍
device=cuda tag=r4_res_ext vocab=4002 params=8,379,907 steps=122070
[resume] step 61035 best=inf bad=0
"""
EVALS = "".join(
    "  {:>6} {:>13,} val {:.4f} ppl {:.2f} top1 {:.2f}% top5 {:.2f}% 17.4min *\n".format(
        61000 + i, 1000000000 + i * 16384000, 3.6 - i * 0.001, 36.0,
        34.0, 55.0)
    for i in range(1, 6)
)
NORMAL_END = ("\n最佳 val_loss = 3.4772  ppl = 32.37\n"
              "有效行权重 w = [0.6808, 0.2455, -2.6021, 2.6758]\n"
              "gate t = [-0.4308, -0.4263, 2.4258]\n")
EARLY_END = ("早停：连续 15 次未改善\n" + NORMAL_END)


def main():
    ok = True

    # 1. 正常跑完：应能识别「结束」，且不判过拟合
    write(HEADER + EVALS + NORMAL_END)
    fin = "最佳 val_loss" in chain_ext.tail_text(TMP, 400)
    over = "早停" in chain_ext.tail_text(TMP, 400)
    print("  [正常结束]   识别到结束 = {}   判过拟合 = {}".format(fin, over))
    ok &= fin and not over

    # 2. 早停结束：应能识别「结束」，且判过拟合
    write(HEADER + EVALS + EARLY_END)
    fin = "最佳 val_loss" in chain_ext.tail_text(TMP, 400)
    over = "早停" in chain_ext.tail_text(TMP, 400)
    print("  [早停结束]   识别到结束 = {}   判过拟合 = {}".format(fin, over))
    ok &= fin and over

    # 3. 训练中途（还没结束）：不应识别为结束
    write(HEADER + EVALS)
    fin = "最佳 val_loss" in chain_ext.tail_text(TMP, 400)
    over = "早停" in chain_ext.tail_text(TMP, 400)
    print("  [中途]       识别到结束 = {}   判过拟合 = {}".format(fin, over))
    ok &= (not fin) and (not over)

    # 4. 日志不存在：不应崩
    txt = chain_ext.tail_text(os.path.join(HERE, "_no_such.log"), 400)
    print("  [文件不存在] 返回空串 = {}".format(txt == ""))
    ok &= txt == ""

    os.remove(TMP)
    print()
    print("  => {}".format("✅ 接力器判定逻辑全部正确" if ok
                          else "✗ 有判定错误，必须修"))


if __name__ == "__main__":
    main()
