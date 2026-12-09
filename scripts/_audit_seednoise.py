# -*- coding: utf-8 -*-
"""统计噪声带：用 2k 协议的多 seed 结果量化"声称优势 vs 换 seed 波动"。"""
import statistics as st

print("2k 协议，同配置多 seed 的 test_acc 分布（这是本项目唯一能量化噪声的资产）")
print("=" * 78)
groups = {
    "senti std             (s0/s1/s2)": [83.53, 81.85, 82.24],
    "senti matrix-bilinear (s0/s1/s2)": [81.47, 82.75, 82.24],
    "senti matrix-single64 (s0/s1/s2)": [81.08, 81.98, 82.75],
    "lcqmc std             (s0/s1/s2)": [68.74, 70.48, 70.55],
    "lcqmc mat-bilinear    (s0/s1/s2)": [69.42, 69.34, 70.02],
    "lcqmc mat-single64    (s0/s1/s2)": [70.17, 70.48, 69.72],
}
for k, v in groups.items():
    print(f"{k}  mean={st.mean(v):6.2f}  sd={st.stdev(v):5.2f}  "
          f"range={max(v) - min(v):5.2f}  {v}")

print()
print("=" * 78)
print("关键推论")
print("=" * 78)
senti_std = [83.53, 81.85, 82.24]
senti_m = [81.08, 81.98, 82.75]
lc_std = [68.74, 70.48, 70.55]
lc_m = [70.17, 70.48, 69.72]
print(f"2k senti : std {st.mean(senti_std):.2f} vs matrix-single {st.mean(senti_m):.2f} "
      f"-> 差 {st.mean(senti_m) - st.mean(senti_std):+.2f}")
print(f"2k lcqmc : std {st.mean(lc_std):.2f} vs matrix-single {st.mean(lc_m):.2f} "
      f"-> 差 {st.mean(lc_m) - st.mean(lc_std):+.2f}")
print()
print(f"全量 lcqmc 声称优势 +0.30pp；2k 上 std 的 seed 跨度 = "
      f"{max(lc_std) - min(lc_std):.2f}pp")
print(f"全量 senti 声称优势 +1.03pp；2k 上 matrix 的 seed 跨度 = "
      f"{max(senti_m) - min(senti_m):.2f}pp")
print("=> 声称的优势幅度 <= 同配置换 seed 的波动幅度。")
print()
print("=" * 78)
print("文档未充分披露的对照：双线性(已废弃)在同协议下的成绩")
print("=" * 78)
print("cls_lcqmc_matv2_e30.txt  lcqmc 全量 = 75.09   <- 高于最终形态 74.11 (+0.98)")
print("cls_senti_matv2_e30.txt  senti 全量 = 83.66   <- 高于 std 83.27 (+0.39)")
print()
print("文档 §4.5 注脚称其'epoch 预算与配置不同，不可直接比较'，")
print("但 §4.4/§五.2 的核心论断是'双线性是历史包袱…准确率却无优势'。")
print("两处口径不一致：既用双线性当反面教材，又拒绝它的最好成绩。")
