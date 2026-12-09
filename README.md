# embedding is all you need

矩阵语义 / 卷积记忆研究的工作区快照。核心问题是：**把 token 的语义状态从向量升级成矩阵/卷积记忆，是否比单纯加宽或加深标准 Transformer 更划算。**

这里保留的是**代码、文档、脚本和小型结果**；数据集、模型权重、检查点、训练日志和私钥都没有上传（见“未包含”）。

## 先读哪份文档

| 文档 | 内容 |
|---|---|
| [`交接文档.md`](交接文档.md) | **当前主线**：MiniMind 26M 上 r×d 多行语义状态 vs 加宽 d；两轮训练、345 个评估点、复现步骤、踩过的坑 |
| [`HANDOFF.md`](HANDOFF.md) | 前一阶段：矩阵语义 Transformer（128/1024 维矩阵语义、文本理解任务、探针与有效秩） |
| [`REVIEW.md`](REVIEW.md) | 早期实现的结构性评审与勘误 |
| [`convnet_design_report.md`](convnet_design_report.md) | 卷积记忆网络的设计报告 |

## 主要目录

| 目录 | 内容 |
|---|---|
| `matrix_loop/` | Matrix loop 架构：`model_matrix_loop.py`、`DESIGN.md`、`DEVLOG.md`、`EXPERIMENT_SUMMARY.md` |
| `matrix_gpt_flow/`、`matrix_gpt_flow_preview/` | 矩阵语义 token flow 的可视化与预览 |
| `minimind_experiment/`、`minimind_interlayer/`、`minimind_seeds/` | MiniMind 对照实验：r×d、interlayer、seed 重复 |
| `nanogpt_shakespeare/`、`memory_shakespeare/`、`blockattn_shakespeare/` | Shakespeare 小规模基准：baseline、memory 模块、block attention |
| `mm_scorer/` | 矩阵记忆 scorer 的训练/相关性分析 |
| `grouped_attention_lab/`、`axial_block_lab/`、`adaptive_activation/`、`odd_power_experiment/` | 注意力/激活/轴向结构的小型实验 |
| `conv_memory_lab/`、`semantic_conv_pyramid.py` | 卷积记忆（余弦扫描 + 金字塔）的原型与实验 |
| `hdpl_paper/`、`arxiv_pack/`、`T-ETCI润色_20261130/`、`tetci_submission/` | 论文、arXiv 打包与投稿材料 |
| `10.16/` | 2026-10-16 阶段的矩阵语义实验：`scripts/`、`spec/`、`实验/` 的代码与小型结果（大数据已排除） |
| `20261113工作小结/`、`人工队/`、`矩阵语义_夜间重构/` | 阶段小结、协作记录与夜间重构 |
| `remote_audit/`、`remote_diag/` | 远程审计/诊断脚本与日志 |
| `results/`、`charts/`、`docs/`、`scripts/`、`research/`、`tools/`、`skills/` | 汇总结果、图表、文档、通用脚本与工具 |

## 未包含

- `gpt2/`（约 8.4 GB 权重）、`checkpoints/`、`ckpt/`、`runs*/`、`logs/`、`data/`、`datasets/`、`archive/`、`server_snapshot/`。
- `10.16/` 下的原始语料与大数组（只保留代码和小结果）。
- `clue_tnews/` 原始数据、pip 临时目录、`__pycache__`、`.pem` 私钥（`20261017.pem` / `rd.pem` 未上传）。
- 所有 `.pt/.pth/.bin/.npy/.npz/.safetensors` 权重或大数组。

实验脚本里会出现训练服务器路径（如 `/root/...`）、数据文件名和硬件信息；复现时需要自行准备 MiniMind / FineWeb-Edu / CLUE 数据。

## 相关仓库

- [matrix-semantic-architecture](https://github.com/shuiyue369/matrix-semantic-architecture) — r×d 矩阵语义的完整实验数据册与论文
- [convolutional-memory-architecture](https://github.com/shuiyue369/convolutional-memory-architecture) — 卷积记忆架构的核心实现与报告

## License

MIT
