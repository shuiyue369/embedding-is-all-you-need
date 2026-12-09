# conv-memory-lm

一个本地 skill，记录 ConvMemory 语言模型的架构、参数配平、加速与踩坑。

- `SKILL.md` — 主文档（架构公式、分配结论、三步加速、数据与环境）
- `reference/cuda_graph_step.py` — CUDA graph 训练步的参考实现

配套代码在工作区 `memory_shakespeare/`（model.py / train.py / data.py），
结果见 `RESULTS.md` §12–§20。
