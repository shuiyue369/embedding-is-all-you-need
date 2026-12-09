# 下次会话提示词

把下面整段复制给新会话即可（路径、环境、数据、现状都在里面，不用再自己写一遍）。

---

我在继续「矩阵参数 / embedding as matrix」的小实验。环境和数据都已就绪，**不要重新下载数据、不要重装 torch**。开始前先读 matrix_param_study\README.md。

【路径】
- 工作区：C:\Users\34318\Desktop\embedding is all you need
- 项目：C:\Users\34318\Desktop\embedding is all you need\matrix_param_study
- 代码、数据、runs 全在这个项目目录里。

【环境】已验证 CUDA 可用
- Python：C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe
- torch 2.5.1+cu121，Python 3.9.13
- GPU：NVIDIA RTX 500 Ada Generation Laptop GPU，4094 MiB，sm_89
- 注意：系统 Python 3.13 的 torch 是 CPU 版（2.14.0+cpu），不要用。

【数据】已经在项目里，别重新下载
- matrix_param_study\data\tinyshakespeare\input.txt / train.bin / val.bin / meta.pkl
- Tiny Shakespeare，char-level，vocab 65，1,115,394 字符
- 划分 90/10：train 1,003,854 tokens，val 111,540 tokens（uint16）
- 来源是 adaptive_activation\data 下的同一份，SHA256 一致；prepare.py 可字节级重建

【代码】
- model.py：标量 GPT，每个参数存成 2×2；主干先 det 成标量再算，读出 logit = det(Σ_d h_d E[v,d]) / √d
- train.py：训练循环（AdamW、cosine、grad clip、ckpt、log.csv）
- configs\：scalar_4l128、matrix_4l128、matrix_4l64、scalar_6l384、matrix_6l384
- inspect_model.py：不训练，查参数量 / det 初始化 / 前向反向
- sample.py、plot_logs.py、README.md

【已有结果】3000 步，batch 64×256，lr 1e-3 cosine，wd 0.1，dropout 0，seed 1337
- scalar 4L/128（0.83M）：val 1.5287
- matrix 4L/128（3.31M）：val 1.5832
- matrix 4L/64（0.87M）：val 1.8565
- 图：runs\compare_val.png
- runs\matrix_4l128_schur 是 schur 初始化消融，跑到 500 步手动停了（500 步时 val 1.976，scalar 同步 1.960，iid 2.159）
- 当前结论：det 压成标量这个版本是负结果；schur 的早期曲线提示瓶颈可能在于 det 乘积让有效权重更新变慢，而不是矩阵形式本身。

【跑法】
    cd "C:\Users\34318\Desktop\embedding is all you need\matrix_param_study"
    $py = "C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
    & $py inspect_model.py --config configs\matrix_4l128.py --smoke
    & $py train.py --config configs\matrix_4l128.py --eval-iters 50

【约束】
- 除非我明确要求，不要重新下载数据、不要重装环境、不要覆盖 runs\ 里已有的结果。
- 一次 3000 步训练约 4 分钟；4GB 显存足够（batch 64×256 实测能跑，未记录峰值）。
- 下一步我想：<在这里写你的要求>
