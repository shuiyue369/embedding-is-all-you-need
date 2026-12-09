# CUDA graph 训练步（关键片段）

```python
graph = None
x_static = torch.zeros(EFFECTIVE_BATCH, BLOCK_SIZE, dtype=torch.long, device="cuda")
y_static = torch.zeros_like(x_static)
lr_tensor = torch.tensor(args.lr, device="cuda")
optimizer = torch.optim.AdamW(groups, lr=lr_tensor, betas=(0.9, 0.99),
                              eps=1e-8, fused=True, capturable=True)

def _step(xb, yb):
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(xb)
        loss = F.cross_entropy(logits.float().reshape(-1, vocab), yb.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()

for step in range(max_steps):
    lr_tensor.fill_(get_lr(step, ...))          # 学习率穿透图
    x_static.copy_(batch_x); y_static.copy_(batch_y)
    if graph is None:
        for _ in range(3):                      # 预热 + 初始化 Adam 状态
            _step(x_static, y_static)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_loss = _step(x_static, y_static)
        torch.cuda.synchronize()
        graph.replay()                          # 捕获不执行，先 replay 一次
    else:
        graph.replay()
    loss_value = float(graph_loss.item())       # 图外读取
```

注意：
- `capturable=True` 必须；否则报 "param_groups' capturable is False"。
- 学习率若用普通 float，图里会被固化成捕获时的值。
- eval 在图外跑。
