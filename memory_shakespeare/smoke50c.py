import sys, time
import torch
import torch.nn.functional as F
import model50 as M

name = sys.argv[1] if len(sys.argv) > 1 else 'b'
cfg = M.Config50B() if name == 'b' else M.Config50()
T = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 256
torch.manual_seed(0)
model = M.MemoryGPT50(cfg).cuda()
opt = M.make_optimizer(model)
idx = torch.randint(0, 50257, (1, T), device='cuda')
tgt = torch.randint(0, 50257, (1, T), device='cuda')
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
for i in range(3):
    if i == 1: t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits = model(idx, chunk_size=chunk, use_checkpoint=True)
    loss = F.cross_entropy(logits.float().reshape(-1, 50257), tgt.reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()
dt = (time.time() - t0) / 2
print('cfg=%s params=%d s=%d T=%d chunk=%d | %.3f s/step | %.0f tok/s | peak %.0f MB | loss %.4f'
      % (name, sum(p.numel() for p in model.parameters()), cfg.s, T, chunk,
         dt, T / dt, torch.cuda.max_memory_allocated() / 2 ** 20, loss.item()))
