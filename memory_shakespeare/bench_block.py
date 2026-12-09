import time
import torch
import torch.nn.functional as F
import model50 as M

class C(M.ConfigWide2):
    m = 726
    stride1 = 8
    stride2 = 8
    route_block = True
    block_v = 262
    block_stride = 232
    block_random = True

cfg = C()
cfg.check()
torch.manual_seed(1)
model = M.MemoryGPT50(cfg).cuda()
print('params %.1fM' % (sum(p.numel() for p in model.parameters()) / 1e6))
opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
x = torch.randint(0, 50257, (8, 1024)).cuda()
y = torch.randint(0, 50257, (8, 1024)).cuda()
for chunk in (128, 256):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            lg = model(x, chunk_size=chunk)
        loss = F.cross_entropy(lg.float().reshape(-1, 50257), y.reshape(-1))
        loss.backward()
        opt.step()
    dt = time.time() - t0
    print('chunk %d: %.0f tok/s, peak %.1f GB' % (chunk, 3 * 8192 / dt,
          torch.cuda.max_memory_allocated() / 1e9))
