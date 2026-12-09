import gc
import sys
import time
import torch
import torch.nn.functional as F
from mm_model import Cfg, build

torch.cuda.empty_cache()
cfg = Cfg()
micro = int(sys.argv[1])
ck = int(sys.argv[2])
m = build(cfg, 'all', 1337).cuda().train()
for b in m.blocks:
    b.attn.chunk_q = ck
    b.attn.chunk_k = ck
print('gpu total %.2f GB' % (torch.cuda.get_device_properties(0).total_memory / 1e9))
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=6e-4)
x = torch.randint(0, 6400, (micro, 128)).cuda()
y = torch.randint(0, 6400, (micro, 128)).cuda()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
opt.zero_grad()
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    lg = m(x)
loss = F.cross_entropy(lg.float().reshape(-1, 6400), y.reshape(-1))
loss.backward()
opt.step()
torch.cuda.synchronize()
print('micro %d chunk %d: %.2f GB peak | %.2f s' % (micro, ck,
      torch.cuda.max_memory_allocated() / 1e9, time.time() - t0), flush=True)
