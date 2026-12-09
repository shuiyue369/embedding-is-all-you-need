import time
import torch
import torch.nn.functional as F
import model50 as M
cfg = M.Config50()
model = M.MemoryGPT50(cfg).cuda().train()
T = 1024
x = torch.randn(1, T, cfg.N, device='cuda')
def timeit(fn, n=3):
    for _ in range(2):
        fn()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / n
mem = model.blocks[0].memory
attn = model.blocks[0].attn
def mem_fwd(ch):
    def f():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            mem(x, chunk_size=ch, use_checkpoint=True)
    return f
def attn_fwd():
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        attn(x)
print('memory 1 layer chunk 128: %.3f s' % timeit(mem_fwd(128)))
print('memory 1 layer chunk 256: %.3f s' % timeit(mem_fwd(256)))
print('attention 1 layer:        %.3f s' % timeit(attn_fwd))
