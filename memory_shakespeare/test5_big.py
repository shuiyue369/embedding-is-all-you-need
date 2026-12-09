"""Test 5: R-big memory/speed smoke test (5 steps)."""
import time
import torch
import torch.nn.functional as F
import model50 as M


class Big(M.ConfigWide2):
    m = 2002
    stride1 = 4
    stride2 = 52
    route = True
    route_k = 2


cfg = Big()
cfg.check()
print('geometry: m=%d s=%d n=%d' % (cfg.m, cfg.s, cfg.n))
assert cfg.s == 494 and cfg.n == 30
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg).cuda()
nparam = sum(p.numel() for p in model.parameters())
print('params %.1fM' % (nparam / 1e6))
decay = [p for p in model.parameters() if p.ndim >= 2]
nodecay = [p for p in model.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                         {'params': nodecay, 'weight_decay': 0.0}],
                        lr=6e-4, betas=(0.9, 0.95), eps=1e-8)
B, T = 8, 1024
x = torch.randint(0, 50257, (B, T)).cuda()
y = torch.randint(0, 50257, (B, T)).cuda()
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for i in range(5):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits = model(x, chunk_size=256)
    loss = F.cross_entropy(logits.float().reshape(-1, 50257), y.reshape(-1))
    total = loss + cfg.route_balance * model.last_balance
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    print('step %d loss %.4f balance %.4f peak %.1fGB' % (
        i, loss.item(), float(model.last_balance),
        torch.cuda.max_memory_allocated() / 1e9))
dt = time.time() - t0
print('tok/s %.0f | peak %.1f GB' % (5 * B * T / dt, torch.cuda.max_memory_allocated() / 1e9))
p = model.blocks[0].memory._route(torch.randn(64, cfg.N, device='cuda').float())[0]
print('windows per token (routed+shared):', p.shape[1] + 1)
