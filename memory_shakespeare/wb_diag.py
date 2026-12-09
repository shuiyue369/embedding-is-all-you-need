"""Constant-energy diagnostics for the write_bias experiment."""
import sys
import torch
import torch.nn.functional as F
from data import load_byte_dataset
from model import build_model

path = sys.argv[1]
ck = torch.load(path, map_location='cpu', weights_only=False)
cfg = ck['model_config']
model, mc = build_model('memory', model_seed=1337, **cfg)
missing = model.load_state_dict(ck['model_state_dict'], strict=False)
model = model.cuda().eval()
_, tok, _ = load_byte_dataset('data/enwik8/enwik8', 20_000_000, 90_000_000, 100_000)
T = mc.block_size if hasattr(mc, 'block_size') else 64
T = 64
gen = torch.Generator().manual_seed(5)
NTOK = 500_000
sums = None
sq = None
cnt = 0
with torch.no_grad():
    for _ in range(NTOK // (12 * T)):
        ix = torch.randint(len(tok) - T - 1, (12,), generator=gen)
        x = torch.stack([tok[i:i + T] for i in ix]).cuda().long()
        h = model.token_embedding(x) + model.position_embedding(torch.arange(T, device='cuda'))[None]
        for li, blk in enumerate(model.blocks):
            u = h + model.eta_attn * blk.attn(blk.ln_1(h))
            r, _, _ = blk.memory_forward(blk.ln_2(u))
            rf = r.reshape(-1, r.shape[-1])
            if sums is None:
                sums = torch.zeros(model.cfg.n_layer, rf.shape[1], device='cuda')
                sq = torch.zeros(model.cfg.n_layer, device='cuda')
            sums[li] += rf.sum(0)
            sq[li] += (rf ** 2).sum()
            cnt += rf.shape[0]
            h = u + model.eta_mem * blk.gamma * r
    mu = sums / cnt
    total = sq / cnt
    const = (mu ** 2).sum(1)
    ratio = const / total.clamp_min(1e-12)
print('layer | const energy | ||b|| | ||buffer||')
for li in range(model.cfg.n_layer):
    blk = model.blocks[li]
    bnorm = blk.b.norm().item() if hasattr(blk, 'b') else 0.0
    buf = blk.r_mean.norm().item() if hasattr(blk, 'r_mean') else 0.0
    print('L%d | %.4f | %.4f | %.4f' % (li, ratio[li].item(), bnorm, buf))
print('mean const energy %.4f' % ratio.mean().item())
