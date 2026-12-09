"""Scale / gradient / cancellation diagnostics for one checkpoint.

Usage: python diag50f.py <ckpt> [--steps N]
"""
import math
import sys

import torch
import torch.nn.functional as F

import model50 as M
from data import SequentialFineweb

path = sys.argv[1] if len(sys.argv) > 1 else '/root/convmem/runs50b/run1/last.pt'
ck = torch.load(path, map_location='cpu', weights_only=False)
cfg_meta = ck.get('cfg')
cfg = M.Config50B()
if isinstance(cfg_meta, dict):
    for k, v in cfg_meta.items():
        if hasattr(cfg, k) and not callable(getattr(cfg, k)):
            setattr(cfg, k, v)
rnorm = getattr(cfg, 'rnorm', False)
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda()
print('checkpoint %s | step %s | rnorm=%s | params %d'
      % (path.split('/')[-2], ck.get('step'), rnorm,
         sum(p.numel() for p in model.parameters())))

ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, y = ds.sample(4)
x, y = x.cuda(), y.cuda()
B, T = x.shape

groups = {}
for nm, p in model.named_parameters():
    if 'embedding' in nm:
        g = 'embedding'
    elif '.attn.' in nm:
        g = 'attention'
    elif nm.endswith('M1'):
        g = 'M1'
    elif nm.endswith('M2'):
        g = 'M2'
    elif 'latent' in nm:
        g = 'latent'
    elif 'gamma' in nm or 'eta' in nm:
        g = 'gates'
    else:
        g = 'layernorm'
    groups.setdefault(g, []).append(p)

print('\n-- per-layer scale and channel structure --')
print('layer | ||R||/||u|| raw | write ratio eta*gamma*R | common-energy | cancel | ch-rms(min..max) | bf16-vs-fp32')
with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(T, device='cuda'))[None]
    for li, blk in enumerate(model.blocks):
        u = h + model.eta_attn * blk.attn(blk.ln_attn(h))
        mem = blk.memory
        zn = blk.ln_mem(u)
        S = B * T
        codes = zn.reshape(S, cfg.N)
        p1, p2 = mem._unfold(torch.float32)
        f = (codes @ p1).reshape(S, cfg.n_channel, cfg.s, cfg.s)
        h0 = F.gelu(f)
        hh = h0 + mem.latent_out(F.gelu(mem.latent_in(h0)))
        yc = torch.einsum('scn,cno->sco', hh.reshape(S, cfg.n_channel, cfg.s * cfg.s), p2)
        r = yc.sum(1) / math.sqrt(cfg.n_channel)
        rn = r.clone()
        if rnorm:
            rn = rn * torch.rsqrt(rn.pow(2).mean(-1, keepdim=True) + 1e-8)
        ratio_raw = r.norm().item() / u.norm().item()
        write = (model.eta_mem * blk.gamma).item() * rn.norm().item() / u.norm().item()
        rc = r - r.mean(0, keepdim=True)
        common = 1.0 - (rc.norm() ** 2 / (r.norm() ** 2)).item()
        cancel = yc.sum(1).norm().item() / yc.norm(dim=2).sum().item()
        ch_rms = yc.pow(2).mean(dim=(0, 2)).sqrt()
        # bf16 vs fp32 channel sum
        hb = hh.bfloat16().reshape(S, cfg.n_channel, cfg.s * cfg.s)
        yb = torch.einsum('scn,cno->sco', hb, p2.bfloat16()).float()
        rb = yb.sum(1) / math.sqrt(cfg.n_channel)
        err = (rb - r).norm().item() / r.norm().item()
        print('L%d | %.2f | %.3f | %.1f%% | %.4f | %.3f..%.3f | %.2e'
              % (li, ratio_raw, write, 100 * common, cancel,
                 ch_rms.min().item(), ch_rms.max().item(), err))
        if li == 0:
            cos = torch.nn.functional.normalize(yc[0].float(), dim=1)
            cc = cos @ cos.t()
            off = (cc - torch.eye(cfg.n_channel, device=cc.device)).abs().mean().item()
            print('      channel pairwise |cos| mean (off-diagonal, token 0): %.3f' % off)
        h = u + model.eta_mem * blk.gamma * (rn if rnorm else r).reshape(B, T, cfg.N)
    print('eta_attn %.4f  eta_mem %.4f  gamma %s'
          % (model.eta_attn.item(), model.eta_mem.item(),
             [round(b.gamma.item(), 3) for b in model.blocks]))

print('\n-- pre-clip gradient norms --')
model.train()
model.zero_grad(set_to_none=True)
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    logits = model(x, chunk_size=256, use_checkpoint=True)
loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
loss.backward()
sq = 0.0
per = {}
for g, ps in groups.items():
    v = sum((p.grad.float() ** 2).sum().item() for p in ps if p.grad is not None)
    per[g] = math.sqrt(v)
    sq += v
total = math.sqrt(sq)
for g in ('embedding', 'attention', 'M1', 'M2', 'latent', 'layernorm', 'gates'):
    print('%-10s %8.3f   share of squared norm %5.1f%%'
          % (g, per[g], 100 * per[g] ** 2 / sq))
print('total %.3f -> clip_scale %.3f' % (total, min(1.0, 1.0 / total)))
print('loss %.4f' % loss.item())
