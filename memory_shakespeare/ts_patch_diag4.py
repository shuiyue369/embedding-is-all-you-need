"""Attention statistics for the Q/K-centered checkpoints."""
import math
import torch
import torch.nn.functional as F
from ts_patch import Cfg, Model

dev = 'cuda'
cfg = Cfg()
txt = open('data/tinyshakespeare/input.txt', encoding='utf-8').read()
chars = sorted(set(txt))
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
va = data[int(0.9 * len(data)):]


def batch(gen, n=4, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    return torch.stack([va[i:i + block] for i in ix]).to(dev)


def stats(run, qk_init, qk_center):
    cfg.qk_init = qk_init
    cfg.qk_center = qk_center
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    m.load_state_dict(torch.load('runs_ts_patch/%s_best.pt' % run, map_location='cpu',
                                 weights_only=False)['model'])
    m.eval()
    gen = torch.Generator().manual_seed(2024)
    ents, diags, flats = [], [], []
    with torch.no_grad():
        for _ in range(4):
            x = batch(gen)
            lg, att = m(x, return_attn=True)
            a = att.float()
            ents.append((-(a.clamp_min(1e-9).log() * a).sum(-1) / math.log(16)).mean(0))
            diags.append(a.diagonal(dim1=-2, dim2=-1).mean())
            flats.append(a.reshape(a.shape[0], 2, -1))
        flats = torch.cat(flats, 0)
        var = flats.var(0).mean().item()
        idx = torch.randperm(flats.shape[0])[:300]
        s = flats[idx]
        d = (s[:, None] - s[None]).abs().sum(-1)
        n = s.shape[0]
        l1 = d[~torch.eye(n, dtype=torch.bool, device=d.device)].mean().item()
        x = batch(gen)
        u = m.tok(x) + m.pos(torch.arange(64, device=dev))[None]
        u = u + m.eta_attn * m.attn(m.ln_attn(u))
        B, T, _ = u.shape
        S = B * T
        mm = m.mem
        zz = F.normalize(m.ln_mem(u).reshape(S, cfg.N), dim=1)
        p1 = F.unfold(mm.M1.unsqueeze(1), kernel_size=cfg.n, stride=cfg.stride)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-8)
        f = torch.einsum('sk,ckp->scp', zz, p1) / m1n[None] * mm.temp1[None, :, None]
        h0 = F.gelu(f).reshape(S, cfg.C, 17, 17)
        xx = F.adaptive_avg_pool2d(F.gelu(m.patch.mix(h0)), (4, 4))
        z0 = xx.flatten(2).transpose(1, 2) + m.patch.emb[None]
        zn = m.patch.ln1(z0)
        if qk_center:
            zin = zn - zn.mean(1, keepdim=True)
            zin = F.normalize(zin, dim=-1) * math.sqrt(cfg.patch_dim)
        else:
            zin = zn
        qkv = m.patch.qkv(zin)
        q, k, v = qkv.chunk(3, dim=-1)
        h, hd = m.patch.h, m.patch.hd
        q = q.view(S, -1, h, hd).transpose(1, 2)
        k = k.view(S, -1, h, hd).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(hd)
    em = torch.stack(ents).mean(0).flatten().tolist()
    print('%-14s ent %.3f/%.3f diag %.4f | QK std %.3f | map var %.1e | pairwise L1 %.3f'
          % (run, em[0], em[-1], float(torch.stack(diags).mean()),
             float(logits.std()), var, l1))


for run, qk, ctr in (('patchqk_s1337', 0.1, False), ('patchctr2_s1337', 0.1, True),
                     ('patchqk_s1338', 0.1, False), ('patchctr2_s1338', 0.1, True),
                     ('patchqk_s1339', 0.1, False), ('patchctr2_s1339', 0.1, True)):
    stats(run, qk, ctr)
