"""Post-training diagnostics for the patch branch."""
import json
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


def batch(gen, n=6, block=64):
    ix = torch.randint(len(va) - block - 1, (n,), generator=gen)
    x = torch.stack([va[i:i + block] for i in ix]).to(dev)
    y = torch.stack([va[i + 1:i + block + 1] for i in ix]).to(dev)
    return x, y


def load(run):
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    ck = torch.load('runs_ts_patch/%s_best.pt' % run, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['model'])
    m.eval()
    return m


def val(m, zero_delta=False, n=20):
    saved = (m.patch.out.weight.detach().clone(), m.patch.out.bias.detach().clone())
    if zero_delta:
        m.patch.out.weight.data.zero_()
        m.patch.out.bias.data.zero_()
    gen = torch.Generator().manual_seed(2024)
    tot = 0.0
    with torch.no_grad():
        for _ in range(n):
            x, y = batch(gen)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = m(x)
            tot += F.cross_entropy(lg.float().reshape(-1, 65), y.reshape(-1)).item()
    m.patch.out.weight.data.copy_(saved[0])
    m.patch.out.bias.data.copy_(saved[1])
    return tot / n


for seed in (1337, 1338, 1339):
    run = 'patchon_s%d' % seed
    m = load(run)
    gen = torch.Generator().manual_seed(2024)
    atts, ratios = [], []
    with torch.no_grad():
        for _ in range(4):
            x, y = batch(gen)
            lg, att = m(x, return_attn=True)
            atts.append(att.detach().float())
            mm = m.mem
        # delta / h0 magnitude on one batch
        x, y = batch(gen)
        u = m.tok(x) + m.pos(torch.arange(64, device=dev))[None]
        u = u + m.eta_attn * m.attn(m.ln_attn(u))
        B, T, _ = u.shape
        S = B * T
        zz = F.normalize(m.ln_mem(u).reshape(S, cfg.N), dim=1)
        p1 = F.unfold(mm.M1.unsqueeze(1), kernel_size=cfg.n, stride=cfg.stride)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-8)
        f = torch.einsum('sk,ckp->scp', zz, p1) / m1n[None] * mm.temp1[None, :, None]
        h0 = F.gelu(f).reshape(S, cfg.C, 17, 17)
        delta, att = m.patch(h0, return_attn=True)
        ratios.append((float(delta.pow(2).mean().sqrt()), float(h0.pow(2).mean().sqrt())))
    att = torch.cat(atts, dim=0)                    # [S,2,16,16]
    ent = -(att.clamp_min(1e-9) * att.clamp_min(1e-9).log()).sum(-1) / math.log(16)
    diag = att.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    flat = att.reshape(att.shape[0], 2, -1)
    var = flat.var(dim=0).mean().item()
    idx = torch.randperm(flat.shape[0])[:200]
    sample = flat[idx]
    l1 = (sample[:, None] - sample[None]).abs().sum(-1)
    n = sample.shape[0]
    l1 = l1[~torch.eye(n, dtype=torch.bool, device=l1.device)].mean().item()
    wo = m.patch.out.weight.detach()
    bo = m.patch.out.bias.detach()
    v_on = val(m, False)
    v_off = val(m, True)
    print('%s: val %.4f | delta RMS %.4f h0 RMS %.4f ratio %.4f'
          % (run, v_on, ratios[0][0], ratios[0][1], ratios[0][0] / ratios[0][1]))
    print('   entropy head0 %.3f head1 %.3f | diag mass %.3f | flat var %.2e | pairwise L1 %.3f'
          % (ent[:, 0].mean(), ent[:, 1].mean(), diag.mean(), var, l1))
    print('   ||W_out|| %.4f | ||b_out|| %.4f | val(delta=0) %.4f | ablation diff %+.4f'
          % (wo.norm(), bo.norm(), v_off, v_off - v_on))
