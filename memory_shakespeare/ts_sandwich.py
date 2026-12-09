"""TinyShakespeare: single-block sandwich memory + equal-width MLP + 3x3 neighbourhood."""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    vocab = 65
    block = 64
    n = 13
    N = 169
    C = 5
    m = 221
    stride = 13
    d_attn = 186
    n_head = 6
    mlp_depth = 2

    @property
    def s(self):
        return (self.m - self.n) // self.stride + 1


def ln(d):
    m = nn.LayerNorm(d)
    m.bias = None
    return m


class Attn(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.qkv = nn.Linear(cfg.N, 3 * cfg.d_attn, bias=False)
        self.proj = nn.Linear(cfg.d_attn, cfg.N, bias=False)
        self.h = cfg.n_head
        self.d = cfg.d_attn

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.h, -1).transpose(1, 2)
        k = k.view(B, T, self.h, -1).transpose(1, 2)
        v = v.view(B, T, self.h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, self.d)
        return self.proj(a)


class SandwichMemory(nn.Module):
    def __init__(self, cfg, alpha_init=0.0, learn_alpha=False):
        super().__init__()
        self.cfg = cfg
        self.C, self.n, self.m, self.st = cfg.C, cfg.n, cfg.m, cfg.stride
        self.s = cfg.s
        self.M1 = nn.Parameter(torch.randn(cfg.C, cfg.m, cfg.m) / cfg.n)
        self.M2 = nn.Parameter(torch.randn(cfg.C, cfg.m, cfg.m) / self.s)
        self.temp1 = nn.Parameter(torch.full((cfg.C,), float(cfg.n)))
        self.temp2 = nn.Parameter(torch.full((cfg.C,), float(self.s)))
        self.w1 = nn.Linear(self.s * self.s, self.s * self.s, bias=True)
        self.w2 = nn.Linear(self.s * self.s, self.s * self.s, bias=True)
        nn.init.normal_(self.w1.weight, std=1.0 / self.s)
        nn.init.normal_(self.w2.weight, std=1.0 / self.s)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)
        eye = torch.ones(cfg.C, 3, 3) / 8.0
        eye[:, 1, 1] = 0.0
        self.nb_w = nn.ParameterList([nn.Parameter(eye.clone()) for _ in range(cfg.mlp_depth)])
        self.alpha = nn.ParameterList([
            nn.Parameter(torch.full((cfg.C,), alpha_init), requires_grad=learn_alpha)
            for _ in range(cfg.mlp_depth)])
        # buffers: masks
        m = torch.ones(3, 3)
        m[1, 1] = 0.0
        self.register_buffer('nb_mask', m, persistent=False)

    def _nb(self, act, S, l):
        C, s = self.C, self.s
        x = act.reshape(S, C, s, s)
        p = F.pad(x, (1, 1, 1, 1))
        w = self.nb_w[l] * self.nb_mask[None]      # [C,3,3], centre zero
        nb = 0
        for i in range(3):
            for j in range(3):
                nb = nb + w[:, i, j][None, :, None, None] * p[:, :, i:i + s, j:j + s]
        return nb.reshape(S, C, s * s)

    def forward(self, z):
        B, T, _ = z.shape
        S = B * T
        C, n, s, st = self.C, self.n, self.s, self.st
        A = z.reshape(S, n * n)
        A = F.normalize(A, dim=1)
        p1 = F.unfold(self.M1.unsqueeze(1), kernel_size=n, stride=st)      # [C, n*n, s*s]
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-6)                     # [C, s*s]
        f = torch.einsum('sk,ckp->scp', A, p1) / m1n[None]
        f = f * self.temp1[None, :, None]
        h = F.gelu(f)                                                     # [S, C, s*s]
        for l, lin in enumerate((self.w1, self.w2)):
            pre = lin(h)                                                  # shared across channels
            a = F.gelu(pre)
            nb = self._nb(a, S, l)
            h = F.gelu(a + self.alpha[l][None, :, None] * nb)
        hn = h.pow(2).sum(2).sqrt().clamp_min(1e-6)
        p2 = F.unfold(self.M2.unsqueeze(1), kernel_size=s, stride=s)      # [C, s*s, n*n]
        m2n = p2.pow(2).sum(1).sqrt().clamp_min(1e-6)                     # [C, n*n]
        y = torch.einsum('scp,cpo->sco', h, p2)
        y = y / (hn[:, :, None] * m2n[None])
        y = y * self.temp2[None, :, None]
        out = y.sum(1) / math.sqrt(C)
        return out.reshape(B, T, n * n)


class Model(nn.Module):
    def __init__(self, cfg, cfg_alpha=0.0, learn_alpha=False):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab, cfg.N)
        self.pos = nn.Embedding(cfg.block, cfg.N)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.01)
        self.ln_attn = ln(cfg.N)
        self.attn = Attn(cfg)
        self.ln_mem = ln(cfg.N)
        self.mem = SandwichMemory(cfg, cfg_alpha, learn_alpha)
        self.ln_f = ln(cfg.N)
        self.eta_attn = nn.Parameter(torch.tensor(1.0))
        self.eta_mem = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        u = x + self.eta_attn * self.attn(self.ln_attn(x))
        r = self.mem(self.ln_mem(u))
        x = u + self.eta_mem * self.gamma * r
        x = self.ln_f(x)
        return x @ self.tok.weight.t()


def load_data(path):
    txt = open(path, encoding='utf-8').read()
    chars = sorted(set(txt))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in txt], dtype=torch.long)
    return data, len(chars)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--alpha', type=float, default=0.0)
    ap.add_argument('--learn_alpha', action='store_true')
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=12)
    ap.add_argument('--block', type=int, default=64)
    ap.add_argument('--lr', type=float, default=6e-4)
    ap.add_argument('--run_name', default='ts_sandwich')
    ap.add_argument('--out_dir', default='runs_ts_sandwich')
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(a.seed)
    cfg = Cfg()
    data, V = load_data('data/tinyshakespeare/input.txt')
    assert V == cfg.vocab, (V, cfg.vocab)
    split = int(0.9 * len(data))
    tr, va = data[:split], data[split:]
    model = Model(cfg, a.alpha, a.learn_alpha).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print('%s | alpha %.3f learn %s | params %d' % (a.run_name, a.alpha, a.learn_alpha, nparam), flush=True)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': 0.1},
                             {'params': nodecay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    def lr_at(t):
        w = 100
        if t < w:
            return a.lr * (t + 1) / w
        p = (t - w) / max(1, a.steps - w)
        return 0.5 * a.lr * (1 + math.cos(math.pi * p))
    g = torch.Generator().manual_seed(a.seed + 1)
    def batch(src, gen=None):
        ix = torch.randint(len(src) - a.block - 1, (a.batch,), generator=gen or g)
        x = torch.stack([src[i:i + a.block] for i in ix]).to(dev)
        y = torch.stack([src[i + 1:i + a.block + 1] for i in ix]).to(dev)
        return x, y
    os.makedirs(a.out_dir, exist_ok=True)
    log = open(os.path.join(a.out_dir, a.run_name + '.log'), 'w')
    t0 = time.time()
    best = 1e9
    for step in range(a.steps):
        for gp in opt.param_groups:
            gp['lr'] = lr_at(step)
        x, y = batch(tr)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 250 == 0 or step == a.steps - 1:
            model.eval()
            eg = torch.Generator().manual_seed(2024)
            with torch.no_grad():
                vl = 0.0
                for _ in range(20):
                    xv, yv = batch(va, eg)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        lg = model(xv)
                    vl += F.cross_entropy(lg.float().reshape(-1, V), yv.reshape(-1)).item()
                vl /= 20
            model.train()
            best = min(best, vl)
            msg = 'step %d | train %.4f | val %.4f | lr %.2e | %.0f tok/s' % (
                step, loss.item(), vl, lr_at(step), (step + 1) * a.batch * a.block / (time.time() - t0))
            print(msg, flush=True)
            log.write(msg + '\n')
            log.flush()
    print('FINAL %s | best val %.4f' % (a.run_name, best), flush=True)
    log.write('FINAL %s best %.4f\n' % (a.run_name, best))
    log.close()
    # paired per-batch val losses on the fixed eval stream
    model.eval()
    eg = torch.Generator().manual_seed(2024)
    per_batch = []
    with torch.no_grad():
        for _ in range(20):
            xv, yv = batch(va, eg)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                lg = model(xv)
            per_batch.append(F.cross_entropy(lg.float().reshape(-1, V), yv.reshape(-1)).item())
    with open(os.path.join(a.out_dir, a.run_name + '_eval.json'), 'w') as f:
        json.dump(per_batch, f)
    print('EVALMEAN %.6f' % (sum(per_batch) / len(per_batch)), flush=True)
    print('alpha', [[round(float(v), 4) for v in al.detach().cpu()] for al in model.mem.alpha],
          flush=True)
    print('nb_w norms', [round(float(w.detach().norm()), 4) for w in model.mem.nb_w], flush=True)
    # relative amplitude of the neighbourhood modulation on one validation batch
    model.eval()
    with torch.no_grad():
        xv, yv = batch(va)
        m = model.mem
        xin = model.tok(xv) + model.pos(torch.arange(xv.shape[1], device=dev))[None]
        uu = xin + model.eta_attn * model.attn(model.ln_attn(xin))
        zz = model.ln_mem(uu).reshape(-1, m.n * m.n)
        A = F.normalize(zz, dim=1)
        p1 = F.unfold(m.M1.unsqueeze(1), kernel_size=m.n, stride=m.st)
        m1n = p1.pow(2).sum(1).sqrt().clamp_min(1e-6)
        f = torch.einsum('sk,ckp->scp', A, p1) / m1n[None] * m.temp1[None, :, None]
        h = F.gelu(f)
        S = h.shape[0]
        for l, lin in enumerate((m.w1, m.w2)):
            act = F.gelu(lin(h))
            nb = m._nb(act, S, l)
            mod = m.alpha[l][None, :, None] * nb
            print('layer%d relative modulation %.4f | mean|a| %.4f | mean|mod| %.4f'
                  % (l, float(mod.abs().mean() / act.abs().mean()), float(act.abs().mean()),
                     float(mod.abs().mean())), flush=True)
            h = act + mod
    torch.save({'model': model.state_dict()}, os.path.join(a.out_dir, a.run_name + '.pt'))


if __name__ == '__main__':
    main()
