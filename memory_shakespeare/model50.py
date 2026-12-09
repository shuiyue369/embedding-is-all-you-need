# -*- coding: utf-8 -*-
"""MemoryGPT: static memory images scanned by per-token dynamic kernels.

Two scans share the n*n activation code as their interface:
    scan1:  F_c = corr(M1_c, A_c)   kernel = A (n x n), stride = stride1  -> s x s
    scan2:  Y_c = corr(M2_c, H_c)   kernel = H (s x s), stride = stride2  -> n x n

Geometry constraints enforced in Config.check():
    (m - n) % stride1 == 0,  s = (m-n)//stride1 + 1
    (m - s) % stride2 == 0,  (m-s)//stride2 + 1 == n
which also guarantee that the last window lands exactly on the border and
that both scans overlap (no dead zones) whenever stride < kernel.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ConfigBase:
    vocab_size = 50257
    block_size = 1024
    n_layer = 4
    n = 28
    N = n * n
    n_channel = 6
    m = 316
    stride1 = 4
    stride2 = 9
    d_attn = 400
    n_head = 5
    head_dim = 80
    latent_hidden = 24
    cos_scan = False       # normalised cross-correlation instead of plain dot product
    topk_frac = 0.0        # if > 0 keep only this fraction of response pixels per channel
    latent_spatial = False # 3x3 conv inside the latent MLP
    featpass = False       # pass block-0 pooled features into block-1's scan input
    route = False          # sparse routed windows instead of the dense scan
    route_k = 2            # routed windows per token (plus one shared window)
    route_balance = 0.01   # load-balancing loss weight
    recur = 1              # weight-shared memory iterations inside one block
    route_block = False    # route one large view-block (+ shared) instead of single windows
    block_v = 262          # view-block side
    block_stride = 232     # stride between neighbouring view-blocks
    block_random = False   # random block choice (control arm), no learned router
    write_bias = "none"    # none | demean | plain
    rnorm = False          # optional parameter-free RMSNorm on the 784-d memory output
    dropout = 0.0

    @property
    def s(self):
        return (self.m - self.n) // self.stride1 + 1

    def check(self):
        n, m, s = self.n, self.m, self.s
        assert n * n == self.N
        if getattr(self, "route_block", False):
            v, bs = self.block_v, self.block_stride
            f = (v - n) // self.stride1 + 1
            assert (v - n) % self.stride1 == 0, (v, n, self.stride1)
            assert (v - f) % self.stride2 == 0, (v, f, self.stride2)
            assert (v - f) // self.stride2 + 1 == n, (v, f, self.stride2, n)
            nb = (m - v) // bs + 1
            assert (nb - 1) * bs + v == m, (m, v, bs, nb)
            assert self.n_head * self.head_dim == self.d_attn
            assert 3 * self.d_attn == self.qkv_dim
            return
        assert (m - n) % self.stride1 == 0
        assert (m - s) % self.stride2 == 0
        assert (m - s) // self.stride2 + 1 == n
        assert (s - 1) * self.stride1 + n == m
        assert (n - 1) * self.stride2 + s == m
        assert self.stride1 <= n, 'scan 1 would leave gaps'
        assert self.stride2 <= s, 'scan 2 would leave gaps'
        assert self.n_head * self.head_dim == self.d_attn
        assert 3 * self.d_attn == self.qkv_dim

    @property
    def qkv_dim(self):
        return 3 * self.d_attn


class Config50(ConfigBase):
    """strict stride=1, 6 layers, 4 channels, m=489"""
    n_layer = 6
    n = 23
    N = n * n
    n_channel = 4
    m = 489
    stride1 = 1
    stride2 = 1
    d_attn = 896
    n_head = 14
    head_dim = 64
    latent_hidden = 16


class Config50B(ConfigBase):
    """stride1=4 / stride2=9, 4 layers, 6 channels, m=316"""
    pass


class ConfigWide2(ConfigBase):
    """Wide-2: 2 blocks, wide single-layer memory (n=30, m=726, C=8), cosine scans."""
    n_layer = 2
    n = 30
    N = 900
    n_channel = 8
    m = 726
    stride1 = 8
    stride2 = 22
    d_attn = 640
    n_head = 8
    head_dim = 80
    latent_hidden = 32
    cos_scan = True


class LayerNorm(nn.Module):
    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, None, self.eps)


class CausalMHA(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_attn = cfg.d_attn
        self.qkv_proj = nn.Linear(cfg.N, 3 * cfg.d_attn, bias=False)
        self.out_proj = nn.Linear(cfg.d_attn, cfg.N, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        hs = self.d_attn // self.n_head
        q, k, v = self.qkv_proj(x).split(self.d_attn, dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=None,
                                           dropout_p=0.0, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, self.d_attn)
        return self.out_proj(a)


def naive_scan1(codes, M1, stride=1):
    """F_c[u,v] = sum_ab A[a,b] * M1_c[u*stride + a, v*stride + b] (float64)."""
    S, N = codes.shape
    C, m, _ = M1.shape
    n = int(round(math.sqrt(N)))
    s = (m - n) // stride + 1
    out = torch.zeros(S, C, s, s, dtype=codes.dtype)
    for t in range(S):
        A = codes[t].reshape(n, n)
        for c in range(C):
            for u in range(s):
                for v in range(s):
                    acc = codes.new_zeros(())
                    for a in range(n):
                        for b in range(n):
                            acc = acc + A[a, b] * M1[c, u * stride + a, v * stride + b]
                    out[t, c, u, v] = acc
    return out


def naive_scan2(H, M2, stride=1):
    """Y_c[p,q] = sum_ij M2_c[p*stride + i, q*stride + j] * H_c[i,j] (float64)."""
    S, C, s, _ = H.shape
    m = M2.shape[1]
    n = (m - s) // stride + 1
    out = torch.zeros(S, C, n, n, dtype=H.dtype)
    for t in range(S):
        for c in range(C):
            for p in range(n):
                for q in range(n):
                    acc = H.new_zeros(())
                    for i in range(s):
                        for j in range(s):
                            acc = acc + M2[c, p * stride + i, q * stride + j] * H[t, c, i, j]
                    out[t, c, p, q] = acc
    return out


class _Router(nn.Module):
    """Linear router that is invisible to MemoryGPT50._init_weights (keeps RNG parity)."""

    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))

    def forward(self, x):
        return F.linear(x, self.weight)


class ConvMemory50(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n, self.m, self.C = cfg.n, cfg.m, cfg.n_channel
        self.s = cfg.s
        self.st1, self.st2 = cfg.stride1, cfg.stride2
        self.rnorm = getattr(cfg, "rnorm", False)
        self.M1 = nn.Parameter(torch.empty(self.C, self.m, self.m))
        self.M2 = nn.Parameter(torch.empty(self.C, self.m, self.m))
        nn.init.normal_(self.M1, mean=0.0, std=1.0 / self.n)
        nn.init.normal_(self.M2, mean=0.0, std=1.0 / self.s)
        self.cos_scan = getattr(cfg, "cos_scan", False)
        if self.cos_scan:
            # one learnable temperature per channel per scan, init to the kernel side
            self.temp1 = nn.Parameter(torch.full((self.C,), float(self.n)))
            self.temp2 = nn.Parameter(torch.full((self.C,), float(self.s)))
        self.latent_in = nn.Conv2d(self.C, cfg.latent_hidden, 1, bias=True)
        self.latent_out = nn.Conv2d(cfg.latent_hidden, self.C, 1, bias=True)
        nn.init.normal_(self.latent_in.weight, mean=0.0, std=1.0 / math.sqrt(self.C))
        nn.init.zeros_(self.latent_in.bias)
        nn.init.zeros_(self.latent_out.weight)
        nn.init.zeros_(self.latent_out.bias)
        self.topk_frac = getattr(cfg, "topk_frac", 0.0)
        self.latent_spatial = getattr(cfg, "latent_spatial", False)
        self.featpass = getattr(cfg, "featpass", False)
        self.route = getattr(cfg, "route", False)
        self.route_k = int(getattr(cfg, "route_k", 2))
        self.route_block = getattr(cfg, "route_block", False)
        if self.route_block:
            self._init_block_route(cfg)
        if self.route:
            with torch.random.fork_rng():
                torch.manual_seed(999)
                N, s = self.n * self.n, self.s
                self.router_row = _Router(N, s)
                self.router_col = _Router(N, s)
                nn.init.normal_(self.router_row.weight, mean=0.0, std=1.0 / math.sqrt(N))
                nn.init.normal_(self.router_col.weight, mean=0.0, std=1.0 / math.sqrt(N))
        if self.latent_spatial:
            with torch.random.fork_rng():
                torch.manual_seed(999)
                hidden = cfg.latent_hidden
                self.latent_sp3 = nn.Conv2d(hidden, hidden, 3, padding=1, bias=True)
                nn.init.normal_(self.latent_sp3.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.latent_sp3.bias)

    def _unfold(self, dtype):
        n, s, C = self.n, self.s, self.C
        p1 = F.unfold(self.M1.to(dtype).unsqueeze(0), kernel_size=n,
                      stride=self.st1)
        p1 = p1.reshape(C, n * n, s * s).permute(1, 0, 2).reshape(n * n, C * s * s)
        p2 = F.unfold(self.M2.to(dtype).unsqueeze(0), kernel_size=s,
                      stride=self.st2)
        p2 = p2.reshape(C, s * s, n * n)
        return p1, p2

    def _chunk(self, codes_chunk, p1, p2):
        S = codes_chunk.shape[0]
        n, s, C = self.n, self.s, self.C
        f = (codes_chunk @ p1).reshape(S, C, s * s)
        if self.cos_scan:
            eps = 1e-6
            a_norm = codes_chunk.norm(dim=1, keepdim=True).clamp_min(eps)
            m1_sq = F.conv2d((self.M1.float() ** 2).unsqueeze(0),
                             torch.ones(C, 1, n, n, device=self.M1.device,
                                        dtype=torch.float32),
                             stride=self.st1, groups=C)
            m1_norm = m1_sq.sqrt().reshape(1, C, s * s).clamp_min(eps)
            f = f.float() / (a_norm.unsqueeze(-1) * m1_norm)
            f = f * self.temp1.reshape(1, C, 1)
        f = f.reshape(S, C, s, s)
        h0 = F.gelu(f, approximate="none")
        mask = None
        if self.topk_frac > 0:
            flat = h0.reshape(S, C, -1)
            k = max(1, int(self.topk_frac * flat.shape[-1]))
            thr = flat.topk(k, dim=-1).values[..., -1:]
            mask = (flat >= thr).to(h0.dtype).reshape(h0.shape)
            h0 = h0 * mask
        if self.latent_spatial:
            z = self.latent_out(F.gelu(self.latent_sp3(
                F.gelu(self.latent_in(h0), approximate="none")), approximate="none"))
        else:
            z = self.latent_out(F.gelu(self.latent_in(h0), approximate="none"))
        h = h0 + z
        if mask is not None:
            h = h * mask
        if self.cos_scan:
            eps = 1e-6
            y = torch.einsum("scn,cno->sco", h.reshape(S, C, s * s), p2)
            h_norm = h.float().reshape(S, C, s * s).norm(dim=2).clamp_min(eps)
            m2_sq = F.conv2d((self.M2.float() ** 2).unsqueeze(0),
                             torch.ones(C, 1, s, s, device=self.M2.device,
                                        dtype=torch.float32),
                             stride=self.st2, groups=C)
            m2_norm = m2_sq.sqrt().reshape(1, C, n * n).clamp_min(eps)
            y = y.float() / (h_norm.unsqueeze(-1) * m2_norm)
            y = y * self.temp2.reshape(1, C, 1)
        else:
            y = torch.einsum("scn,cno->sco", h.reshape(S, C, s * s), p2)
        out = y.sum(dim=1) / math.sqrt(C)
        if self.rnorm:
            out = out.float()
            rms = out.pow(2).mean(dim=-1, keepdim=True)
            out = out * torch.rsqrt(rms + 1e-8)
        if self.featpass:
            pooled = F.avg_pool2d(h.float(), kernel_size=s // 8, stride=s // 8)
            return out, pooled.reshape(S, -1)
        return out

    def _init_block_route(self, cfg):
        n, m, st1 = self.n, self.m, self.st1
        v, bs = int(cfg.block_v), int(cfg.block_stride)
        assert (v - n) % st1 == 0, (v, n, st1)
        self.block_v = v
        self.block_f = (v - n) // st1 + 1
        self.block_nb = (m - v) // bs + 1
        self.block_bs = bs
        assert self.block_nb * bs + v == m or (self.block_nb - 1) * bs + v == m, (m, v, bs)
        self.block_pos = [i * bs for i in range(self.block_nb)]
        self.block_random = bool(getattr(cfg, 'block_random', False))
        if not self.block_random:
            with torch.random.fork_rng():
                torch.manual_seed(999)
                nb = self.block_nb * self.block_nb
                self.router_block = _Router(self.n * self.n, nb)
                nn.init.normal_(self.router_block.weight, mean=0.0,
                                std=1.0 / math.sqrt(self.n * self.n))

    def _prep_blocks(self):
        n, st1, st2 = self.n, self.st1, self.st2
        v, f = self.block_v, self.block_f
        p1s, p2s = {}, {}
        for bi in range(self.block_nb):
            for bj in range(self.block_nb):
                r0, c0 = self.block_pos[bi], self.block_pos[bj]
                m1b = self.M1[:, r0:r0 + v, c0:c0 + v].unsqueeze(1)
                m2b = self.M2[:, r0:r0 + v, c0:c0 + v].unsqueeze(1)
                p1s[(bi, bj)] = F.unfold(m1b, kernel_size=n, stride=st1)
                p2 = F.unfold(m2b, kernel_size=f, stride=st2)
                p2s[(bi, bj)] = p2.detach()
        return p1s, p2s

    def _block_scan(self, codes, bi, bj, p1, p2):
        n, st1, st2, C = self.n, self.st1, self.st2, self.C
        S = codes.shape[0]
        fmap = torch.einsum('sk,ckp->scp', codes, p1)
        nA = codes.pow(2).sum(1).sqrt().clamp_min(1e-6)
        nW1 = p1.pow(2).sum(1).sqrt().clamp_min(1e-6)
        fmap = fmap.float() / (nA[:, None, None] * nW1[None]) * self.temp1.reshape(1, C, 1)
        h0 = F.gelu(fmap)
        z = self.latent_out(F.gelu(self.latent_in(h0.reshape(-1, C, 1, 1))))
        h = h0 + z.reshape(S, C, -1)
        with torch.no_grad():
            nW2 = p2.float().pow(2).sum(1).sqrt().clamp_min(1e-6)
        raw = torch.einsum('scp,cpo->sco', h, p2)
        nH = h.pow(2).sum(2).sqrt().clamp_min(1e-6)
        Y = raw.float() / (nH[:, :, None] * nW2[None]) * self.temp2.reshape(1, C, 1)
        return (Y.sum(1) / math.sqrt(C)).reshape(S, n * n)

    def _block_chunk(self, chunk, pick, g, p1s, p2s):
        S = chunk.shape[0]
        nb = self.block_nb
        out = torch.zeros(S, self.n * self.n, device=chunk.device)
        for k in range(nb * nb):
            sel = (pick == k).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            bi, bj = int(k // nb), int(k % nb)
            out = out.index_copy(0, sel, self._block_scan(chunk.index_select(0, sel),
                                                           bi, bj, p1s[(bi, bj)], p2s[(bi, bj)]))
        c = nb // 2
        sh = self._block_scan(chunk, c, c, p1s[(c, c)], p2s[(c, c)])
        if getattr(self, '_capture', False):
            self._parts = (out.detach(), sh.detach(), g.detach(), pick.detach())
        return g * out + (1.0 - g) * sh

    def _all_chunks_block(self, codes, chunk_size):
        p1s, p2s = self._prep_blocks()
        self._blk_cache = (p1s, p2s)
        outs = []
        bal = None
        for chunk in codes.split(chunk_size, dim=0):
            S = chunk.shape[0]
            nb = self.block_nb
            if self.block_random:
                g = torch.full((S, 1), 1.0 / (nb * nb), device=chunk.device)
                pick = torch.randint(0, nb * nb, (S,), device=chunk.device)
            else:
                logits = self.router_block(chunk.float())
                probs = F.softmax(logits, dim=-1)
                pick = logits.argmax(dim=-1)
                g = probs.gather(1, pick[:, None])
                cnt = torch.zeros(nb * nb, device=chunk.device)
                cnt = cnt.index_add(0, pick, torch.ones(S, device=chunk.device))
                load = cnt / S
                imp = probs.mean(0)
                b = (nb * nb) * (imp * load).sum()
                bal = b if bal is None else bal + b
            if torch.is_grad_enabled():
                out = checkpoint(self._block_chunk, chunk, pick, g, p1s, p2s,
                                 use_reentrant=False)
            else:
                out = self._block_chunk(chunk, pick, g, p1s, p2s)
            outs.append(out)
        if bal is not None:
            bal = bal / max(1, len(outs))
        return torch.cat(outs, dim=0), bal
    def _norm_m2(self):
        """Per-readout-slice M2 norm, computed once per forward and detached."""
        with torch.no_grad():
            m2 = self.M2.float() ** 2
            ones = torch.ones(self.C, 1, self.s, self.s, device=m2.device)
            out = F.conv2d(m2.unsqueeze(0), ones, stride=self.st2, groups=self.C)
        return out.sqrt().clamp_min(1e-6).squeeze(0)

    def _route(self, codes):
        S = codes.shape[0]
        k, s = self.route_k, self.s
        rl = self.router_row(codes.float())
        cl = self.router_col(codes.float())
        rlp = F.log_softmax(rl, dim=-1)
        clp = F.log_softmax(cl, dim=-1)
        rtop = rl.topk(k, dim=-1).indices
        ctop = cl.topk(k, dim=-1).indices
        ro = rlp.gather(1, rtop)
        co = clp.gather(1, ctop)
        score = ro.unsqueeze(2) + co.unsqueeze(1)
        sp = sq = s // 2
        shared_mask = (rtop.unsqueeze(2) == sp) & (ctop.unsqueeze(1) == sq)
        score = score.masked_fill(shared_mask, float('-inf'))
        sel_score, sel_idx = score.reshape(S, k * k).topk(k, dim=-1)
        ri = sel_idx // k
        ci = sel_idx % k
        p = rtop.gather(1, ri)
        q = ctop.gather(1, ci)
        gate = torch.softmax(sel_score, dim=-1)
        imp_r = F.softmax(rl, dim=-1).sum(0)
        imp_c = F.softmax(cl, dim=-1).sum(0)
        return p, q, gate, imp_r, imp_c

    def _chunk_routed(self, codes, p, q, gate, normM2):
        S = codes.shape[0]
        n, st1, st2, C = self.n, self.st1, self.st2, self.C
        V = p.shape[1]
        idx = torch.arange(n, device=codes.device)
        rows1 = p[..., None, None] * st1 + idx[None, None, :, None]
        cols1 = q[..., None, None] * st1 + idx[None, None, None, :]
        W1 = self.M1[:, rows1, cols1].permute(1, 2, 0, 3, 4)
        A = codes.reshape(S, n, n)
        dot = torch.einsum('sij,svcij->svc', A, W1)
        nA = A.pow(2).sum((1, 2)).sqrt().clamp_min(1e-6)
        nW = W1.pow(2).sum((-1, -2)).sqrt().clamp_min(1e-6)
        f = dot.float() / (nA[:, None, None] * nW + 1e-6) * self.temp1.reshape(1, 1, C)
        h0 = F.gelu(f)
        z = self.latent_out(F.gelu(self.latent_in(h0.reshape(-1, C, 1, 1))))
        h = (h0 + z.reshape(S, V, C).float()) * gate[..., None]
        rows2 = p[..., None, None] + idx[None, None, :, None] * st2
        cols2 = q[..., None, None] + idx[None, None, None, :] * st2
        D = self.M2[:, rows2, cols2].permute(1, 2, 0, 3, 4)
        rawY = torch.einsum('svc,svcab->scab', h, D)
        nH = h.pow(2).sum(1).sqrt().clamp_min(1e-6)
        Y = rawY.float() / (nH[:, :, None, None] * normM2[None] + 1e-6)
        Y = Y * self.temp2.reshape(1, C, 1, 1)
        if getattr(self, '_capture', False):
            mr = torch.cat([torch.ones(V - 1, device=codes.device),
                            torch.zeros(1, device=codes.device)])
            ms = 1.0 - mr
            Yr = torch.einsum('svc,svcab->scab', h * mr[None, :, None], D)
            Ys = torch.einsum('svc,svcab->scab', h * ms[None, :, None], D)
            den = (nH[:, :, None, None] * normM2[None] + 1e-6)
            Yr = Yr.float() / den * self.temp2.reshape(1, C, 1, 1)
            Ys = Ys.float() / den * self.temp2.reshape(1, C, 1, 1)
            self._parts = (Yr.sum(1) / math.sqrt(C), Ys.sum(1) / math.sqrt(C))
        return (Y.sum(1) / math.sqrt(C)).reshape(S, n * n)

    def _all_chunks_routed(self, codes, chunk_size, normM2):
        s = self.s
        outs = []
        row_cnt = torch.zeros(s, device=codes.device)
        col_cnt = torch.zeros(s, device=codes.device)
        imp_r = torch.zeros(s, device=codes.device)
        imp_c = torch.zeros(s, device=codes.device)
        total = 0
        for chunk in codes.split(chunk_size, dim=0):
            Sc = chunk.shape[0]
            total += Sc
            p, q, gate, ir, ic = self._route(chunk)
            imp_r = imp_r + ir
            imp_c = imp_c + ic
            row_cnt = row_cnt.index_add(0, p.reshape(-1), torch.ones(p.numel(), device=codes.device))
            col_cnt = col_cnt.index_add(0, q.reshape(-1), torch.ones(q.numel(), device=codes.device))
            sh = torch.full((Sc, 1), s // 2, device=codes.device, dtype=p.dtype)
            pg = torch.cat([p, sh], dim=1)
            qg = torch.cat([q, sh], dim=1)
            gg = torch.cat([gate, torch.ones(Sc, 1, device=codes.device, dtype=gate.dtype)], dim=1)
            if torch.is_grad_enabled():
                out = checkpoint(self._chunk_routed, chunk, pg, qg, gg, normM2,
                                  use_reentrant=False)
            else:
                out = self._chunk_routed(chunk, pg, qg, gg, normM2)
            outs.append(out)
        row_load = row_cnt / max(1, total * self.route_k)
        col_load = col_cnt / max(1, total * self.route_k)
        row_imp = imp_r / max(1, total)
        col_imp = imp_c / max(1, total)
        bal = 0.5 * (s * (row_imp * row_load).sum() + s * (col_imp * col_load).sum())
        return torch.cat(outs, dim=0), bal
    def forward(self, z, chunk_size=1, use_checkpoint=True, return_feat=False):
        B, T, N = z.shape
        assert N == self.n * self.n
        codes = z.reshape(B * T, N)
        if torch.is_autocast_enabled('cuda') and codes.dtype == torch.float32:
            codes = codes.to(torch.bfloat16)
        feat = None
        if self.route_block:
            out, bal = self._all_chunks_block(codes, chunk_size)
            self.last_balance = bal if bal is not None else torch.zeros((), device=codes.device)
            return out.reshape(B, T, N)
        if self.route:
            nm2 = self._norm_m2()
            if use_checkpoint and torch.is_grad_enabled():
                out, bal = checkpoint(self._all_chunks_routed, codes, chunk_size, nm2,
                                      use_reentrant=False)
            else:
                out, bal = self._all_chunks_routed(codes, chunk_size, nm2)
            self.last_balance = bal
            return out.reshape(B, T, N)
        if use_checkpoint and torch.is_grad_enabled():
            out = checkpoint(self._all_chunks, codes, chunk_size,
                             use_reentrant=False)
        else:
            out = self._all_chunks(codes, chunk_size)
        if return_feat:
            out, feat = out
            feat = feat.reshape(B, T, -1)
        return (out.reshape(B, T, N), feat) if return_feat else out.reshape(B, T, N)

    def _all_chunks(self, codes, chunk_size):
        p1, p2 = self._unfold(codes.dtype)
        outs = []
        feats = []
        for chunk in codes.split(chunk_size, dim=0):
            if torch.is_grad_enabled():
                r = checkpoint(self._chunk, chunk, p1, p2, use_reentrant=False)
            else:
                r = self._chunk(chunk, p1, p2)
            if self.featpass:
                outs.append(r[0])
                feats.append(r[1])
            else:
                outs.append(r)
        out = torch.cat(outs, dim=0)
        return (out, torch.cat(feats, dim=0)) if self.featpass else out


class MemoryBlock50(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_attn = LayerNorm(cfg.N)
        self.attn = CausalMHA(cfg)
        self.ln_mem = LayerNorm(cfg.N)
        self.memory = ConvMemory50(cfg)
        self.gamma = nn.Parameter(torch.tensor(0.1))
        self.recur = int(getattr(cfg, "recur", 1))

    def forward(self, x, eta_attn, eta_mem, chunk_size=1, use_checkpoint=True,
                feat_in=None, return_feat=False):
        u = x + eta_attn * self.attn(self.ln_attn(x))
        if self.recur > 1:
            z = u
            bals, stats, deltas = [], [], []
            for _ in range(self.recur):
                prev = z
                delta = self.memory(self.ln_mem(z), chunk_size=chunk_size,
                                    use_checkpoint=use_checkpoint)
                z = z + eta_mem * self.gamma * delta
                if getattr(self.memory, "route", False):
                    bals.append(self.memory.last_balance)
                with torch.no_grad():
                    a, b = z.detach(), prev.detach()
                    d = a - b
                    deltas.append(d)
                    cow = float(d.norm())
                    cd = 0.0
                    if len(deltas) >= 2:
                        cd = float(torch.nn.functional.cosine_similarity(
                            deltas[-1].reshape(1, -1), deltas[-2].reshape(1, -1), dim=1))
                    ratio = 0.0
                    if len(deltas) >= 2:
                        ratio = cow / max(1e-9, float(deltas[-2].norm()))
                    stats.append((float(cow / b.norm().clamp_min(1e-6)),
                                  float(torch.nn.functional.cosine_similarity(
                                      a.reshape(1, -1), b.reshape(1, -1), dim=1)),
                                  float(a.pow(2).mean().sqrt()),
                                  cd, ratio))
            self.last_stats = stats
            self.last_balance = torch.stack(bals).mean() if bals else None
            return z
        z = self.ln_mem(u)
        if feat_in is not None:
            z = z + feat_in
        if return_feat:
            r, feat = self.memory(z, chunk_size=chunk_size,
                                  use_checkpoint=use_checkpoint, return_feat=True)
        else:
            r = self.memory(z, chunk_size=chunk_size, use_checkpoint=use_checkpoint)
            feat = None
        x = u + eta_mem * self.gamma * r
        routed_mem = getattr(self.memory, "route", False) or getattr(self.memory, "route_block", False)
        self.last_balance = self.memory.last_balance if routed_mem else None
        return (x, feat) if return_feat else x


class MemoryGPT50(nn.Module):
    def __init__(self, cfg=None, model_seed=1337):
        super().__init__()
        cfg = cfg or Config50B()
        cfg.check()
        self.cfg = cfg
        torch.manual_seed(model_seed)
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.N)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.N)
        self.blocks = nn.ModuleList([MemoryBlock50(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.N)
        self.eta_attn = nn.Parameter(torch.tensor(1.0))
        self.eta_mem = nn.Parameter(torch.tensor(1.0))
        self.featpass = getattr(cfg, "featpass", False)
        self.route = getattr(cfg, "route", False)
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(12))
        if self.featpass:
            with torch.random.fork_rng():
                torch.manual_seed(999)
                self.w_feat = nn.Linear(cfg.n_channel * 8 * 8, cfg.N, bias=True)
                nn.init.zeros_(self.w_feat.weight)
                nn.init.zeros_(self.w_feat.bias)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, chunk_size=1, use_checkpoint=True):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)[None]
        feat = None
        for li, blk in enumerate(self.blocks):
            if self.featpass:
                fin = self.w_feat(feat) if feat is not None else None
                x, feat = blk(x, self.eta_attn, self.eta_mem, chunk_size=chunk_size,
                              use_checkpoint=use_checkpoint, feat_in=fin,
                              return_feat=True)
            else:
                x = blk(x, self.eta_attn, self.eta_mem,
                        chunk_size=chunk_size, use_checkpoint=use_checkpoint)
        if getattr(self, "route", False) or getattr(self, "route_block", False):
            self.last_balance = torch.stack([b.last_balance for b in self.blocks]).sum()
        x = self.ln_f(x)
        return x @ self.token_embedding.weight.t()


def param_report(model):
    def count(mod):
        return sum(p.numel() for p in mod.parameters())

    emb = count(model.token_embedding) + count(model.position_embedding)
    attn = sum(count(b.attn) for b in model.blocks)
    m1 = sum(b.memory.M1.numel() for b in model.blocks)
    m2 = sum(b.memory.M2.numel() for b in model.blocks)
    latent = sum(b.memory.latent_in.weight.numel() + b.memory.latent_in.bias.numel()
                 + b.memory.latent_out.weight.numel() + b.memory.latent_out.bias.numel()
                 for b in model.blocks)
    ln = sum(p.numel() for nm, p in model.named_parameters()
             if "ln_" in nm or nm.startswith("ln_f"))
    gate = (model.eta_attn.numel() + model.eta_mem.numel()
            + sum(b.gamma.numel() for b in model.blocks))
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "embedding": emb, "attention": attn, "M1": m1,
            "M2": m2, "latent": latent, "layernorm": ln, "gates": gate,
            "memory": m1 + m2 + latent}


def make_optimizer(model, lr=6e-4, wd=0.1):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    nodecay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": wd},
        {"params": nodecay, "weight_decay": 0.0},
    ], lr=lr, betas=(0.9, 0.95), eps=1e-8)
