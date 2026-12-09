# -*- coding: utf-8 -*-
"""Correctness tests for MemoryGPT (both geometries)."""
import math

import torch
import torch.nn.functional as F

import model50 as M


class SmallCfg:
    vocab_size = 65
    block_size = 32
    n_layer = 2
    n = 3
    N = 9
    n_channel = 2
    m = 7
    stride1 = 2
    stride2 = 2
    d_attn = 8
    n_head = 2
    head_dim = 4
    latent_hidden = 4
    dropout = 0.0

    @property
    def s(self):
        return (self.m - self.n) // self.stride1 + 1

    @property
    def qkv_dim(self):
        return 3 * self.d_attn

    def check(self):
        assert self.s == 3
        assert (self.m - self.s) // self.stride2 + 1 == self.n


def test_scan1_naive_vs_vectorized():
    cfg = SmallCfg()
    torch.manual_seed(0)
    codes = torch.randn(2, cfg.N, dtype=torch.float64)
    M1 = torch.randn(cfg.n_channel, cfg.m, cfg.m, dtype=torch.float64)
    p1 = F.unfold(M1.unsqueeze(0), kernel_size=cfg.n, stride=cfg.stride1)
    p1 = p1.reshape(cfg.n_channel, cfg.n * cfg.n, cfg.s * cfg.s)
    vec = torch.einsum("sn,cno->sco", codes, p1).reshape(2, cfg.n_channel, cfg.s, cfg.s)
    ref = M.naive_scan1(codes, M1, cfg.stride1)
    torch.testing.assert_close(vec, ref, rtol=1e-9, atol=1e-9)
    print('scan1 (stride %d) naive == vectorized  max diff %.3e'
          % (cfg.stride1, (vec - ref).abs().max().item()))


def test_scan2_naive_vs_vectorized():
    cfg = SmallCfg()
    torch.manual_seed(1)
    H = torch.randn(2, cfg.n_channel, cfg.s, cfg.s, dtype=torch.float64)
    M2 = torch.randn(cfg.n_channel, cfg.m, cfg.m, dtype=torch.float64)
    p2 = F.unfold(M2.unsqueeze(0), kernel_size=cfg.s, stride=cfg.stride2)
    p2 = p2.reshape(cfg.n_channel, cfg.s * cfg.s, cfg.n * cfg.n)
    vec = torch.einsum("scn,cno->sco", H.reshape(2, cfg.n_channel, -1), p2)
    vec = vec.reshape(2, cfg.n_channel, cfg.n, cfg.n)
    ref = M.naive_scan2(H, M2, cfg.stride2)
    torch.testing.assert_close(vec, ref, rtol=1e-9, atol=1e-9)
    print('scan2 (stride %d) naive == vectorized  max diff %.3e'
          % (cfg.stride2, (vec - ref).abs().max().item()))


def test_full_memory_matches_naive_pipeline():
    cfg = SmallCfg()
    mem = M.ConvMemory50(cfg).double()
    torch.manual_seed(2)
    with torch.no_grad():
        mem.M1.normal_(0, 1.0 / cfg.n)
        mem.M2.normal_(0, 1.0 / cfg.s)
        mem.latent_in.weight.normal_(0, 0.5)
        mem.latent_in.bias.normal_(0, 0.5)
        mem.latent_out.weight.uniform_(-0.1, 0.1)
        mem.latent_out.bias.uniform_(-0.1, 0.1)
    codes = torch.randn(2, cfg.N, dtype=torch.float64)
    z = codes.reshape(1, 2, cfg.N)
    vec = mem(z, chunk_size=1, use_checkpoint=False).reshape(2, cfg.N)
    f = M.naive_scan1(codes, mem.M1.detach(), cfg.stride1)
    h0 = F.gelu(f)
    zz = torch.einsum("scuv,pc->spuv", h0, mem.latent_in.weight[:, :, 0, 0])
    zz = zz + mem.latent_in.bias[None, :, None, None]
    zz = F.gelu(zz)
    delta = torch.einsum("spuv,cp->scuv", zz, mem.latent_out.weight[:, :, 0, 0])
    delta = delta + mem.latent_out.bias[None, :, None, None]
    h = h0 + delta
    y = M.naive_scan2(h, mem.M2.detach(), cfg.stride2)
    ref = (y.sum(dim=1) / math.sqrt(cfg.n_channel)).reshape(2, cfg.N)
    torch.testing.assert_close(vec, ref, rtol=1e-9, atol=1e-9)
    print('full memory == naive pipeline  max diff %.3e' % (vec - ref).abs().max().item())


def test_latent_shapes_and_zero_init():
    for cfg in (M.Config50(), M.Config50B()):
        mem = M.ConvMemory50(cfg)
        assert tuple(mem.latent_in.weight.shape) == (cfg.latent_hidden, cfg.n_channel, 1, 1)
        assert tuple(mem.latent_out.weight.shape) == (cfg.n_channel, cfg.latent_hidden, 1, 1)
        assert mem.latent_out.weight.abs().sum().item() == 0.0
        assert mem.latent_out.bias.abs().sum().item() == 0.0
        h0 = torch.randn(2, cfg.n_channel, 5, 5)
        z = mem.latent_out(F.gelu(mem.latent_in(h0), approximate="none"))
        torch.testing.assert_close(h0 + z, h0, rtol=0, atol=0)
    print('latent shapes ok for both configs; zero-init gives H == H0 exactly')


def test_coverage():
    for cfg in (SmallCfg(), M.Config50(), M.Config50B()):
        for kernel, stride, m in ((cfg.n, cfg.stride1, cfg.m), (cfg.s, cfg.stride2, cfg.m)):
            k_n = (m - kernel) // stride + 1
            cov = torch.zeros(m, m)
            for u in range(k_n):
                for v in range(k_n):
                    cov[u * stride:u * stride + kernel, v * stride:v * stride + kernel] += 1
            assert (cov > 0).all(), 'uncovered pixels'
            assert (k_n - 1) * stride + kernel == m, 'last window misses the border'
        print('  coverage ok: n=%d m=%d s=%d strides=(%d,%d)'
              % (cfg.n, cfg.m, cfg.s, cfg.stride1, cfg.stride2))
    print('coverage 100%% for both scans in every config')


def test_gradients():
    cfg = SmallCfg()
    model = M.MemoryGPT50(cfg).double()
    idx = torch.randint(0, cfg.vocab_size, (1, 4))
    out = model(idx, chunk_size=1, use_checkpoint=True)
    loss = out.square().mean()
    loss.backward()
    for b in model.blocks:
        assert b.memory.M1.grad is not None and b.memory.M2.grad is not None
        assert torch.isfinite(b.memory.M1.grad).all()
        assert torch.isfinite(b.memory.M2.grad).all()
        assert b.memory.M2.grad.abs().sum().item() > 0
        assert b.gamma.grad is not None
    assert torch.isfinite(model.eta_attn.grad).all()
    assert torch.isfinite(model.eta_mem.grad).all()
    print('gradients finite; M2 grad norm %.3e; eta_mem grad %.3e'
          % (model.blocks[0].memory.M2.grad.norm().item(), model.eta_mem.grad.item()))


def test_causality():
    cfg = SmallCfg()
    model = M.MemoryGPT50(cfg, model_seed=7).double().eval()
    torch.manual_seed(3)
    idx = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.no_grad():
        base = model(idx, chunk_size=2, use_checkpoint=False)
    k = 7
    idx2 = idx.clone()
    idx2[0, k + 1:] = torch.randint(0, cfg.vocab_size, (idx.shape[1] - k - 1,))
    with torch.no_grad():
        other = model(idx2, chunk_size=1, use_checkpoint=False)
    diff = (base[0, :k + 1] - other[0, :k + 1]).abs().max().item()
    assert diff < 1e-10, diff
    print('causality ok: prefix logits unchanged (max diff %.3e)' % diff)


def test_params():
    expect = {
        'Config50': (49988846, {'embedding': 27127649, 'attention': 11375616,
                                'M1': 5738904, 'M2': 5738904, 'latent': 888,
                                'layernorm': 6877, 'gates': 8}),
        'Config50B': (50023326, {'embedding': 40204304, 'attention': 5017600,
                                 'M1': 2396544, 'M2': 2396544, 'latent': 1272,
                                 'layernorm': 7056, 'gates': 6}),
    }
    for name, cfg in (('Config50', M.Config50()), ('Config50B', M.Config50B())):
        rep = M.param_report(M.MemoryGPT50(cfg))
        total, parts = expect[name]
        assert rep['total'] == total, (name, rep['total'])
        for k, v in parts.items():
            assert rep[k] == v, (name, k, rep[k], v)
        mem, attn = rep['memory'], rep['attention']
        print('%-9s total %d | memory/(mem+attn) %.4f%%'
              % (name, rep['total'], 100.0 * mem / (mem + attn)))


if __name__ == '__main__':
    for fn in (test_scan1_naive_vs_vectorized, test_scan2_naive_vs_vectorized,
               test_full_memory_matches_naive_pipeline, test_latent_shapes_and_zero_init,
               test_coverage, test_gradients, test_causality, test_params):
        fn()
        print('  [ok]', fn.__name__)
    print('ALL TESTS PASSED')
