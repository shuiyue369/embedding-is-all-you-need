"""Unit tests for view-block routed memory."""
import torch
import torch.nn.functional as F
import model50 as M

dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def cfg_of(**kw):
    return type('C', (M.ConfigBase,), dict(kw))()


SMALL = dict(n=4, N=16, n_channel=2, latent_hidden=4, cos_scan=True,
             block_size=64)


def test1_block_matches_dense_single_block():
    # one block covering the whole matrix must reproduce the dense forward
    torch.manual_seed(0)
    c_dense = cfg_of(**SMALL, m=8, stride1=1, stride2=1)
    dense = M.ConvMemory50(c_dense).to(dev)
    c_blk = cfg_of(**SMALL, m=8, stride1=1, stride2=1, route_block=True,
                   block_v=8, block_stride=8, block_random=True)
    blk = M.ConvMemory50(c_blk).to(dev)
    blk.load_state_dict(dense.state_dict(), strict=False)
    z = torch.randn(1, 3, 16, device=dev)
    with torch.no_grad():
        ref = dense(z, chunk_size=4).reshape(3, 16)
        codes = z.reshape(3, 16)
        got = blk._block_scan(codes, 0, 0)
    err = (ref - got).abs().max().item()
    print('test1 block==dense max_abs_error %.3e  [%s]' % (err, 'PASS' if err < 1e-5 else 'FAIL'))
    return err < 1e-5


def test2_rank_capacity():
    # the readout of one block must be able to span all N directions
    torch.manual_seed(1)
    c = cfg_of(**SMALL, m=8, stride1=1, stride2=1, route_block=True,
               block_v=8, block_stride=8, block_random=True)
    blk = M.ConvMemory50(c).to(dev)
    codes = torch.randn(64, 16, device=dev)
    outs = blk._block_scan(codes, 0, 0).detach()
    r = torch.linalg.matrix_rank(outs - outs.mean(0, keepdim=True))
    print('test2 block readout rank %d / %d  [%s]' % (r, 16, 'PASS' if r >= 15 else 'FAIL'))
    return r >= 15


def test3_eval_determinism_random():
    torch.manual_seed(2)
    c = cfg_of(**SMALL, m=8, stride1=1, stride2=1, route_block=True,
               block_v=8, block_stride=8, block_random=True)
    blk = M.ConvMemory50(c).to(dev).eval()
    z = torch.randn(1, 2, 16, device=dev)
    with torch.no_grad():
        a = blk(z, chunk_size=2)
        b = blk(z, chunk_size=2)
    err = (a - b).abs().max().item()
    print('test3 random-mode reproducibility err %.2e  [%s]' % (err, 'PASS' if err < 1e-8 else 'FAIL'))
    return err < 1e-8


def test4_gradients_and_balance():
    torch.manual_seed(3)
    c = cfg_of(**SMALL, m=16, stride1=1, stride2=1,
               route_block=True, block_v=8, block_stride=8)
    blk = M.ConvMemory50(c).to(dev)
    z = torch.randn(1, 5, 16, device=dev)
    out = blk(z, chunk_size=5)
    bal = blk.last_balance
    out.sum().backward()
    g = {n: float(p.grad.abs().sum()) for n, p in blk.named_parameters()
         if p.grad is not None}
    ok = g.get('M1', 0) > 0 and g.get('router_block.weight', 0) > 0
    print('test4 grads M1 %.2e M2 %.2e router %.2e | balance %.3f  [%s]'
          % (g.get('M1', 0), g.get('M2', 0), g.get('router_block.weight', 0), float(bal),
             'PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    res = [test1_block_matches_dense_single_block(), test2_rank_capacity(),
           test3_eval_determinism_random(), test4_gradients_and_balance()]
    print('ALL PASS' if all(res) else 'SOME FAILED')
