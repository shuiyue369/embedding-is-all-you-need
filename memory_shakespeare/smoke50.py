# -*- coding: utf-8 -*-
"""GPU smoke test for the full 50M config (forward / backward / step / ckpt)."""
import sys
import time

import torch
import torch.nn.functional as F

import model50 as M


def mb(x):
    return x / 2 ** 20


def run(B, T, chunk, checkpointing=True, steps=1):
    cfg = M.Config50()
    cfg.block_size = max(cfg.block_size, T)
    torch.manual_seed(0)
    model = M.MemoryGPT50(cfg).cuda()
    opt = M.make_optimizer(model)
    idx = torch.randint(0, cfg.vocab_size, (B, T), device='cuda')
    tgt = torch.randint(0, cfg.vocab_size, (B, T), device='cuda')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(idx, chunk_size=chunk, use_checkpoint=checkpointing)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    peak_a = mb(torch.cuda.max_memory_allocated())
    peak_r = mb(torch.cuda.max_memory_reserved())
    finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters()
                 if p.grad is not None)
    print('B=%d T=%d chunk=%d ckpt=%s | logits %s | loss %.4f | gnorm %.3f | %.3f s/step'
          % (B, T, chunk, checkpointing, tuple(logits.shape), loss.item(),
             gnorm.item(), dt))
    print('   peak allocated %.0f MB | peak reserved %.0f MB | grads finite %s'
          % (peak_a, peak_r, finite))
    return model, loss.item()


if __name__ == '__main__':
    print(torch.__version__, torch.cuda.get_device_name(0))
    print('total params', sum(p.numel() for p in M.MemoryGPT50().parameters()))
    model, loss0 = run(1, 8, 1)
    # checkpoint round trip
    torch.save({'model': model.state_dict()}, '/tmp/ck50.pt')
    ck = torch.load('/tmp/ck50.pt', map_location='cuda', weights_only=False)
    model2 = M.MemoryGPT50().cuda()
    model2.load_state_dict(ck['model'])
    same = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                  model2.state_dict().values()))
    print('checkpoint save/load identical:', same)
    del model, model2, ck
    torch.cuda.empty_cache()
    run(1, 64, 1)
    torch.cuda.empty_cache()
    run(1, 64, 4)
