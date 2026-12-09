# -*- coding: utf-8 -*-
"""Larger-T smoke for the 50M config: find the largest T that fits and time it."""
import sys
import time

import torch
import torch.nn.functional as F

import model50 as M


def run(B, T, chunk, steps=2):
    cfg = M.Config50()
    torch.manual_seed(0)
    model = M.MemoryGPT50(cfg).cuda()
    opt = M.make_optimizer(model)
    idx = torch.randint(0, cfg.vocab_size, (B, T), device='cuda')
    tgt = torch.randint(0, cfg.vocab_size, (B, T), device='cuda')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(steps):
            if i == 1:
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(idx, chunk_size=chunk, use_checkpoint=True)
            loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
        print('B=%d T=%-4d chunk=%-3d | %7.2f s/step | %8.0f tok/s | peak %.0f MB | loss %.4f'
              % (B, T, chunk, dt, B * T / dt,
                 torch.cuda.max_memory_allocated() / 2 ** 20, loss.item()))
        return True
    except torch.cuda.OutOfMemoryError:
        print('B=%d T=%-4d chunk=%-3d | OOM' % (B, T, chunk))
        return False
    finally:
        del model, opt, idx, tgt
        torch.cuda.empty_cache()


if __name__ == '__main__':
    print(torch.__version__, torch.cuda.get_device_name(0),
          'total params', sum(p.numel() for p in M.MemoryGPT50().parameters()))
    for T, c in ((64, 64), (256, 64), (512, 64), (1024, 64), (1024, 128)):
        run(1, T, c)
