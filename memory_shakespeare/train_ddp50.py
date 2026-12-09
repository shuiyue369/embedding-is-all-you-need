# -*- coding: utf-8 -*-
"""DDP training loop for the 50M MemoryGPT (config B: strides 4/9).

Full run: 1e9 tokens, cosine lr, warmup, checkpoints, resume.
"""
import argparse
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import model50 as M


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='b', choices=['a', 'b'])
    ap.add_argument('--rnorm', action='store_true',
                    help='parameter-free RMSNorm on the 784-d memory output')
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=512)
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--total_tokens', type=float, default=1e9)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--min_lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=2000)
    ap.add_argument('--save_every', type=int, default=2000)
    ap.add_argument('--log_every', type=int, default=10)
    ap.add_argument('--out_dir', default='/root/convmem/runs50b/run1')
    ap.add_argument('--data_dir', default='/root/data/fineweb10B')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--reset_step', action='store_true',
                    help='on resume keep weights but restart the step/schedule counter')
    return ap.parse_args()


def main():
    args = get_args()
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group(backend='nccl', device_id=torch.device('cuda', local_rank))
    torch.manual_seed(1337 + rank)

    cfg = M.Config50B() if args.cfg == 'b' else M.Config50()
    cfg.block_size = max(cfg.block_size, args.block)
    cfg.rnorm = bool(args.rnorm)
    cfg_dict = {k: getattr(cfg, k) for k in dir(cfg)
                if not k.startswith('_') and not callable(getattr(cfg, k))}
    model = M.MemoryGPT50(cfg).cuda()
    raw = model
    opt = M.make_optimizer(model, lr=args.lr)
    if world > 1:
        model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)

    from data import SequentialFineweb
    ds = SequentialFineweb(args.data_dir, args.block, rank=rank, world_size=world)
    tokens_per_step = world * args.batch * args.block * args.accum
    total_steps = int(args.total_tokens // tokens_per_step)

    start_step = 0
    ckpt_path = os.path.join(args.out_dir, 'last.pt')
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        raw.load_state_dict(ck['model'])
        if 'optimizer' in ck:
            opt.load_state_dict(ck['optimizer'])
        start_step = 0 if args.reset_step else ck.get('step', 0)
        if rank == 0:
            print('resumed from step %d' % start_step, flush=True)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        import json
        with open(os.path.join(args.out_dir, 'config.json'), 'w') as fh:
            json.dump({'cfg': cfg_dict, 'batch': args.batch, 'block': args.block,
                       'chunk': args.chunk, 'accum': args.accum, 'lr': args.lr,
                       'min_lr': args.min_lr, 'warmup': args.warmup,
                       'total_tokens': args.total_tokens,
                       'tokens_per_step': tokens_per_step, 'rnorm': cfg.rnorm}, fh, indent=2)
        print('world %d | params %d | rnorm %s | tokens/step %d | total steps %d | lr %.1e -> %.1e'
              % (world, sum(p.numel() for p in raw.parameters()), cfg.rnorm,
                 tokens_per_step, total_steps, args.lr, args.min_lr), flush=True)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, total_steps - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * p))

    def next_batch():
        out = ds.sample(args.batch)
        if out is None:
            raise SystemExit('data exhausted')
        x, y = out
        return x.cuda(), y.cuda()

    model.train()
    run_loss = None
    t0 = time.time()
    tok_done = start_step * tokens_per_step
    for step in range(start_step, total_steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.zero_grad(set_to_none=True)
        for micro in range(args.accum):
            x, y = next_batch()
            ctx = model.no_sync() if (micro < args.accum - 1 and world > 1) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(x, chunk_size=args.chunk, use_checkpoint=True)
                loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
                (loss / args.accum).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss = loss.item() if run_loss is None else 0.98 * run_loss + 0.02 * loss.item()
        tok_done += tokens_per_step
        if rank == 0 and step % args.log_every == 0:
            dt = time.time() - t0
            print('step %d/%d | loss %.4f | lr %.2e | gnorm %.3f | %.0f tok/s | %.0f MB'
                  % (step, total_steps, run_loss, lr, gnorm.item(),
                     tok_done / dt if dt > 0 else 0.0,
                     torch.cuda.max_memory_allocated() / 2 ** 20), flush=True)
        if rank == 0 and step > 0 and step % args.save_every == 0:
            torch.save({'model': raw.state_dict(), 'optimizer': opt.state_dict(),
                        'step': step, 'cfg': cfg_dict},
                       os.path.join(args.out_dir, 'last.pt'))
    if rank == 0:
        torch.save({'model': raw.state_dict(), 'optimizer': opt.state_dict(),
                    'step': total_steps, 'cfg': args.cfg},
                   os.path.join(args.out_dir, 'final.pt'))
        print('done | final smoothed loss %.4f' % run_loss, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
