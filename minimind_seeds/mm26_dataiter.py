# -*- coding: utf-8 -*-
"""确定性数据迭代器（无 % 回绕、无短批、permutation 与环境随机数解耦）"""
import numpy as np

N_DOC = 1_268_238
DOCS_PER_STEP = 256
STEPS_PER_EPOCH = N_DOC // DOCS_PER_STEP          # 4,954
STEPS_PER_STAGE = STEPS_PER_EPOCH * 2             # 9,908
SLOT_TOKENS_PER_STEP = DOCS_PER_STEP * 340        # 87,040


def epoch_permutation(training_seed: int, stage_id: int, epoch: int, n_doc=N_DOC):
    """由 (seed, stage, epoch) 唯一决定；用 SeedSequence 保证与模型消耗的随机数无关。"""
    ss = np.random.SeedSequence([int(training_seed), int(stage_id), int(epoch)])
    rng = np.random.default_rng(ss)
    perm = rng.permutation(n_doc)
    assert perm.shape == (n_doc,)
    return perm


def step_docs(training_seed: int, stage_id: int, local_step: int,
              n_doc=N_DOC) -> np.ndarray:
    """返回该优化步精确的 256 篇文档 id（顺序确定）。"""
    assert 0 <= local_step < STEPS_PER_STAGE, local_step
    epoch = local_step // STEPS_PER_EPOCH
    step_in_epoch = local_step % STEPS_PER_EPOCH
    perm = epoch_permutation(training_seed, stage_id, epoch, n_doc)
    lo = step_in_epoch * DOCS_PER_STEP
    hi = lo + DOCS_PER_STEP
    assert hi <= n_doc, (lo, hi, n_doc)
    out = perm[lo:hi]
    assert out.shape[0] == DOCS_PER_STEP and len(np.unique(out)) == DOCS_PER_STEP
    return out


def micro_batches(docs, micro):
    """按 accum/micro 切分，保持文档顺序不变。"""
    n = len(docs)
    assert n % micro == 0
    return [docs[i:i + micro] for i in range(0, n, micro)]


def local_lr(local_step: int, peak_lr: float, steps=STEPS_PER_STAGE):
    """余弦 1.0 → 0.1，无 warmup；第一阶段与第二阶段都从 local_step=0 起。"""
    return peak_lr * (0.1 + 0.45 * (1 + np.cos(np.pi * min(1.0, local_step / steps))))


def token_account(local_step_end: int, stage_base_tokens: int = 0):
    """返回 (stage_slot, chain_slot)。"""
    stage_slot = local_step_end * SLOT_TOKENS_PER_STEP
    return stage_slot, stage_base_tokens + stage_slot
