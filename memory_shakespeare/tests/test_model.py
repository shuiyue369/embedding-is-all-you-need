# -*- coding: utf-8 -*-
"""Automated tests for the parameter-matched BaselineGPT / MemoryGPT study."""

import os
import tempfile

import pytest
import torch
from torch.nn import functional as F

from data import CharTokenizer, make_batch
from model import (
    BASELINE_PARAMS,
    EXPECTED_PARAMS,
    MEMORY_PARAMS,
    BaselineConfig,
    BaselineGPT,
    MemoryBlock,
    MemoryConfig,
    MemoryGPT,
    baseline_param_breakdown,
    build_model,
    count_params,
    memory_param_breakdown,
)

SMALL = dict(n=4, m=16, stride=2, n_layer=2, n_head=2, block_size=16)


@pytest.fixture(scope="module")
def baseline_model():
    model, _ = build_model("baseline", model_seed=0)
    model.eval()
    return model


@pytest.fixture(scope="module")
def memory_model():
    model, _ = build_model("memory", model_seed=0)
    model.eval()
    return model


def test_param_counts_default():
    baseline = BaselineGPT(BaselineConfig())
    memory = MemoryGPT(MemoryConfig())
    assert count_params(baseline) == BASELINE_PARAMS == EXPECTED_PARAMS["baseline"]
    assert count_params(memory) == MEMORY_PARAMS == EXPECTED_PARAMS["memory"]
    assert count_params(baseline) - count_params(memory) == 3234
    assert baseline_param_breakdown(baseline) == {
        "embed": 8320 + 8192, "attn": 4 * 65536, "mlp": 4 * 131072, "ln": 4 * 256 + 128
    }
    assert memory_param_breakdown(memory) == {
        "embed": 8256,
        "attn": 229376,
        "memory": 14 * (196 * 196 + 41 * 41),
        "ln": 1856,
        "gamma": 14,
        "gates": 2,
    }


def test_parameter_gap_below_half_percent():
    gap = abs(BASELINE_PARAMS - MEMORY_PARAMS)
    assert gap / BASELINE_PARAMS < 0.005


def test_conv_geometry_default():
    cfg = MemoryConfig()
    assert cfg.d_model == 64
    assert cfg.s == 48 and cfg.r == 41
    assert cfg.s - cfg.r + 1 == 8
    block = MemoryBlock(cfg)
    assert tuple(block.M1.shape) == (1, 1, 196, 196)
    assert tuple(block.M2.shape) == (1, 1, 41, 41)


def test_conv_shapes_default():
    cfg = MemoryConfig()
    block = MemoryBlock(cfg)
    z = torch.randn(1, 2, 64)          # B=1, T=2
    with torch.no_grad():
        out, feature_map, hidden = block.memory_forward(z)
    assert tuple(feature_map.shape) == (2, 1, 48, 48)
    assert tuple(hidden.shape) == (2, 1, 48, 48)
    assert tuple(out.shape) == (1, 2, 64)


def test_conv_shapes_small():
    cfg = MemoryConfig(**SMALL)
    assert cfg.s == 7 and cfg.r == 4
    block = MemoryBlock(cfg)
    z = torch.randn(1, 3, 16)
    with torch.no_grad():
        out, feature_map, _ = block.memory_forward(z)
    assert tuple(feature_map.shape) == (3, 1, 7, 7)
    assert tuple(out.shape) == (1, 3, 16)


def test_memory_scan_matches_literal_conv2d():
    """The im2col fast path must equal the per-token F.conv2d definition."""
    torch.manual_seed(0)
    block = MemoryBlock(MemoryConfig(**SMALL))
    z = torch.randn(1, 2, 16)
    with torch.no_grad():
        fast, feat_fast, _ = block.memory_forward(z)
        slow = block.memory_forward_reference(z)
        code = z[0, 0].reshape(1, 1, 4, 4)
        ref_feat = F.conv2d(block.M1, code, stride=2)
    torch.testing.assert_close(fast, slow, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(feat_fast[0], ref_feat[0], atol=1e-6, rtol=1e-6)


def test_full_model_shapes():
    memory, _ = build_model("memory", model_seed=0)
    baseline, _ = build_model("baseline", model_seed=0)
    ids = torch.randint(0, 65, (2, 8))
    with torch.no_grad():
        assert tuple(memory(ids).shape) == (2, 8, 65)
        assert tuple(baseline(ids).shape) == (2, 8, 65)


def test_gradients_small_memory():
    model = MemoryGPT(MemoryConfig(**SMALL))
    model.train()
    ids = torch.randint(0, 65, (1, 8))
    logits = model(ids)
    loss = F.cross_entropy(logits.float().reshape(-1, 65), torch.randint(0, 65, (8,)))
    loss.backward()

    for index, block in enumerate(model.blocks):
        for name, param in (("M1", block.M1), ("M2", block.M2), ("gamma", block.gamma)):
            grad = param.grad
            assert grad is not None, "missing grad for block %d %s" % (index, name)
            assert torch.isfinite(grad).all(), "non-finite grad for block %d %s" % (index, name)
            assert grad.abs().sum().item() > 0, "all-zero grad for block %d %s" % (index, name)
    for name in ("eta_attn", "eta_mem"):
        grad = getattr(model, name).grad
        assert grad is not None and torch.isfinite(grad).all(), "bad grad for %s" % name


def test_causality_baseline(baseline_model):
    torch.manual_seed(0)
    ids = torch.randint(0, 65, (1, 64))
    ids2 = ids.clone()
    ids2[0, 31] = (int(ids2[0, 31]) + 1) % 65
    with torch.no_grad():
        a = baseline_model(ids)
        b = baseline_model(ids2)
    torch.testing.assert_close(a[:, :31], b[:, :31], atol=1e-5, rtol=1e-5)


def test_causality_memory(memory_model):
    torch.manual_seed(0)
    ids = torch.randint(0, 65, (1, 64))
    ids2 = ids.clone()
    ids2[0, 31] = (int(ids2[0, 31]) + 1) % 65
    with torch.no_grad():
        a = memory_model(ids)
        b = memory_model(ids2)
    torch.testing.assert_close(a[:, :31], b[:, :31], atol=1e-5, rtol=1e-5)


def test_forward_is_finite(baseline_model, memory_model):
    ids = torch.randint(0, 65, (1, 64))
    targets = torch.randint(0, 65, (1, 64))
    for model in (baseline_model, memory_model):
        with torch.no_grad():
            logits = model(ids)
            loss = F.cross_entropy(logits.float().reshape(-1, 65), targets.reshape(-1))
        assert tuple(logits.shape) == (1, 64, 65)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(loss)


def test_data_targets_are_shifted_by_one():
    data = torch.arange(300, dtype=torch.int64)
    starts = torch.tensor([0, 17, 100, 235])
    x, y = make_batch(data, starts, 64)
    assert tuple(x.shape) == (4, 64) and tuple(y.shape) == (4, 64)
    assert torch.equal(y[:, :-1], x[:, 1:])
    for row, start in enumerate(starts.tolist()):
        assert torch.equal(x[row], data[start:start + 64])
        assert int(y[row, -1]) == int(data[start + 64])


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello world")) == "hello world"
    clone = CharTokenizer.from_json(tok.to_json())
    assert clone.chars == tok.chars


def test_checkpoint_roundtrip():
    """Uses the real train.save_checkpoint -> generate.load_model path."""
    from generate import load_model
    from train import save_checkpoint

    torch.manual_seed(0)
    cfg = MemoryConfig(**SMALL)
    model = MemoryGPT(cfg, use_checkpoint=False)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokenizer = CharTokenizer(list("abcdefghij"))
    ids = torch.randint(0, 10, (1, 8))
    with torch.no_grad():
        before = model(ids)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "best.pt")
        save_checkpoint(path, model, optimizer, "memory", cfg, {"tag": "unit-test"},
                        7, 1.25, tokenizer)
        restored, model_type, restored_tok, ckpt = load_model(path, "cpu")

    assert model_type == "memory"
    assert ckpt["step"] == 7
    assert ckpt["best_val_loss"] == 1.25
    assert ckpt["train_config"] == {"tag": "unit-test"}
    assert restored_tok.decode([0, 1, 2]) == "abc"
    assert restored_tok.chars == tokenizer.chars
    assert count_params(restored) == count_params(model)
    restored.eval()
    with torch.no_grad():
        after = restored(ids)
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-6)

def test_multichannel_and_latent_mlp():
    cfg = MemoryConfig(n=4, m=16, stride=2, n_layer=2, n_head=2,
                       n_channel=3, latent_mult=4)
    block = MemoryBlock(cfg)
    z = torch.randn(1, 3, 16)
    out, feat, hidden = block.memory_forward(z)
    assert tuple(out.shape) == (1, 3, 16)
    assert tuple(feat.shape) == (3, 3, 7, 7)      # [B*T, C, s, s]
    assert tuple(hidden.shape) == (3, 3, 7, 7)


def test_latent_mlp_is_identity_at_init():
    cfg = MemoryConfig(n=4, m=16, stride=2, n_layer=2, n_head=2, latent_mult=4)
    block = MemoryBlock(cfg)
    z = torch.randn(1, 2, 16)
    out, feat, hidden = block.memory_forward(z)
    with torch.no_grad():
        assert torch.allclose(hidden, F.gelu(feat, approximate="none"), atol=1e-6)
    loss = out.square().mean()
    loss.backward()
    assert block.latent_1.weight.grad is not None
    assert block.latent_2.weight.grad is not None
    assert torch.isfinite(block.latent_1.weight.grad).all()
