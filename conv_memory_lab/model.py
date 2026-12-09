"""Convolutional memory activation-code LM (minimal, no M2).

Data flow (L=1):
    ids -> token_emb + pos_emb
        -> [causal MHA + residual]
        -> LN -> [16x16 code] -> cosine scan over M1 -> processor
        -> PixelShuffle -> 16x16 code -> gate * w_out -> residual
        -> LN -> tied embedding logits
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from processor import ResponseProcessor
from scan import CosineScan


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # is_causal=True applies the mask before softmax inside SDPA.
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, N)
        return self.out_proj(y)


class MemoryBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.scan = CosineScan(
            cfg.C,
            cfg.m,
            cfg.n,
            cfg.s1,
            tau_max_mult=cfg.tau_max_mult,
            output_activation=cfg.scan_output_activation,
            partial_cos=cfg.partial_cos,
        )
        self.processor = ResponseProcessor(
            c_in=cfg.C,
            n=cfg.n,
            f=cfg.f,
            lcn_mode=cfg.lcn_mode,
            variant=cfg.processor_variant,
            lcn_affine=cfg.lcn_affine,
            slot_gain_bias=cfg.slot_gain_bias,
            nms_sharpen=cfg.nms_sharpen,
            down_maxpool=cfg.down_maxpool,
        )
        self.w_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(0.1))
        if cfg.score_bypass:
            self.score_mlp = nn.Sequential(
                nn.Linear(cfg.C * 3, 64, bias=False),
                nn.GELU(),
                nn.Linear(64, cfg.d_model, bias=False),
            )
        if cfg.branch_scale:
            self.s_mem = nn.Parameter(torch.tensor(1.0))
        self._perm_cache = {}
        if cfg.freeze_m1:
            self.scan.m1.requires_grad_(False)
        if cfg.gate_fixed_zero:
            with torch.no_grad():
                self.gate.zero_()
            self.gate.requires_grad_(False)

    def _fixed_perm(self, size: int, device: torch.device) -> torch.Tensor:
        key = (int(size), str(device))
        if key not in self._perm_cache:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(0)
            self._perm_cache[key] = torch.randperm(size, generator=gen).to(device)
        return self._perm_cache[key]

    def forward(
        self,
        u: torch.Tensor,
        z: torch.Tensor,
        return_diag: bool = False,
        tau_scale: float = 1.0,
        intervention: Optional[str] = None,
        gate_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, N = u.shape
        assert N == self.cfg.d_model
        if intervention not in (None, "a_perm", "r_perm", "r_mean"):
            raise ValueError(f"unknown intervention {intervention!r}")
        a = z.reshape(B * T, self.cfg.n, self.cfg.n)
        if intervention == "a_perm":
            perm = self._fixed_perm(self.cfg.n * self.cfg.n, a.device)
            a = a.flatten(1)[:, perm].reshape(B * T, self.cfg.n, self.cfg.n)
        need_cos = return_diag or self.cfg.score_bypass
        r, aux = self.scan(a, return_aux=need_cos, tau_scale=tau_scale)
        if intervention == "r_perm":
            perm = self._fixed_perm(self.cfg.f * self.cfg.f, r.device)
            r = r.flatten(2)[:, :, perm].reshape(
                B * T, self.cfg.C, self.cfg.f, self.cfg.f
            )
        elif intervention == "r_mean":
            r = r.mean(dim=(-1, -2), keepdim=True).expand_as(r)
        y = self.processor(r)  # [BT,1,n,n]
        y = y.squeeze(1).reshape(B * T, N)
        if self.cfg.score_bypass:
            assert aux is not None
            raw = aux["cos"].float()
            peak1 = raw.amax(dim=(2, 3))
            k = min(8, self.cfg.f * self.cfg.f)
            topk = raw.flatten(2).topk(k, dim=-1).values.mean(dim=-1)
            probs = torch.softmax(raw.flatten(2) * 16.0, dim=-1)
            ent = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
            peaks = torch.stack([peak1, topk, ent], dim=-1).to(y.dtype)
            y = y + self.score_mlp(peaks.flatten(1))
        if self.cfg.branch_scale:
            y = y * self.s_mem.clamp(0.1, 10.0)
        y = y.reshape(B, T, N)
        x = u + (self.gate * float(gate_scale)) * self.w_out(y)
        diag = None
        if return_diag:
            assert aux is not None
            diag = {"cos": aux["cos"], "r": r, "a": a, "y": y}
        return x, diag


class FFNBlock(nn.Module):
    """A6 control: replace the whole memory sublayer with a two-layer FFN."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.fc2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(
        self,
        z: torch.Tensor,
        return_diag: bool = False,
        tau_scale: float = 1.0,
        intervention: Optional[str] = None,
        gate_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, None]:
        del return_diag, tau_scale, intervention, gate_scale
        h = F.gelu(self.fc1(z))
        return self.fc2(h), None


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln_attn = nn.LayerNorm(cfg.d_model, elementwise_affine=True, bias=False)
        self.attn = CausalSelfAttention(cfg)
        self.ln_mem = nn.LayerNorm(cfg.d_model, elementwise_affine=True, bias=False)
        self.memory_type = cfg.memory_type
        if cfg.memory_type == "conv":
            self.memory = MemoryBlock(cfg)
        elif cfg.memory_type == "ffn":
            self.memory = FFNBlock(cfg)
        else:
            raise ValueError(cfg.memory_type)

    def forward(
        self,
        x: torch.Tensor,
        return_diag: bool = False,
        tau_scale: float = 1.0,
        intervention: Optional[str] = None,
        gate_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        u = x + self.attn(self.ln_attn(x))
        z = self.ln_mem(u)
        if self.memory_type == "conv":
            assert isinstance(self.memory, MemoryBlock)
            return self.memory(
                u,
                z,
                return_diag=return_diag,
                tau_scale=tau_scale,
                intervention=intervention,
                gate_scale=gate_scale,
            )
        assert isinstance(self.memory, FFNBlock)
        delta, diag = self.memory(
            z,
            return_diag=return_diag,
            tau_scale=tau_scale,
            intervention=intervention,
            gate_scale=gate_scale,
        )
        return u + delta, diag


class ConvMemoryLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.V, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.T, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.L)])
        self.ln_final = nn.LayerNorm(cfg.d_model, elementwise_affine=True, bias=False)

        self.apply(self._init_weights)
        # w_out must be exactly 0.1*I, not random.
        for block in self.blocks:
            if isinstance(block.memory, MemoryBlock):
                with torch.no_grad():
                    block.memory.w_out.weight.copy_(
                        0.1 * torch.eye(
                            cfg.d_model, device=block.memory.w_out.weight.device
                        )
                    )
                    if not cfg.gate_fixed_zero:
                        block.memory.gate.fill_(0.1)
                    else:
                        block.memory.gate.zero_()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.GroupNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_diag: bool = False,
        tau_scale: float = 1.0,
        intervention: Optional[str] = None,
        gate_scale: float = 1.0,
    ):
        B, T = ids.shape
        assert T <= self.cfg.T, (T, self.cfg.T)
        assert ids.max().item() < self.cfg.V and ids.min().item() >= 0
        pos = torch.arange(T, device=ids.device, dtype=torch.long)
        x = self.token_emb(ids) + self.pos_emb(pos).unsqueeze(0)
        diags: List[Optional[Dict[str, torch.Tensor]]] = []
        for block in self.blocks:
            x, diag = block(
                x,
                return_diag=return_diag,
                tau_scale=tau_scale,
                intervention=intervention,
                gate_scale=gate_scale,
            )
            diags.append(diag)
        x = self.ln_final(x)
        logits = x @ self.token_emb.weight.T
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.cfg.V), targets.reshape(-1))
        if return_diag:
            return logits, loss, diags
        return logits, loss

    # ---------------- introspection ----------------
    @staticmethod
    def _count(module: nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    def parameter_table(self) -> List[Tuple[str, int]]:
        rows: List[Tuple[str, int]] = [
            ("token_emb", self._count(self.token_emb)),
            ("pos_emb", self._count(self.pos_emb)),
        ]
        for i, block in enumerate(self.blocks):
            prefix = f"block{i}."
            rows.append((prefix + "ln_attn", self._count(block.ln_attn)))
            rows.append((prefix + "attn", self._count(block.attn)))
            rows.append((prefix + "ln_mem", self._count(block.ln_mem)))
            if isinstance(block.memory, MemoryBlock):
                mem = block.memory
                rows.append((prefix + "M1", mem.scan.m1.numel()))
                rows.append((prefix + "tau", mem.scan.theta.numel()))
                rows.append((prefix + "processor.stem", self._count(mem.processor.stem)))
                rows.append((prefix + "processor.stage_a", self._count(mem.processor.stage_a)))
                rows.append((prefix + "processor.down1", self._count(mem.processor.down1)))
                rows.append((prefix + "processor.stage_b", self._count(mem.processor.stage_b)))
                rows.append((prefix + "processor.down2", self._count(mem.processor.down2)))
                rows.append((prefix + "processor.stage_c", self._count(mem.processor.stage_c)))
                rows.append((prefix + "processor.down3", self._count(mem.processor.down3)))
                rows.append((prefix + "processor.stage_d", self._count(mem.processor.stage_d)))
                rows.append((prefix + "processor.head", self._count(mem.processor.head_pw)))
                if hasattr(mem.scan, "tau_norm"):
                    rows.append((prefix + "scan.tau_norm", mem.scan.tau_norm.numel()))
                if hasattr(mem.processor, "lcn_gamma"):
                    rows.append((prefix + "lcn_affine",
                                 mem.processor.lcn_gamma.numel() + mem.processor.lcn_beta.numel()))
                if hasattr(mem.processor, "slot_gain"):
                    rows.append((prefix + "slot_gain_bias",
                                 mem.processor.slot_gain.numel() + mem.processor.slot_bias.numel()))
                if hasattr(mem, "score_mlp"):
                    rows.append((prefix + "score_bypass", self._count(mem.score_mlp)))
                if hasattr(mem, "s_mem"):
                    rows.append((prefix + "branch_scale", mem.s_mem.numel()))
                rows.append((prefix + "w_out", self._count(mem.w_out)))
                rows.append((prefix + "gate", mem.gate.numel()))
            else:
                assert isinstance(block.memory, FFNBlock)
                rows.append((prefix + "ffn.fc1", self._count(block.memory.fc1)))
                rows.append((prefix + "ffn.fc2", self._count(block.memory.fc2)))
        rows.append(("ln_final", self._count(self.ln_final)))
        return rows

    def total_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )

    def m1(self) -> Optional[nn.Parameter]:
        for block in self.blocks:
            if isinstance(block.memory, MemoryBlock):
                return block.memory.scan.m1
        return None

    def gate(self) -> Optional[nn.Parameter]:
        for block in self.blocks:
            if isinstance(block.memory, MemoryBlock):
                return block.memory.gate
        return None

    def scan_module(self) -> Optional[CosineScan]:
        for block in self.blocks:
            if isinstance(block.memory, MemoryBlock):
                return block.memory.scan
        return None
