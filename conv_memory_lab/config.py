"""Configuration for the convolutional memory activation-code network.

All geometry is explicit. The defaults are the A0 baseline from the task
specification; ablations only override the fields listed in CONFIG_OVERRIDES.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional


@dataclass
class Config:
    # ---- data ----
    data_dir: str = "data"
    data_file: str = "tinyshakespeare.txt"
    train_frac: float = 0.90
    expected_vocab: int = 65

    # ---- fixed geometry ----
    B: int = 12                 # micro batch
    T: int = 64                 # block size
    V: int = 65                 # char vocab
    n: int = 16                 # activation-code side
    d_model: int = 256          # residual width, equals n*n
    C: int = 16                 # memory channels
    m: int = 256                # memory matrix side
    s1: int = 8                 # scan stride
    L: int = 1                  # number of blocks

    # ---- attention ----
    n_head: int = 8
    dropout: float = 0.0

    # ---- processor ----
    lcn_mode: str = "full"      # full | subtract_only | none
    processor_variant: str = "baseline"  # baseline | additive
    scan_output_activation: str = "none"  # none | gelu (B1)
    lcn_affine: bool = False          # C1: per-channel affine after LCN
    partial_cos: bool = False         # C2: /||K||^tau_norm, tau_norm learnable
    slot_gain_bias: bool = False      # C3: per-slot gain/bias before head
    score_bypass: bool = False        # C4: raw-cosine peak bypass to branch output
    nms_sharpen: bool = False         # C5: local-max NMS on response map
    branch_scale: bool = False        # C6: learnable branch scale
    down_maxpool: bool = False        # C7: maxpool downsampling instead of DW conv

    # ---- memory / output ----
    memory_type: str = "conv"   # conv | ffn
    ffn_hidden: int = 1024
    freeze_m1: bool = False
    gate_fixed_zero: bool = False
    m1_weight_decay: float = 0.0
    lr_mem_multiplier: float = 1.0  # B2: separate M1 learning rate
    tau_max_mult: float = 4.0   # tau upper bound = tau_max_mult * n

    # ---- optimisation (fixed protocol) ----
    max_steps: int = 2000
    eval_interval: int = 250
    eval_iters: int = 64
    lr: float = 6.0e-4
    min_lr: float = 6.0e-5
    betas: tuple = (0.9, 0.95)
    eps: float = 1.0e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 100

    # ---- reproducibility / diagnostics ----
    seed: int = 1337
    eval_seed: int = 9999
    diag_seed: int = 12345
    log_interval: int = 50

    # ---- runtime ----
    device: str = "cuda"
    dtype: str = "bf16"         # bf16 | fp32
    out_dir: str = "runs"
    save_checkpoint: bool = True

    # computed, included in asdict for the run metadata
    f: int = field(init=False)

    def __post_init__(self) -> None:
        assert self.n > 0 and self.m > self.n and self.s1 > 0
        assert (self.m - self.n) % self.s1 == 0, (
            f"scan geometry requires (m-n) % s1 == 0, got "
            f"({self.m}-{self.n}) % {self.s1}"
        )
        self.f = (self.m - self.n) // self.s1 + 1
        assert self.f > 0
        assert self.d_model == self.n * self.n, (
            f"d_model must equal n*n, got {self.d_model} vs {self.n * self.n}"
        )
        assert self.d_model % self.n_head == 0
        assert self.L >= 1
        assert self.memory_type in ("conv", "ffn")
        assert self.processor_variant in ("baseline", "additive")
        assert self.lcn_mode in ("full", "subtract_only", "none")
        assert self.scan_output_activation in ("none", "gelu")
        assert self.lr_mem_multiplier > 0.0
        assert 0.0 < self.train_frac < 1.0
        assert self.max_steps >= 1
        assert self.eval_interval >= 1 and self.eval_iters >= 1
        assert self.warmup_steps >= 0
        assert self.tau_max_mult > 0.0
        assert self.m1_weight_decay >= 0.0
        assert self.dtype in ("bf16", "fp32")
        if self.memory_type == "ffn":
            assert self.ffn_hidden > 0
        if self.processor_variant == "additive":
            assert self.d_model == 256
        assert len(self.betas) == 2

    @property
    def data_path(self) -> str:
        import os
        return os.path.join(self.data_dir, self.data_file)

    @property
    def param_count_expected(self) -> Optional[int]:
        if (self.memory_type == "conv" and not self.freeze_m1
                and not self.gate_fixed_zero and self.s1 == 8
                and self.lcn_mode == "full"
                and self.processor_variant == "baseline"
                and not (self.lcn_affine or self.partial_cos or self.slot_gain_bias
                         or self.score_bypass or self.nms_sharpen
                         or self.branch_scale or self.down_maxpool)
                and self.C == 16 and self.m == 256 and self.n == 16
                and self.T == 64 and self.V == 65):
            return 1_602_273
        return None


CONFIG_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "baseline": {},
    "A0": {},
    "A1": {"s1": 16},
    "A2": {"lcn_mode": "none"},
    "A3": {"processor_variant": "additive"},
    "A4": {"freeze_m1": True},
    "A5": {"gate_fixed_zero": True},
    "A6": {"memory_type": "ffn", "ffn_hidden": 1024},
    "A6b": {"memory_type": "ffn", "ffn_hidden": 2432},
    "A7": {"lcn_mode": "subtract_only"},
    "tau8n": {"tau_max_mult": 8.0},
    "B1": {"scan_output_activation": "gelu"},
    "B2": {"lr_mem_multiplier": 3.0},
    "B5b": {"C": 56, "m": 136, "s1": 8},
    "C_all": {
        "lcn_affine": True,
        "partial_cos": True,
        "slot_gain_bias": True,
        "score_bypass": True,
        "nms_sharpen": True,
        "branch_scale": True,
        "down_maxpool": True,
    },
}


def _parse_override(current: Any, raw: str) -> Any:
    if isinstance(current, bool):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"cannot parse bool override: {raw!r}")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, str):
        return raw
    return raw


def get_config(name: str, overrides: Optional[Iterable[str]] = None) -> Config:
    if name not in CONFIG_OVERRIDES:
        raise KeyError(f"unknown config {name!r}; choose from {sorted(CONFIG_OVERRIDES)}")
    cfg = Config(**CONFIG_OVERRIDES[name])
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if not hasattr(cfg, key):
            raise KeyError(f"unknown config field {key!r}")
        current = getattr(cfg, key)
        setattr(cfg, key, _parse_override(current, raw))
    cfg.__post_init__()
    return cfg


def config_to_dict(cfg: Config) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)
