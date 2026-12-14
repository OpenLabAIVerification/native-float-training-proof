"""Model shapes and K1 arm configurations from the declared recipe.

Author: Deepak Buddha
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class ModelConfig:
    """Dense Llama 3.2-convention transformer shape."""

    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    ctx_len: int
    batch_size: int
    tie_word_embeddings: bool = True
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500_000.0
    use_llama3_rope_scaling: bool = True
    rope_factor: float = 32.0
    rope_low_freq_factor: float = 1.0
    rope_high_freq_factor: float = 4.0
    rope_original_max_position_embeddings: int = 8192
    note: str = ""

    def __post_init__(self) -> None:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads * self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by "
                f"n_kv_heads ({self.n_kv_heads})"
            )
        if self.head_dim <= 0 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError("head_dim must be a power of two")

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.ctx_len

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def exact_param_count(self) -> int:
        """Exact parameter count under Llama 3.2 conventions (no biases)."""
        embed = self.vocab_size * self.d_model
        head = 0 if self.tie_word_embeddings else self.vocab_size * self.d_model
        per_layer_norms = 2 * self.d_model
        per_layer_attn = (
            self.d_model * self.d_model
            + self.kv_dim * self.d_model
            + self.kv_dim * self.d_model
            + self.d_model * self.d_model
        )
        per_layer_mlp = 3 * self.d_ff * self.d_model
        per_layer = per_layer_norms + per_layer_attn + per_layer_mlp
        final_norm = self.d_model
        return embed + head + self.n_layers * per_layer + final_norm

    def gemm_param_count(self) -> int:
        """Total parameters in embedding, tied/untied head, and linear GEMMs."""
        norm_params = (2 * self.n_layers + 1) * self.d_model
        return self.exact_param_count() - norm_params

    def head_gemm_share(self) -> float:
        """Share of GEMM parameters held by the vocabulary head table."""
        return float(self.vocab_size * self.d_model) / float(
            self.gemm_param_count()
        )


@dataclass(frozen=True)
class OptimConfig:
    """Public AdamW and clipping hyperparameters from the declared recipe."""

    lr: float = 6e-4
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0


@dataclass(frozen=True)
class StaticScaleExponents:
    """Public power-of-2 exponents used when scale_rule == 'static'."""

    act_exp: int = -5
    weight_exp: int = -8
    grad_exp: Optional[int] = None
    attn_qkv_exp: int = -5
    attn_prob_exp: int = -8
    attn_grad_exp: Optional[int] = None
    head_act_exp: int = -5
    head_grad_exp: Optional[int] = None

    def resolved_grad_exp(self, tokens_per_step: int) -> int:
        """Public grad scale adjusted for CE loss averaging over tokens."""
        if self.grad_exp is not None:
            return self.grad_exp
        # CE averages over tokens_per_step, shifting gradients down by ~1/M.
        shift = max(0, (tokens_per_step - 1).bit_length())
        return -(shift + 4)

    def resolved_attn_grad_exp(self, tokens_per_step: int) -> int:
        if self.attn_grad_exp is not None:
            return self.attn_grad_exp
        return self.resolved_grad_exp(tokens_per_step)

    def resolved_head_grad_exp(self, tokens_per_step: int) -> int:
        if self.head_grad_exp is not None:
            return self.head_grad_exp
        return self.resolved_grad_exp(tokens_per_step)


@dataclass(frozen=True)
class K1ArmConfig:
    """Configuration for one K1 recipe fidelity arm."""

    arm_id: str
    title: str
    description: str
    linear_fwd_fmt: str
    linear_dgrad_fmt: str
    linear_wgrad_fmt: str
    attn_fmt: str
    head_fmt: str
    scale_geometry: str = "tile"
    scale_rule: str = "online_max_abs"
    tile_size: int = 128
    use_hadamard_qk: bool = False
    bf16_grid_window_binades: int = 10
    static_scales: StaticScaleExponents = field(
        default_factory=StaticScaleExponents
    )
    optim: OptimConfig = field(default_factory=OptimConfig)

    def __post_init__(self) -> None:
        valid_fmts = {"bf16", "e4m3", "bf16_grid", "r1_int8"}
        for field_name in (
            "linear_fwd_fmt",
            "linear_dgrad_fmt",
            "linear_wgrad_fmt",
            "attn_fmt",
            "head_fmt",
        ):
            val = getattr(self, field_name)
            if val not in valid_fmts:
                raise ValueError(f"Invalid format for {field_name}: {val}")
        if self.scale_geometry not in {"tile", "per_tensor"}:
            raise ValueError(f"Invalid scale_geometry: {self.scale_geometry}")
        if self.scale_rule not in {"online_max_abs", "clamped_max_abs", "static"}:
            raise ValueError(f"Invalid scale_rule: {self.scale_rule}")


# MVP rung: 8,655,104 params (~8.66M), NOT Marin's llama_nano.
LLAMA_NANO_8M = ModelConfig(
    name="llama_nano_8m",
    n_layers=8,
    d_model=256,
    n_heads=4,
    n_kv_heads=1,
    head_dim=64,
    d_ff=1024,
    vocab_size=4096,
    ctx_len=256,
    batch_size=32,
    tie_word_embeddings=True,
    rms_norm_eps=1e-5,
    rope_theta=500_000.0,
    use_llama3_rope_scaling=True,
    note="MVP rung (8.66M params, Llama 3.2 conventions; not Marin llama_nano)",
)

# Fast CPU smoke shape keeping Llama 3.2 conventions and 64-dim heads.
T0_SMOKE = ModelConfig(
    name="t0_smoke",
    n_layers=2,
    d_model=128,
    n_heads=2,
    n_kv_heads=1,
    head_dim=64,
    d_ff=512,
    vocab_size=512,
    ctx_len=128,
    batch_size=2,
    tie_word_embeddings=True,
    rms_norm_eps=1e-5,
    rope_theta=500_000.0,
    use_llama3_rope_scaling=True,
    note="T0 smoke shape (256 tok/step, Llama 3.2 conventions)",
)

# Middle rung: 149,447,424 params (149.4M).
LLAMA_MICRO_150M = ModelConfig(
    name="llama_micro_150m",
    n_layers=16,
    d_model=768,
    n_heads=12,
    n_kv_heads=3,
    head_dim=64,
    d_ff=3072,
    vocab_size=16384,
    ctx_len=512,
    batch_size=32,
    tie_word_embeddings=True,
    rms_norm_eps=1e-5,
    rope_theta=500_000.0,
    use_llama3_rope_scaling=True,
    note="Scale rung (149,447,424 params, Llama 3.2 conventions)",
)

# Reference released shape: 1,235,814,400 params (1.236B).
LLAMA_3_2_1B = ModelConfig(
    name="llama_3_2_1b",
    n_layers=16,
    d_model=2048,
    n_heads=32,
    n_kv_heads=8,
    head_dim=64,
    d_ff=8192,
    vocab_size=128256,
    ctx_len=256,
    batch_size=32,
    tie_word_embeddings=True,
    rms_norm_eps=1e-5,
    rope_theta=500_000.0,
    use_llama3_rope_scaling=True,
    note="Llama 3.2 1B reference shape (1.236B params)",
)

MODEL_SHAPES: Dict[str, ModelConfig] = {
    "nano8m": LLAMA_NANO_8M,
    "llama_nano_8m": LLAMA_NANO_8M,
    "t0_smoke": T0_SMOKE,
    "micro150m": LLAMA_MICRO_150M,
    "llama_micro_150m": LLAMA_MICRO_150M,
    "llama32_1b": LLAMA_3_2_1B,
}

K1_ARMS: Dict[str, K1ArmConfig] = {
    "K1-0": K1ArmConfig(
        arm_id="K1-0",
        title="BF16 baseline",
        description=(
            "BF16 reference with Llama 3.2 conventions and FP32 AdamW masters "
            "and moments."
        ),
        linear_fwd_fmt="bf16",
        linear_dgrad_fmt="bf16",
        linear_wgrad_fmt="bf16",
        attn_fmt="bf16",
        head_fmt="bf16",
        scale_geometry="per_tensor",
        scale_rule="online_max_abs",
    ),
    "K1-1": K1ArmConfig(
        arm_id="K1-1",
        title="Exact E4M3 recipe (row of record candidate)",
        description=(
            "OCP E4M3FN (max 448, RNE saturate) everywhere with DeepSeek-V3 "
            "tile geometry and power-of-2 online max-abs scales, exact "
            "integer Ozaki-I accumulation, and FP32 masters and moments."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="e4m3",
        attn_fmt="e4m3",
        head_fmt="e4m3",
        scale_geometry="tile",
        scale_rule="online_max_abs",
    ),
    "K1-2": K1ArmConfig(
        arm_id="K1-2",
        title="Attention and head in BF16 power-of-2 grid",
        description=(
            "K1-1 with attention (QK^T, PV) and tied output head in BF16 on "
            "a per-row power-of-2 grid with a bounded exponent window."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="e4m3",
        attn_fmt="bf16_grid",
        head_fmt="bf16_grid",
        scale_geometry="tile",
        scale_rule="online_max_abs",
    ),
    "K1-3": K1ArmConfig(
        arm_id="K1-3",
        title="E4M3 with Hadamard rotation on q and k",
        description=(
            "K1-1 plus a declared normalized Walsh-Hadamard orthogonal "
            "rotation applied to q and k before E4M3 quantization."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="e4m3",
        attn_fmt="e4m3",
        head_fmt="e4m3",
        scale_geometry="tile",
        scale_rule="online_max_abs",
        use_hadamard_qk=True,
    ),
    "K1-4": K1ArmConfig(
        arm_id="K1-4",
        title="E4M3 with BF16 weight gradients (SwitchBack)",
        description=(
            "K1-1 with linear and head weight gradients (wgrad) computed in "
            "BF16 with FP32 accumulation."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="bf16",
        attn_fmt="e4m3",
        head_fmt="e4m3",
        scale_geometry="tile",
        scale_rule="online_max_abs",
    ),
    "K1-5": K1ArmConfig(
        arm_id="K1-5",
        title="R-1 int8 mantissa with power-of-2 exponents",
        description=(
            "Symmetric int8 mantissa [-127, 127] with power-of-2 tile "
            "exponents (1 int8 limb, no Ozaki split) and exact accumulation."
        ),
        linear_fwd_fmt="r1_int8",
        linear_dgrad_fmt="r1_int8",
        linear_wgrad_fmt="r1_int8",
        attn_fmt="r1_int8",
        head_fmt="r1_int8",
        scale_geometry="tile",
        scale_rule="online_max_abs",
    ),
    "K1-6": K1ArmConfig(
        arm_id="K1-6",
        title="Static public per-tensor scales ablation",
        description=(
            "E4M3 everywhere with static public per-tensor power-of-2 scales "
            "against K1-1 online max-abs tile scales (D12)."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="e4m3",
        attn_fmt="e4m3",
        head_fmt="e4m3",
        scale_geometry="per_tensor",
        scale_rule="static",
    ),
    "K1-7": K1ArmConfig(
        arm_id="K1-7",
        title="Exact E4M3 with 12-binade clamped online tile scales (TV-C03)",
        description=(
            "K1-1 with per-operand K-tile exponent floor clamped to "
            "max_k - 6 (<= 12-binade product spread, strict < 2^62 int64 "
            "exact accumulation, zero float64 fallback, zero saturation)."
        ),
        linear_fwd_fmt="e4m3",
        linear_dgrad_fmt="e4m3",
        linear_wgrad_fmt="e4m3",
        attn_fmt="e4m3",
        head_fmt="e4m3",
        scale_geometry="tile",
        scale_rule="clamped_max_abs",
    ),
}

KILL_THRESHOLD_REL_VAL_LOSS: float = 0.02


def get_model_config(name: str) -> ModelConfig:
    """Resolve a shape name to its ModelConfig."""
    key = name.strip().lower()
    if key not in MODEL_SHAPES:
        valid = ", ".join(sorted(MODEL_SHAPES.keys()))
        raise ValueError(f"Unknown shape '{name}'. Choose from: {valid}")
    return MODEL_SHAPES[key]


def get_arm_config(arm_id: str) -> K1ArmConfig:
    """Resolve an arm id (K1-0..K1-6) to its K1ArmConfig."""
    key = arm_id.strip().upper()
    if key not in K1_ARMS:
        valid = ", ".join(K1_ARMS.keys())
        raise ValueError(f"Unknown arm '{arm_id}'. Choose from: {valid}")
    return K1_ARMS[key]
