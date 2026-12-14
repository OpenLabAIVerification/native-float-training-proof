"""Pinned Marin tiny-Llama CPU execution; no proof-system arithmetic here.

The canonical compilation boundary returns the scalar loss, raw autodiff
gradient, updated model, optimizer state and applied updates. Extra diagnostic
outputs must use a separately labelled function: they can change XLA fusion.
"""

from __future__ import annotations

import equinox as eqx
import haliax as hax
import haliax.quantization as haxq
import jax
import jax.numpy as jnp
import jmp

from levanter.layers.attention import AttentionMask
from levanter.models.llama import LlamaConfig
from levanter.models.lm_model import LmExample
from levanter.optim.config import AdamConfig
from levanter.trainer_state import TrainerState, take_train_step
from levanter.utils.tree_utils import inference_mode


MARIN_COMMIT = "a94af9be66ea7ed6134851fb79fd12f683c21808"
COMPUTE_POLICY = "p=f32,c=bfloat16"
INITIALIZATION_SEED = 20261114
TRAINING_SEED = 20261115
FIXTURES = {"ordinary": [0, 1, 2, 3], "repeated-token": [1, 1, 3, 1]}


def model_config() -> LlamaConfig:
    """Keep the native Llama defaults explicit at the selected tiny dimensions."""
    return LlamaConfig(
        max_seq_len=4,
        hidden_dim=8,
        intermediate_dim=16,
        num_layers=1,
        num_heads=1,
        num_kv_heads=1,
        head_dim=None,
        activation_function="silu",
        initializer_range=0.02,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=False,
        hybrid_norm=False,
        use_qk_norm=False,
        input_embedding_norm=False,
        upcast_attn=False,
        attn_backend=None,
        flash_attention_block_size=None,
        gradient_checkpointing=True,
        scan_layers=True,
        use_bias=False,
        use_layer_norm_weight=True,
    )


def optimizer_config() -> AdamConfig:
    """Use native masked AdamW, with an explicit nonzero fresh-step schedule."""
    return AdamConfig(
        learning_rate=6e-4,
        lr_schedule="constant",
        warmup=0.0,
        weight_decay=0.1,
        weight_decay_modules=None,
        default_weight_decay_mask=None,
        beta1=0.9,
        beta2=0.95,
        epsilon=1e-8,
        max_grad_norm=1.0,
        nesterov=False,
        update_rms_clipping=None,
        clip_update_norm=None,
        skip_bad_steps=False,
        adamc_weight_decay=False,
    )


def build_fixture(fixture: str):
    """Build native parameters/state and one declassified synthetic token batch."""
    cfg = model_config()
    model = cfg.build(hax.Axis("vocab", 8), key=jax.random.PRNGKey(INITIALIZATION_SEED))
    policy = jmp.get_policy(COMPUTE_POLICY)
    adam = optimizer_config()
    optimizer = adam.build(num_train_steps=1)
    state = TrainerState.init(
        optimizer,
        model,
        key=jax.random.PRNGKey(TRAINING_SEED),
        mp=policy,
        is_trainable=True,
        quantization=haxq.QuantizationConfig(
            targets=None,
            fp8=True,
            int8=False,
            amax_history_length=1024,
            compute_dtype=None,
        ),
    )
    Batch, Pos = hax.Axis("batch", 1), cfg.max_Pos
    example = LmExample(
        tokens=hax.named(jnp.array([FIXTURES[fixture]], dtype=jnp.int32), (Batch, Pos)),
        loss_weight=hax.named(jnp.array([[1, 1, 1, 0]], dtype=jnp.float32), (Batch, Pos)),
        attn_mask=AttentionMask.causal(),
    )
    return state.model, state.opt_state, example, state.training_key, optimizer, adam


def build_step(optimizer):
    """Use native next-token loss, autodiff and the Trainer's update function."""
    policy = jmp.get_policy(COMPUTE_POLICY)

    def loss(master_model, example, key):
        compute_model = policy.cast_to_compute(master_model)
        return compute_model.compute_next_token_loss(
            example,
            key=key,
            logsumexp_weight=0.0,
            loss_dtype=jnp.float32,
            logit_soft_cap=None,
        ).scalar()

    value_and_grad = eqx.filter_value_and_grad(loss)

    def step(model, state, example, key):
        loss_key, next_key = jax.random.split(key)
        model = inference_mode(model, False)
        scalar_loss, gradients = value_and_grad(model, example, loss_key)
        next_model, next_state, updates = take_train_step(
            optimizer, model, state, gradients, loss=scalar_loss, is_trainable=True
        )
        return scalar_loss, gradients, next_model, next_state, updates, next_key

    return step
