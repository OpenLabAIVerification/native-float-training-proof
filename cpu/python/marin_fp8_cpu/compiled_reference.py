"""Canonical compiled CPU component extracted from ``one_layer.py``.

This module preserves the original whole-tree JMP fixture and numerical step.
It does not add instrumentation, impose a new numerical domain, or implement
DeepSeek block scaling. Callers select and freeze their compilation environment.

``build_fixture()`` returns ``(model, inputs, optimizer_state, incoming_gradient)``.
``build_step(incoming_gradient)`` returns the uncompiled original step callable;
wrap it in ``equinox.filter_jit`` to execute the selected compiled CPU reference.
"""

from __future__ import annotations

import equinox as eqx
import haliax as hax
import haliax.quantization as haxq
import jax
import jax.numpy as jnp
import jmp
import optax


M = 8
K = 32
N = 16
COMPUTE_POLICY = "p=f32,c=bfloat16"


def _optimizer():
    # Keep literal constants and operation order identical to the original run.
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.scale_by_adam(b1=0.9, b2=0.95, eps=1e-8),
        optax.add_decayed_weights(0.1),
        optax.scale(-6e-4),
    )


def build_fixture():
    """Construct the original deterministic single-layer, fresh-state fixture."""
    Batch, In, Out = hax.Axis("batch", M), hax.Axis("in", K), hax.Axis("out", N)
    x = hax.named((((jnp.arange(M * K).reshape(M, K) * 37) % 127 - 63) / jnp.float32(23)).astype(jnp.bfloat16), (Batch, In))
    w = (((jnp.arange(N * K).reshape(N, K) * 17) % 131 - 65) / jnp.float32(233)).astype(jnp.float32)
    dy = (((jnp.arange(M * N).reshape(M, N) * 11) % 31 - 15) / jnp.float32(64)).astype(jnp.bfloat16)
    base = hax.nn.Linear.init(In, Out, key=jax.random.PRNGKey(20261112), use_bias=False)
    base = eqx.tree_at(lambda layer: layer.weight, base, hax.named(w, (Out, In)))
    model = haxq.quantize_linear_layers(base, haxq.QuantizationConfig(fp8=True))
    _, initial_trainables = haxq.partition_for_grad_overwrite(model)
    initial_state = _optimizer().init(initial_trainables)
    return model, x, initial_state, dy


def build_step(dy):
    """Return the original whole-tree-JMP step, with the incoming seed closed over.

    Output order is unchanged: scalar loss, output, input gradient, trainable
    weight gradient, updated model, updated optimizer state, FP8 overwrites,
    and the weight update. Updated FP8 state bypasses AdamW, as in Haliax.
    """
    Batch, Out = hax.Axis("batch", M), hax.Axis("out", N)
    policy = jmp.get_policy(COMPUTE_POLICY)
    optimizer = _optimizer()

    def compute_model(layer):
        return policy.cast_to_compute(layer)

    def loss_aux(bundle):
        layer, inputs = bundle
        output = compute_model(layer)(inputs).rearrange((Batch, Out)).array
        loss = jnp.sum(output.astype(jnp.float32) * dy.astype(jnp.float32))
        return loss, output

    value_grad = eqx.filter_value_and_grad(loss_aux, has_aux=True)

    def step(layer, inputs, state):
        (loss, output), (gradient, input_gradient) = value_grad((layer, inputs))
        overwrites, trainable_gradient = haxq.partition_for_grad_overwrite(gradient)
        _, trainables = haxq.partition_for_grad_overwrite(layer)
        updates, next_state = optimizer.update(trainable_gradient, state, params=trainables)
        next_layer = haxq.apply_updates(layer, updates, overwrites)
        return loss, output, input_gradient.array, trainable_gradient.weight.array, next_layer, next_state, overwrites, updates.weight.array

    return step
