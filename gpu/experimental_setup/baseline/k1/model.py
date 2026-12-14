"""Llama 3.2-convention dense transformer with K1 exact-recipe autograd hooks.

Author: Deepak Buddha
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import K1ArmConfig, ModelConfig
    from .exact_ops import (
        StepTelemetry,
        exact_quant_bmm,
        exact_quant_matmul,
        fwht,
    )
except ImportError:
    from config import K1ArmConfig, ModelConfig
    from exact_ops import (
        StepTelemetry,
        exact_quant_bmm,
        exact_quant_matmul,
        fwht,
    )


class RMSNorm(nn.Module):
    """Exact FP32 RMSNorm (matches Llama 3.2 eps=1e-5)."""

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return xf * rms * self.weight.to(torch.float32)


def _compute_llama3_inv_freq(cfg: ModelConfig) -> torch.Tensor:
    """Compute Llama 3.2 inverse frequencies with optional smooth scaling."""
    idx = torch.arange(0, cfg.head_dim, 2, dtype=torch.float64)
    inv_freq = 1.0 / (cfg.rope_theta ** (idx / float(cfg.head_dim)))
    if not cfg.use_llama3_rope_scaling:
        return inv_freq.to(torch.float32)

    orig_ctx = float(cfg.rope_original_max_position_embeddings)
    low_wl = orig_ctx / float(cfg.rope_low_freq_factor)
    high_wl = orig_ctx / float(cfg.rope_high_freq_factor)
    wavelen = 2.0 * math.pi / inv_freq

    scaled = inv_freq / float(cfg.rope_factor)
    smooth = (orig_ctx / wavelen - cfg.rope_low_freq_factor) / (
        cfg.rope_high_freq_factor - cfg.rope_low_freq_factor
    )
    blended = (1.0 - smooth) * scaled + smooth * inv_freq
    out = torch.where(wavelen < high_wl, inv_freq, blended)
    out = torch.where(wavelen > low_wl, scaled, out)
    return out.to(torch.float32)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class LlamaRotaryEmbedding(nn.Module):
    """Deterministic FP32 Llama 3.2 rotary embedding tables."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        inv_freq = _compute_llama3_inv_freq(cfg)
        pos = torch.arange(cfg.ctx_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_table", torch.cos(emb), persistent=False)
        self.register_buffer("sin_table", torch.sin(emb), persistent=False)

    def apply(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.shape[2]
        cos = self.cos_table[:seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_table[:seq_len].unsqueeze(0).unsqueeze(0)
        q_rot = q * cos + _rotate_half(q) * sin
        k_rot = k * cos + _rotate_half(k) * sin
        return q_rot, k_rot


class _QuantLinearFn(torch.autograd.Function):
    """Custom autograd linear op enforcing exact K1 fwd/dgrad/wgrad formats."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        arm: K1ArmConfig,
        site: str,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_2d = weight.contiguous()

        is_head = site == "head"
        fwd_fmt = arm.head_fmt if is_head else arm.linear_fwd_fmt
        st = arm.static_scales
        a_exp = st.head_act_exp if is_head else st.act_exp
        b_exp = st.weight_exp

        y_2d = exact_quant_matmul(
            x_2d,
            w_2d,
            fmt=fwd_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=arm.tile_size,
            static_a_exp=a_exp,
            static_b_exp=b_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site=f"{site}_fwd",
        )

        ctx.save_for_backward(x_2d, w_2d)
        ctx.orig_shape = orig_shape
        ctx.arm = arm
        ctx.site = site
        ctx.tokens_per_step = tokens_per_step
        ctx.ozaki_mode = ozaki_mode
        ctx.telemetry = telemetry
        return y_2d.reshape(*orig_shape[:-1], w_2d.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_2d = ctx.saved_tensors
        arm: K1ArmConfig = ctx.arm
        site: str = ctx.site
        tokens_per_step: int = ctx.tokens_per_step
        ozaki_mode: str = ctx.ozaki_mode
        telemetry: Optional[StepTelemetry] = ctx.telemetry

        dy_2d = grad_output.reshape(-1, w_2d.shape[0]).contiguous()
        is_head = site == "head"
        dgrad_fmt = arm.head_fmt if is_head else arm.linear_dgrad_fmt
        if is_head:
            wgrad_fmt = (
                "bf16" if arm.linear_wgrad_fmt == "bf16" else arm.head_fmt
            )
        else:
            wgrad_fmt = arm.linear_wgrad_fmt

        st = arm.static_scales
        act_exp = st.head_act_exp if is_head else st.act_exp
        grad_exp = (
            st.resolved_head_grad_exp(tokens_per_step)
            if is_head
            else st.resolved_grad_exp(tokens_per_step)
        )

        # Dgrad: dX = dY @ W -> A = dY [M, N], B = W^T [K, N].
        dx_2d = exact_quant_matmul(
            dy_2d,
            w_2d.T.contiguous(),
            fmt=dgrad_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=arm.tile_size,
            static_a_exp=grad_exp,
            static_b_exp=st.weight_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site=f"{site}_dgrad",
        )

        # Wgrad: dW = dY^T @ X -> 128x1 tiles on dY and X along token axis M.
        dw_2d = exact_quant_matmul(
            dy_2d.T.contiguous(),
            x_2d.T.contiguous(),
            fmt=wgrad_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=grad_exp,
            static_b_exp=act_exp,
            out_dtype=torch.float32,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site=f"{site}_wgrad",
        )

        dx = dx_2d.reshape(ctx.orig_shape)
        return dx, dw_2d, None, None, None, None, None


class QuantLinear(nn.Module):
    """Bias-free linear layer routed through K1 exact quantized GEMMs."""

    def __init__(self, in_features: int, out_features: int, site: str) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.site = site
        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), dtype=torch.float32)
        )

    def forward(
        self,
        x: torch.Tensor,
        arm: K1ArmConfig,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        return _QuantLinearFn.apply(
            x, self.weight, arm, self.site, tokens_per_step, ozaki_mode,
            telemetry,
        )


class _QuantAttentionCoreFn(torch.autograd.Function):
    """Causal attention QK^T, FP32 softmax, PV, and exact K1 backward."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        arm: K1ArmConfig,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        bsz, n_heads, seq_len, head_dim = q.shape
        bh = bsz * n_heads
        q_3d = q.reshape(bh, seq_len, head_dim).contiguous()
        k_3d = k.reshape(bh, seq_len, head_dim).contiguous()
        v_3d = v.reshape(bh, seq_len, head_dim).contiguous()

        if arm.use_hadamard_qk:
            q_use = fwht(q_3d)
            k_use = fwht(k_3d)
        else:
            q_use = q_3d
            k_use = k_3d

        st = arm.static_scales
        scale_qk = 1.0 / math.sqrt(float(head_dim))

        scores = (
            exact_quant_bmm(
                q_use,
                k_use,
                fmt=arm.attn_fmt,
                scale_geometry=arm.scale_geometry,
                scale_rule=arm.scale_rule,
                tile_size=arm.tile_size,
                a_block_rows=1,
                b_block_rows=1,
                static_a_exp=st.attn_qkv_exp,
                static_b_exp=st.attn_qkv_exp,
                out_dtype=torch.float32,
                bf16_grid_window=arm.bf16_grid_window_binades,
                ozaki_mode=ozaki_mode,
                telemetry=telemetry,
                site="attn_qk_fwd",
            )
            * scale_qk
        )

        causal = torch.triu(
            torch.ones(
                (seq_len, seq_len), dtype=torch.bool, device=q.device
            ),
            diagonal=1,
        )
        scores = scores.masked_fill(causal.unsqueeze(0), float("-inf"))
        p = F.softmax(scores.to(torch.float32), dim=-1)

        out = exact_quant_bmm(
            p,
            v_3d.transpose(1, 2).contiguous(),
            fmt=arm.attn_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=st.attn_prob_exp,
            static_b_exp=st.attn_qkv_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site="attn_pv_fwd",
        )

        ctx.save_for_backward(q_use, k_use, v_3d, p)
        ctx.shape_info = (bsz, n_heads, seq_len, head_dim)
        ctx.scale_qk = scale_qk
        ctx.arm = arm
        ctx.tokens_per_step = tokens_per_step
        ctx.ozaki_mode = ozaki_mode
        ctx.telemetry = telemetry
        return out.reshape(bsz, n_heads, seq_len, head_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_use, k_use, v_3d, p = ctx.saved_tensors
        bsz, n_heads, seq_len, head_dim = ctx.shape_info
        bh = bsz * n_heads
        scale_qk: float = ctx.scale_qk
        arm: K1ArmConfig = ctx.arm
        tokens_per_step: int = ctx.tokens_per_step
        ozaki_mode: str = ctx.ozaki_mode
        telemetry: Optional[StepTelemetry] = ctx.telemetry

        st = arm.static_scales
        g_exp = st.resolved_attn_grad_exp(tokens_per_step)
        do_3d = grad_out.reshape(bh, seq_len, head_dim).contiguous()

        # dP = dO @ V^T
        dp = exact_quant_bmm(
            do_3d,
            v_3d,
            fmt=arm.attn_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=g_exp,
            static_b_exp=st.attn_qkv_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site="attn_bwd",
        )

        # dV = P^T @ dO
        dv = exact_quant_bmm(
            p.transpose(1, 2).contiguous(),
            do_3d.transpose(1, 2).contiguous(),
            fmt=arm.attn_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=st.attn_prob_exp,
            static_b_exp=g_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site="attn_bwd",
        )

        # Softmax backward in FP32.
        dot = (dp.to(torch.float32) * p).sum(dim=-1, keepdim=True)
        ds = (p * (dp.to(torch.float32) - dot)) * scale_qk

        # dQ_rot = dS @ K_rot, dK_rot = dS^T @ Q_rot.
        dq_use = exact_quant_bmm(
            ds,
            k_use.transpose(1, 2).contiguous(),
            fmt=arm.attn_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=g_exp,
            static_b_exp=st.attn_qkv_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site="attn_bwd",
        )
        dk_use = exact_quant_bmm(
            ds.transpose(1, 2).contiguous(),
            q_use.transpose(1, 2).contiguous(),
            fmt=arm.attn_fmt,
            scale_geometry=arm.scale_geometry,
            scale_rule=arm.scale_rule,
            tile_size=arm.tile_size,
            a_block_rows=1,
            b_block_rows=1,
            static_a_exp=g_exp,
            static_b_exp=st.attn_qkv_exp,
            out_dtype=torch.bfloat16,
            bf16_grid_window=arm.bf16_grid_window_binades,
            ozaki_mode=ozaki_mode,
            telemetry=telemetry,
            site="attn_bwd",
        )

        if arm.use_hadamard_qk:
            dq = fwht(dq_use)
            dk = fwht(dk_use)
        else:
            dq = dq_use
            dk = dk_use

        dq = dq.reshape(bsz, n_heads, seq_len, head_dim)
        dk = dk.reshape(bsz, n_heads, seq_len, head_dim)
        dv = dv.reshape(bsz, n_heads, seq_len, head_dim)
        return dq, dk, dv, None, None, None, None


class QuantAttention(nn.Module):
    """Grouped-query causal attention with Llama 3.2 RoPE and K1 hooks."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.wq = QuantLinear(cfg.d_model, cfg.d_model, site="attn_proj")
        self.wk = QuantLinear(cfg.d_model, cfg.kv_dim, site="attn_proj")
        self.wv = QuantLinear(cfg.d_model, cfg.kv_dim, site="attn_proj")
        self.wo = QuantLinear(cfg.d_model, cfg.d_model, site="attn_proj")

    def forward(
        self,
        x: torch.Tensor,
        rope: LlamaRotaryEmbedding,
        arm: K1ArmConfig,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.wq(x, arm, tokens_per_step, ozaki_mode, telemetry)
        k = self.wk(x, arm, tokens_per_step, ozaki_mode, telemetry)
        v = self.wv(x, arm, tokens_per_step, ozaki_mode, telemetry)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = rope.apply(q, k)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = _QuantAttentionCoreFn.apply(
            q, k, v, arm, tokens_per_step, ozaki_mode, telemetry
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.wo(out, arm, tokens_per_step, ozaki_mode, telemetry)


class QuantMLP(nn.Module):
    """SwiGLU feed-forward block with SwiGLU peak telemetry."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = QuantLinear(cfg.d_model, cfg.d_ff, site="mlp")
        self.w_up = QuantLinear(cfg.d_model, cfg.d_ff, site="mlp")
        self.w_down = QuantLinear(cfg.d_ff, cfg.d_model, site="mlp")

    def forward(
        self,
        x: torch.Tensor,
        arm: K1ArmConfig,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        gate = self.w_gate(x, arm, tokens_per_step, ozaki_mode, telemetry)
        up = self.w_up(x, arm, tokens_per_step, ozaki_mode, telemetry)
        act = F.silu(gate.to(torch.float32)) * up.to(torch.float32)
        if telemetry is not None and act.numel() > 0:
            telemetry.record_swiglu(float(act.detach().abs().max().item()))
        return self.w_down(act, arm, tokens_per_step, ozaki_mode, telemetry)


class TransformerBlock(nn.Module):
    """Pre-norm Llama 3.2 transformer block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = QuantAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = QuantMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope: LlamaRotaryEmbedding,
        arm: K1ArmConfig,
        tokens_per_step: int,
        ozaki_mode: str,
        telemetry: Optional[StepTelemetry],
    ) -> torch.Tensor:
        h = x + self.attn(
            self.attn_norm(x), rope, arm, tokens_per_step, ozaki_mode,
            telemetry,
        )
        return h + self.mlp(
            self.ffn_norm(h), arm, tokens_per_step, ozaki_mode, telemetry
        )


def compute_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 next-token cross-entropy loss with optional target mask."""
    vocab = logits.shape[-1]
    loss_per_tok = F.cross_entropy(
        logits.to(torch.float32).reshape(-1, vocab),
        targets.reshape(-1).to(torch.long),
        reduction="none",
    )
    if target_mask is not None:
        mask_f = target_mask.reshape(-1).to(torch.float32)
        denom = mask_f.sum().clamp_min(1.0)
        return (loss_per_tok * mask_f).sum() / denom
    return loss_per_tok.mean()


class LlamaModel(nn.Module):
    """Dense Llama 3.2-convention transformer for K1 co-design arms."""

    def __init__(
        self,
        cfg: ModelConfig,
        arm: K1ArmConfig,
        ozaki_mode: str = "fast_f64",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.arm = arm
        self.ozaki_mode = ozaki_mode

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = LlamaRotaryEmbedding(cfg)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = QuantLinear(
                cfg.d_model, cfg.vocab_size, site="head"
            )

        self.reset_parameters()

    @property
    def lm_head_weight(self) -> nn.Parameter:
        if self.lm_head is None:
            return self.tok_emb.weight
        return self.lm_head.weight

    def reset_parameters(self) -> None:
        std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * float(self.cfg.n_layers))
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=std)
        for layer in self.layers:
            nn.init.ones_(layer.attn_norm.weight)
            nn.init.ones_(layer.ffn_norm.weight)
            nn.init.normal_(layer.attn.wq.weight, mean=0.0, std=std)
            nn.init.normal_(layer.attn.wk.weight, mean=0.0, std=std)
            nn.init.normal_(layer.attn.wv.weight, mean=0.0, std=std)
            nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.mlp.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.w_up.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp.w_down.weight, mean=0.0, std=resid_std)
        nn.init.ones_(self.final_norm.weight)
        if self.lm_head is not None:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        target_mask: Optional[torch.Tensor] = None,
        shift_labels: bool = False,
        telemetry: Optional[StepTelemetry] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_emb(input_ids).to(torch.float32)
        tokens_per_step = int(input_ids.numel())
        for layer in self.layers:
            x = layer(
                x, self.rope, self.arm, tokens_per_step, self.ozaki_mode,
                telemetry,
            )
        x = self.final_norm(x)
        logits = _QuantLinearFn.apply(
            x,
            self.lm_head_weight,
            self.arm,
            "head",
            tokens_per_step,
            self.ozaki_mode,
            telemetry,
        )

        loss: Optional[torch.Tensor] = None
        if shift_labels and targets is None:
            shifted_logits = logits[:, :-1, :].contiguous()
            shifted_targets = input_ids[:, 1:].contiguous()
            shifted_mask = (
                target_mask[:, 1:].contiguous()
                if target_mask is not None
                else None
            )
            loss = compute_lm_loss(
                shifted_logits, shifted_targets, shifted_mask
            )
        elif targets is not None:
            loss = compute_lm_loss(logits, targets, target_mask)
        return logits, loss
