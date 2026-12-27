"""Flat registry of architecture KV-cache and active-weight calculators."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

from .schema import ModelCard


@dataclass
class ArchMetrics:
    kv_bytes: int
    fixed_state_bytes: int
    active_weight_bytes: int


ArchFn = Callable[[ModelCard, int, float, float], ArchMetrics]


def _head_dim_v(card: ModelCard) -> int:
    return max(0, card.head_dim_v if card.head_dim_v is not None else card.head_dim_k)


def _per_layer_kv_per_tok(card: ModelCard, k_bpe: float, v_bpe: float) -> float:
    return max(0, card.n_heads_kv) * (max(0, card.head_dim_k) * k_bpe + _head_dim_v(card) * v_bpe)


def _moe_active_ratio(card: ModelCard) -> float:
    if card.active_params is not None and card.active_params > 0 and card.total_params > 0:
        ratio = card.active_params / card.total_params
    elif card.n_experts > 0:
        shared = min(1.0, max(0.0, card.shared_weight_ratio))
        used = min(card.n_experts, max(0, card.n_experts_used))
        ratio = shared + (1.0 - shared) * (used / card.n_experts)
    else:
        ratio = 1.0
    return min(1.0, max(1e-6, ratio))


def _calc_active_weight_bytes(card: ModelCard) -> int:
    """Exact active-weight traffic per token (Potato Guide Ch 03 §1).

    Subtracts unstreamed lookup tables (untied token_embd.weight, PLE tables)
    and inactive routed MoE experts, then scales by num_loops for looped models.
    """
    base_total = max(0, max(0, card.file_size_bytes) - max(0, card.unstreamed_bytes))
    if card.routed_expert_bytes > 0 and card.n_experts > 0:
        r_moe = min(1.0, max(0.0, card.n_experts_used / card.n_experts))
        active = max(0, base_total - int(card.routed_expert_bytes * (1.0 - r_moe)))
    else:
        active = int(base_total * _moe_active_ratio(card))
    return active * max(1, card.num_loops)


def _swa_per_layer_kv(card: ModelCard, k_bpe: float, v_bpe: float) -> float:
    dk = max(0, card.swa_head_dim_k if card.swa_head_dim_k is not None else card.head_dim_k)
    dv = max(
        0,
        card.swa_head_dim_v
        if card.swa_head_dim_v is not None
        else (card.swa_head_dim_k if card.swa_head_dim_k is not None else _head_dim_v(card)),
    )
    return max(0, card.n_heads_kv) * (dk * k_bpe + dv * v_bpe)


def _shared_kv_scale(card: ModelCard, kv_layers: int) -> float:
    if card.shared_kv_layers <= 0 or kv_layers <= 0:
        return 1.0
    kept = max(1, kv_layers - card.shared_kv_layers)
    return kept / kv_layers


def _calc_dense(card: ModelCard, ctx: int, k_bpe: float, v_bpe: float) -> ArchMetrics:
    loops = max(1, card.num_loops)
    scale = _shared_kv_scale(card, max(0, card.n_layers))
    kv = int(max(0, card.n_layers) * _per_layer_kv_per_tok(card, k_bpe, v_bpe) * max(0, ctx) * scale * loops)
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=0, active_weight_bytes=_calc_active_weight_bytes(card))


def _calc_swa(card: ModelCard, ctx: int, k_bpe: float, v_bpe: float) -> ArchMetrics:
    loops = max(1, card.num_loops)
    swa_n = max(0, card.swa_layers)
    full_n = max(0, card.full_attn_layers) if card.full_attn_layers is not None else max(0, card.n_layers - swa_n)
    ctx_clean = max(0, ctx)
    eff_ctx_swa = min(ctx_clean, card.swa_window) if card.swa_window > 0 else ctx_clean
    full_tok = _per_layer_kv_per_tok(card, k_bpe, v_bpe)
    swa_tok = _swa_per_layer_kv(card, k_bpe, v_bpe)
    scale = _shared_kv_scale(card, full_n + swa_n)
    kv = int((full_n * full_tok * ctx_clean + swa_n * swa_tok * eff_ctx_swa) * scale * loops)
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=0, active_weight_bytes=_calc_active_weight_bytes(card))


def _calc_moe(card: ModelCard, ctx: int, k_bpe: float, v_bpe: float) -> ArchMetrics:
    loops = max(1, card.num_loops)
    if card.kv_lora_rank > 0:
        kv = _calc_mla(card, ctx, k_bpe, v_bpe).kv_bytes
    elif card.swa_layers > 0:
        base = _calc_swa(card, ctx, k_bpe, v_bpe)
        kv = base.kv_bytes
    elif card.full_attn_layers is not None:
        full_n = max(0, card.full_attn_layers)
        scale = _shared_kv_scale(card, full_n)
        kv = int(full_n * _per_layer_kv_per_tok(card, k_bpe, v_bpe) * max(0, ctx) * scale * loops)
    else:
        kv = _calc_dense(card, ctx, k_bpe, v_bpe).kv_bytes
    fixed = max(0, card.recurrent_state_bytes) * loops
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=fixed, active_weight_bytes=_calc_active_weight_bytes(card))


def _calc_hybrid_linear(card: ModelCard, ctx: int, k_bpe: float, v_bpe: float) -> ArchMetrics:
    loops = max(1, card.num_loops)
    full_n = card.full_attn_layers if card.full_attn_layers is not None else max(1, card.n_layers // 4)
    scale = _shared_kv_scale(card, max(0, full_n))
    kv = int(max(0, full_n) * _per_layer_kv_per_tok(card, k_bpe, v_bpe) * max(0, ctx) * scale * loops)
    fixed = max(0, card.recurrent_state_bytes) * loops
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=fixed, active_weight_bytes=_calc_active_weight_bytes(card))


def _calc_mla(card: ModelCard, ctx: int, k_bpe: float, v_bpe: float) -> ArchMetrics:
    del v_bpe  # MLA compresses K/V jointly into a single latent vector + RoPE dim.
    loops = max(1, card.num_loops)
    attn_n = max(0, card.full_attn_layers) if card.full_attn_layers is not None else max(0, card.n_layers)
    latent_dim = max(0, card.kv_lora_rank) + max(0, card.qk_rope_head_dim)
    kv = int(attn_n * latent_dim * k_bpe * max(0, ctx) * loops)
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=0, active_weight_bytes=_calc_active_weight_bytes(card))


ARCH_HANDLERS: dict[str, ArchFn] = {
    "dense": _calc_dense,
    "moe": _calc_moe,
    "swa": _calc_swa,
    "hybrid_linear": _calc_hybrid_linear,
    "mla": _calc_mla,
    "looped": _calc_dense,
}


def register_arch(name: str, fn: ArchFn) -> None:
    """Register or override an architecture metric handler at runtime."""
    ARCH_HANDLERS[name.strip().lower()] = fn


def calc_arch_metrics(
    card: ModelCard,
    ctx: int,
    k_bpe: float,
    v_bpe: float,
) -> tuple[ArchMetrics, list[str]]:
    """Dispatch KV/state/active-weight calculation, falling back to dense."""
    if not (math.isfinite(k_bpe) and math.isfinite(v_bpe)) or k_bpe < 0 or v_bpe < 0:
        raise ValueError(f"k_bpe and v_bpe must be finite and >= 0 (got {k_bpe}, {v_bpe})")
    key = card.arch.strip().lower()
    handler = ARCH_HANDLERS.get(key)
    warns: list[str] = []
    if handler is None:
        warns.append(f"Unknown arch '{card.arch}', falling back to 'dense'")
        handler = _calc_dense
    return handler(card, ctx, k_bpe, v_bpe), warns
