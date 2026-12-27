"""Pure OS-free placement solver and roofline speed estimator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .architectures import ArchMetrics, calc_arch_metrics
from .schema import GB, GIB, KIB, KV_BYTES, MIB, FitReport, ModelCard, Rig, sanity_check_card

_EPS = 1e-6


@dataclass
class _Placement:
    allocs: list[dict[str, Any]]
    raw_weights_gib: list[float]
    raw_kv_gib: list[float]
    raw_used_gib: list[float]
    total_weights_bytes: int
    kv_bytes_total: int
    fixed_state_total: int
    scratch_bytes: int
    rem_kv_gib: float
    ram_spill_gib: float
    vram_headroom_gib: float
    ram_headroom_gib: float
    tier: str
    runnable: bool
    bottleneck: str
    metrics: ArchMetrics
    warnings: list[str]


def parse_kv_quant(spec: str) -> tuple[float, float]:
    """Parse KV quant spec like 'q8_0', 'q8_0/q4_0', or 'f16' into (k_bpe, v_bpe)."""
    parts = [p.strip().lower() for p in spec.split("/")]
    if len(parts) == 1:
        parts = [parts[0], parts[0]]
    if len(parts) != 2 or parts[0] not in KV_BYTES or parts[1] not in KV_BYTES:
        valid = ", ".join(sorted(KV_BYTES))
        raise ValueError(f"Invalid kv_quant '{spec}'. Expected one of: {valid} (or K/V pair)")
    return KV_BYTES[parts[0]], KV_BYTES[parts[1]]


def estimate_scratch_bytes(card: ModelCard, ctx: int) -> int:
    """Estimate compute graph / activation scratch buffer in bytes."""
    del card  # Reserved for future per-arch scratch tuning.
    return min(768 * MIB, 256 * MIB + min(max(0, ctx), 32768) * 8 * KIB)


def _clean_eff(val: float) -> float:
    if not math.isfinite(val) or val <= 0:
        return 0.80
    return min(1.0, max(0.05, val))


def _clean_bw(val: float, default: float = 0.0) -> float:
    if not math.isfinite(val) or val <= 0:
        return default
    return val


def _place_on_devices(
    rig: Rig,
    card: ModelCard,
    ctx: int,
    k_bpe: float,
    v_bpe: float,
    include_mmproj: bool,
    concurrent_slots: int,
    max_ram_spill_gib: float | None,
) -> _Placement:
    metrics, arch_warns = calc_arch_metrics(card, ctx, k_bpe, v_bpe)
    slots = max(1, concurrent_slots)

    total_weights_bytes = max(0, card.file_size_bytes) + (max(0, card.mmproj_bytes) if include_mmproj else 0)
    fixed_state_total = metrics.fixed_state_bytes * slots
    kv_bytes_total = (metrics.kv_bytes + metrics.fixed_state_bytes) * slots
    scratch_bytes = estimate_scratch_bytes(card, ctx)

    rem_w_gib = total_weights_bytes / GIB
    rem_kv_gib = kv_bytes_total / GIB
    rem_sc_gib = scratch_bytes / GIB

    allocs: list[dict[str, Any]] = []
    raw_w: list[float] = []
    raw_kv: list[float] = []
    raw_used: list[float] = []
    discrete_free_gib = 0.0
    unified_used_gib = 0.0

    total_gpu_cap_gib = sum(max(0.0, dev.usable_gib - dev.reserved_gib) for dev in rig.devices)
    is_moe = (card.active_params is not None and card.active_params < card.total_params) or card.n_experts > 0
    # On hybrid MoEs, pin KV + scratch to GPU first (matching llama.cpp '-ot exps=CPU').
    kv_first = is_moe and (rem_w_gib + rem_kv_gib + rem_sc_gib) > total_gpu_cap_gib

    for dev in rig.devices:
        cap_gib = max(0.0, dev.usable_gib - dev.reserved_gib)
        if dev.unified:
            cap_gib = min(cap_gib, max(0.0, rig.host_ram.usable_gib - unified_used_gib))

        left = cap_gib
        if kv_first:
            dkv = min(rem_kv_gib, left)
            rem_kv_gib -= dkv
            left -= dkv

            dsc = min(rem_sc_gib, left)
            rem_sc_gib -= dsc
            left -= dsc

            dw = min(rem_w_gib, left)
            rem_w_gib -= dw
            left -= dw
        else:
            dw = min(rem_w_gib, left)
            rem_w_gib -= dw
            left -= dw

            dkv = min(rem_kv_gib, left)
            rem_kv_gib -= dkv
            left -= dkv

            dsc = min(rem_sc_gib, left)
            rem_sc_gib -= dsc
            left -= dsc

        used = dw + dkv + dsc
        free = max(0.0, cap_gib - used)
        if dev.unified:
            unified_used_gib += used
        else:
            discrete_free_gib += free

        raw_w.append(dw)
        raw_kv.append(dkv)
        raw_used.append(used)
        allocs.append(
            {
                "device": dev.name,
                "backend": dev.backend,
                "unified": dev.unified,
                "cap_gib": round(cap_gib, 3),
                "weights_gib": round(dw, 3),
                "kv_gib": round(dkv, 3),
                "scratch_gib": round(dsc, 3),
                "used_gib": round(used, 3),
                "free_gib": round(free, 3),
            }
        )

    has_unified = any(d.unified for d in rig.devices)
    has_discrete = any(not d.unified for d in rig.devices)
    # On mixed dGPU + unified APU rigs, memory placed on the unified APU is system DDR5 RAM spill.
    ram_spill_gib = rem_w_gib + rem_kv_gib + rem_sc_gib + (unified_used_gib if has_discrete else 0.0)
    ram_headroom_gib = rig.host_ram.usable_gib - (rem_w_gib + rem_kv_gib + rem_sc_gib + unified_used_gib)
    vram_headroom_gib = ram_headroom_gib if (has_unified and not has_discrete) else discrete_free_gib

    # Hard tier gate: never mark OOM or over-limit spill as runnable.
    if ram_headroom_gib < -_EPS:
        tier, runnable, bottleneck = "SWAP_OOM", False, "RAM-Cap"
    elif ram_spill_gib <= _EPS:
        tier, runnable, bottleneck = "ZERO_OFFLOAD", True, ""
    elif max_ram_spill_gib is None or ram_spill_gib <= max_ram_spill_gib + _EPS:
        tier, runnable, bottleneck = "SAFE_HYBRID", True, ""
    else:
        tier, runnable, bottleneck = "SWAP_OOM", False, "VRAM-Cap"

    return _Placement(
        allocs=allocs,
        raw_weights_gib=raw_w,
        raw_kv_gib=raw_kv,
        raw_used_gib=raw_used,
        total_weights_bytes=total_weights_bytes,
        kv_bytes_total=kv_bytes_total,
        fixed_state_total=fixed_state_total,
        scratch_bytes=scratch_bytes,
        rem_kv_gib=rem_kv_gib,
        ram_spill_gib=ram_spill_gib,
        vram_headroom_gib=vram_headroom_gib,
        ram_headroom_gib=ram_headroom_gib,
        tier=tier,
        runnable=runnable,
        bottleneck=bottleneck,
        metrics=metrics,
        warnings=arch_warns,
    )


def _estimate_roofline(rig: Rig, card: ModelCard, p: _Placement) -> tuple[float, float, float, float, str]:
    """Estimate decode tok/s at d=0 and ctx_target in base-10 GB/(GB/s).

    Multi-GPU models llama.cpp's sequential '-sm layer' split.
    """
    if not p.runnable:
        return 0.0, 0.0, 0.0, 0.0, p.bottleneck

    gpu_w_bytes = sum(p.raw_weights_gib) * GIB
    active_w_bytes = p.metrics.active_weight_bytes
    is_moe = (card.active_params is not None and card.active_params < card.total_params) or card.n_experts > 0
    routed_gpu_frac = 1.0

    if card.routed_expert_bytes > 0 and card.n_experts > 0:
        loops = max(1, card.num_loops)
        shared_w_bytes = max(0.0, card.file_size_bytes - card.routed_expert_bytes - card.unstreamed_bytes)
        routed_total = float(card.routed_expert_bytes)
        r_moe = min(1.0, max(0.0, card.n_experts_used / card.n_experts))
        routed_active = routed_total * r_moe
        # Assume non-routed layers and unstreamed tables fit on GPU first, routed experts spill last.
        gpu_non_routed = min(gpu_w_bytes, shared_w_bytes + card.unstreamed_bytes)
        gpu_routed = max(0.0, gpu_w_bytes - gpu_non_routed)
        routed_gpu_frac = min(1.0, gpu_routed / routed_total) if routed_total > 0 else 1.0
        shared_gpu_frac = min(1.0, gpu_w_bytes / shared_w_bytes) if shared_w_bytes > 0 else 1.0
        gpu_active_w_bytes = (shared_w_bytes * shared_gpu_frac + routed_active * routed_gpu_frac) * loops
        gpu_active_w_bytes = min(float(active_w_bytes), gpu_active_w_bytes)
    else:
        shared_w_bytes = max(0.0, card.file_size_bytes - card.unstreamed_bytes) * min(1.0, max(0.0, card.shared_weight_ratio))
        if is_moe and shared_w_bytes < active_w_bytes:
            routed_active = active_w_bytes - shared_w_bytes
            routed_total = max(0.0, card.file_size_bytes - shared_w_bytes)
            gpu_shared = min(gpu_w_bytes, shared_w_bytes)
            gpu_routed = max(0.0, gpu_w_bytes - gpu_shared)
            routed_gpu_frac = min(1.0, gpu_routed / routed_total) if routed_total > 0 else 1.0
            gpu_active_w_bytes = gpu_shared + routed_active * routed_gpu_frac
        else:
            # Proportional fallback prevents false 0 DRAM traffic when shared_weight_ratio >= active ratio.
            gpu_frac = min(1.0, gpu_w_bytes / p.total_weights_bytes) if p.total_weights_bytes > 0 else 1.0
            gpu_active_w_bytes = active_w_bytes * gpu_frac

    cpu_active_w_bytes = max(0.0, active_w_bytes - gpu_active_w_bytes)

    gpu_t_theo = 0.0
    gpu_t_est = 0.0
    gpu_t_theo_d0 = 0.0
    gpu_t_est_d0 = 0.0
    cpu_t_theo = 0.0
    cpu_t_est = 0.0
    cpu_t_theo_d0 = 0.0
    cpu_t_est_d0 = 0.0
    discrete_active = 0
    unified_active = 0
    discrete_pcie_bw: list[float] = []
    has_discrete = any(not d.unified for d in rig.devices)

    # Recurrent/SSM/RWKV layers read AND write fixed state every decode token.
    state_rw_bytes = 2.0 * max(0, p.fixed_state_total)
    first_active_assigned = False

    for dev, dw, dkv, used in zip(rig.devices, p.raw_weights_gib, p.raw_kv_gib, p.raw_used_gib):
        if used <= _EPS:
            continue
        if dev.unified:
            unified_active += 1
        else:
            discrete_active += 1
            discrete_pcie_bw.append(_clean_bw(dev.pcie_bw_gbs, default=16.0))
        share = (dw * GIB / gpu_w_bytes) if gpu_w_bytes > 0 else 0.0
        state_share = state_rw_bytes if not first_active_assigned else 0.0
        first_active_assigned = True
        dev_w_gb = (gpu_active_w_bytes * share + state_share) / GB
        dev_active_gb = (gpu_active_w_bytes * share + dkv * GIB + state_share) / GB
        bw = _clean_bw(dev.bw_gbs)
        if bw > 0:
            eff = _clean_eff(dev.efficiency)
            if dev.unified and has_discrete:
                cpu_t_theo_d0 += dev_w_gb / bw
                cpu_t_est_d0 += dev_w_gb / (bw * eff)
                cpu_t_theo += dev_active_gb / bw
                cpu_t_est += dev_active_gb / (bw * eff)
            else:
                gpu_t_theo_d0 += dev_w_gb / bw
                gpu_t_est_d0 += dev_w_gb / (bw * eff)
                gpu_t_theo += dev_active_gb / bw
                gpu_t_est += dev_active_gb / (bw * eff)

    cpu_state_bytes = state_rw_bytes if not first_active_assigned else 0.0
    cpu_w_gb = (cpu_active_w_bytes + cpu_state_bytes) / GB
    cpu_active_gb = (cpu_active_w_bytes + p.rem_kv_gib * GIB + cpu_state_bytes) / GB
    ram_bw = _clean_bw(rig.host_ram.bw_gbs)
    if ram_bw > 0:
        heff = _clean_eff(rig.host_ram.efficiency)
        cpu_t_theo_d0 += cpu_w_gb / ram_bw
        cpu_t_est_d0 += cpu_w_gb / (ram_bw * heff)
        cpu_t_theo += cpu_active_gb / ram_bw
        cpu_t_est += cpu_active_gb / (ram_bw * heff)

    # Pure unified rigs have no PCIe crossing; mixed dGPU + unified/RAM splits do.
    ram_or_apu_spill = (p.ram_spill_gib > _EPS) or (unified_active > 0)
    n_splits = max(0, discrete_active - 1) + (1 if discrete_active > 0 and ram_or_apu_spill else 0)
    if n_splits > 0 and discrete_pcie_bw:
        min_pcie = max(1.0, min(discrete_pcie_bw))
        transfer_s = n_splits * max(0.0005, (max(0, card.n_layers) * 4096) / (min_pcie * GB))
    else:
        transfer_s = 0.0

    # Each CPU-offloaded MoE layer forces 2 graph-split syncs (GPU attn -> CPU experts -> GPU residual).
    if is_moe and discrete_active > 0 and cpu_active_w_bytes > 0 and routed_gpu_frac < 1.0 - _EPS:
        offloaded_layers = max(1, round(max(1, card.n_layers) * (1.0 - routed_gpu_frac)))
        transfer_s += offloaded_layers * 2 * 0.00012

    step_s_theo_d0 = gpu_t_theo_d0 + cpu_t_theo_d0 + transfer_s
    step_s_est_d0 = gpu_t_est_d0 + cpu_t_est_d0 + transfer_s
    step_s_theo = gpu_t_theo + cpu_t_theo + transfer_s
    step_s_est = gpu_t_est + cpu_t_est + transfer_s
    if step_s_est <= 0:
        return 0.0, 0.0, 0.0, 0.0, p.bottleneck

    theo_tps_d0 = 1.0 / step_s_theo_d0 if step_s_theo_d0 > 0 else 0.0
    est_tps_d0 = 1.0 / step_s_est_d0 if step_s_est_d0 > 0 else 0.0
    theo_tps = 1.0 / step_s_theo if step_s_theo > 0 else 0.0
    est_tps = 1.0 / step_s_est
    if gpu_t_est >= cpu_t_est and gpu_t_est >= transfer_s:
        bottleneck = "VRAM-BW"
    elif cpu_t_est >= gpu_t_est and cpu_t_est >= transfer_s:
        bottleneck = "DRAM-BW"
    else:
        bottleneck = "PCIe"
    return theo_tps_d0, est_tps_d0, theo_tps, est_tps, bottleneck


def _max_ctx_for_tiers(
    allowed_tiers: set[str],
    rig: Rig,
    card: ModelCard,
    k_bpe: float,
    v_bpe: float,
    include_mmproj: bool,
    concurrent_slots: int,
    max_ram_spill_gib: float | None,
) -> int:
    hi = max(0, card.max_ctx)
    if _place_on_devices(rig, card, 0, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib).tier not in allowed_tiers:
        return 0
    if _place_on_devices(rig, card, hi, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib).tier in allowed_tiers:
        return hi
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _place_on_devices(rig, card, mid, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib).tier in allowed_tiers:
            lo = mid
        else:
            hi = mid - 1
    return lo


def evaluate_model(
    rig: Rig,
    card: ModelCard,
    ctx_target: int = 8192,
    kv_quant: str = "q8_0/q8_0",
    include_mmproj: bool = False,
    max_ram_spill_gib: float | None = None,
    concurrent_slots: int = 1,
) -> FitReport:
    """Evaluate how a model fits on a rig and estimate its roofline decode speed."""
    ctx_target = max(0, ctx_target)
    k_bpe, v_bpe = parse_kv_quant(kv_quant)
    warns = sanity_check_card(card)
    placement = _place_on_devices(
        rig, card, ctx_target, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib
    )
    warns.extend(placement.warnings)
    theo_tps_d0, est_tps_d0, theo_tps, est_tps, bottleneck = _estimate_roofline(rig, card, placement)
    if placement.runnable and (placement.metrics.active_weight_bytes / GB) < 1.5:
        warns.append(
            "Low active weight traffic (<1.5 GB/tok): bandwidth roofline is an upper bound; "
            "real speed may be 20-40% lower due to kernel-launch/dispatch overhead."
        )

    max_ctx_zero = _max_ctx_for_tiers(
        {"ZERO_OFFLOAD"}, rig, card, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib
    )
    max_ctx_hyb = _max_ctx_for_tiers(
        {"ZERO_OFFLOAD", "SAFE_HYBRID"}, rig, card, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib
    )

    return FitReport(
        model_name=card.name,
        arch=card.arch,
        tier=placement.tier,
        runnable=placement.runnable,
        ctx_target=ctx_target,
        kv_quant=kv_quant,
        weights_gib=round(placement.total_weights_bytes / GIB, 3),
        kv_gib=round(placement.kv_bytes_total / GIB, 3),
        scratch_gib=round(placement.scratch_bytes / GIB, 3),
        gpu_allocations=placement.allocs,
        ram_spill_gib=round(placement.ram_spill_gib, 3),
        vram_headroom_gib=round(placement.vram_headroom_gib, 3),
        ram_headroom_gib=round(placement.ram_headroom_gib, 3),
        max_ctx_zero_offload=max_ctx_zero,
        max_ctx_hybrid=max_ctx_hyb,
        theo_tps=round(theo_tps, 2),
        est_tps=round(est_tps, 2),
        theo_tps_d0=round(theo_tps_d0, 2),
        est_tps_d0=round(est_tps_d0, 2),
        bottleneck=bottleneck,
        warnings=warns,
    )
