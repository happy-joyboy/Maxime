"""Pure OS-free placement solver and roofline speed estimator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .architectures import ArchMetrics, calc_arch_metrics
from .schema import GB, GIB, KIB, KV_BYTES, MIB, FitReport, ModelCard, Rig, sanity_check_card

_EPS = 1e-6
# Standard ggml general.file_type integers for IQ1/IQ2/IQ3/IQ4 LUT quants.
_GGUF_IQ_FILE_TYPES = {"20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31"}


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

    # Per-layer kernel launch floor (applied only when there is actual compute/traffic; theo remains pure BW).
    base_est_d0 = gpu_t_est_d0 + cpu_t_est_d0 + transfer_s
    base_est = gpu_t_est + cpu_t_est + transfer_s
    t_launch_s = (max(0, card.n_layers) * (0.000035 if is_moe else 0.000015)) if base_est > 0 else 0.0

    step_s_theo_d0 = gpu_t_theo_d0 + cpu_t_theo_d0 + transfer_s
    step_s_est_d0 = base_est_d0 + (t_launch_s if base_est_d0 > 0 else 0.0)
    step_s_theo = gpu_t_theo + cpu_t_theo + transfer_s
    step_s_est = base_est + t_launch_s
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


def _estimate_moe_cache_roofline(
    rig: Rig,
    card: ModelCard,
    p: _Placement,
    moe_cpu_share: float | None = None,
) -> dict[str, float] | None:
    """Estimate dynamic per-expert VRAM cache decode speed on hybrid discrete+RAM MoE rigs."""
    is_moe = (card.active_params is not None and card.active_params < card.total_params) or card.n_experts > 0
    if not (
        p.runnable
        and is_moe
        and card.routed_expert_bytes > 0
        and card.n_experts > 0
        and card.n_experts_used > 0
        and p.ram_spill_gib > _EPS
    ):
        return None
    discrete_devs = [d for d in rig.devices if not d.unified]
    if not discrete_devs:
        return None

    gpu_w_bytes = sum(dw for d, dw in zip(rig.devices, p.raw_weights_gib) if not d.unified) * GIB
    loops = max(1, card.num_loops)
    shared_w_bytes = max(0.0, card.file_size_bytes - card.routed_expert_bytes - card.unstreamed_bytes)
    routed_total = float(card.routed_expert_bytes)
    cache_bytes = max(0.0, gpu_w_bytes - (shared_w_bytes + card.unstreamed_bytes))
    if cache_bytes <= 0.0:
        return None

    cache_frac = min(1.0, max(0.0, cache_bytes / routed_total))
    hit_rate = 1.0 if cache_frac >= 1.0 - _EPS else min(0.95, cache_frac ** 0.30)
    n_layers = max(1, card.n_layers)
    slot_bytes = routed_total / max(1.0, float(n_layers * card.n_experts))
    tok_slots = cache_bytes / max(1.0, slot_bytes * float(card.n_experts_used) * float(n_layers))

    ram_bw = _clean_bw(rig.host_ram.bw_gbs)
    heff = _clean_eff(rig.host_ram.efficiency)
    ram_bw_eff = ram_bw * heff
    min_pcie = max(1.0, min(_clean_bw(d.pcie_bw_gbs, default=16.0) for d in discrete_devs))
    pcie_bw_eff = min_pcie * 0.80

    if moe_cpu_share is None or not math.isfinite(float(moe_cpu_share)):
        cpu_share = 0.90 if ram_bw_eff > pcie_bw_eff else 0.0
    else:
        cpu_share = min(1.0, max(0.0, float(moe_cpu_share)))

    r_moe = min(1.0, max(0.0, float(card.n_experts_used) / float(card.n_experts)))
    routed_active = routed_total * r_moe * loops
    non_exp_active = shared_w_bytes * loops

    gpu_exp = hit_rate * routed_active
    cpu_exp = cpu_share * (1.0 - hit_rate) * routed_active
    pcie_exp = (1.0 - cpu_share) * (1.0 - hit_rate) * routed_active

    state_rw_bytes = 2.0 * max(0, p.fixed_state_total)
    gpu_kv_bytes = sum(dkv for d, dkv in zip(rig.devices, p.raw_kv_gib) if not d.unified) * GIB
    # Use effective BW of the primary discrete device carrying the cache.
    primary_gpu = max(discrete_devs, key=lambda d: d.usable_gib - d.reserved_gib)
    gpu_bw_eff = _clean_bw(primary_gpu.bw_gbs) * _clean_eff(primary_gpu.efficiency)
    if gpu_bw_eff <= 0:
        return None

    t_gpu_d0 = ((non_exp_active + gpu_exp + state_rw_bytes) / GB) / gpu_bw_eff
    t_gpu_ctx = ((non_exp_active + gpu_exp + gpu_kv_bytes + state_rw_bytes) / GB) / gpu_bw_eff
    t_cpu = ((cpu_exp / GB) / ram_bw_eff) if ram_bw_eff > 0 else 0.0
    t_pcie = ((pcie_exp / GB) / pcie_bw_eff) if pcie_bw_eff > 0 else 0.0
    t_sync_s = 0.0024  # Host/device dynamic cache dispatch sync floor (matches calibrated telemetry).
    t_launch_s = max(0, card.n_layers) * 0.000035

    step_d0 = t_gpu_d0 + t_cpu + t_pcie + t_sync_s + t_launch_s
    step_ctx = t_gpu_ctx + t_cpu + t_pcie + t_sync_s + t_launch_s
    return {
        "est_tps_d0": round(1.0 / step_d0, 2) if step_d0 > 0 else 0.0,
        "est_tps": round(1.0 / step_ctx, 2) if step_ctx > 0 else 0.0,
        "hit_pct": round(hit_rate * 100.0, 1),
        "cpu_share": round(cpu_share, 2),
        "tok_slots": round(tok_slots, 2),
    }


def evaluate_model(
    rig: Rig,
    card: ModelCard,
    ctx_target: int = 8192,
    kv_quant: str = "q8_0/q8_0",
    include_mmproj: bool = False,
    max_ram_spill_gib: float | None = None,
    concurrent_slots: int = 1,
    moe_mode: str = "static",
    moe_cpu_share: float | None = None,
) -> FitReport:
    """Evaluate how a model fits on a rig and estimate its roofline decode speed."""
    if moe_mode not in ("static", "dynamic_cache"):
        raise ValueError(f"Invalid moe_mode '{moe_mode}'. Expected 'static' or 'dynamic_cache'.")
    ctx_target = max(0, ctx_target)
    k_bpe, v_bpe = parse_kv_quant(kv_quant)
    warns = sanity_check_card(card)
    hints: list[str] = []
    placement = _place_on_devices(
        rig, card, ctx_target, k_bpe, v_bpe, include_mmproj, concurrent_slots, max_ram_spill_gib
    )
    warns.extend(placement.warnings)
    theo_tps_d0, est_tps_d0, theo_tps, est_tps, bottleneck = _estimate_roofline(rig, card, placement)
    is_moe = (card.active_params is not None and card.active_params < card.total_params) or card.n_experts > 0
    has_discrete = any(not d.unified for d in rig.devices)

    mc = _estimate_moe_cache_roofline(rig, card, placement, moe_cpu_share=moe_cpu_share)
    if mc is not None:
        hints.append(
            f"Dynamic MoE cache est: {mc['est_tps_d0']:.1f} t/s @d0 "
            f"(hit~{mc['hit_pct']:.0f}%, cpu_share={mc['cpu_share']:.2f}, tok_slots={mc['tok_slots']:.2f})"
        )
        if mc["tok_slots"] < 1.5:
            warns.append(
                f"Low MoE cache capacity ({mc['tok_slots']:.2f} token-slots < 1.5): "
                "dynamic caching may thrash without high --moe-cache-cpu-share."
            )
        if moe_mode == "dynamic_cache":
            est_tps_d0 = mc["est_tps_d0"]
            est_tps = mc["est_tps"]

    if placement.runnable and (placement.metrics.active_weight_bytes / GB) < 1.5:
        warns.append(
            "Low active weight traffic (<1.5 GB/tok): bandwidth roofline is an upper bound; "
            "real speed may be 20-40% lower due to kernel-launch/dispatch overhead."
        )
    if placement.runnable and placement.ram_spill_gib > _EPS and placement.ram_headroom_gib < 4.0:
        warns.append(
            f"Tight host RAM ({placement.ram_headroom_gib:.2f} GiB < 4.0 GiB headroom): "
            "llama.cpp --moe-cache-fit may silently fall back to NVMe (-lm dio); pass -nr -lm none --cache-ram 0."
        )
    if placement.runnable and placement.tier == "ZERO_OFFLOAD" and has_discrete and placement.vram_headroom_gib < 0.25:
        warns.append(
            f"Tight VRAM headroom ({placement.vram_headroom_gib:.2f} GiB < 0.25 GiB): "
            "large -ub prefill spikes may OOM; lower -c or use -ctv q4_0."
        )
    q_up = card.quant.upper()
    if q_up.startswith(("IQ", "UD-IQ")) or q_up in _GGUF_IQ_FILE_TYPES:
        hints.append(f"LUT quant ({card.quant}): expect ~5-10% CUDA dequantization overhead.")
    if placement.runnable:
        if is_moe and placement.ram_spill_gib > _EPS:
            hints.append(
                "Offloaded MoE: avoid wide ngram-mod (expert-union bandwidth penalty); "
                "prefer embedded MTP (--spec-draft-n-max 1..2) if present."
            )
        elif placement.ram_spill_gib <= _EPS:
            hints.append("Pure-VRAM fit: --spec-type ngram-mod is viable for edit/code workloads.")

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
        moe_mode=moe_mode,
        moe_cache_est_tps_d0=mc["est_tps_d0"] if mc else None,
        moe_cache_est_tps=mc["est_tps"] if mc else None,
        moe_cache_hit_pct=mc["hit_pct"] if mc else None,
        moe_cache_cpu_share=mc["cpu_share"] if mc else None,
        moe_cache_tok_slots=mc["tok_slots"] if mc else None,
        hints=hints,
    )
