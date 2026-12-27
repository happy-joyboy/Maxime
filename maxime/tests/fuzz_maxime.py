"""Standalone randomized fuzzer for Maxime (stdlib only).

Usage:
    PYTHONPATH=Rei0finer python3 Rei0finer/maxime/tests/fuzz_maxime.py --runs 500 --seed 42
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import struct
import sys
import tempfile

from maxime import Device, GB, HostRAM, ModelCard, Rig, card_from_gguf, evaluate_model

ARCHS = ["dense", "moe", "swa", "hybrid_linear", "mla", "looped", "unknown_future_arch"]
KV_SPECS = ["f16", "bf16", "q8_0", "f8_e4m3", "f8_e4m3/q4_0", "q5_0", "q5_1", "q4_0", "q8_0/q4_0", "q8_0/q8_0"]
VALID_TIERS = {"ZERO_OFFLOAD", "SAFE_HYBRID", "SWAP_OOM"}


def _rand_float(rng: random.Random, lo: float, hi: float, spicy: bool = True) -> float:
    if spicy and rng.random() < 0.08:
        return rng.choice([0.0, -1.0, -100.0, float("nan"), float("inf"), float("-inf")])
    return rng.uniform(lo, hi)


def _rand_rig(rng: random.Random, i: int) -> Rig:
    n_devs = rng.randint(0, 4)
    host = HostRAM(
        total_gib=_rand_float(rng, 0.0, 256.0, spicy=False),
        usable_gib=_rand_float(rng, 0.0, 256.0),
        bw_gbs=_rand_float(rng, 0.0, 300.0),
        efficiency=_rand_float(rng, 0.0, 1.5),
    )
    devs = [
        Device(
            name=f"dev-{d}",
            backend=rng.choice(["CUDA", "Vulkan", "Metal", "ROCm"]),
            total_gib=_rand_float(rng, 0.0, 80.0, spicy=False),
            usable_gib=_rand_float(rng, 0.0, 80.0),
            bw_gbs=_rand_float(rng, 0.0, 3500.0),
            unified=rng.choice([True, False]),
            pcie_bw_gbs=_rand_float(rng, 0.0, 64.0),
            reserved_gib=_rand_float(rng, 0.0, 10.0),
            efficiency=_rand_float(rng, 0.0, 1.5),
        )
        for d in range(n_devs)
    ]
    return Rig(name=f"fuzz-rig-{i}", host_ram=host, devices=devs)


def _rand_card(rng: random.Random, i: int) -> ModelCard:
    fsize = rng.choice([-100, 0, rng.randint(1, 200 * GB)])
    total_p = rng.choice([-1, 0, rng.randint(1, 200_000_000_000)])
    return ModelCard(
        name=f"fuzz-model-{i}",
        arch=rng.choice(ARCHS),
        file_size_bytes=fsize,
        total_params=total_p,
        active_params=rng.choice([None, -100, 0, rng.randint(1, 100_000_000_000)]),
        n_layers=rng.choice([-5, 0, rng.randint(1, 128)]),
        n_heads_kv=rng.choice([-4, 0, rng.randint(1, 64)]),
        head_dim_k=rng.choice([-128, 0, 64, 128, 256]),
        head_dim_v=rng.choice([None, -64, 0, 64, 128]),
        max_ctx=rng.choice([-100, 0, 4096, 32768, 131072, 1_000_000]),
        mmproj_bytes=rng.choice([-1 * GB, 0, rng.randint(1, 2 * GB)]),
        swa_layers=rng.choice([-2, 0, rng.randint(1, 64)]),
        swa_window=rng.choice([-1, 0, 128, 512, 4096]),
        full_attn_layers=rng.choice([None, -1, 0, rng.randint(1, 32)]),
        recurrent_state_bytes=rng.choice([-100, 0, rng.randint(1, 200_000_000)]),
        kv_lora_rank=rng.choice([-1, 0, 512]),
        qk_rope_head_dim=rng.choice([-1, 0, 64]),
        shared_weight_ratio=_rand_float(rng, -0.5, 1.5, spicy=False),
        n_experts=rng.choice([-2, 0, 8, 64, 128]),
        n_experts_used=rng.choice([-2, 0, 2, 8, 256]),
        unstreamed_bytes=rng.choice([-100, 0, rng.randint(1, 50 * GB)]),
        routed_expert_bytes=rng.choice([-100, 0, rng.randint(1, 150 * GB)]),
        shared_kv_layers=rng.choice([-1, 0, 18]),
        num_loops=rng.choice([-2, 0, 1, 2, 4]),
    )


def fuzz_solver(runs: int, rng: random.Random) -> list[str]:
    failures: list[str] = []
    for i in range(runs):
        rig = _rand_rig(rng, i)
        card = _rand_card(rng, i)
        ctx = rng.choice([-100, 0, 512, 16384, 131072, 10_000_000])
        kv = rng.choice(KV_SPECS)
        spill = rng.choice([None, -1.0, 0.0, 4.0, float("nan"), float("inf")])
        slots = rng.choice([-3, 0, 1, 4, 100])
        inc_mm = rng.choice([True, False])
        moe_mode = rng.choice(["static", "dynamic_cache"])
        moe_cpu_share = rng.choice([None, -1.0, 0.0, 0.5, 0.9, 1.5, float("nan"), float("inf")])
        try:
            r = evaluate_model(
                rig,
                card,
                ctx_target=ctx,
                kv_quant=kv,
                include_mmproj=inc_mm,
                max_ram_spill_gib=spill,
                concurrent_slots=slots,
                moe_mode=moe_mode,
                moe_cpu_share=moe_cpu_share,
            )
            assert r.tier in VALID_TIERS, f"bad tier {r.tier}"
            assert r.weights_gib >= 0.0, f"negative weights_gib {r.weights_gib}"
            assert r.kv_gib >= 0.0, f"negative kv_gib {r.kv_gib}"
            assert r.ram_spill_gib >= 0.0, f"negative ram_spill_gib {r.ram_spill_gib}"
            assert r.ctx_target >= 0, f"negative ctx_target {r.ctx_target}"
            assert math.isfinite(r.est_tps) and r.est_tps >= 0.0, f"bad est_tps {r.est_tps}"
            assert math.isfinite(r.est_tps_d0) and r.est_tps_d0 >= 0.0, f"bad est_tps_d0 {r.est_tps_d0}"
            if r.moe_cache_est_tps is not None:
                assert math.isfinite(r.moe_cache_est_tps) and r.moe_cache_est_tps >= 0.0, (
                    f"bad moe_cache_est_tps {r.moe_cache_est_tps}"
                )
            if r.moe_cache_cpu_share is not None:
                assert math.isfinite(r.moe_cache_cpu_share) and 0.0 <= r.moe_cache_cpu_share <= 1.0, (
                    f"bad moe_cache_cpu_share {r.moe_cache_cpu_share}"
                )
            if r.tier == "SWAP_OOM":
                assert not r.runnable and r.est_tps == 0.0, f"SWAP_OOM runnable={r.runnable} est_tps={r.est_tps}"
            assert r.max_ctx_hybrid >= r.max_ctx_zero_offload >= 0, (
                f"max_ctx monotonicity broken: {r.max_ctx_hybrid} < {r.max_ctx_zero_offload}"
            )
        except Exception as exc:
            failures.append(f"solver run #{i}: {type(exc).__name__}: {exc}")
            if len(failures) >= 10:
                break
    return failures


def _base_valid_gguf() -> bytearray:
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 1))
    key = b"general.architecture"
    val = b"dense"
    buf += struct.pack("<Q", len(key)) + key + struct.pack("<I", 8) + struct.pack("<Q", len(val)) + val
    tname = b"token_embd.weight"
    buf += struct.pack("<Q", len(tname)) + tname + struct.pack("<IQQIQ", 2, 32, 32, 0, 0)
    return buf


def fuzz_gguf(runs: int, rng: random.Random) -> list[str]:
    failures: list[str] = []
    base = _base_valid_gguf()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fuzz.gguf"
        for i in range(runs):
            mode = i % 3
            if mode == 0:
                # Random garbage bytes
                data = rng.randbytes(rng.randint(0, 256))
            elif mode == 1:
                # Bit-flip mutation of a valid GGUF header
                mut = bytearray(base)
                for _ in range(rng.randint(1, 5)):
                    idx = rng.randrange(len(mut))
                    mut[idx] ^= rng.randint(1, 255)
                data = bytes(mut)
            else:
                # Crafted wild header fields
                ver = rng.choice([0, 1, 2, 3, 4, 999])
                tc = rng.choice([0, 1, 100, 1 << 32, 1 << 60])
                kc = rng.choice([0, 1, 100, 1 << 32, 1 << 60])
                data = b"GGUF" + struct.pack("<IQQ", ver, tc, kc) + rng.randbytes(rng.randint(0, 64))

            path.write_bytes(data)
            try:
                card = card_from_gguf(path)
                assert card.unstreamed_bytes <= card.file_size_bytes, "unstreamed_bytes overflow"
                assert card.routed_expert_bytes <= card.file_size_bytes, "routed_expert_bytes overflow"
            except ValueError:
                pass  # Expected clean rejection for malformed GGUF.
            except Exception as exc:
                failures.append(f"gguf run #{i} (mode={mode}): {type(exc).__name__}: {exc}")
                if len(failures) >= 10:
                    break
    return failures


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Randomized fuzzer for Maxime.")
    p.add_argument("--runs", type=int, default=500, help="Number of solver fuzz runs (default: 500).")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility (default: 42).")
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    gguf_runs = max(1, args.runs // 2)
    solver_failures = fuzz_solver(args.runs, rng)
    gguf_failures = fuzz_gguf(gguf_runs, rng)
    all_failures = solver_failures + gguf_failures

    if all_failures:
        print(f"FAIL (seed={args.seed}): {len(all_failures)} failure(s):")
        for msg in all_failures:
            print(f"  - {msg}")
        return 1

    print(f"PASS (seed={args.seed}): {args.runs} rig/model runs + {gguf_runs} GGUF mutations, 0 failures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
