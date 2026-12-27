"""Unit and end-to-end tests for Maxime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from maxime import (
    ARCH_HANDLERS,
    GB,
    GIB,
    KV_BYTES,
    ArchMetrics,
    Device,
    HostRAM,
    ModelCard,
    Rig,
    calc_arch_metrics,
    card_from_gguf,
    evaluate_model,
    load_cards,
    load_rig,
    register_arch,
    sanity_check_card,
)
from maxime.solver import parse_kv_quant

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _write_gguf_str(buf: bytearray, s: str) -> None:
    enc = s.encode("utf-8")
    buf += struct.pack("<Q", len(enc))
    buf += enc


def _build_synthetic_gguf(
    path: Path,
    arch: str,
    name: str,
    kvs: dict[str, tuple[int, object]],
    tensors: list[tuple[str, list[int]]],
    pad_bytes: int = 0,
) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)  # GGUF v3
    buf += struct.pack("<Q", len(tensors))
    all_kvs: dict[str, tuple[int, object]] = {
        "general.architecture": (8, arch),
        "general.name": (8, name),
        **kvs,
    }
    buf += struct.pack("<Q", len(all_kvs))
    for k, (vtype, val) in all_kvs.items():
        _write_gguf_str(buf, k)
        buf += struct.pack("<I", vtype)
        if vtype == 4:
            buf += struct.pack("<I", int(val))
        elif vtype == 8:
            _write_gguf_str(buf, str(val))
        elif vtype == 9:
            elem_type, items = val  # type: ignore[misc]
            buf += struct.pack("<I", elem_type)
            buf += struct.pack("<Q", len(items))
            for item in items:
                if elem_type == 8:
                    _write_gguf_str(buf, str(item))
                elif elem_type == 4:
                    buf += struct.pack("<I", int(item))
                elif elem_type == 7:
                    buf += struct.pack("<?", bool(item))
        else:
            raise AssertionError(f"Unsupported test vtype {vtype}")
    for tname, dims in tensors:
        _write_gguf_str(buf, tname)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", 0)  # ggml_type F32
        buf += struct.pack("<Q", 0)  # offset
    if pad_bytes > 0:
        buf += b"\x00" * pad_bytes
    path.write_bytes(bytes(buf))


class TestMaximeUnits(unittest.TestCase):
    def test_gb_vs_gib_and_kv_quant(self) -> None:
        self.assertEqual(GB, 1_000_000_000)
        self.assertEqual(GIB, 1_073_741_824)
        self.assertAlmostEqual(KV_BYTES["q8_0"], 34 / 32)
        self.assertAlmostEqual(KV_BYTES["q4_0"], 18 / 32)
        self.assertEqual(parse_kv_quant("q8_0/q4_0"), (1.0625, 0.5625))
        self.assertEqual(parse_kv_quant("f16"), (2.0, 2.0))
        with self.assertRaises(ValueError):
            parse_kv_quant("int3")

    def test_sanity_check_catches_broken_528k_card(self) -> None:
        bad = ModelCard(
            name="Broken-528K",
            arch="dense",
            file_size_bytes=3_200_000_000,
            total_params=528_000,
            n_layers=32,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=8192,
        )
        warns = sanity_check_card(bad)
        self.assertTrue(any("bits-per-weight" in w for w in warns))

    def test_all_five_architectures_and_custom_register(self) -> None:
        dense = ModelCard("d", "dense", 5 * GB, 8_000_000_000, 32, 8, 128, 32768)
        m_dense, w_dense = calc_arch_metrics(dense, 8192, 1.0, 1.0)
        self.assertEqual(w_dense, [])
        self.assertEqual(m_dense.kv_bytes, 32 * 8 * (128 + 128) * 8192)
        self.assertEqual(m_dense.active_weight_bytes, dense.file_size_bytes)

        moe = ModelCard(
            "m", "moe", 18 * GB, 30_000_000_000, 48, 4, 128, 32768, active_params=3_000_000_000
        )
        m_moe, _ = calc_arch_metrics(moe, 8192, 1.0, 1.0)
        self.assertEqual(m_moe.active_weight_bytes, int(18 * GB * 0.1))

        swa = ModelCard(
            "s", "swa", 5 * GB, 9_000_000_000, 42, 8, 256, 65536, swa_layers=21, swa_window=4096
        )
        m_swa, _ = calc_arch_metrics(swa, 16384, 1.0, 1.0)
        expected_swa = 8 * 512 * (21 * 16384 + 21 * 4096)
        self.assertEqual(m_swa.kv_bytes, expected_swa)

        hyb = ModelCard(
            "h",
            "hybrid_linear",
            5 * GB,
            9_000_000_000,
            32,
            4,
            128,
            65536,
            full_attn_layers=8,
            recurrent_state_bytes=64 * 1024 * 1024,
        )
        m_hyb, _ = calc_arch_metrics(hyb, 8192, 1.0, 1.0)
        self.assertEqual(m_hyb.kv_bytes, 8 * 4 * 256 * 8192)
        self.assertEqual(m_hyb.fixed_state_bytes, 64 * 1024 * 1024)

        mla = ModelCard(
            "l",
            "mla",
            10 * GB,
            16_000_000_000,
            27,
            16,
            128,
            65536,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            n_experts=64,
            n_experts_used=6,
            shared_weight_ratio=0.15,
        )
        m_mla, _ = calc_arch_metrics(mla, 8192, 1.0, 1.0)
        self.assertEqual(m_mla.kv_bytes, 27 * (512 + 64) * 8192)
        self.assertLess(m_mla.active_weight_bytes, mla.file_size_bytes)

        # Unknown arch falls back to dense with warning.
        unk = ModelCard("u", "nonexistent_arch", 5 * GB, 8_000_000_000, 32, 8, 128, 8192)
        m_unk, w_unk = calc_arch_metrics(unk, 1024, 1.0, 1.0)
        self.assertEqual(m_unk.kv_bytes, 32 * 8 * 256 * 1024)
        self.assertTrue(len(w_unk) == 1)

        # Custom arch registration at runtime.
        register_arch(
            "test_tiny",
            lambda card, ctx, k, v: ArchMetrics(kv_bytes=ctx, fixed_state_bytes=0, active_weight_bytes=card.file_size_bytes // 2),
        )
        try:
            self.assertIn("test_tiny", ARCH_HANDLERS)
            custom = ModelCard("c", "test_tiny", 4 * GB, 8_000_000_000, 32, 8, 128, 8192)
            m_c, w_c = calc_arch_metrics(custom, 2048, 1.0, 1.0)
            self.assertEqual(w_c, [])
            self.assertEqual(m_c.kv_bytes, 2048)
            self.assertEqual(m_c.active_weight_bytes, 2 * GB)
        finally:
            ARCH_HANDLERS.pop("test_tiny", None)

    def test_single_gpu_tiers_and_llmfit_30b_oom(self) -> None:
        rtx4050 = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        cards = {c.name: c for c in load_cards(EXAMPLES_DIR / "models.json")}

        rep_8b = evaluate_model(rtx4050, cards["Llama-3.1-8B-Q4_K_M"], ctx_target=4096, kv_quant="q8_0/q8_0")
        self.assertEqual(rep_8b.tier, "ZERO_OFFLOAD")
        self.assertTrue(rep_8b.runnable)

        # 30B-A3B (~17.28 GiB) on 5.5 GiB usable VRAM + 10.94 GiB usable RAM = 16.44 GiB -> SWAP_OOM!
        rep_30b = evaluate_model(rtx4050, cards["Qwen3-30B-A3B-Q4_K_M"], ctx_target=8192, kv_quant="q8_0/q8_0")
        self.assertEqual(rep_30b.tier, "SWAP_OOM")
        self.assertFalse(rep_30b.runnable)
        self.assertEqual(rep_30b.est_tps, 0.0)
        self.assertEqual(rep_30b.bottleneck, "RAM-Cap")

        # On RTX 3090 (22.5 GiB usable VRAM), 30B-A3B fits ZERO_OFFLOAD; 70B Q4 spills SAFE_HYBRID or SWAP_OOM.
        rtx3090 = load_rig(EXAMPLES_DIR / "rtx3090_32gb_win.json")
        rep_30b_3090 = evaluate_model(rtx3090, cards["Qwen3-30B-A3B-Q4_K_M"], ctx_target=8192)
        self.assertEqual(rep_30b_3090.tier, "ZERO_OFFLOAD")

        rep_70b_3090 = evaluate_model(rtx3090, cards["Llama-3.1-70B-Q4_K_M"], ctx_target=8192)
        self.assertEqual(rep_70b_3090.tier, "SAFE_HYBRID")
        self.assertTrue(rep_70b_3090.runnable)
        self.assertGreater(rep_70b_3090.ram_spill_gib, 0.0)

    def test_max_ram_spill_zero_forces_swap_oom(self) -> None:
        rtx3090 = load_rig(EXAMPLES_DIR / "rtx3090_32gb_win.json")
        cards = {c.name: c for c in load_cards(EXAMPLES_DIR / "models.json")}
        rep = evaluate_model(rtx3090, cards["Llama-3.1-70B-Q4_K_M"], ctx_target=8192, max_ram_spill_gib=0.0)
        self.assertEqual(rep.tier, "SWAP_OOM")
        self.assertFalse(rep.runnable)
        self.assertEqual(rep.bottleneck, "VRAM-Cap")

    def test_moe_hybrid_shared_ratio_guard_charges_dram(self) -> None:
        # 18 GB MoE with active_params/total_params=0.10 but shared_weight_ratio=0.15 (>= 0.10)
        # on a 6 GB GPU + 32 GB RAM must still charge DRAM traffic for spilled weights.
        rig = Rig(
            name="SmallGPU-BigRAM",
            host_ram=HostRAM(total_gib=32.0, usable_gib=28.0, bw_gbs=40.0, os_reserve_gib=4.0),
            devices=[Device("SmallGPU", "CUDA", total_gib=6.0, usable_gib=6.0, bw_gbs=200.0)],
        )
        moe = ModelCard(
            name="OverShared-MoE",
            arch="moe",
            file_size_bytes=18 * GB,
            total_params=30_000_000_000,
            active_params=3_000_000_000,
            n_layers=48,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=32768,
            shared_weight_ratio=0.15,
            n_experts=128,
            n_experts_used=8,
        )
        rep = evaluate_model(rig, moe, ctx_target=4096)
        self.assertEqual(rep.tier, "SAFE_HYBRID")
        self.assertGreater(rep.est_tps, 0.0)
        self.assertEqual(rep.bottleneck, "DRAM-BW")

    def test_multi_gpu_fits_70b_zero_offload(self) -> None:
        dual = load_rig(EXAMPLES_DIR / "dual_3090_server.json")
        cards = {c.name: c for c in load_cards(EXAMPLES_DIR / "models.json")}
        rep = evaluate_model(dual, cards["Llama-3.1-70B-Q4_K_M"], ctx_target=16384, kv_quant="q8_0/q8_0")
        self.assertEqual(rep.tier, "ZERO_OFFLOAD")
        self.assertTrue(rep.runnable)
        self.assertEqual(rep.ram_spill_gib, 0.0)
        self.assertEqual(len([a for a in rep.gpu_allocations if a["used_gib"] > 0]), 2)

    def test_unified_memory_no_double_counting(self) -> None:
        mac = load_rig(EXAMPLES_DIR / "mac_m3_max_64gb.json")
        # 55 GiB model exceeds 52 GiB usable unified RAM even though GPU cap is 48 GiB.
        huge = ModelCard(
            name="Huge-55GiB",
            arch="dense",
            file_size_bytes=55 * GIB,
            total_params=90_000_000_000,
            n_layers=80,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=8192,
        )
        rep = evaluate_model(mac, huge, ctx_target=2048)
        self.assertEqual(rep.tier, "SWAP_OOM")
        self.assertFalse(rep.runnable)
        self.assertLess(rep.ram_headroom_gib, 0.0)

        # 30 GiB model fits inside unified RAM with headroom = 52 - (30 + kv + scratch).
        mid = ModelCard(
            name="Mid-30GiB",
            arch="dense",
            file_size_bytes=30 * GIB,
            total_params=50_000_000_000,
            n_layers=64,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=16384,
        )
        rep_mid = evaluate_model(mac, mid, ctx_target=4096)
        self.assertEqual(rep_mid.tier, "ZERO_OFFLOAD")
        self.assertAlmostEqual(
            rep_mid.ram_headroom_gib,
            mac.host_ram.usable_gib - (rep_mid.weights_gib + rep_mid.kv_gib + rep_mid.scratch_gib),
            delta=0.05,
        )

    def test_max_ctx_monotonicity(self) -> None:
        rtx3090 = load_rig(EXAMPLES_DIR / "rtx3090_32gb_win.json")
        cards = {c.name: c for c in load_cards(EXAMPLES_DIR / "models.json")}
        for card in cards.values():
            rep = evaluate_model(rtx3090, card, ctx_target=8192)
            self.assertLessEqual(rep.max_ctx_zero_offload, rep.max_ctx_hybrid)
            self.assertLessEqual(rep.max_ctx_hybrid, card.max_ctx)

    def test_synthetic_gguf_v3_dense_and_moe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dense_path = Path(tmp) / "tiny_dense.gguf"
            _build_synthetic_gguf(
                dense_path,
                arch="llama",
                name="Tiny-Dense-Test",
                kvs={
                    "llama.block_count": (4, 16),
                    "llama.attention.head_count": (4, 16),
                    "llama.attention.head_count_kv": (4, 4),
                    "llama.embedding_length": (4, 2048),
                    "llama.context_length": (4, 8192),
                    "tokenizer.ggml.tokens": (9, (8, [f"tok{i}" for i in range(100)])),
                },
                tensors=[
                    ("tok_embd.weight", [32000, 2048]),
                    ("blk.0.attn_q.weight", [2048, 2048]),
                ],
                pad_bytes=4096,
            )
            dc = card_from_gguf(dense_path)
            self.assertEqual(dc.arch, "dense")
            self.assertEqual(dc.name, "Tiny-Dense-Test")
            self.assertEqual(dc.n_layers, 16)
            self.assertEqual(dc.n_heads_kv, 4)
            self.assertEqual(dc.head_dim_k, 128)
            self.assertEqual(dc.max_ctx, 8192)
            self.assertEqual(dc.total_params, 32000 * 2048 + 2048 * 2048)
            self.assertEqual(dc.file_size_bytes, os.path.getsize(dense_path))

            moe_path = Path(tmp) / "tiny_moe.gguf"
            _build_synthetic_gguf(
                moe_path,
                arch="qwen2moe",
                name="Tiny-MoE-Test",
                kvs={
                    "qwen2moe.block_count": (4, 24),
                    "qwen2moe.attention.head_count": (4, 16),
                    "qwen2moe.attention.head_count_kv": (4, 4),
                    "qwen2moe.embedding_length": (4, 2048),
                    "qwen2moe.context_length": (4, 32768),
                    "qwen2moe.expert_count": (4, 64),
                    "qwen2moe.expert_used_count": (4, 4),
                },
                tensors=[("blk.0.ffn_gate_exps.weight", [2048, 512, 64])],
            )
            mc = card_from_gguf(moe_path)
            self.assertEqual(mc.arch, "moe")
            self.assertEqual(mc.n_experts, 64)
            self.assertEqual(mc.n_experts_used, 4)
            self.assertEqual(mc.total_params, 2048 * 512 * 64)

            arr80_path = Path(tmp) / "dense_80l.gguf"
            _build_synthetic_gguf(
                arr80_path,
                arch="llama",
                name="Dense-80L-KV-Array",
                kvs={
                    "llama.block_count": (4, 80),
                    "llama.attention.head_count": (4, 64),
                    "llama.attention.head_count_kv": (9, (4, [8] * 80)),
                    "llama.attention.value_length": (4, 0),
                    "llama.embedding_length": (4, 8192),
                    "llama.context_length": (4, 131072),
                },
                tensors=[("tok_embd.weight", [128256, 8192])],
            )
            ac = card_from_gguf(arr80_path)
            self.assertEqual(ac.n_layers, 80)
            self.assertEqual(ac.n_heads_kv, 8)
            self.assertIsNone(ac.head_dim_v)

            generic_path = Path(tmp) / "Qwensploit-V2-4B.gguf"
            _build_synthetic_gguf(
                generic_path,
                arch="llama",
                name="Model",
                kvs={
                    "llama.block_count": (4, 32),
                    "llama.attention.head_count": (4, 32),
                    "llama.attention.head_count_kv": (4, 8),
                    "llama.embedding_length": (4, 2560),
                    "llama.context_length": (4, 32768),
                },
                tensors=[("token_embd.weight", [32000, 2560])],
            )
            gc = card_from_gguf(generic_path)
            self.assertEqual(gc.name, "Qwensploit-V2-4B")

    def test_rig_json_roundtrip(self) -> None:
        orig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        rebuilt = Rig.from_dict(json.loads(json.dumps(orig.to_dict())))
        self.assertEqual(orig, rebuilt)

    def test_cli_end_to_end(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent.parent)

        p1 = subprocess.run(
            [
                sys.executable,
                "-m",
                "maxime",
                "--rig",
                str(EXAMPLES_DIR / "rtx3090_32gb_win.json"),
                "--models",
                str(EXAMPLES_DIR / "models.json"),
                "--json",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        data = json.loads(p1.stdout)
        self.assertEqual(data["rig"]["name"], "RTX-3090-32GB-Win")
        self.assertEqual(len(data["reports"]), 7)

        p2 = subprocess.run(
            [sys.executable, "-m", "maxime", "--probe-rig"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertIn("Rig:", p2.stdout)

        p3 = subprocess.run(
            [sys.executable, "-m", "maxime", "--probe-rig", "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            tf.write(p3.stdout)
            rig_tmp = Path(tf.name)
        try:
            probed = load_rig(rig_tmp)
            self.assertTrue(bool(probed.name))
            self.assertGreater(probed.host_ram.total_gib, 0.0)
        finally:
            rig_tmp.unlink(missing_ok=True)

    def test_unstreamed_and_looped_physics(self) -> None:
        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        base_card = ModelCard(
            name="Dense-Test",
            arch="dense",
            file_size_bytes=4 * GB,
            total_params=7_000_000_000,
            n_layers=28,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=32768,
        )
        r_tied = evaluate_model(rig, base_card, ctx_target=8192, kv_quant="q8_0/q4_0")
        untied_card = ModelCard(**{**base_card.to_dict(), "unstreamed_bytes": 500_000_000})
        r_untied = evaluate_model(rig, untied_card, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertGreater(r_untied.theo_tps_d0, r_tied.theo_tps_d0)
        self.assertGreaterEqual(r_untied.est_tps_d0, r_untied.est_tps)

        looped_card = ModelCard(**{**base_card.to_dict(), "arch": "looped", "num_loops": 2})
        r_looped = evaluate_model(rig, looped_card, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertAlmostEqual(r_looped.theo_tps_d0 * 2.0, r_tied.theo_tps_d0, delta=0.5)
        self.assertAlmostEqual(r_looped.kv_gib, r_tied.kv_gib * 2.0, delta=0.01)

    def test_gguf_hybrid_swa_and_zero_kv_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Per-layer head_count_kv with zeros (Granite / LFM2.5 style)
            granite_path = Path(tmp) / "granite_synth.gguf"
            kv_arr = [4 if i in (5, 15, 25, 35) else 0 for i in range(40)]
            _build_synthetic_gguf(
                granite_path,
                arch="granitehybrid",
                name="abcdef0123456789abcdef0123456789",  # hex hash -> fallback to stem
                kvs={
                    "granitehybrid.block_count": (4, 40),
                    "granitehybrid.attention.head_count": (4, 12),
                    "granitehybrid.attention.head_count_kv": (9, (4, kv_arr)),
                    "granitehybrid.embedding_length": (4, 1536),
                    "granitehybrid.expert_count": (4, 64),
                    "granitehybrid.expert_used_count": (4, 6),
                    "granitehybrid.ssm.state_size": (4, 128),
                    "granitehybrid.ssm.inner_size": (4, 3072),
                    "granitehybrid.context_length": (4, 131072),
                },
                tensors=[
                    ("token_embd.weight", [32000, 1536]),
                    ("blk.0.ffn_gate_exps.weight", [1536, 512, 64]),
                ],
            )
            gc = card_from_gguf(granite_path)
            self.assertEqual(gc.name, "granite_synth")
            self.assertEqual(gc.arch, "moe")
            self.assertEqual(gc.full_attn_layers, 4)
            self.assertEqual(gc.n_heads_kv, 4)
            self.assertGreater(gc.recurrent_state_bytes, 0)

            # 2) Qwen3.5 full_attention_interval + SSM state + nextn
            qwen35_path = Path(tmp) / "qwen35_synth.gguf"
            _build_synthetic_gguf(
                qwen35_path,
                arch="qwen35",
                name="Qwen3.5-9B-Synth",
                kvs={
                    "qwen35.block_count": (4, 33),
                    "qwen35.nextn_predict_layers": (4, 1),
                    "qwen35.full_attention_interval": (4, 4),
                    "qwen35.attention.head_count": (4, 16),
                    "qwen35.attention.head_count_kv": (4, 4),
                    "qwen35.attention.key_length": (4, 256),
                    "qwen35.attention.value_length": (4, 256),
                    "qwen35.ssm.state_size": (4, 128),
                    "qwen35.ssm.inner_size": (4, 4096),
                    "qwen35.context_length": (4, 262144),
                },
                tensors=[("token_embd.weight", [151936, 4096]), ("output.weight", [151936, 4096])],
            )
            qc = card_from_gguf(qwen35_path)
            self.assertEqual(qc.arch, "hybrid_linear")
            self.assertEqual(qc.full_attn_layers, 8)
            self.assertEqual(qc.recurrent_state_bytes, 24 * 4096 * 128 * 4)

            # 3) Gemma-4 sliding_window_pattern + shared_kv_layers
            gemma4_path = Path(tmp) / "gemma4_synth.gguf"
            pat = [True, True, True, True, True, False] * 7
            _build_synthetic_gguf(
                gemma4_path,
                arch="gemma4",
                name="Gemma-4-Synth",
                kvs={
                    "gemma4.block_count": (4, 42),
                    "gemma4.attention.head_count": (4, 8),
                    "gemma4.attention.head_count_kv": (4, 2),
                    "gemma4.attention.key_length": (4, 512),
                    "gemma4.attention.value_length": (4, 512),
                    "gemma4.attention.key_length_swa": (4, 256),
                    "gemma4.attention.value_length_swa": (4, 256),
                    "gemma4.attention.sliding_window": (4, 512),
                    "gemma4.attention.sliding_window_pattern": (9, (7, pat)),
                    "gemma4.attention.shared_kv_layers": (4, 18),
                    "gemma4.context_length": (4, 131072),
                },
                tensors=[("token_embd.weight", [256000, 2560])],
            )
            g4 = card_from_gguf(gemma4_path)
            self.assertEqual(g4.arch, "swa")
            self.assertEqual(g4.swa_layers, 35)
            self.assertEqual(g4.full_attn_layers, 7)
            self.assertEqual(g4.shared_kv_layers, 18)
            self.assertEqual(g4.swa_head_dim_k, 256)

    def test_cli_multiple_models_args(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent.parent)
        with tempfile.TemporaryDirectory() as tmp:
            cards = json.loads((EXAMPLES_DIR / "models.json").read_text(encoding="utf-8"))
            c1 = Path(tmp) / "m1.json"
            c2 = Path(tmp) / "m2.json"
            c1.write_text(json.dumps(cards[0]), encoding="utf-8")
            c2.write_text(json.dumps(cards[1]), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxime",
                    "--rig",
                    str(EXAMPLES_DIR / "rtx3090_32gb_win.json"),
                    "--models",
                    str(c1),
                    str(c2),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            self.assertIn("D0 t/s", proc.stdout)
            self.assertIn("Ctx t/s", proc.stdout)
            self.assertIn(cards[0]["name"][:20], proc.stdout)
            self.assertIn(cards[1]["name"][:20], proc.stdout)

    def test_moe_hybrid_pins_kv_first_and_dispatch_warning(self) -> None:
        from maxime.probe import _pcie_bw_from_link

        # PCIe Gen 4 x8 sustained DMA ~ 1.969 * 8 * 0.75 = 11.81 GB/s
        self.assertAlmostEqual(_pcie_bw_from_link(4, 8), 11.81, delta=0.05)

        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        big_moe = ModelCard(
            name="Big-MoE-Hybrid",
            arch="moe",
            file_size_bytes=12 * GB,
            total_params=30_000_000_000,
            active_params=3_000_000_000,
            n_layers=40,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=65536,
            n_experts=64,
            n_experts_used=12,
            routed_expert_bytes=10 * GB,
        )
        rep = evaluate_model(rig, big_moe, ctx_target=16384, kv_quant="q8_0/q4_0")
        self.assertEqual(rep.tier, "SAFE_HYBRID")
        self.assertGreater(rep.gpu_allocations[0]["kv_gib"], 0.0)
        self.assertAlmostEqual(rep.gpu_allocations[0]["kv_gib"], rep.kv_gib, delta=0.01)
        self.assertEqual(rep.bottleneck, "DRAM-BW")

        tiny_moe = ModelCard(
            name="Tiny-Active-MoE",
            arch="moe",
            file_size_bytes=4 * GB,
            total_params=7_000_000_000,
            active_params=1_000_000_000,
            n_layers=40,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=131072,
            n_experts=64,
            n_experts_used=6,
            routed_expert_bytes=int(3.2 * GB),
        )
        rep_tiny = evaluate_model(rig, tiny_moe, ctx_target=16384, kv_quant="q8_0/q4_0")
        self.assertTrue(any("<1.5 GB/tok" in w for w in rep_tiny.warnings))

    def test_gpu_specs_and_init_rig_interactive(self) -> None:
        from maxime.probe import _guess_bw_gbs, init_rig_interactive, load_gpu_specs

        gpus, presets = load_gpu_specs()
        self.assertGreater(len(gpus), 20)
        self.assertGreaterEqual(len(presets), 4)
        self.assertEqual(_guess_bw_gbs("NVIDIA GeForce RTX 4050 Laptop GPU"), (192.0, True))
        self.assertEqual(_guess_bw_gbs("NVIDIA GeForce RTX 5090"), (1792.0, True))
        self.assertEqual(_guess_bw_gbs("Apple M4 Max"), (546.0, True))
        self.assertEqual(_guess_bw_gbs("AMD Radeon RX 7900 XTX"), (960.0, True))

        # Feed fake answers: custom rig name, preset "2" (DDR5-4800 = 51.5 GB/s), custom GPU bw "320"
        answers = iter(["My-Test-Rig", "2", "320", ""])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "rig.json"
            rig, saved_path = init_rig_interactive(
                output_path=out_path,
                input_fn=lambda _prompt: next(answers, ""),
                output_fn=lambda _msg: None,
            )
            self.assertEqual(saved_path, out_path)
            self.assertEqual(rig.name, "My-Test-Rig")
            self.assertEqual(rig.host_ram.bw_gbs, 51.5)
            reloaded = load_rig(out_path)
            self.assertEqual(reloaded, rig)
            discrete = [d for d in reloaded.devices if not (d.unified and d.backend == "Vulkan")]
            if discrete:
                self.assertEqual(discrete[0].bw_gbs, 320.0)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent.parent)
        ver = subprocess.run(
            [sys.executable, "-m", "maxime", "--version"],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        self.assertIn("0.5.0", ver.stdout)

    def test_tinkerman_fuzz_regressions(self) -> None:
        import math
        from maxime.probe import _parse_positive_float, init_rig_interactive

        # 1) Corrupt GGUFs raise clean ValueError (never MemoryError / RecursionError / petabytes).
        with tempfile.TemporaryDirectory() as tmp:
            bad_str = Path(tmp) / "bad_str.gguf"
            bad_str.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 60))
            with self.assertRaises(ValueError):
                card_from_gguf(bad_str)

            bad_arr = Path(tmp) / "bad_arr.gguf"
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            _write_gguf_str(buf, "x")
            buf += struct.pack("<IIQ", 9, 4, 1 << 63)
            bad_arr.write_bytes(bytes(buf))
            with self.assertRaises(ValueError):
                card_from_gguf(bad_arr)

            deep_arr = Path(tmp) / "deep_arr.gguf"
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
            _write_gguf_str(buf, "x")
            buf += struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 50 + struct.pack("<IQI", 4, 1, 42)
            deep_arr.write_bytes(bytes(buf))
            with self.assertRaises(ValueError):
                card_from_gguf(deep_arr)

            # Out-of-bounds tensor offsets and non-numeric / negative alignment clamp safely.
            oob = Path(tmp) / "oob.gguf"
            buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 3, 3))
            _write_gguf_str(buf, "general.architecture")
            buf += struct.pack("<I", 8)
            _write_gguf_str(buf, "dense")
            _write_gguf_str(buf, "general.alignment")
            buf += struct.pack("<Ii", 5, -32)
            _write_gguf_str(buf, "dense.block_count")
            buf += struct.pack("<I", 8)
            _write_gguf_str(buf, "abc")
            for name, off in [("token_embd.weight", 500), ("output.weight", 100), ("blk.0.ffn_gate_exps.weight", 1 << 50)]:
                _write_gguf_str(buf, name)
                buf += struct.pack("<IQIQ", 1, 4, 0, off)
            oob.write_bytes(bytes(buf))
            oc = card_from_gguf(oob)
            self.assertLessEqual(oc.unstreamed_bytes, oc.file_size_bytes)
            self.assertLessEqual(oc.routed_expert_bytes, oc.file_size_bytes)

        # 2) Mixed discrete dGPU + unified APU reports SAFE_HYBRID & ram_spill_gib > 0 & DRAM-BW.
        mixed_rig = Rig(
            name="Mixed-15ARH7",
            host_ram=HostRAM(total_gib=15.0, usable_gib=10.0, bw_gbs=50.0, efficiency=0.9),
            devices=[
                Device(name="dGPU", backend="CUDA", total_gib=6.0, usable_gib=5.5, bw_gbs=192.0, unified=False, pcie_bw_gbs=10.5, efficiency=0.9),
                Device(name="APU", backend="Vulkan", total_gib=9.0, usable_gib=9.0, bw_gbs=50.0, unified=True, pcie_bw_gbs=50.0, efficiency=0.9),
            ],
        )
        m8 = ModelCard(
            name="Dense-8G",
            arch="dense",
            file_size_bytes=8 * GB,
            total_params=14_000_000_000,
            n_layers=40,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=32768,
        )
        rm = evaluate_model(mixed_rig, m8, ctx_target=4096, kv_quant="q8_0/q4_0")
        self.assertEqual(rm.tier, "SAFE_HYBRID")
        self.assertGreater(rm.ram_spill_gib, 0.0)
        self.assertEqual(rm.bottleneck, "DRAM-BW")

        # 3) Negative / non-finite values handled safely.
        bad_card = ModelCard(
            name="Bad-Neg",
            arch="moe",
            file_size_bytes=-10 * GB,
            total_params=7_000_000_000,
            active_params=-1_000_000_000,
            n_layers=28,
            n_heads_kv=-4,
            head_dim_k=-128,
            max_ctx=4096,
            mmproj_bytes=-1 * GB,
        )
        rb = evaluate_model(mixed_rig, bad_card, ctx_target=-100, kv_quant="q8_0/q4_0", include_mmproj=True)
        self.assertEqual(rb.weights_gib, 0.0)
        self.assertGreaterEqual(rb.kv_gib, 0.0)
        self.assertEqual(rb.ctx_target, 0)
        self.assertLess(rb.est_tps_d0, 1000.0)
        with self.assertRaises(ValueError):
            calc_arch_metrics(m8, 1024, float("nan"), 1.0)
        self.assertIsNone(_parse_positive_float("inf"))
        self.assertIsNone(_parse_positive_float("nan"))

        # 4) --init-rig handles EOF cleanly and writes finite JSON.
        def _eof(_msg: str) -> str:
            raise EOFError

        with tempfile.TemporaryDirectory() as tmp:
            out_rig = Path(tmp) / "eof_rig.json"
            rig_eof, _ = init_rig_interactive(output_path=out_rig, input_fn=_eof, output_fn=lambda _m: None)
            self.assertTrue(math.isfinite(rig_eof.host_ram.bw_gbs))
            self.assertTrue(out_rig.is_file())

        # 5) CLI returns exit code 2 cleanly without Python traceback on bad input.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent.parent)
        bad_cli = subprocess.run(
            [sys.executable, "-m", "maxime", "--rig", str(EXAMPLES_DIR / "rtx3090_32gb_win.json"), "--from-gguf", "/nonexistent/nope.gguf"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(bad_cli.returncode, 2)
        self.assertIn("Error:", bad_cli.stderr)
        self.assertNotIn("Traceback", bad_cli.stderr)

    def test_v030_physics_upgrades(self) -> None:
        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")

        # 1) MLA + MoE combined KV uses latent dim instead of full n_heads_kv * head_dim_k.
        mla_moe = ModelCard(
            name="MLA-MoE",
            arch="moe",
            file_size_bytes=12 * GB,
            total_params=20_000_000_000,
            active_params=2_000_000_000,
            n_layers=32,
            n_heads_kv=8,
            head_dim_k=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            max_ctx=131072,
            n_experts=64,
            n_experts_used=6,
            routed_expert_bytes=10 * GB,
        )
        m_moe, _ = calc_arch_metrics(mla_moe, 16384, KV_BYTES["q8_0"], KV_BYTES["q4_0"])
        m_mla, _ = calc_arch_metrics(ModelCard(**{**mla_moe.to_dict(), "arch": "mla"}), 16384, KV_BYTES["q8_0"], KV_BYTES["q4_0"])
        self.assertEqual(m_moe.kv_bytes, m_mla.kv_bytes)

        # 2) Recurrent state 2x RW traffic slows down hybrid_linear at d=0.
        hyb_no_state = ModelCard(
            name="Hybrid-NoState",
            arch="hybrid_linear",
            file_size_bytes=4 * GB,
            total_params=7_000_000_000,
            n_layers=32,
            n_heads_kv=4,
            head_dim_k=128,
            full_attn_layers=8,
            recurrent_state_bytes=0,
            max_ctx=65536,
        )
        hyb_with_state = ModelCard(**{**hyb_no_state.to_dict(), "recurrent_state_bytes": 100 * 1024 * 1024})
        r0 = evaluate_model(rig, hyb_no_state, ctx_target=8192, kv_quant="q8_0/q4_0")
        r1 = evaluate_model(rig, hyb_with_state, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertLess(r1.est_tps_d0, r0.est_tps_d0)

        # 3) Offloaded-MoE sync overhead adds per-layer penalty vs un-synced.
        moe_off = ModelCard(
            name="MoE-Offload",
            arch="moe",
            file_size_bytes=14 * GB,
            total_params=35_000_000_000,
            active_params=3_000_000_000,
            n_layers=40,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=65536,
            n_experts=64,
            n_experts_used=6,
            routed_expert_bytes=12 * GB,
        )
        rm = evaluate_model(rig, moe_off, ctx_target=16384, kv_quant="q8_0/q4_0")
        self.assertEqual(rm.tier, "SAFE_HYBRID")
        self.assertLess(rm.est_tps_d0, 55.0)

    def test_v030_stream_and_hf_offline(self) -> None:
        import io
        from maxime import card_from_stream
        from maxime.hf import HTTPRangeReader, card_from_hf_config, cards_from_hf, group_gguf_shards

        # 1) card_from_stream + multi-shard size scaling
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "shard1.gguf"
            _build_synthetic_gguf(
                p,
                arch="llama",
                name="Sharded-Llama",
                kvs={
                    "llama.block_count": (4, 32),
                    "llama.attention.head_count": (4, 32),
                    "llama.attention.head_count_kv": (4, 8),
                    "llama.embedding_length": (4, 4096),
                    "llama.context_length": (4, 32768),
                },
                tensors=[("token_embd.weight", [32000, 4096])],
                pad_bytes=1024,
            )
            raw = p.read_bytes()
            sc = card_from_stream(io.BytesIO(raw), len(raw), "sharded", total_file_size=len(raw) * 4)
            self.assertEqual(sc.file_size_bytes, len(raw) * 4)
            self.assertEqual(sc.n_layers, 32)

            # 2) HTTPRangeReader skips large gaps without fetching skipped chunks
            fetched: list[tuple[int, int]] = []
            blob = raw + (b"\x00" * (2 * 1024 * 1024))

            def fake_fetch(s: int, e: int) -> bytes:
                fetched.append((s, e))
                return blob[s : e + 1]

            reader = HTTPRangeReader("https://example.invalid/m.gguf", len(blob), chunk_size=4096, fetch_range=fake_fetch)
            self.assertEqual(reader.read(4), b"GGUF")
            reader.seek(1024 * 1024)  # jump 1 MiB without downloading
            self.assertEqual(len(fetched), 1)
            self.assertEqual(reader.tell(), 1024 * 1024)
            reader.read(4)
            self.assertEqual(len(fetched), 2)

            # 3) Multi-shard grouping collapses 4 shards and ignores mmproj
            entries = [
                {"path": "Model-Q4_K_M-00001-of-00004.gguf", "size": len(raw), "oid": "abc123"},
                {"path": "Model-Q4_K_M-00002-of-00004.gguf", "size": len(raw), "oid": "def456"},
                {"path": "Model-Q4_K_M-00003-of-00004.gguf", "size": len(raw), "oid": "ghi789"},
                {"path": "Model-Q4_K_M-00004-of-00004.gguf", "size": len(raw), "oid": "jkl012"},
                {"path": "mmproj-model-f16.gguf", "size": 9999, "oid": "zzz"},
            ]
            grouped = group_gguf_shards(entries)
            self.assertEqual(len(grouped), 1)
            self.assertEqual(grouped[0]["shard_count"], 4)
            self.assertEqual(grouped[0]["total_size"], len(raw) * 4)
            self.assertEqual(grouped[0]["quant_label"], "Q4_K_M")

            # 4) cards_from_hf caches parsed card by OID -> 0 fetches on second call
            calls = [0]

            def counting_fetch(_url: str, s: int, e: int) -> bytes:
                calls[0] += 1
                return raw[s : e + 1]

            cache_dir = Path(tmp) / "cache"
            c1 = cards_from_hf("org/repo", cache_dir=cache_dir, entries=entries, range_fetcher=counting_fetch)
            self.assertEqual(len(c1), 1)
            self.assertGreater(calls[0], 0)
            prev = calls[0]
            c2 = cards_from_hf("org/repo", cache_dir=cache_dir, entries=entries, range_fetcher=counting_fetch)
            self.assertEqual(calls[0], prev)  # cache hit!
            self.assertEqual(c2[0].file_size_bytes, len(raw) * 4)

        # 5) config.json fallback for dense, MoE, and MLA
        cfg_mla = {
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "hidden_size": 4096,
            "max_position_embeddings": 131072,
            "num_local_experts": 64,
            "num_experts_per_tok": 6,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
        }
        cc = card_from_hf_config("deepseek-ai/Demo", quant="Q4_K_M", config=cfg_mla, total_params_hint=16_000_000_000)
        self.assertEqual(cc.arch, "moe")
        self.assertEqual(cc.kv_lora_rank, 512)
        self.assertGreater(cc.file_size_bytes, 0)

    def test_scan_models_merge_save_and_cli(self) -> None:
        from contextlib import redirect_stdout
        import io
        from maxime.cli import main as cli_main
        from maxime.schema import load_cards, merge_cards, save_cards, scan_models

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "models"
            sub_single = root / "persona" / "nested"
            sub_single.mkdir(parents=True)
            single_path = sub_single / "demo.gguf"
            _build_synthetic_gguf(
                single_path,
                arch="llama",
                name="Nested Demo",
                kvs={
                    "llama.block_count": (4, 32),
                    "llama.attention.head_count": (4, 32),
                    "llama.attention.head_count_kv": (4, 8),
                    "llama.embedding_length": (4, 4096),
                    "llama.context_length": (4, 8192),
                },
                tensors=[("blk.0.attn_q.weight", [1024])],
                pad_bytes=512,
            )
            raw = single_path.read_bytes()
            mmproj = sub_single / "mmproj-F16.gguf"
            mmproj.write_bytes(b"M" * 4096)

            sub_shard = root / "coding" / "sharded"
            sub_shard.mkdir(parents=True)
            shard1_path = sub_shard / "big-00001-of-00002.gguf"
            _build_synthetic_gguf(
                shard1_path,
                arch="llama",
                name="Sharded Demo",
                kvs={
                    "llama.block_count": (4, 32),
                    "llama.attention.head_count": (4, 32),
                    "llama.attention.head_count_kv": (4, 8),
                    "llama.embedding_length": (4, 4096),
                    "llama.context_length": (4, 8192),
                },
                tensors=[("blk.0.attn_q.weight", [1024])],
                pad_bytes=512,
            )
            shard_raw = shard1_path.read_bytes()
            (sub_shard / "big-00002-of-00002.gguf").write_bytes(b"X" * 2048)

            cards, skipped = scan_models([root])
            self.assertEqual(skipped, [])
            self.assertEqual(len(cards), 2)
            by_size = sorted(cards, key=lambda c: c.file_size_bytes)
            # Single GGUF skips mmproj-F16.gguf and records its byte size
            self.assertEqual(by_size[0].file_size_bytes, len(raw))
            self.assertEqual(by_size[0].mmproj_bytes, 4096)
            # Sharded GGUF sums both shards and does not inherit mmproj
            self.assertEqual(by_size[1].file_size_bytes, len(shard_raw) + 2048)
            self.assertEqual(by_size[1].mmproj_bytes, 0)

            # merge_cards + save_cards round-trip
            existing = [
                ModelCard(
                    name="KeepMe",
                    arch="dense",
                    file_size_bytes=1000,
                    total_params=1000,
                    n_layers=1,
                    n_heads_kv=1,
                    head_dim_k=1,
                    max_ctx=1024,
                ),
                ModelCard(
                    name="Nested Demo",
                    arch="dense",
                    file_size_bytes=123,
                    total_params=1000,
                    n_layers=1,
                    n_heads_kv=1,
                    head_dim_k=1,
                    max_ctx=1024,
                ),
            ]
            merged, added, updated = merge_cards(existing, [by_size[0]])
            self.assertEqual((added, updated, len(merged)), (0, 1, 2))
            self.assertEqual([c.name for c in merged], ["KeepMe", "Nested Demo"])
            self.assertEqual(merged[1].file_size_bytes, len(raw))
            cat = Path(tmp) / "catalog.json"
            save_cards(merged, cat)
            reloaded = load_cards(cat)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded[1].mmproj_bytes, 4096)

            # CLI --scan-models works without --rig
            cli_cat = Path(tmp) / "cli_catalog.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--scan-models", str(root), "--catalog", str(cli_cat)])
            self.assertEqual(rc, 0)
            self.assertIn("Saved catalog:", buf.getvalue())
            self.assertEqual(len(load_cards(cli_cat)), 2)

    def test_v050_new_kv_quant_types(self) -> None:
        self.assertEqual(KV_BYTES["f8_e4m3"], 1.0)
        self.assertAlmostEqual(KV_BYTES["q5_0"], 22 / 32)
        self.assertAlmostEqual(KV_BYTES["q5_1"], 24 / 32)
        self.assertEqual(parse_kv_quant("f8_e4m3/q4_0"), (1.0, 0.5625))
        self.assertEqual(parse_kv_quant("q5_1/q5_0"), (0.75, 0.6875))

    def test_v050_dynamic_moe_cache_and_auto_cpu_share(self) -> None:
        rig_ddr5 = Rig(
            name="DDR5-PCIe4x8",
            host_ram=HostRAM(total_gib=16.0, usable_gib=14.0, bw_gbs=51.5, efficiency=0.95),
            devices=[
                Device(
                    name="dGPU",
                    backend="CUDA",
                    total_gib=6.0,
                    usable_gib=5.75,
                    bw_gbs=192.0,
                    pcie_bw_gbs=15.75,
                    reserved_gib=0.25,
                    efficiency=0.90,
                )
            ],
        )
        card = ModelCard(
            name="MoE-35B-A3B",
            arch="moe",
            file_size_bytes=int(12.0 * GIB),
            total_params=35_000_000_000,
            active_params=3_000_000_000,
            n_layers=40,
            n_heads_kv=2,
            head_dim_k=128,
            max_ctx=131072,
            quant="UD-IQ3_XXS",
            n_experts=256,
            n_experts_used=8,
            routed_expert_bytes=int(10.1 * GIB),
        )
        rep_static = evaluate_model(rig_ddr5, card, ctx_target=32768, kv_quant="q8_0/q4_0", moe_mode="static")
        rep_dyn = evaluate_model(rig_ddr5, card, ctx_target=32768, kv_quant="q8_0/q4_0", moe_mode="dynamic_cache")
        self.assertIsNotNone(rep_static.moe_cache_est_tps_d0)
        self.assertGreater(rep_dyn.est_tps_d0, rep_static.est_tps_d0)
        # RAM eff (48.9) > PCIe eff (12.6) -> auto cpu_share = 0.90
        self.assertEqual(rep_dyn.moe_cache_cpu_share, 0.90)
        self.assertTrue(any("IQ" in h for h in rep_dyn.hints))
        self.assertTrue(any("embedded MTP" in h for h in rep_dyn.hints))

        # When PCIe eff (51.2 GB/s) >= RAM eff (24 GB/s), auto cpu_share = 0.0
        rig_pcie5 = Rig(
            name="DDR4-PCIe5x16",
            host_ram=HostRAM(total_gib=32.0, usable_gib=28.0, bw_gbs=30.0, efficiency=0.80),
            devices=[
                Device(
                    name="dGPU",
                    backend="CUDA",
                    total_gib=6.0,
                    usable_gib=5.75,
                    bw_gbs=192.0,
                    pcie_bw_gbs=64.0,
                    reserved_gib=0.25,
                    efficiency=0.90,
                )
            ],
        )
        rep_pcie5 = evaluate_model(rig_pcie5, card, ctx_target=32768, kv_quant="q8_0/q4_0", moe_mode="dynamic_cache")
        self.assertEqual(rep_pcie5.moe_cache_cpu_share, 0.0)

        # Non-finite moe_cpu_share (NaN) falls back safely to auto cpu_share.
        rep_nan = evaluate_model(
            rig_ddr5, card, ctx_target=32768, kv_quant="q8_0/q4_0",
            moe_mode="dynamic_cache", moe_cpu_share=float("nan"),
        )
        self.assertEqual(rep_nan.moe_cache_cpu_share, 0.90)

        # Numeric GGUF file_type "30" (IQ4_XS) triggers LUT dequant hint.
        iq_num = ModelCard(
            name="IQ-Numeric",
            arch="dense",
            file_size_bytes=int(2.2 * GIB),
            total_params=4_000_000_000,
            n_layers=32,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=32768,
            quant="30",
        )
        rep_iq = evaluate_model(rig_ddr5, iq_num, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertTrue(any("LUT quant" in h for h in rep_iq.hints))

        # Low token-slot count (< 1.5) triggers warning.
        big_exp = ModelCard(
            name="MoE-BigExp",
            arch="moe",
            file_size_bytes=int(12.0 * GIB),
            total_params=20_000_000_000,
            active_params=3_600_000_000,
            n_layers=24,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=65536,
            quant="MXFP4",
            n_experts=32,
            n_experts_used=8,
            routed_expert_bytes=int(10.0 * GIB),
        )
        rep_big = evaluate_model(rig_ddr5, big_exp, ctx_target=4096, kv_quant="f16/f16", moe_mode="dynamic_cache")
        self.assertIsNotNone(rep_big.moe_cache_tok_slots)
        self.assertLess(rep_big.moe_cache_tok_slots, 1.5)
        self.assertTrue(any("token-slots" in w for w in rep_big.warnings))

    def test_v050_launch_floor_and_guardrails(self) -> None:
        rig = Rig(
            name="SmallGPU",
            host_ram=HostRAM(total_gib=16.0, usable_gib=13.0, bw_gbs=50.0, efficiency=0.9),
            devices=[
                Device(
                    name="dGPU",
                    backend="CUDA",
                    total_gib=6.0,
                    usable_gib=5.75,
                    bw_gbs=192.0,
                    pcie_bw_gbs=16.0,
                    reserved_gib=0.25,
                    efficiency=0.90,
                )
            ],
        )
        tiny_moe = ModelCard(
            name="TinyMoE",
            arch="moe",
            file_size_bytes=int(2.0 * GIB),
            total_params=4_000_000_000,
            active_params=500_000_000,
            n_layers=40,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=65536,
            quant="Q4_K_M",
            n_experts=64,
            n_experts_used=4,
            routed_expert_bytes=int(1.2 * GIB),
        )
        rep = evaluate_model(rig, tiny_moe, ctx_target=8192, kv_quant="q8_0/q8_0")
        pure_bw_est = (rep.theo_tps_d0 * 0.90)
        self.assertLess(rep.est_tps_d0, pure_bw_est)
        self.assertTrue(any("ngram-mod is viable" in h for h in rep.hints))

        # Tight RAM (<4 GiB) on SAFE_HYBRID must warn Tight host RAM, NOT Tight VRAM headroom.
        tight_hyb = ModelCard(
            name="TightHybrid",
            arch="dense",
            file_size_bytes=int(15.0 * GIB),
            total_params=20_000_000_000,
            n_layers=32,
            n_heads_kv=8,
            head_dim_k=128,
            max_ctx=32768,
            quant="Q4_K_M",
        )
        rep_tight_hyb = evaluate_model(rig, tight_hyb, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertEqual(rep_tight_hyb.tier, "SAFE_HYBRID")
        self.assertTrue(any("Tight host RAM" in w for w in rep_tight_hyb.warnings))
        self.assertFalse(any("Tight VRAM headroom" in w for w in rep_tight_hyb.warnings))

        # Tight VRAM (<0.25 GiB) on ZERO_OFFLOAD must warn Tight VRAM headroom.
        tight_zero = ModelCard(
            name="TightZero",
            arch="dense",
            file_size_bytes=int(4.8 * GIB),
            total_params=7_000_000_000,
            n_layers=28,
            n_heads_kv=4,
            head_dim_k=128,
            max_ctx=32768,
            quant="Q4_K_M",
        )
        rep_tight_zero = evaluate_model(rig, tight_zero, ctx_target=8192, kv_quant="q8_0/q4_0")
        self.assertEqual(rep_tight_zero.tier, "ZERO_OFFLOAD")
        self.assertTrue(any("Tight VRAM headroom" in w for w in rep_tight_zero.warnings))


if __name__ == "__main__":
    unittest.main()
