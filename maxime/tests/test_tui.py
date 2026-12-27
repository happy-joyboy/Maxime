"""Headless Textual TUI tests for Maxime (skipped if textual is not installed)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from maxime import Device, HostRAM, Rig, load_cards, load_rig

try:
    from textual.widgets import DataTable, Input, Select, Static
    from maxime.tui import MaximeApp

    HAS_TEXTUAL = True
except ImportError:
    HAS_TEXTUAL = False

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@unittest.skipUnless(HAS_TEXTUAL, "optional dependency 'textual' not installed")
class TestMaximeTUI(unittest.IsolatedAsyncioTestCase):
    async def test_local_models_table_sidebar_and_controls(self) -> None:
        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        cards = load_cards(EXAMPLES_DIR / "models.json")
        app = MaximeApp(rig=rig, cards=cards, ctx=16384, kv="q8_0/q4_0")

        async with app.run_test(size=(128, 36)) as pilot:
            await pilot.pause()
            table = app.query_one("#table", DataTable)
            self.assertEqual(table.row_count, len(cards))

            detail = str(app.query_one("#detail", Static).content)
            self.assertIn("MEMORY BUDGET", detail)
            self.assertIn("PERFORMANCE", detail)
            self.assertTrue(
                any(v in detail for v in ("Fits 100% in VRAM", "Hybrid GPU + RAM", "Exceeds")),
                f"Expected plain-English verdict in detail:\n{detail}",
            )
            self.assertIn("Rig:", detail)

            # Mount should only trigger one initial refresh (no redundant Select.Changed storm).
            mount_refreshes = [ln for ln in app.debug_history if "Refresh Local:" in ln]
            self.assertEqual(len(mount_refreshes), 1, f"Expected 1 mount refresh, got {mount_refreshes}")

            # Cycle tier filter to zero-offload only and verify row count shrinks and cache is reused.
            app.query_one("#tier-select", Select).value = "zero"
            await pilot.pause()
            self.assertLess(table.row_count, len(cards))
            self.assertTrue(
                any("eval=0.0ms (cached)" in ln and "render=" in ln for ln in app.debug_history),
                f"Expected cached refresh timing log in {app.debug_history}",
            )

            # Reset to all, change context, verify detail updates.
            app.query_one("#tier-select", Select).value = "all"
            app.query_one("#ctx-select", Select).value = 32768
            await pilot.pause()
            detail_32k = str(app.query_one("#detail", Static).content)
            self.assertIn("32,768 tok", detail_32k)

            # Search filter narrows rows.
            app.query_one("#search", Input).value = "qwen"
            await pilot.pause()
            self.assertGreaterEqual(table.row_count, 1)
            self.assertLess(table.row_count, len(cards))

            # Clear search and move cursor to verify sidebar switches models.
            app.query_one("#search", Input).value = ""
            await pilot.pause()
            first_name = app._selected_report.model_name if app._selected_report else ""
            await pilot.press("down")
            await pilot.pause()
            second_name = app._selected_report.model_name if app._selected_report else ""
            self.assertNotEqual(first_name, second_name)

            # Export SVG preview for visual inspection.
            app.save_screenshot("/tmp/maxime_tui_preview.svg")

    async def test_hf_search_and_quant_drilldown(self) -> None:
        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        cards = load_cards(EXAMPLES_DIR / "models.json")
        fake_repos = [
            {"id": "bartowski/Demo-7B-GGUF", "downloads": 12345, "likes": 42, "lastModified": "2026-12-20"},
            {"id": "unsloth/Demo-30B-GGUF", "downloads": 6789, "likes": 19, "lastModified": "2026-12-21"},
        ]
        app = MaximeApp(rig=rig, cards=cards[:2], ctx=8192, kv="q8_0/q4_0")

        with (
            patch("maxime.tui.search_hf_models", return_value=fake_repos),
            patch("maxime.tui.cards_from_hf", return_value=cards[:3]),
        ):
            async with app.run_test(size=(128, 36)) as pilot:
                await pilot.pause()
                app.query_one("#search", Input).value = "demo"
                await pilot.click("#btn-hf")
                await asyncio.sleep(0.15)
                await pilot.pause()

                self.assertEqual(app.mode, "hf_repos")
                table = app.query_one("#table", DataTable)
                self.assertEqual(table.row_count, 2)
                self.assertIn("bartowski/Demo-7B-GGUF", str(app.query_one("#detail", Static).content))

                # Click Inspect Quants button to drill into remote GGUF headers.
                await pilot.click("#btn-inspect")
                await asyncio.sleep(0.15)
                await pilot.pause()

                self.assertEqual(app.mode, "hf_quants")
                self.assertEqual(table.row_count, 3)

                # Back button returns to HF repo list, then to local models.
                await pilot.click("#btn-back")
                await pilot.pause()
                self.assertEqual(app.mode, "hf_repos")

                await pilot.click("#btn-back")
                await pilot.pause()
                self.assertEqual(app.mode, "models")

    async def test_tui_keyboard_mouse_fuzz_and_debug_console(self) -> None:
        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        cards = load_cards(EXAMPLES_DIR / "models.json") * 5  # 35 cards for multi-page fuzz
        fake_repos = [
            {"id": f"org/Model-{i}-GGUF", "downloads": 1000 - i, "likes": 50 - i, "lastModified": "2026-12-20"}
            for i in range(40)
        ]

        # Test tall wide screen (180x48): uses extra height (page_size > 15) and shows debug console.
        app = MaximeApp(rig=rig, cards=cards, ctx=16384, kv="q8_0/q4_0", debug=True)
        with (
            patch("maxime.tui.search_hf_models", return_value=fake_repos),
            patch("maxime.tui.cards_from_hf", return_value=cards[:6]),
        ):
            async with app.run_test(size=(180, 48)) as pilot:
                await pilot.pause()
                self.assertTrue(app.debug_enabled)
                self.assertGreater(app.page_size, 15)
                self.assertGreater(len(app.debug_history), 0)

                # Exercise keyboard shortcuts end-to-end.
                for key in ("s", "f", "c", "k", "n", "p", "question_mark", "down", "up", "d", "d"):
                    await pilot.press(key)
                    await pilot.pause()
                self.assertTrue(app.debug_enabled)

                # Focus search, type safely (must not trigger shortcuts like 'q' or 's'), blur with Escape.
                await pilot.press("/")
                await pilot.pause()
                await pilot.press("q", "w", "e", "n")
                await pilot.pause()
                self.assertEqual(app.query_one("#search", Input).value, "qwen")
                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(app.mode, "models")

                # Click Clear, Search HF, Enter to inspect, Back, Back.
                await pilot.click("#btn-clear")
                await pilot.pause()
                await pilot.click("#btn-hf")
                await asyncio.sleep(0.15)
                await pilot.pause()
                self.assertEqual(app.mode, "hf_repos")
                await pilot.press("enter")
                await asyncio.sleep(0.15)
                await pilot.pause()
                self.assertEqual(app.mode, "hf_quants")
                await pilot.click("#btn-back")
                await pilot.pause()
                self.assertEqual(app.mode, "hf_repos")

                # Toggle debug via button and verify narrow 80x24 layout does not crash.
                await pilot.click("#btn-debug")
                await pilot.pause()
                self.assertFalse(app.debug_enabled)

        # Verify HF error renders cleanly in #detail (not silent).
        err_app = MaximeApp(rig=rig, cards=cards[:2], ctx=8192, kv="q8_0/q4_0", debug=True)
        with patch("maxime.tui.search_hf_models", side_effect=ValueError("network offline")):
            async with err_app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()
                self.assertTrue(err_app.query_one("#main").has_class("narrow"))
                await pilot.click("#btn-hf")
                await asyncio.sleep(0.15)
                await pilot.pause()
                detail_txt = str(err_app.query_one("#detail", Static).content)
                self.assertIn("network offline", detail_txt)
                self.assertTrue(any("ERROR:" in line for line in err_app.debug_history))

    async def test_rig_setup_modal_enters_user_device_and_updates_live(self) -> None:
        cards = load_cards(EXAMPLES_DIR / "models.json")
        dummy_rig = Rig(
            name="Dummy-CPU",
            host_ram=HostRAM(total_gib=8.0, usable_gib=6.0, bw_gbs=20.0),
            devices=[],
        )
        with tempfile.TemporaryDirectory() as tmp:
            rig_path = Path(tmp) / "rig.json"
            app = MaximeApp(rig=dummy_rig, cards=cards, ctx=8192, kv="q8_0/q4_0", rig_path=rig_path)
            async with app.run_test(size=(128, 36)) as pilot:
                await pilot.pause()
                await pilot.click("#btn-rig")
                await pilot.pause()

                modal = app.screen
                modal.query_one("#rig-name", Input).value = "RTX-4050-15ARH7"
                modal.query_one("#gpu-name", Input).value = "NVIDIA GeForce RTX 4050 Laptop GPU"
                modal.query_one("#gpu-backend", Select).value = "CUDA"
                modal.query_one("#gpu-vram", Input).value = "5.84"
                modal.query_one("#gpu-bw", Input).value = "192"
                modal.query_one("#gpu-pcie", Input).value = "11.8"
                modal.query_one("#ram-usable", Input).value = "14.0"
                modal.query_one("#ram-bw", Input).value = "51.5"
                await pilot.click("#btn-rig-save")
                await pilot.pause()

                self.assertTrue(rig_path.is_file())
                saved = load_rig(rig_path)
                self.assertEqual(saved.name, "RTX-4050-15ARH7")
                self.assertEqual(len(saved.devices), 1)
                self.assertAlmostEqual(saved.devices[0].usable_gib, 5.84, places=2)
                self.assertAlmostEqual(saved.devices[0].bw_gbs, 192.0, places=1)
                self.assertAlmostEqual(saved.devices[0].pcie_bw_gbs, 11.8, places=1)
                self.assertAlmostEqual(saved.host_ram.usable_gib, 14.0, places=1)
                self.assertAlmostEqual(saved.host_ram.bw_gbs, 51.5, places=1)

                self.assertIn("RTX-4050-15ARH7", app.sub_title)
                detail = str(app.query_one("#detail", Static).content)
                self.assertIn("192 GB/s", detail)
                self.assertIn("51.5 GB/s", detail)

    async def test_add_model_modal_and_modal_fuzzing(self) -> None:
        from maxime.tests.test_maxime import _build_synthetic_gguf

        rig = load_rig(EXAMPLES_DIR / "rtx4050_15arh7.json")
        cards = load_cards(EXAMPLES_DIR / "models.json")[:2]
        with tempfile.TemporaryDirectory() as tmp:
            cat_path = Path(tmp) / "models.json"
            rig_path = Path(tmp) / "rig.json"
            corrupt = Path(tmp) / "broken.gguf"
            corrupt.write_bytes(b"NOT_A_GGUF_AT_ALL")
            valid_gguf = Path(tmp) / "tiny_demo.gguf"
            _build_synthetic_gguf(
                valid_gguf,
                arch="llama",
                name="UI Added Demo",
                kvs={
                    "llama.block_count": (4, 16),
                    "llama.attention.head_count": (4, 16),
                    "llama.attention.head_count_kv": (4, 4),
                    "llama.embedding_length": (4, 2048),
                    "llama.context_length": (4, 8192),
                },
                tensors=[("blk.0.attn_q.weight", [1024])],
                pad_bytes=512,
            )

            app = MaximeApp(
                rig=rig,
                cards=cards,
                ctx=8192,
                kv="q8_0/q4_0",
                catalog_path=cat_path,
                rig_path=rig_path,
            )
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()

                # Fuzz AddModelModal with empty, missing, and corrupt paths.
                await pilot.click("#btn-add-model")
                await pilot.pause()
                for bad, expected in (
                    ("", "Enter a file or folder path"),
                    ("/does/not/exist/nope.gguf", "Path not found"),
                    (str(corrupt), "No valid models found"),
                ):
                    inp = app.screen.query_one("#add-model-path", Input)
                    inp.value = bad
                    inp.focus()
                    await pilot.pause()
                    await pilot.press("enter")
                    await pilot.pause()
                    err_txt = str(app.screen.query_one("#add-model-error", Static).content)
                    self.assertIn(expected, err_txt, f"Unexpected error for bad path {bad!r}: {err_txt!r}")

                # Valid GGUF adds 1 model and saves catalog.json.
                app.screen.query_one("#add-model-path", Input).value = str(valid_gguf)
                await pilot.pause()
                await pilot.click("#btn-modal-scan")
                await pilot.pause()
                self.assertEqual(len(app.local_cards), 3)
                self.assertTrue(cat_path.is_file())
                self.assertEqual(len(load_cards(cat_path)), 3)

                # Fuzz RigSetupModal with bad numeric inputs.
                from textual.widgets import Button

                await pilot.click("#btn-rig")
                await pilot.pause()
                for bad_num in ("", "abc", "-5", "NaN", "inf", "1e999", "0"):
                    app.screen.query_one("#gpu-bw", Input).value = bad_num
                    app.screen.query_one("#btn-rig-save", Button).press()
                    await pilot.pause()
                    err_txt = str(app.screen.query_one("#rig-error", Static).content)
                    self.assertTrue(len(err_txt) > 0, f"Expected error for gpu-bw={bad_num!r}")

                # Test Re-Probe button (mocked) and Cancel.
                probed_rig = Rig(
                    name="Probed-AMD-Box",
                    host_ram=HostRAM(total_gib=32.0, usable_gib=30.0, bw_gbs=52.0),
                    devices=[
                        Device(
                            name="AMD GPU (card1)",
                            backend="ROCm/Vulkan",
                            total_gib=16.0,
                            usable_gib=15.5,
                            bw_gbs=384.0,
                            unified=False,
                            pcie_bw_gbs=16.0,
                        )
                    ],
                )
                with patch("maxime.tui.probe_rig_with_notes", return_value=(probed_rig, ["Set exact bw_gbs"])):
                    await pilot.click("#btn-rig-probe")
                    await pilot.pause()
                    self.assertEqual(app.screen.query_one("#rig-name", Input).value, "Probed-AMD-Box")
                    self.assertEqual(app.screen.query_one("#gpu-bw", Input).value, "384")
                await pilot.click("#btn-rig-cancel")
                await pilot.pause()
                self.assertEqual(app.rig.name, rig.name)


if __name__ == "__main__":
    unittest.main()
