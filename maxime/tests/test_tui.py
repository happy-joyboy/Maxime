"""Headless Textual TUI tests for Maxime (skipped if textual is not installed)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import unittest
from unittest.mock import patch

from maxime import load_cards, load_rig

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

            # Cycle tier filter to zero-offload only and verify row count shrinks.
            app.query_one("#tier-select", Select).value = "zero"
            await pilot.pause()
            self.assertLess(table.row_count, len(cards))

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


if __name__ == "__main__":
    unittest.main()
