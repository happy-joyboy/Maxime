"""Interactive Textual TUI for Maxime (optional dependency: textual).

Launch with:
    python3 -m maxime --tui
    python3 -m maxime --tui --debug
    python3 -m maxime --rig my_rig.json --models model.gguf --tui
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Header, Input, RichLog, Select, Static

from . import __version__
from .hf import cards_from_hf, search_hf_models
from .probe import DEFAULT_RIG_PATH, probe_rig_with_notes
from .schema import (
    DEFAULT_MODELS_PATH,
    GB,
    GIB,
    Device,
    FitReport,
    HostRAM,
    ModelCard,
    Rig,
    load_cards,
    merge_cards,
    save_cards,
    scan_models,
)
from .solver import evaluate_model

MIN_PAGE_SIZE = 15
_CTX_OPTIONS = [(f"{c // 1024}K", c) for c in (4096, 8192, 16384, 32768, 65536, 131072, 256000, 512000)] + [("1M", 1048576)]
_KV_OPTIONS = [("q8/q4", "q8_0/q4_0"), ("q8/q8", "q8_0/q8_0"), ("f8", "f8_e4m3"), ("f16", "f16")]
_TIER_OPTIONS = [("All", "all"), ("Zero", "zero"), ("Run", "runnable")]
_SORT_OPTIONS = [
    ("Fit", "fit"),
    ("Name", "name"),
    ("DL", "downloads"),
    ("Likes", "likes"),
    ("New", "lastModified"),
]
_TIER_BADGE = {
    "ZERO_OFFLOAD": "[bold green]ZERO[/bold green]",
    "SAFE_HYBRID": "[bold yellow]HYBR[/bold yellow]",
    "SWAP_OOM": "[bold red]OOM [/bold red]",
}

_BACKEND_OPTIONS = [
    ("CUDA (NVIDIA)", "CUDA"),
    ("ROCm/Vulkan (AMD/Intel)", "ROCm/Vulkan"),
    ("Metal (Apple Silicon)", "Metal"),
    ("Vulkan (Unified APU)", "Vulkan_Unified"),
]

_HELP_TEXT = """[bold]Maxime Controls & Where Things Go[/bold]

[bold dim]TOOLBAR[/bold dim]
  [cyan]Search input[/cyan]  Types a live filter in Local mode; press [bold]Enter[/bold] or [bold]HF[/bold] to query Hugging Face Hub.
  [cyan]×[/cyan]             Clears the search/filter input.
  [cyan]HF[/cyan]            Calls HF Hub API (/api/models?filter=gguf, limit 60) on a background thread.
  [cyan]+ Model[/cyan]       Opens the local model scanner modal ([bold]a[/bold]) to add .gguf/.json or folders.
  [cyan]Rig[/cyan]           Opens Hardware / Rig Setup ([bold]r[/bold]) with VRAM/RAM bandwidth hints & Re-Probe.
  [cyan]Debug[/cyan]         Toggles the live Debug Console at the bottom (same as [bold]d[/bold] or [bold]--debug[/bold]).
  [cyan]Sort / Tier[/cyan]   Sorts by Fit/Speed, Name, Downloads, Likes, or Newest; filters All / Zero / Runnable.
  [cyan]Ctx / KV[/cyan]      Re-runs solver math instantly for every visible model at the chosen context & KV quant.

[bold dim]NAVIGATION & DRILL-DOWN[/bold dim]
  [cyan]↑ / ↓[/cyan]         Highlight row (sidebar updates live).
  [cyan]Enter[/cyan]         In HF search results, opens remote GGUF headers via HTTP Range (zero weight download).
  [cyan]Inspect Quants[/cyan] Same as Enter — reads header once, derives sibling quants, caches by OID.
  [cyan]← Back / Esc[/cyan]  Blurs Search first; otherwise steps back: HF Quants → HF Repos → Local Models.
  [cyan]n / p[/cyan]         Next / Previous page (page size grows automatically with terminal height).
  [cyan]a / r / d / ? / q[/cyan] Add model / Rig setup / Debug Console / help / quit.
"""


def _parse_float(raw: str, label: str, *, allow_zero: bool = False) -> float:
    text = raw.strip()
    if not text:
        raise ValueError(f"{label} is required.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid number.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{label} must be a finite number.")
    if allow_zero and val < 0:
        raise ValueError(f"{label} must be >= 0.")
    if not allow_zero and val <= 0:
        raise ValueError(f"{label} must be > 0.")
    return val


def _backend_value_for_device(dev: Device | None) -> str:
    if dev is None:
        return "CUDA"
    if dev.backend == "Metal":
        return "Metal"
    if dev.unified and "Vulkan" in dev.backend:
        return "Vulkan_Unified"
    if "ROCm" in dev.backend or "Vulkan" in dev.backend:
        return "ROCm/Vulkan"
    return "CUDA"


class AddModelModal(ModalScreen[tuple[list[ModelCard], list[tuple[str, str]]] | None]):
    """Modal dialog to scan a local .gguf/.json file or folder into the catalog."""

    CSS = """
    AddModelModal {
        align: center middle;
    }
    #modal-dialog {
        width: 72;
        max-width: 96%;
        height: auto;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    #add-model-error {
        height: 2;
        margin-top: 1;
        color: $error;
    }
    .modal-buttons {
        height: 3;
        margin-top: 1;
        align: right middle;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-dialog"):
            yield Static("[bold]Add Local Model(s)[/bold]")
            yield Static(
                "[dim]Paste a .gguf file, a .json card, or a models folder (scans subfolders & skips mmproj).[/dim]"
            )
            yield Input(placeholder="/path/to/model.gguf or /path/to/models_folder", id="add-model-path")
            yield Static("", id="add-model-error")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="btn-modal-cancel")
                yield Button("Scan & Add", id="btn-modal-scan", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#add-model-path", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _submit(self) -> None:
        raw = self.query_one("#add-model-path", Input).value.strip()
        err = self.query_one("#add-model-error", Static)
        if not raw:
            err.update("[red]Enter a file or folder path first.[/red]")
            return
        target = Path(raw).expanduser()
        if not target.exists():
            err.update(f"[red]Path not found: {target}[/red]")
            return
        cards, skipped = scan_models([target])
        if not cards:
            reason = f": {skipped[0][1]}" if skipped else ""
            err.update(f"[red]No valid models found{reason}[/red]")
            return
        self.dismiss((cards, skipped))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "add-model-path":
            self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "btn-modal-cancel":
            self.dismiss(None)
        elif event.button.id == "btn-modal-scan":
            self._submit()


class RigSetupModal(ModalScreen[Rig | None]):
    """Guided hardware setup modal with explicit bandwidth search hints."""

    CSS = """
    RigSetupModal {
        align: center middle;
    }
    #rig-dialog {
        width: 82;
        max-width: 96%;
        height: 92%;
        border: thick $primary;
        background: $surface;
        padding: 1 2;
    }
    #rig-body {
        height: 1fr;
    }
    .field-label {
        margin-top: 1;
    }
    .field-hint {
        color: $text-muted;
    }
    #rig-error {
        height: 2;
        margin-top: 1;
    }
    .modal-buttons {
        height: 3;
        margin-top: 1;
        align: right middle;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, rig: Rig, *, first_run: bool = False) -> None:
        super().__init__()
        self._base_rig = rig
        self._first_run = first_run
        self._extra_devices: list[Device] = list(rig.devices[1:])
        self._gpu0: Device | None = rig.devices[0] if rig.devices else None

    def compose(self) -> ComposeResult:
        dev = self._gpu0
        hr = self._base_rig.host_ram
        with Vertical(id="rig-dialog"):
            yield Static("[bold]Hardware / Rig Setup[/bold]")
            if self._first_run:
                yield Static(
                    "[yellow]No saved rig found yet.[/yellow] "
                    "[dim]Review the auto-probed values below, fill your memory bandwidths, then Save & Apply.[/dim]"
                )
            if self._extra_devices:
                yield Static(
                    f"[dim]Multi-GPU rig detected: editing GPU 0 here; {len(self._extra_devices)} extra GPU(s) preserved.[/dim]"
                )
            with VerticalScroll(id="rig-body"):
                yield Static("Rig Name", classes="field-label")
                yield Input(value=self._base_rig.name, id="rig-name")

                yield Static("GPU Name", classes="field-label")
                yield Static("[dim]Leave blank for CPU-only[/dim]", classes="field-hint")
                yield Input(value=dev.name if dev else "", id="gpu-name")

                yield Static("GPU Backend", classes="field-label")
                yield Select(
                    _BACKEND_OPTIONS,
                    value=_backend_value_for_device(dev),
                    allow_blank=False,
                    id="gpu-backend",
                )

                yield Static("GPU VRAM Usable (GiB)", classes="field-label")
                yield Static(
                    "[dim]Free VRAM in GiB (e.g. 5.84 for 6 GB, 15.5 for 16 GB — check Task Manager / nvidia-smi / rocm-smi)[/dim]",
                    classes="field-hint",
                )
                yield Input(value=f"{dev.usable_gib:g}" if dev else "0", id="gpu-vram")

                yield Static("GPU Memory Bandwidth (GB/s)", classes="field-label")
                yield Static(
                    '[dim]Search "<GPU model> TechPowerUp memory bandwidth" (RTX 4050=192, RX 7800 XT=624, RTX 3090=936, M3 Max=400)[/dim]',
                    classes="field-hint",
                )
                yield Input(value=f"{dev.bw_gbs:g}" if dev else "0", id="gpu-bw")

                yield Static("GPU PCIe Bandwidth (GB/s)", classes="field-label")
                yield Static(
                    "[dim]Gen4 x8≈12, Gen4 x16≈24, Gen3 x16≈12 (ignored for Unified/Metal)[/dim]",
                    classes="field-hint",
                )
                yield Input(value=f"{dev.pcie_bw_gbs:g}" if dev else "16", id="gpu-pcie")

                yield Static("Host RAM Usable (GiB)", classes="field-label")
                yield Static(
                    "[dim]Total RAM minus ~2 GiB OS (e.g. 14 for 16 GB, 28 for 32 GB)[/dim]",
                    classes="field-hint",
                )
                yield Input(value=f"{hr.usable_gib:g}", id="ram-usable")

                yield Static("Host RAM Bandwidth (GB/s)", classes="field-label")
                yield Static(
                    '[dim]Search "<DDR4/DDR5 speed> dual channel bandwidth" (DDR4-3200≈38, DDR5-4800≈52, DDR5-5600≈64; single-channel≈half)[/dim]',
                    classes="field-hint",
                )
                yield Input(value=f"{hr.bw_gbs:g}", id="ram-bw")

            yield Static("", id="rig-error")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="btn-rig-cancel")
                yield Button("Re-Probe", id="btn-rig-probe")
                yield Button("Save & Apply", id="btn-rig-save", variant="primary")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _fill_from_rig(self, rig: Rig) -> None:
        self._extra_devices = list(rig.devices[1:])
        self._gpu0 = rig.devices[0] if rig.devices else None
        dev = self._gpu0
        self.query_one("#rig-name", Input).value = rig.name
        self.query_one("#gpu-name", Input).value = dev.name if dev else ""
        self.query_one("#gpu-backend", Select).value = _backend_value_for_device(dev)
        self.query_one("#gpu-vram", Input).value = f"{dev.usable_gib:g}" if dev else "0"
        self.query_one("#gpu-bw", Input).value = f"{dev.bw_gbs:g}" if dev else "0"
        self.query_one("#gpu-pcie", Input).value = f"{dev.pcie_bw_gbs:g}" if dev else "16"
        self.query_one("#ram-usable", Input).value = f"{rig.host_ram.usable_gib:g}"
        self.query_one("#ram-bw", Input).value = f"{rig.host_ram.bw_gbs:g}"

    def _save(self) -> None:
        err = self.query_one("#rig-error", Static)
        try:
            rig_name = self.query_one("#rig-name", Input).value.strip()
            if not rig_name:
                raise ValueError("Rig Name is required.")
            ram_usable = _parse_float(self.query_one("#ram-usable", Input).value, "Host RAM Usable (GiB)")
            ram_bw = _parse_float(self.query_one("#ram-bw", Input).value, "Host RAM Bandwidth (GB/s)")

            gpu_name = self.query_one("#gpu-name", Input).value.strip()
            devices: list[Device] = []
            if gpu_name:
                raw_backend = str(self.query_one("#gpu-backend", Select).value)
                unified = raw_backend in {"Metal", "Vulkan_Unified"}
                backend = "Vulkan" if raw_backend == "Vulkan_Unified" else raw_backend
                vram_gib = _parse_float(self.query_one("#gpu-vram", Input).value, "GPU VRAM Usable (GiB)")
                gpu_bw = _parse_float(self.query_one("#gpu-bw", Input).value, "GPU Memory Bandwidth (GB/s)")
                pcie_raw = self.query_one("#gpu-pcie", Input).value.strip()
                gpu_pcie = gpu_bw if unified else _parse_float(pcie_raw or "16", "GPU PCIe Bandwidth (GB/s)")
                prev = self._gpu0
                devices.append(
                    Device(
                        name=gpu_name,
                        backend=backend,
                        total_gib=vram_gib,
                        usable_gib=vram_gib,
                        bw_gbs=gpu_bw,
                        unified=unified,
                        pcie_bw_gbs=gpu_pcie,
                        reserved_gib=prev.reserved_gib if prev else 0.0,
                        efficiency=prev.efficiency if prev else 0.80,
                    )
                )
            devices.extend(self._extra_devices)

            hr_prev = self._base_rig.host_ram
            new_rig = Rig(
                name=rig_name,
                host_ram=HostRAM(
                    total_gib=max(ram_usable + hr_prev.os_reserve_gib, ram_usable),
                    usable_gib=ram_usable,
                    bw_gbs=ram_bw,
                    os_reserve_gib=hr_prev.os_reserve_gib,
                    efficiency=hr_prev.efficiency,
                ),
                devices=devices,
            )
        except ValueError as exc:
            err.update(f"[red]{exc}[/red]")
            return
        self.dismiss(new_rig)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        bid = event.button.id
        if bid == "btn-rig-cancel":
            self.dismiss(None)
        elif bid == "btn-rig-probe":
            probed, notes = probe_rig_with_notes()
            self._fill_from_rig(probed)
            note_txt = " | ".join(notes[:2]) if notes else "Auto-probed hardware values loaded."
            self.query_one("#rig-error", Static).update(f"[cyan]{note_txt}[/cyan]")
        elif bid == "btn-rig-save":
            self._save()


def _bar(used: float, total: float, width: int = 18, color: str = "green") -> str:
    if total <= 0:
        return f"[dim]{'░' * width}[/dim]   0%"
    ratio = max(0.0, min(1.0, used / total))
    filled = int(round(ratio * width))
    pct = (used / total) * 100.0
    bar_color = "red" if pct > 98 else ("yellow" if pct > 85 else color)
    return f"[{bar_color}]{'█' * filled}[/{bar_color}][dim]{'░' * (width - filled)}[/dim] {pct:3.0f}%"


def _rig_summary(rig: Rig) -> str:
    if rig.devices:
        devs = " + ".join(f"{d.usable_gib:.1f}G {d.backend}" for d in rig.devices[:2])
        if len(rig.devices) > 2:
            devs += f" +{len(rig.devices) - 2}"
    else:
        devs = "CPU-only"
    return f"{rig.name}  ·  {devs}  ·  {rig.host_ram.usable_gib:.1f}G RAM"


def _fmt_ctx(val: int) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if val >= 1024:
        return f"{val // 1024}K"
    return str(val)


def _tier_rank(tier: str) -> int:
    return {"ZERO_OFFLOAD": 0, "SAFE_HYBRID": 1, "SWAP_OOM": 2}.get(tier, 3)


def _fmt_params(val: int | None) -> str:
    if not val or val <= 0:
        return ""
    if val >= 1_000_000_000:
        return f"{val / 1e9:.1f}B"
    if val >= 1_000_000:
        return f"{val / 1e6:.0f}M"
    return str(val)


def _format_verdict(r: FitReport) -> str:
    if r.tier == "ZERO_OFFLOAD":
        return (
            f"[bold green]✓ Fits 100% in VRAM[/bold green] "
            f"[dim]({r.vram_headroom_gib:.2f} GiB free · max zero ctx {r.max_ctx_zero_offload:,})[/dim]"
        )
    if r.tier == "SAFE_HYBRID":
        extra = (
            f" · ≤{r.max_ctx_zero_offload:,} for 100% VRAM"
            if r.max_ctx_zero_offload > 0
            else ""
        )
        return (
            f"[bold yellow]~ Hybrid GPU + RAM[/bold yellow] "
            f"[dim]({r.ram_spill_gib:.2f} GiB in RAM · max hyb ctx {r.max_ctx_hybrid:,}{extra})[/dim]"
        )
    shortage = f" by {abs(r.ram_headroom_gib):.2f} GiB" if r.ram_headroom_gib < 0 else ""
    if r.max_ctx_hybrid > 0:
        advice = f"Lower ctx to ≤{r.max_ctx_hybrid:,} for SAFE_HYBRID"
    else:
        advice = "Needs smaller quant or more RAM/VRAM"
    return f"[bold red]✗ Exceeds {r.bottleneck}{shortage}[/bold red] [dim]— {advice}[/dim]"


def _rig_bw_summary(rig: Rig) -> str:
    parts = [f"{d.backend} {d.bw_gbs:g} GB/s ×{d.efficiency:.2f}" for d in rig.devices[:2]]
    parts.append(f"RAM {rig.host_ram.bw_gbs:g} GB/s ×{rig.host_ram.efficiency:.2f}")
    return " · ".join(parts)


def _format_report_detail(rig: Rig, r: FitReport, card: ModelCard | None = None) -> str:
    badge = _TIER_BADGE.get(r.tier, r.tier)
    gpu_cap = sum(max(0.0, d.usable_gib - d.reserved_gib) for d in rig.devices)
    gpu_used = sum(a.get("used_gib", 0.0) for a in r.gpu_allocations)
    ram_used = max(0.0, rig.host_ram.usable_gib - r.ram_headroom_gib)

    meta_parts = [f"{badge}", f"[cyan]{r.arch}[/cyan]", f"[dim]KV {r.kv_quant}[/dim]"]
    if card is not None and card.quant and card.quant != "unknown":
        meta_parts.append(f"[dim]{card.quant}[/dim]")
    lines = [
        f"[bold]{r.model_name}[/bold]",
        "  ·  ".join(meta_parts),
    ]
    if card is not None:
        size_gb = card.file_size_bytes / GB
        size_gib = card.file_size_bytes / GIB
        size_bits = [f"{size_gb:.2f} GB ({size_gib:.2f} GiB)"]
        if card.active_params and card.total_params and card.active_params < card.total_params:
            size_bits.append(f"{_fmt_params(card.active_params)} / {_fmt_params(card.total_params)} active")
        elif card.total_params:
            size_bits.append(f"{_fmt_params(card.total_params)} params")
        lines.append(f"[dim]{' · '.join(size_bits)}[/dim]")

    ctx_drop = ""
    if r.est_tps_d0 > 0:
        delta_pct = (r.est_tps - r.est_tps_d0) / r.est_tps_d0 * 100.0
        if abs(delta_pct) >= 0.5:
            ctx_drop = f" [dim]({delta_pct:+.0f}% vs D0)[/dim]"

    lines.extend(
        [
            "",
            _format_verdict(r),
            "",
            "[bold dim]MEMORY BUDGET[/bold dim]",
        ]
    )
    if gpu_cap > 0:
        lines.append(f"  VRAM  {_bar(gpu_used, gpu_cap)}")
        lines.append(f"        [dim]{gpu_used:.2f} / {gpu_cap:.2f} GiB[/dim]")
    lines.append(f"  RAM   {_bar(ram_used, rig.host_ram.usable_gib, color='cyan')}")
    lines.append(f"        [dim]{ram_used:.2f} / {rig.host_ram.usable_gib:.2f} GiB[/dim]")
    lines.extend(
        [
            "",
            "[bold dim]BREAKDOWN[/bold dim]",
            f"  Weights:      [bold]{r.weights_gib:.2f} GiB[/bold]",
            f"  KV + State:   {r.kv_gib:.2f} GiB  [dim]({r.ctx_target:,} tok)[/dim]",
            f"  Scratch:      {r.scratch_gib:.2f} GiB",
            f"  RAM Spill:    {r.ram_spill_gib:.2f} GiB",
            f"  Headroom:     V {r.vram_headroom_gib:+.2f} / R {r.ram_headroom_gib:+.2f} GiB",
            "",
            "[bold dim]PERFORMANCE (ROOFLINE CEILING)[/bold dim]",
            f"  Speed D0:     [bold]{r.est_tps_d0:.1f} t/s[/bold]  [dim](theo {r.theo_tps_d0:.1f})[/dim]",
            f"  Speed @Ctx:   [bold]{r.est_tps:.1f} t/s[/bold]{ctx_drop}  [dim](theo {r.theo_tps:.1f})[/dim]",
            f"  Max Ctx Zero: [green]{r.max_ctx_zero_offload:,}[/green]",
            f"  Max Ctx Hyb:  [yellow]{r.max_ctx_hybrid:,}[/yellow]",
            f"  Bottleneck:   [bold]{r.bottleneck}[/bold]",
            f"  Rig:          [dim]{_rig_bw_summary(rig)}[/dim]",
        ]
    )
    if r.warnings:
        lines.append("")
        lines.append("[bold yellow]WARNINGS[/bold yellow]")
        for w in r.warnings:
            lines.append(f"  [yellow]![/yellow] {w}")
    if r.hints:
        lines.append("")
        lines.append("[bold cyan]HINTS[/bold cyan]")
        for h in r.hints:
            lines.append(f"  [cyan]~[/cyan] {h}")
    return "\n".join(lines)


def _format_repo_detail(item: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[bold]{item.get('id', '')}[/bold]",
            "[cyan]Hugging Face GGUF Repository[/cyan]",
            "",
            "[bold dim]METADATA[/bold dim]",
            f"  Downloads:  [bold]{item.get('downloads', 0):,}[/bold]",
            f"  Likes:      {item.get('likes', 0):,}",
            f"  Updated:    {item.get('lastModified', '')}",
            "",
            "[dim]Press Enter or click 'Inspect Quants' to read the remote GGUF header "
            "via HTTP Range requests (zero weight download, cached locally). "
            "Toggle 'Debug' (or press d) to watch every request live.[/dim]",
        ]
    )


class MaximeApp(App[int]):
    """Interactive mouse + keyboard TUI for Maxime."""

    TITLE = f"Maxime v{__version__}"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {
        background: $surface;
    }
    #toolbar-top {
        height: 3;
        padding: 0 1;
        background: $panel;
        align: left middle;
    }
    #toolbar-filters {
        height: 3;
        padding: 0 1;
        background: $panel-darken-1;
        border-bottom: solid $primary-darken-2;
        align: left middle;
    }
    #search {
        width: 1fr;
        min-width: 12;
        margin-right: 1;
    }
    #btn-clear {
        min-width: 5;
        width: 5;
        margin-right: 1;
    }
    #btn-hf {
        min-width: 6;
        width: 6;
        margin-right: 1;
    }
    #btn-add-model {
        min-width: 11;
        width: 11;
        margin-right: 1;
    }
    #btn-rig {
        min-width: 7;
        width: 7;
        margin-right: 1;
    }
    #btn-debug {
        min-width: 9;
        width: 9;
    }
    .ctl {
        width: 1fr;
        min-width: 12;
        max-width: 24;
        margin-right: 1;
    }
    #main {
        height: 1fr;
    }
    #left-pane {
        width: 60%;
        border-right: solid $primary-darken-2;
        padding: 0 1;
    }
    #right-pane {
        width: 40%;
        padding: 1 2;
        background: $surface-darken-1;
    }
    #main.narrow {
        layout: vertical;
    }
    #main.narrow #left-pane {
        width: 100%;
        height: 55%;
        border-right: none;
        border-bottom: solid $primary-darken-2;
    }
    #main.narrow #right-pane {
        width: 100%;
        height: 45%;
    }
    #status-line {
        height: 1;
        color: $text-muted;
        padding: 0 1;
    }
    #table {
        height: 1fr;
    }
    #pager {
        height: 3;
        align: center middle;
        border-top: solid $primary-darken-2;
    }
    #pager Button {
        min-width: 10;
        margin: 0 1;
    }
    #page-label {
        width: 16;
        height: 3;
        content-align: center middle;
        color: $text-muted;
    }
    #detail-actions {
        height: 3;
        align: left middle;
        margin-bottom: 1;
    }
    #detail-actions Button {
        margin-right: 1;
    }
    #debug-panel {
        height: 9;
        border-top: solid $warning;
        background: $surface-darken-2;
        padding: 0 1;
    }
    .hidden {
        display: none;
    }
    """

    BINDINGS = [
        Binding("/", "focus_search", "Search"),
        Binding("a", "open_add_model", "Add"),
        Binding("r", "open_rig_setup", "Rig"),
        Binding("s", "cycle_sort", "Sort"),
        Binding("f", "cycle_tier", "Filter"),
        Binding("c", "cycle_ctx", "Ctx"),
        Binding("k", "cycle_kv", "KV"),
        Binding("n", "next_page", "Next"),
        Binding("p", "prev_page", "Prev"),
        Binding("d", "toggle_debug", "Debug"),
        Binding("question_mark", "show_help", "Help"),
        Binding("escape", "escape_or_back", "Back"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(
        self,
        rig: Rig,
        cards: list[ModelCard] | None = None,
        ctx: int = 8192,
        kv: str = "q8_0/q8_0",
        debug: bool = False,
        catalog_path: Path | None = None,
        rig_path: Path | None = None,
        open_rig_setup: bool = False,
    ) -> None:
        super().__init__()
        self.rig = rig
        self.catalog_path = catalog_path
        self.rig_path = rig_path
        self.open_rig_setup = open_rig_setup
        self.sub_title = _rig_summary(rig)
        self.ctx = ctx if any(v == ctx for _, v in _CTX_OPTIONS) else 8192
        self.kv = kv if any(v == kv for _, v in _KV_OPTIONS) else "q8_0/q8_0"
        self.sort_mode = "fit"
        self.tier_filter = "all"
        self.search_text = ""
        self.hf_query = ""
        self.page = 0
        self.page_size = MIN_PAGE_SIZE
        self.debug_enabled = debug
        self.debug_history: list[str] = []

        self.local_cards: list[ModelCard] = list(cards or [])
        self.mode: str = "models"  # "models" | "hf_repos" | "hf_quants"
        self.hf_repos: list[dict[str, Any]] = []
        self.hf_quants: list[ModelCard] = []
        self.active_repo_id: str = ""
        self._busy = False
        self._ui_ready = False
        self._eval_cache_key: tuple[str, int, int, str] | None = None
        self._eval_cache: list[tuple[ModelCard, FitReport]] = []
        self._table_schema: tuple[str, int] | None = None
        self._last_detail_key: tuple[str, str, int, str] | None = None
        self._visible_pairs: list[tuple[ModelCard, FitReport]] = []
        self._visible_reports: list[FitReport] = []
        self._visible_repos: list[dict[str, Any]] = []
        self._selected_report: FitReport | None = None
        self._selected_repo: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="toolbar-top"):
            yield Input(placeholder="Filter local or search HF... [/]", id="search")
            yield Button("×", id="btn-clear", variant="default")
            yield Button("HF", id="btn-hf", variant="primary")
            yield Button("+ Model", id="btn-add-model", variant="success")
            yield Button("Rig", id="btn-rig", variant="default")
            yield Button("Debug", id="btn-debug", variant="warning" if self.debug_enabled else "default")
        with Horizontal(id="toolbar-filters"):
            yield Select(_SORT_OPTIONS, value=self.sort_mode, allow_blank=False, id="sort-select", classes="ctl")
            yield Select(_TIER_OPTIONS, value=self.tier_filter, allow_blank=False, id="tier-select", classes="ctl")
            yield Select(_CTX_OPTIONS, value=self.ctx, allow_blank=False, id="ctx-select", classes="ctl")
            yield Select(_KV_OPTIONS, value=self.kv, allow_blank=False, id="kv-select", classes="ctl")
        with Horizontal(id="main"):
            with Vertical(id="left-pane"):
                yield Static("", id="status-line")
                yield DataTable(id="table", cursor_type="row", zebra_stripes=True)
                with Horizontal(id="pager"):
                    yield Button("← Prev", id="btn-prev")
                    yield Static("Page 1/1", id="page-label")
                    yield Button("Next →", id="btn-next")
            with VerticalScroll(id="right-pane"):
                with Horizontal(id="detail-actions"):
                    yield Button("← Back", id="btn-back", classes="hidden")
                    yield Button("Inspect Quants", id="btn-inspect", variant="success", classes="hidden")
                yield Static("Select a model to inspect memory & speed.", id="detail")
        yield RichLog(
            id="debug-panel",
            highlight=False,
            markup=False,
            wrap=True,
            classes="" if self.debug_enabled else "hidden",
        )
        yield Footer()

    def _log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        self.debug_history.append(line)
        if len(self.debug_history) > 300:
            self.debug_history = self.debug_history[-300:]
        if self.is_mounted:
            self.query_one("#debug-panel", RichLog).write(line)

    def _compute_layout_metrics(self) -> tuple[int, int]:
        """Compute dynamic page size and left-pane name width to use all terminal space."""
        height = self.size.height or 36
        width = self.size.width or 128
        header_rows = 1 + 3 + 3 + 1  # Header + 2 toolbars + Footer
        debug_rows = 9 if self.debug_enabled else 0
        pane_overhead = 1 + 1 + 3  # status + table header + pager
        avail_rows = height - header_rows - debug_rows - pane_overhead
        if width < 100:
            avail_rows = int((height - header_rows - debug_rows) * 0.55) - pane_overhead
        page_size = max(MIN_PAGE_SIZE, avail_rows)

        left_w = width if width < 100 else int(width * 0.60)
        return page_size, max(24, left_w - 6)

    def _mark_ui_ready(self) -> None:
        self._ui_ready = True

    def on_mount(self) -> None:
        self._apply_responsive_layout(self.size.width)
        self.page_size, _ = self._compute_layout_metrics()
        self._log(
            f"Mounted Maxime v{__version__} · rig={self.rig.name} · "
            f"local_cards={len(self.local_cards)} · ctx={self.ctx} · kv={self.kv} · "
            f"terminal={self.size.width}x{self.size.height} · page_size={self.page_size}"
        )
        self._refresh_table()
        self.query_one("#table", DataTable).focus()
        self.call_after_refresh(self._mark_ui_ready)
        if self.open_rig_setup:
            self.call_after_refresh(lambda: self.action_open_rig_setup(first_run=True))

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_layout(event.size.width)
        new_ps, _ = self._compute_layout_metrics()
        if new_ps != self.page_size:
            self.page_size = new_ps
            self._log(f"Resize {event.size.width}x{event.size.height} -> page_size={self.page_size}")
        if self._ui_ready:
            self._refresh_table()

    def _apply_responsive_layout(self, width: int) -> None:
        main = self.query_one("#main")
        if width < 100:
            main.add_class("narrow")
        else:
            main.remove_class("narrow")

    def _active_cards(self) -> list[ModelCard]:
        return self.hf_quants if self.mode == "hf_quants" else self.local_cards

    def _set_status(self, text: str) -> None:
        self.query_one("#status-line", Static).update(text)

    def _refresh_table(self) -> None:
        t0 = time.perf_counter()
        table = self.query_one("#table", DataTable)
        self.page_size, left_inner = self._compute_layout_metrics()

        if self.mode == "hf_repos":
            repo_w = max(28, left_inner - 30)
            new_schema = ("hf_repos", repo_w)
            if self._table_schema != new_schema:
                table.clear(columns=True)
                table.add_columns("Repo ID", "Downloads", "Likes", "Updated")
                self._table_schema = new_schema
            else:
                table.clear(columns=False)
            repos = list(self.hf_repos)
            total_pages = max(1, (len(repos) + self.page_size - 1) // self.page_size)
            self.page = max(0, min(self.page, total_pages - 1))
            start = self.page * self.page_size
            self._visible_repos = repos[start : start + self.page_size]
            self._visible_pairs = []
            self._visible_reports = []
            for item in self._visible_repos:
                table.add_row(
                    str(item.get("id", ""))[:repo_w],
                    f"{item.get('downloads', 0):,}",
                    f"{item.get('likes', 0):,}",
                    str(item.get("lastModified", "")),
                )
            self._set_status(
                f"HF '{self.hf_query}' · {len(repos)} repo(s) · showing {len(self._visible_repos)}/page · Enter/Inspect"
            )
            self.query_one("#page-label", Static).update(f"Page {self.page + 1}/{total_pages}")
            self.query_one("#btn-prev", Button).disabled = self.page == 0
            self.query_one("#btn-next", Button).disabled = self.page >= total_pages - 1
            if self._visible_repos:
                self._show_repo(0, force=True)
            else:
                self._clear_detail("No Hugging Face repos matched.")
            render_ms = (time.perf_counter() - t0) * 1000.0
            self._log(f"Refresh HF repos: {len(self._visible_repos)}/{len(repos)} shown · render={render_ms:.1f}ms")
            return

        cards = self._active_cards()
        cache_key = (self.mode, id(cards), self.ctx, self.kv)
        if self._eval_cache_key != cache_key:
            te0 = time.perf_counter()
            self._eval_cache = [
                (c, evaluate_model(self.rig, c, ctx_target=self.ctx, kv_quant=self.kv))
                for c in cards
            ]
            self._eval_cache_key = cache_key
            eval_ms = (time.perf_counter() - te0) * 1000.0
            cached = False
        else:
            eval_ms = 0.0
            cached = True

        pairs = self._eval_cache
        if self.mode == "models" and self.search_text:
            q = self.search_text.lower()
            pairs = [
                (c, r)
                for c, r in pairs
                if q in c.name.lower() or q in c.arch.lower() or q in c.quant.lower()
            ]

        if self.tier_filter == "zero":
            pairs = [(c, r) for c, r in pairs if r.tier == "ZERO_OFFLOAD"]
        elif self.tier_filter == "runnable":
            pairs = [(c, r) for c, r in pairs if r.tier in ("ZERO_OFFLOAD", "SAFE_HYBRID")]

        if self.sort_mode == "fit":
            pairs = sorted(pairs, key=lambda pair: (_tier_rank(pair[1].tier), -pair[1].est_tps))
        else:
            pairs = sorted(pairs, key=lambda pair: pair[1].model_name.lower())

        total_pages = max(1, (len(pairs) + self.page_size - 1) // self.page_size)
        self.page = max(0, min(self.page, total_pages - 1))
        start = self.page * self.page_size
        self._visible_pairs = pairs[start : start + self.page_size]
        self._visible_reports = [r for _, r in self._visible_pairs]
        self._visible_repos = []

        model_w = max(24, left_inner - 36)
        new_schema = ("models", model_w)
        if self._table_schema != new_schema:
            table.clear(columns=True)
            table.add_columns("Tier", "Model", "Arch", "D0 t/s", "@Ctx", "MaxCtx")
            self._table_schema = new_schema
        else:
            table.clear(columns=False)

        for _, r in self._visible_pairs:
            badge = _TIER_BADGE.get(r.tier, r.tier)
            if r.max_ctx_zero_offload > 0:
                max_ctx_txt = _fmt_ctx(r.max_ctx_zero_offload)
            elif r.max_ctx_hybrid > 0:
                max_ctx_txt = f"[yellow]H:{_fmt_ctx(r.max_ctx_hybrid)}[/yellow]"
            else:
                max_ctx_txt = "0"
            table.add_row(
                badge,
                r.model_name[:model_w],
                r.arch[:13],
                f"{r.est_tps_d0:.1f}",
                f"{r.est_tps:.1f}",
                max_ctx_txt,
            )

        src = f"HF: {self.active_repo_id}" if self.mode == "hf_quants" else "Local"
        self._set_status(
            f"{src} · {len(pairs)} model(s) · {self.page_size}/page · ctx={self.ctx:,} · kv={self.kv}"
        )
        self.query_one("#page-label", Static).update(f"Page {self.page + 1}/{total_pages}")
        self.query_one("#btn-prev", Button).disabled = self.page == 0
        self.query_one("#btn-next", Button).disabled = self.page >= total_pages - 1
        if self._visible_pairs:
            self._show_report(0, force=True)
        else:
            self._clear_detail("No models match the current filter.")

        render_ms = (time.perf_counter() - t0) * 1000.0
        state_lbl = "cached" if cached else "fresh"
        self._log(
            f"Refresh {src}: {len(self._visible_pairs)}/{len(pairs)} models · "
            f"eval={eval_ms:.1f}ms ({state_lbl}) · render={render_ms:.1f}ms"
        )

    def _sync_back_button(self) -> None:
        btn = self.query_one("#btn-back", Button)
        if self.mode in ("hf_quants", "hf_repos"):
            btn.remove_class("hidden")
        else:
            btn.add_class("hidden")

    def _clear_detail(self, msg: str) -> None:
        self._selected_report = None
        self._selected_repo = None
        self._last_detail_key = None
        self.query_one("#detail", Static).update(msg)
        self.query_one("#btn-inspect", Button).add_class("hidden")
        self._sync_back_button()

    def _show_report(self, row_idx: int, force: bool = False) -> None:
        if 0 <= row_idx < len(self._visible_pairs):
            card, rep = self._visible_pairs[row_idx]
            detail_key = (self.mode, rep.model_name, rep.ctx_target, rep.kv_quant)
            if not force and detail_key == self._last_detail_key:
                return
            self._last_detail_key = detail_key
            self._selected_report = rep
            self._selected_repo = None
            self.query_one("#detail", Static).update(_format_report_detail(self.rig, rep, card=card))
            self.query_one("#btn-inspect", Button).add_class("hidden")
            self._sync_back_button()

    def _show_repo(self, row_idx: int, force: bool = False) -> None:
        if 0 <= row_idx < len(self._visible_repos):
            item = self._visible_repos[row_idx]
            detail_key = ("hf_repos", str(item.get("id", "")), 0, "")
            if not force and detail_key == self._last_detail_key:
                return
            self._last_detail_key = detail_key
            self._selected_repo = item
            self._selected_report = None
            self.query_one("#detail", Static).update(_format_repo_detail(item))
            inspect_btn = self.query_one("#btn-inspect", Button)
            inspect_btn.remove_class("hidden")
            inspect_btn.disabled = self._busy
            self._sync_back_button()

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self.mode == "hf_repos":
            self._show_repo(event.cursor_row)
        else:
            self._show_report(event.cursor_row)

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self._log(f"RowSelected mode={self.mode} row={event.cursor_row}")
        if self.mode == "hf_repos":
            self._show_repo(event.cursor_row)
            if self._selected_repo:
                self._start_inspect(self._selected_repo["id"])
        else:
            self._show_report(event.cursor_row)

    def on_input_changed(self, event: Input.Changed) -> None:
        if not self._ui_ready:
            return
        if event.input.id == "search" and self.mode == "models":
            new_q = event.value.strip()
            if new_q == self.search_text:
                return
            self.search_text = new_q
            self.page = 0
            self._refresh_table()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search":
            q = event.value.strip()
            self._log(f"InputSubmitted search='{q}'")
            if q:
                self._start_search(q)

    def on_select_changed(self, event: Select.Changed) -> None:
        if not self._ui_ready or event.value == Select.BLANK:
            return
        sid = event.select.id
        if sid == "ctx-select":
            val = int(event.value)
            if val == self.ctx:
                return
            self.ctx = val
        elif sid == "kv-select":
            val_s = str(event.value)
            if val_s == self.kv:
                return
            self.kv = val_s
        elif sid == "tier-select":
            val_s = str(event.value)
            if val_s == self.tier_filter:
                return
            self.tier_filter = val_s
            self.page = 0
        elif sid == "sort-select":
            val_s = str(event.value)
            if val_s == self.sort_mode:
                return
            self.sort_mode = val_s
            if self.mode == "hf_repos" and self.hf_query and self.sort_mode in ("downloads", "likes", "lastModified"):
                self._log(f"SelectChanged {sid} -> {event.value}")
                self._start_search(self.hf_query)
                return
        self._log(f"SelectChanged {sid} -> {event.value}")
        self._refresh_table()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        bid = event.button.id
        self._log(f"ButtonPressed {bid} (mode={self.mode})")
        if bid == "btn-clear":
            self.query_one("#search", Input).value = ""
            self.search_text = ""
            self.page = 0
            self._refresh_table()
        elif bid == "btn-hf":
            q = self.query_one("#search", Input).value.strip() or "qwen"
            self._start_search(q)
        elif bid == "btn-add-model":
            self.action_open_add_model()
        elif bid == "btn-rig":
            self.action_open_rig_setup()
        elif bid == "btn-debug":
            self.action_toggle_debug()
        elif bid == "btn-prev":
            self.action_prev_page()
        elif bid == "btn-next":
            self.action_next_page()
        elif bid == "btn-inspect" and self._selected_repo:
            self._start_inspect(self._selected_repo["id"])
        elif bid == "btn-back":
            self.action_go_back()

    def _start_search(self, query: str) -> None:
        self._busy = True
        self.hf_query = query
        self._set_status(f"Searching Hugging Face for '{query}'...")
        self.query_one("#detail", Static).update(
            f"[bold cyan]Searching Hugging Face...[/bold cyan]\n\nQuery: [bold]{query}[/bold]\n"
            f"[dim]Calling /api/models?filter=gguf (limit=60)...[/dim]"
        )
        self._search_hf_async(query)

    @work(thread=True)
    def _search_hf_async(self, query: str) -> None:
        hf_sort = self.sort_mode if self.sort_mode in ("downloads", "likes", "lastModified") else "downloads"
        self.call_from_thread(self._log, f"Starting HF search: query='{query}', sort={hf_sort}, limit=60")
        try:
            results = search_hf_models(
                query,
                sort=hf_sort,
                limit=60,
                log_fn=lambda msg: self.call_from_thread(self._log, msg),
            )
        except Exception as exc:
            self.call_from_thread(self._apply_hf_error, f"HF search failed: {exc}")
            return
        self.call_from_thread(self._apply_hf_results, results)

    def _apply_hf_results(self, results: list[dict[str, Any]]) -> None:
        self._busy = False
        self.hf_repos = results
        self.mode = "hf_repos"
        self.page = 0
        self._log(f"Applied HF search results: {len(results)} repo(s)")
        self._refresh_table()
        self.query_one("#table", DataTable).focus()

    def _start_inspect(self, repo_id: str) -> None:
        self._busy = True
        self.query_one("#btn-inspect", Button).disabled = True
        self._set_status(f"Inspecting {repo_id}...")
        self.query_one("#detail", Static).update(
            f"[bold cyan]Inspecting {repo_id}...[/bold cyan]\n\n"
            f"[dim]1. Listing GGUF files via HF tree API\n"
            f"2. Reading remote GGUF header via HTTP Range (~256 KiB)\n"
            f"3. Deriving sibling quants & running solver[/dim]"
        )
        self._inspect_repo_async(repo_id)

    @work(thread=True)
    def _inspect_repo_async(self, repo_id: str) -> None:
        self.call_from_thread(self._log, f"Inspecting repo: {repo_id}")
        try:
            cards = cards_from_hf(
                repo_id,
                log_fn=lambda msg: self.call_from_thread(self._log, msg),
                fast_repo_quants=True,
            )
        except Exception as exc:
            self.call_from_thread(self._apply_hf_error, f"Error inspecting {repo_id}: {exc}")
            return
        self.call_from_thread(self._apply_hf_quants, repo_id, cards)

    def _apply_hf_quants(self, repo_id: str, cards: list[ModelCard]) -> None:
        self._busy = False
        self.active_repo_id = repo_id
        self.hf_quants = cards
        self.mode = "hf_quants"
        self.page = 0
        self._log(f"Loaded {len(cards)} quant(s) for {repo_id} -> switching to hf_quants view")
        self._refresh_table()
        self.query_one("#table", DataTable).focus()

    def _apply_hf_error(self, message: str) -> None:
        self._busy = False
        self.query_one("#btn-inspect", Button).disabled = False
        self._set_status(message)
        self._log(f"ERROR: {message}")
        self.query_one("#detail", Static).update(f"[bold red]Error[/bold red]\n\n{message}")
        self._sync_back_button()

    def _cycle_select(self, select_id: str, options: list[tuple[str, Any]]) -> None:
        sel = self.query_one(select_id, Select)
        vals = [v for _, v in options]
        try:
            idx = vals.index(sel.value)
        except ValueError:
            idx = 0
        sel.value = vals[(idx + 1) % len(vals)]

    def action_focus_search(self) -> None:
        self._log("Action: focus_search")
        self.query_one("#search", Input).focus()

    def action_open_add_model(self) -> None:
        self._log("Action: open_add_model")
        self.push_screen(AddModelModal(), self._on_models_added)

    def _on_models_added(self, result: tuple[list[ModelCard], list[tuple[str, str]]] | None) -> None:
        if not result:
            self._log("AddModelModal cancelled")
            return
        scanned, skipped = result
        merged, added, updated = merge_cards(self.local_cards, scanned)
        self.local_cards = merged
        target_catalog = self.catalog_path or DEFAULT_MODELS_PATH
        try:
            save_cards(merged, target_catalog)
            saved_msg = f"saved to {target_catalog}"
        except OSError as exc:
            saved_msg = f"catalog write failed: {exc}"
        self._eval_cache_key = None
        self._last_detail_key = None
        self.mode = "models"
        self.page = 0
        self._refresh_table()
        skip_note = f", {len(skipped)} skipped" if skipped else ""
        msg = f"Models: +{added} added, {updated} updated ({len(merged)} total{skip_note}) · {saved_msg}"
        self._set_status(msg)
        self._log(msg)

    def action_open_rig_setup(self, *, first_run: bool = False) -> None:
        self._log(f"Action: open_rig_setup (first_run={first_run})")
        self.push_screen(RigSetupModal(self.rig, first_run=first_run), self._on_rig_saved)

    def _on_rig_saved(self, new_rig: Rig | None) -> None:
        if new_rig is None:
            self._log("RigSetupModal cancelled")
            return
        target_rig = self.rig_path or DEFAULT_RIG_PATH
        try:
            target_rig.parent.mkdir(parents=True, exist_ok=True)
            target_rig.write_text(json.dumps(new_rig.to_dict(), indent=2) + "\n", encoding="utf-8")
            saved_msg = f"saved to {target_rig}"
        except OSError as exc:
            saved_msg = f"rig write failed: {exc}"
        self.rig = new_rig
        self.sub_title = _rig_summary(new_rig)
        self._eval_cache_key = None
        self._last_detail_key = None
        self._refresh_table()
        msg = f"Rig updated: {new_rig.name} · {saved_msg}"
        self._set_status(msg)
        self._log(msg)

    def action_cycle_sort(self) -> None:
        self._cycle_select("#sort-select", _SORT_OPTIONS)

    def action_cycle_tier(self) -> None:
        self._cycle_select("#tier-select", _TIER_OPTIONS)

    def action_cycle_ctx(self) -> None:
        self._cycle_select("#ctx-select", _CTX_OPTIONS)

    def action_cycle_kv(self) -> None:
        self._cycle_select("#kv-select", _KV_OPTIONS)

    def action_next_page(self) -> None:
        self.page += 1
        self._log(f"Action: next_page -> {self.page + 1}")
        self._refresh_table()

    def action_prev_page(self) -> None:
        self.page = max(0, self.page - 1)
        self._log(f"Action: prev_page -> {self.page + 1}")
        self._refresh_table()

    def action_toggle_debug(self) -> None:
        self.debug_enabled = not self.debug_enabled
        panel = self.query_one("#debug-panel", RichLog)
        btn = self.query_one("#btn-debug", Button)
        if self.debug_enabled:
            panel.remove_class("hidden")
            btn.variant = "warning"
            self._log("Debug console enabled (press d to hide)")
        else:
            panel.add_class("hidden")
            btn.variant = "default"
        self.page_size, _ = self._compute_layout_metrics()
        self._refresh_table()

    def action_show_help(self) -> None:
        self._log("Action: show_help")
        self.query_one("#detail", Static).update(_HELP_TEXT)

    def action_escape_or_back(self) -> None:
        search_input = self.query_one("#search", Input)
        if search_input.has_focus:
            self._log("Action: escape (blur search -> focus table)")
            self.query_one("#table", DataTable).focus()
            return
        self.action_go_back()

    def action_go_back(self) -> None:
        if self.mode == "hf_quants":
            self.mode = "hf_repos"
            self.page = 0
            self._log("Action: go_back hf_quants -> hf_repos")
            self._refresh_table()
        elif self.mode == "hf_repos":
            self.mode = "models"
            self.page = 0
            self._log("Action: go_back hf_repos -> models")
            self._refresh_table()


def run_tui(
    rig: Rig,
    cards: list[ModelCard] | None = None,
    ctx: int = 8192,
    kv: str = "q8_0/q8_0",
    debug: bool = False,
    catalog_path: Path | None = None,
    rig_path: Path | None = None,
    open_rig_setup: bool = False,
) -> int:
    """Launch the interactive Maxime Textual TUI."""
    initial_cards = list(cards) if cards else []
    if not initial_cards:
        cat = catalog_path or DEFAULT_MODELS_PATH
        if cat.is_file():
            initial_cards = load_cards(cat)
    if not initial_cards:
        sample = Path(__file__).with_name("examples") / "models.json"
        if sample.is_file():
            initial_cards = load_cards(sample)
    app = MaximeApp(
        rig=rig,
        cards=initial_cards,
        ctx=ctx,
        kv=kv,
        debug=debug,
        catalog_path=catalog_path,
        rig_path=rig_path,
        open_rig_setup=open_rig_setup,
    )
    result = app.run()
    return int(result or 0)
