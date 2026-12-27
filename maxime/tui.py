"""Interactive Textual TUI for Maxime (optional dependency: textual).

Launch with:
    python3 -m maxime --tui
    python3 -m maxime --tui --debug
    python3 -m maxime --rig my_rig.json --models model.gguf --tui
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, DataTable, Footer, Header, Input, RichLog, Select, Static

from . import __version__
from .hf import cards_from_hf, search_hf_models
from .schema import DEFAULT_MODELS_PATH, FitReport, ModelCard, Rig, load_cards
from .solver import evaluate_model

MIN_PAGE_SIZE = 15
_CTX_OPTIONS = [(f"{c // 1024}K", c) for c in (4096, 8192, 16384, 32768, 65536, 131072)]
_KV_OPTIONS = [("q8/q4", "q8_0/q4_0"), ("q8/q8", "q8_0/q8_0"), ("f16", "f16")]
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

_HELP_TEXT = """[bold]Maxime Controls & Where Things Go[/bold]

[bold dim]TOOLBAR[/bold dim]
  [cyan]Search input[/cyan]  Types a live filter in Local mode; press [bold]Enter[/bold] or [bold]Search HF[/bold] to query Hugging Face Hub.
  [cyan]×[/cyan]             Clears the search/filter input.
  [cyan]Search HF[/cyan]     Calls HF Hub API (/api/models?filter=gguf, limit 60) on a background thread.
  [cyan]Debug[/cyan]         Toggles the live Debug Console at the bottom (same as [bold]d[/bold] or [bold]--debug[/bold]).
  [cyan]Sort / Tier[/cyan]   Sorts by Fit/Speed, Name, Downloads, Likes, or Newest; filters All / Zero / Runnable.
  [cyan]Ctx / KV[/cyan]      Re-runs solver math instantly for every visible model at the chosen context & KV quant.

[bold dim]NAVIGATION & DRILL-DOWN[/bold dim]
  [cyan]↑ / ↓[/cyan]         Highlight row (sidebar updates live).
  [cyan]Enter[/cyan]         In HF search results, opens remote GGUF headers via HTTP Range (zero weight download).
  [cyan]Inspect Quants[/cyan] Same as Enter — reads header once, derives sibling quants, caches by OID.
  [cyan]← Back / Esc[/cyan]  Blurs Search first; otherwise steps back: HF Quants → HF Repos → Local Models.
  [cyan]n / p[/cyan]         Next / Previous page (page size grows automatically with terminal height).
  [cyan]? / d / q[/cyan]     Show this help / toggle Debug Console / quit.
"""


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


def _format_report_detail(rig: Rig, r: FitReport) -> str:
    badge = _TIER_BADGE.get(r.tier, r.tier)
    gpu_cap = sum(max(0.0, d.usable_gib - d.reserved_gib) for d in rig.devices)
    gpu_used = sum(a.get("used_gib", 0.0) for a in r.gpu_allocations)
    ram_used = max(0.0, rig.host_ram.usable_gib - r.ram_headroom_gib)

    lines = [
        f"[bold]{r.model_name}[/bold]",
        f"{badge}  ·  [cyan]{r.arch}[/cyan]  ·  [dim]KV {r.kv_quant}[/dim]",
        "",
        "[bold dim]MEMORY BUDGET[/bold dim]",
    ]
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
            f"  Speed @Ctx:   [bold]{r.est_tps:.1f} t/s[/bold]  [dim](theo {r.theo_tps:.1f})[/dim]",
            f"  Max Ctx Zero: [green]{r.max_ctx_zero_offload:,}[/green]",
            f"  Max Ctx Hyb:  [yellow]{r.max_ctx_hybrid:,}[/yellow]",
            f"  Bottleneck:   [bold]{r.bottleneck}[/bold]",
        ]
    )
    if r.warnings:
        lines.append("")
        lines.append("[bold yellow]WARNINGS[/bold yellow]")
        for w in r.warnings:
            lines.append(f"  [yellow]![/yellow] {w}")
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
        min-width: 12;
        width: 12;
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
    ) -> None:
        super().__init__()
        self.rig = rig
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
        self._visible_reports: list[FitReport] = []
        self._visible_repos: list[dict[str, Any]] = []
        self._selected_report: FitReport | None = None
        self._selected_repo: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="toolbar-top"):
            yield Input(placeholder="Filter local or search HF... [/]", id="search")
            yield Button("×", id="btn-clear", variant="default")
            yield Button("Search HF", id="btn-hf", variant="primary")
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

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_layout(event.size.width)
        new_ps, _ = self._compute_layout_metrics()
        if new_ps != self.page_size:
            self.page_size = new_ps
            self._log(f"Resize {event.size.width}x{event.size.height} -> page_size={self.page_size}")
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
        table = self.query_one("#table", DataTable)
        table.clear(columns=True)
        self.page_size, left_inner = self._compute_layout_metrics()

        if self.mode == "hf_repos":
            repos = list(self.hf_repos)
            total_pages = max(1, (len(repos) + self.page_size - 1) // self.page_size)
            self.page = max(0, min(self.page, total_pages - 1))
            start = self.page * self.page_size
            self._visible_repos = repos[start : start + self.page_size]
            self._visible_reports = []
            repo_w = max(28, left_inner - 30)
            table.add_columns("Repo ID", "Downloads", "Likes", "Updated")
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
                self._show_repo(0)
            else:
                self._clear_detail("No Hugging Face repos matched.")
            return

        cards = self._active_cards()
        if self.mode == "models" and self.search_text:
            q = self.search_text.lower()
            cards = [c for c in cards if q in c.name.lower() or q in c.arch.lower() or q in c.quant.lower()]

        reports = [evaluate_model(self.rig, c, ctx_target=self.ctx, kv_quant=self.kv) for c in cards]
        if self.tier_filter == "zero":
            reports = [r for r in reports if r.tier == "ZERO_OFFLOAD"]
        elif self.tier_filter == "runnable":
            reports = [r for r in reports if r.tier in ("ZERO_OFFLOAD", "SAFE_HYBRID")]

        if self.sort_mode == "fit":
            reports.sort(key=lambda r: (_tier_rank(r.tier), -r.est_tps))
        else:
            reports.sort(key=lambda r: r.model_name.lower())

        total_pages = max(1, (len(reports) + self.page_size - 1) // self.page_size)
        self.page = max(0, min(self.page, total_pages - 1))
        start = self.page * self.page_size
        self._visible_reports = reports[start : start + self.page_size]
        self._visible_repos = []

        model_w = max(24, left_inner - 36)
        table.add_columns("Tier", "Model", "Arch", "D0", "Ctx", "Max0")
        for r in self._visible_reports:
            badge = _TIER_BADGE.get(r.tier, r.tier)
            table.add_row(
                badge,
                r.model_name[:model_w],
                r.arch[:13],
                f"{r.est_tps_d0:.1f}",
                f"{r.est_tps:.1f}",
                _fmt_ctx(r.max_ctx_zero_offload),
            )

        src = f"HF: {self.active_repo_id}" if self.mode == "hf_quants" else "Local"
        self._set_status(
            f"{src} · {len(reports)} model(s) · {self.page_size}/page · ctx={self.ctx:,} · kv={self.kv}"
        )
        self.query_one("#page-label", Static).update(f"Page {self.page + 1}/{total_pages}")
        self.query_one("#btn-prev", Button).disabled = self.page == 0
        self.query_one("#btn-next", Button).disabled = self.page >= total_pages - 1
        if self._visible_reports:
            self._show_report(0)
        else:
            self._clear_detail("No models match the current filter.")

    def _sync_back_button(self) -> None:
        btn = self.query_one("#btn-back", Button)
        if self.mode in ("hf_quants", "hf_repos"):
            btn.remove_class("hidden")
        else:
            btn.add_class("hidden")

    def _clear_detail(self, msg: str) -> None:
        self._selected_report = None
        self._selected_repo = None
        self.query_one("#detail", Static).update(msg)
        self.query_one("#btn-inspect", Button).add_class("hidden")
        self._sync_back_button()

    def _show_report(self, row_idx: int) -> None:
        if 0 <= row_idx < len(self._visible_reports):
            rep = self._visible_reports[row_idx]
            self._selected_report = rep
            self._selected_repo = None
            self.query_one("#detail", Static).update(_format_report_detail(self.rig, rep))
            self.query_one("#btn-inspect", Button).add_class("hidden")
            self._sync_back_button()

    def _show_repo(self, row_idx: int) -> None:
        if 0 <= row_idx < len(self._visible_repos):
            item = self._visible_repos[row_idx]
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
        if not self.is_mounted:
            return
        if event.input.id == "search" and self.mode == "models":
            self.search_text = event.value.strip()
            self.page = 0
            self._refresh_table()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search":
            q = event.value.strip()
            self._log(f"InputSubmitted search='{q}'")
            if q:
                self._start_search(q)

    def on_select_changed(self, event: Select.Changed) -> None:
        if not self.is_mounted or event.value == Select.BLANK:
            return
        sid = event.select.id
        self._log(f"SelectChanged {sid} -> {event.value}")
        if sid == "ctx-select":
            self.ctx = int(event.value)
        elif sid == "kv-select":
            self.kv = str(event.value)
        elif sid == "tier-select":
            self.tier_filter = str(event.value)
            self.page = 0
        elif sid == "sort-select":
            self.sort_mode = str(event.value)
            if self.mode == "hf_repos" and self.hf_query and self.sort_mode in ("downloads", "likes", "lastModified"):
                self._start_search(self.hf_query)
                return
        self._refresh_table()

    def on_button_pressed(self, event: Button.Pressed) -> None:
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
    app = MaximeApp(rig=rig, cards=initial_cards, ctx=ctx, kv=kv, debug=debug)
    result = app.run()
    return int(result or 0)
