"""Command-line interface for Maxime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .gguf_card import card_from_gguf
from .hf import cards_from_hf, search_hf_models
from .probe import DEFAULT_RIG_PATH, init_rig_interactive, probe_rig_with_notes
from .schema import (
    DEFAULT_MODELS_PATH,
    FitReport,
    ModelCard,
    Rig,
    load_cards,
    load_rig,
    merge_cards,
    save_cards,
    scan_models,
)
from .solver import evaluate_model


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="maxime",
        description="Portable local LLM fit & roofline estimator (stdlib only).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--rig", help="Path to rig JSON file.")
    p.add_argument("--probe-rig", action="store_true", help="Probe the current machine's RAM/GPUs.")
    p.add_argument(
        "--init-rig",
        nargs="?",
        const="__DEFAULT__",
        metavar="PATH",
        help=f"Interactively probe hardware, prompt for bandwidths, and save rig JSON (default: {DEFAULT_RIG_PATH}).",
    )
    p.add_argument("--models", nargs="+", help="Path(s) to model card JSON file(s), GGUF(s), or director(ies).")
    p.add_argument(
        "--scan-models",
        nargs="+",
        metavar="PATH",
        help="Scan GGUF/JSON file(s) or director(ies) recursively and save/merge them into the local model catalog.",
    )
    p.add_argument(
        "--catalog",
        metavar="PATH",
        help=f"Path to saved local model catalog JSON (default: {DEFAULT_MODELS_PATH}).",
    )
    p.add_argument("--from-gguf", help="Read a single GGUF file header directly.")
    p.add_argument("--hf", help="Evaluate GGUF quants (or config.json fallback) from a Hugging Face repo ID.")
    p.add_argument("--quant-filter", help="Substring filter for --hf GGUF quants (e.g. Q4_K_M, IQ4_XS).")
    p.add_argument("--hf-quant", default="Q4_K_M", help="Quant used for --hf config.json fallback (default: Q4_K_M).")
    p.add_argument("--search", help="Search Hugging Face Hub for GGUF repos (no rig required).")
    p.add_argument("--sort", default="downloads", help="Sort order for --search (default: downloads).")
    p.add_argument("--limit", type=int, default=15, help="Max results for --search (default: 15).")
    p.add_argument("--author", help="Optional author/org filter for --search.")
    p.add_argument("--ctx", type=int, default=8192, help="Target context length (default: 8192).")
    p.add_argument("--kv", default="q8_0/q8_0", help="KV cache quant spec, e.g. q8_0/q4_0 (default: q8_0/q8_0).")
    p.add_argument("--include-mmproj", action="store_true", help="Include vision projector bytes.")
    p.add_argument("--max-ram-spill", type=float, default=None, help="Maximum allowed host RAM spill in GiB.")
    p.add_argument("--slots", type=int, default=1, help="Concurrent KV cache slots (default: 1).")
    p.add_argument(
        "--moe-mode",
        choices=("static", "dynamic_cache"),
        default="static",
        help="MoE offload estimate mode: 'static' (--n-cpu-moe) or 'dynamic_cache' (--moe-cache-mib).",
    )
    p.add_argument(
        "--moe-cpu-share",
        type=float,
        default=None,
        help="Override CPU miss share (0.0-1.0) for dynamic_cache mode (default: auto from RAM vs PCIe BW).",
    )
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    p.add_argument("--show-oom", action="store_true", help="Include SWAP_OOM rows in table output.")
    p.add_argument(
        "--tui",
        action="store_true",
        help="Launch the interactive Textual TUI (optional dependency: 'textual').",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug tracing (stderr in CLI; live Debug Console in --tui).",
    )
    return p


def _format_rig(rig: Rig, notes: list[str]) -> str:
    lines = [f"Rig: {rig.name}"]
    hr = rig.host_ram
    lines.append(
        f"  Host RAM: {hr.total_gib:.2f} GiB total, {hr.usable_gib:.2f} GiB usable, "
        f"{hr.bw_gbs:.1f} GB/s (eff {hr.efficiency:.2f})"
    )
    if rig.devices:
        for d in rig.devices:
            tag = " [unified]" if d.unified else ""
            lines.append(
                f"  Device:   {d.name} ({d.backend}){tag} — {d.total_gib:.2f} GiB total, "
                f"{d.usable_gib:.2f} GiB usable, {d.bw_gbs:.1f} GB/s, PCIe {d.pcie_bw_gbs:.1f} GB/s"
            )
    else:
        lines.append("  Device:   (none detected)")
    for note in notes:
        lines.append(f"  Note:     {note}")
    return "\n".join(lines)


def _format_table(rig: Rig, reports: list[FitReport], show_oom: bool) -> str:
    visible = reports if show_oom else [r for r in reports if r.tier != "SWAP_OOM"]
    hidden = len(reports) - len(visible)
    lines = [
        f"Rig: {rig.name} | ctx={reports[0].ctx_target if reports else 0} | kv={reports[0].kv_quant if reports else ''}",
        f"{'Model':<32} {'Arch':<13} {'Tier':<12} {'W(GiB)':>7} {'KV(GiB)':>7} {'Spill':>7} {'D0 t/s':>7} {'Ctx t/s':>7} {'MaxCtx0':>8} {'MaxCtxH':>8}  {'Bottleneck'}",
        "-" * 128,
    ]
    for r in visible:
        lines.append(
            f"{r.model_name[:32]:<32} {r.arch:<13} {r.tier:<12} "
            f"{r.weights_gib:>7.2f} {r.kv_gib:>7.2f} {r.ram_spill_gib:>7.2f} "
            f"{r.est_tps_d0:>7.1f} {r.est_tps:>7.1f} {r.max_ctx_zero_offload:>8} {r.max_ctx_hybrid:>8}  {r.bottleneck}"
        )
        for w in r.warnings:
            lines.append(f"    ! {w}")
        for h in r.hints:
            lines.append(f"    ~ {h}")
    if hidden > 0:
        lines.append(f"\n({hidden} model(s) gated as SWAP_OOM; pass --show-oom to inspect)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(argv)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _run(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    log_fn = (lambda msg: print(msg, file=sys.stderr)) if args.debug else None
    if args.search:
        results = search_hf_models(args.search, sort=args.sort, limit=args.limit, author=args.author, log_fn=log_fn)
        if args.as_json:
            print(json.dumps(results, indent=2))
        else:
            print(f"{'Repo ID':<50} {'Downloads':>10} {'Likes':>6} {'Updated':>10}")
            print("-" * 80)
            for item in results:
                print(f"{item['id'][:50]:<50} {item['downloads']:>10} {item['likes']:>6} {item['lastModified']:>10}")
        return 0

    catalog_path = Path(args.catalog).expanduser() if args.catalog else None

    if args.scan_models:
        target_catalog = catalog_path or DEFAULT_MODELS_PATH
        existing = load_cards(target_catalog) if target_catalog.is_file() else []
        scanned, skipped = scan_models(args.scan_models, log_fn=log_fn)
        merged, added, updated = merge_cards(existing, scanned)
        saved = save_cards(merged, target_catalog)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "catalog": str(saved),
                        "added": added,
                        "updated": updated,
                        "total": len(merged),
                        "skipped": [{"path": p, "reason": r} for p, r in skipped],
                    },
                    indent=2,
                )
            )
        else:
            print(f"Saved catalog: {saved} (+{added} added, {updated} updated, {len(merged)} total)")
            for path_str, reason in skipped:
                print(f"  skipped {path_str}: {reason}", file=sys.stderr)
        if not args.tui:
            return 0

    probe_notes: list[str] = []
    rig_path: Path = Path(args.rig).expanduser() if args.rig else DEFAULT_RIG_PATH
    open_rig_setup = False

    if args.init_rig is not None:
        out_path = None if args.init_rig == "__DEFAULT__" else Path(args.init_rig)
        rig, saved_path = init_rig_interactive(output_path=out_path)
        print(f"\nSaved rig profile to: {saved_path}")
        print(f"Try: python3 -m maxime --rig {saved_path} --models <model.gguf> --ctx 16384 --kv q8_0/q4_0")
        return 0

    if args.rig:
        rig = load_rig(args.rig)
    elif args.probe_rig:
        rig, probe_notes = probe_rig_with_notes()
    elif DEFAULT_RIG_PATH.is_file():
        print(
            f"Using saved rig: {DEFAULT_RIG_PATH} (pass --rig or --probe-rig to override)",
            file=sys.stderr,
        )
        rig = load_rig(DEFAULT_RIG_PATH)
    elif args.tui:
        rig, probe_notes = probe_rig_with_notes()
        open_rig_setup = True
    else:
        print(
            "Error: no saved rig found. Run 'python3 -m maxime --init-rig' or pass --rig <path> / --probe-rig",
            file=sys.stderr,
        )
        return 2

    cards: list[ModelCard] = []
    if args.models:
        for model_path in args.models:
            cards.extend(load_cards(model_path))
    if args.from_gguf:
        cards.append(card_from_gguf(args.from_gguf))
    if args.hf:
        cards.extend(
            cards_from_hf(
                args.hf,
                quant_filter=args.quant_filter,
                quant_fallback=args.hf_quant,
                log_fn=log_fn,
            )
        )
    if not cards and catalog_path and not args.scan_models:
        cards.extend(load_cards(catalog_path))

    if args.tui:
        try:
            from .tui import run_tui
        except ImportError:
            print(
                "Error: --tui requires the optional 'textual' package.\n"
                "Install it with: uv pip install textual   (or: pip install textual)",
                file=sys.stderr,
            )
            return 2
        return run_tui(
            rig,
            cards or None,
            ctx=args.ctx,
            kv=args.kv,
            debug=args.debug,
            catalog_path=catalog_path,
            rig_path=rig_path,
            open_rig_setup=open_rig_setup,
        )

    if not cards:
        if args.as_json:
            for note in probe_notes:
                print(f"Note: {note}", file=sys.stderr)
            print(json.dumps(rig.to_dict(), indent=2))
        else:
            print(_format_rig(rig, probe_notes))
        return 0

    reports = [
        evaluate_model(
            rig,
            card,
            ctx_target=args.ctx,
            kv_quant=args.kv,
            include_mmproj=args.include_mmproj,
            max_ram_spill_gib=args.max_ram_spill,
            concurrent_slots=args.slots,
            moe_mode=args.moe_mode,
            moe_cpu_share=args.moe_cpu_share,
        )
        for card in cards
    ]
    if args.hf:
        tier_rank = {"ZERO_OFFLOAD": 0, "SAFE_HYBRID": 1, "SWAP_OOM": 2}
        reports.sort(key=lambda r: (tier_rank.get(r.tier, 3), -r.est_tps))

    if args.as_json:
        payload = {"rig": rig.to_dict(), "reports": [r.to_dict() for r in reports]}
        print(json.dumps(payload, indent=2))
    else:
        print(_format_table(rig, reports, args.show_oom))
    return 0
