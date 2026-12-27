"""Flat data models, constants, sanity checks, and JSON loaders for Maxime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
import os
from pathlib import Path
import re
from typing import Any, Callable

# Binary capacities (GiB/MiB/KiB) vs base-10 bandwidth/traffic (GB).
GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024
GB = 10 ** 9

DEFAULT_MODELS_PATH = Path.home() / ".config" / "maxime" / "models.json"
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_IGNORE_DIR_JSON = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "chat_template.json",
}

# Exact ggml bytes per element: q8_0 = 34B / 32, q5_1 = 24B / 32, q5_0 = 22B / 32, q4_0 = 18B / 32.
KV_BYTES: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "f8_e4m3": 1.0,
    "q5_1": 0.75,
    "q5_0": 0.6875,
    "q4_0": 0.5625,
}


def _filter_fields(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    allowed = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in allowed}


@dataclass
class HostRAM:
    total_gib: float
    usable_gib: float
    bw_gbs: float
    os_reserve_gib: float = 2.0
    efficiency: float = 0.80


@dataclass
class Device:
    name: str
    backend: str
    total_gib: float
    usable_gib: float
    bw_gbs: float
    unified: bool = False
    pcie_bw_gbs: float = 16.0
    reserved_gib: float = 0.0
    efficiency: float = 0.80


@dataclass
class Rig:
    name: str
    host_ram: HostRAM
    devices: list[Device]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rig:
        host = HostRAM(**_filter_fields(HostRAM, data["host_ram"]))
        devs = [Device(**_filter_fields(Device, d)) for d in data.get("devices", [])]
        return cls(name=data["name"], host_ram=host, devices=devs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ModelCard:
    name: str
    arch: str
    file_size_bytes: int
    total_params: int
    n_layers: int
    n_heads_kv: int
    head_dim_k: int
    max_ctx: int
    quant: str = "unknown"
    active_params: int | None = None
    head_dim_v: int | None = None
    mmproj_bytes: int = 0
    swa_layers: int = 0
    swa_window: int = 0
    full_attn_layers: int | None = None
    recurrent_state_bytes: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    shared_weight_ratio: float = 0.15
    n_experts: int = 0
    n_experts_used: int = 0
    unstreamed_bytes: int = 0
    routed_expert_bytes: int = 0
    shared_kv_layers: int = 0
    swa_head_dim_k: int | None = None
    swa_head_dim_v: int | None = None
    num_loops: int = 1

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCard:
        return cls(**_filter_fields(cls, data))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FitReport:
    model_name: str
    arch: str
    tier: str  # ZERO_OFFLOAD | SAFE_HYBRID | SWAP_OOM
    runnable: bool
    ctx_target: int
    kv_quant: str
    weights_gib: float
    kv_gib: float
    scratch_gib: float
    gpu_allocations: list[dict[str, Any]]
    ram_spill_gib: float
    vram_headroom_gib: float
    ram_headroom_gib: float
    max_ctx_zero_offload: int
    max_ctx_hybrid: int
    theo_tps: float
    est_tps: float
    bottleneck: str
    warnings: list[str]
    theo_tps_d0: float = 0.0
    est_tps_d0: float = 0.0
    moe_mode: str = "static"
    moe_cache_est_tps_d0: float | None = None
    moe_cache_est_tps: float | None = None
    moe_cache_hit_pct: float | None = None
    moe_cache_cpu_share: float | None = None
    moe_cache_tok_slots: float | None = None
    hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sanity_check_card(card: ModelCard) -> list[str]:
    """Return warnings for broken or implausible model metadata."""
    warns: list[str] = []
    if card.file_size_bytes <= 0:
        warns.append("file_size_bytes must be > 0")
    if card.total_params <= 0:
        warns.append("total_params must be > 0")
    if card.n_layers <= 0:
        warns.append("n_layers must be > 0")
    if card.max_ctx <= 0:
        warns.append("max_ctx must be > 0")
    if card.active_params is not None:
        if card.active_params < 0:
            warns.append(f"active_params ({card.active_params}) must be >= 0")
        elif card.total_params > 0 and card.active_params > card.total_params:
            warns.append(
                f"active_params ({card.active_params}) exceeds total_params ({card.total_params})"
            )
    if card.n_heads_kv < 0:
        warns.append("n_heads_kv must be >= 0")
    if card.head_dim_k < 0:
        warns.append("head_dim_k must be >= 0")
    if card.head_dim_v is not None and card.head_dim_v < 0:
        warns.append("head_dim_v must be >= 0")
    if card.mmproj_bytes < 0:
        warns.append("mmproj_bytes must be >= 0")
    if card.n_experts < 0 or card.n_experts_used < 0:
        warns.append("n_experts and n_experts_used must be >= 0")
    if card.file_size_bytes > 0 and card.unstreamed_bytes > card.file_size_bytes:
        warns.append(
            f"unstreamed_bytes ({card.unstreamed_bytes}) exceeds file_size_bytes ({card.file_size_bytes})"
        )
    if card.file_size_bytes > 0 and card.routed_expert_bytes > card.file_size_bytes:
        warns.append(
            f"routed_expert_bytes ({card.routed_expert_bytes}) exceeds file_size_bytes ({card.file_size_bytes})"
        )
    if card.file_size_bytes > 0 and card.total_params > 0:
        bpw = (card.file_size_bytes * 8.0) / card.total_params
        if bpw < 1.2 or bpw > 34.0:
            warns.append(
                f"Suspicious bits-per-weight ({bpw:.2f} bpw): check file_size_bytes / total_params metadata"
            )
    return warns


def load_rig(path: str | Path) -> Rig:
    """Load a Rig definition from a JSON file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        return Rig.from_dict(json.load(fh))


def _load_json_cards(path: Path) -> list[ModelCard]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        return [ModelCard.from_dict(item) for item in data]
    if isinstance(data, dict):
        if "models" in data and isinstance(data["models"], list):
            return [ModelCard.from_dict(item) for item in data["models"]]
        return [ModelCard.from_dict(data)]
    raise ValueError(f"Unsupported JSON structure in {path}")


def _mmproj_size_in_dir(directory: Path) -> int:
    total = 0
    try:
        entries = list(directory.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() == ".gguf" and "mmproj" in entry.name.lower():
            try:
                total += os.path.getsize(entry)
            except OSError:
                pass
    return total


def _parse_local_gguf_group(files: list[Path]) -> ModelCard:
    from .gguf_card import card_from_stream

    ordered = sorted(files, key=lambda f: f.name)
    file_size = sum(os.path.getsize(f) for f in ordered)
    first = ordered[0]
    match = _SHARD_RE.match(first.name)
    stem = match.group(1) if match else first.stem
    with first.open("rb") as fh:
        card = card_from_stream(fh, file_size, stem)
    if card.mmproj_bytes == 0:
        card.mmproj_bytes = _mmproj_size_in_dir(first.parent)
    return card


def scan_models(
    paths: list[str | Path],
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[ModelCard], list[tuple[str, str]]]:
    """Recursively scan JSON/GGUF files or directories into ModelCards.

    Skips mmproj*.gguf files (attaching their byte size to sibling models) and
    groups multi-shard GGUF files by stem. Returns (cards, skipped).
    """
    json_files: list[Path] = []
    gguf_groups: dict[tuple[Path, str], list[Path]] = {}
    seen_json: set[Path] = set()
    seen_gguf: set[Path] = set()
    skipped: list[tuple[str, str]] = []

    def _add_gguf(f: Path) -> None:
        resolved = f.resolve()
        if resolved in seen_gguf:
            return
        if "mmproj" in f.name.lower():
            if log_fn:
                log_fn(f"[scan] skip mmproj: {f}")
            return
        seen_gguf.add(resolved)
        match = _SHARD_RE.match(f.name)
        key = (f.parent.resolve(), match.group(1) if match else f.name)
        gguf_groups.setdefault(key, []).append(f)

    for raw in paths:
        p = Path(raw).expanduser()
        if not p.exists():
            skipped.append((str(p), "Path not found"))
            continue
        if p.is_dir():
            for entry in sorted(p.rglob("*")):
                if not entry.is_file():
                    continue
                if any(part.startswith(".") for part in entry.relative_to(p).parts):
                    continue
                suffix = entry.suffix.lower()
                if suffix == ".json":
                    lname = entry.name.lower()
                    if lname in _IGNORE_DIR_JSON or lname.endswith(".index.json"):
                        continue
                    resolved = entry.resolve()
                    if resolved not in seen_json:
                        seen_json.add(resolved)
                        json_files.append(entry)
                elif suffix == ".gguf":
                    _add_gguf(entry)
        elif p.is_file():
            suffix = p.suffix.lower()
            if suffix == ".json":
                resolved = p.resolve()
                if resolved not in seen_json:
                    seen_json.add(resolved)
                    json_files.append(p)
            elif suffix == ".gguf":
                match = _SHARD_RE.match(p.name)
                if match:
                    stem = match.group(1)
                    for sib in sorted(p.parent.glob("*.gguf")):
                        sm = _SHARD_RE.match(sib.name)
                        if sm and sm.group(1) == stem:
                            _add_gguf(sib)
                else:
                    _add_gguf(p)
            else:
                skipped.append((str(p), f"Unsupported file type: {p.suffix or '(none)'}"))

    cards: list[ModelCard] = []
    for jf in json_files:
        try:
            loaded = _load_json_cards(jf)
            cards.extend(loaded)
            if log_fn:
                log_fn(f"[scan] json {jf}: {len(loaded)} card(s)")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            skipped.append((str(jf), str(exc)))
            if log_fn:
                log_fn(f"[scan] skipped {jf}: {exc}")

    for (_parent, _key), files in sorted(gguf_groups.items(), key=lambda item: str(item[1][0])):
        try:
            card = _parse_local_gguf_group(files)
            cards.append(card)
            if log_fn:
                shard_info = f" ({len(files)} shards)" if len(files) > 1 else ""
                log_fn(f"[scan] gguf {files[0]}{shard_info} -> {card.name} [{card.arch}]")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            skipped.append((str(files[0]), str(exc)))
            if log_fn:
                log_fn(f"[scan] skipped {files[0]}: {exc}")

    return cards, skipped


def merge_cards(
    existing: list[ModelCard],
    incoming: list[ModelCard],
) -> tuple[list[ModelCard], int, int]:
    """Merge incoming cards into existing by card.name, preserving order."""
    merged = list(existing)
    index = {c.name: i for i, c in enumerate(merged)}
    added = 0
    updated = 0
    for card in incoming:
        if card.name in index:
            merged[index[card.name]] = card
            updated += 1
        else:
            index[card.name] = len(merged)
            merged.append(card)
            added += 1
    return merged, added, updated


def save_cards(cards: list[ModelCard], path: str | Path = DEFAULT_MODELS_PATH) -> Path:
    """Write ModelCards to a JSON catalog file."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([c.to_dict() for c in cards], indent=2) + "\n", encoding="utf-8")
    return out


def load_cards(path: str | Path) -> list[ModelCard]:
    """Load ModelCard(s) from a JSON file, GGUF file, or directory of both."""
    p = Path(path)
    if p.is_dir():
        cards, _skipped = scan_models([p])
        return cards
    if p.suffix.lower() == ".gguf":
        from .gguf_card import card_from_gguf

        return [card_from_gguf(p)]
    return _load_json_cards(p)
