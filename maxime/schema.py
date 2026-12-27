"""Flat data models, constants, sanity checks, and JSON loaders for Maxime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any

# Binary capacities (GiB/MiB/KiB) vs base-10 bandwidth/traffic (GB).
GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024
GB = 10 ** 9

# Exact ggml bytes per element: q8_0 = 34B / 32, q4_0 = 18B / 32.
KV_BYTES: dict[str, float] = {
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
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


def load_cards(path: str | Path) -> list[ModelCard]:
    """Load ModelCard(s) from a JSON file, GGUF file, or directory of both."""
    p = Path(path)
    if p.is_dir():
        cards: list[ModelCard] = []
        for entry in sorted(p.iterdir()):
            if entry.suffix.lower() == ".json":
                cards.extend(_load_json_cards(entry))
            elif entry.suffix.lower() == ".gguf":
                from .gguf_card import card_from_gguf

                cards.append(card_from_gguf(entry))
        return cards
    if p.suffix.lower() == ".gguf":
        from .gguf_card import card_from_gguf

        return [card_from_gguf(p)]
    return _load_json_cards(p)
