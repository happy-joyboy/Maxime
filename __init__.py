"""Maxime: portable, stdlib-only local LLM fit & roofline estimator."""

__version__ = "0.1.0"

from .architectures import ARCH_HANDLERS, ArchMetrics, calc_arch_metrics, register_arch
from .gguf_card import card_from_gguf
from .probe import probe_rig
from .schema import (
    GB,
    GIB,
    KV_BYTES,
    MIB,
    Device,
    FitReport,
    HostRAM,
    ModelCard,
    Rig,
    load_cards,
    load_rig,
    sanity_check_card,
)
from .solver import evaluate_model

__all__ = [
    "__version__",
    "ARCH_HANDLERS",
    "ArchMetrics",
    "Device",
    "FitReport",
    "GB",
    "GIB",
    "HostRAM",
    "KV_BYTES",
    "MIB",
    "ModelCard",
    "Rig",
    "calc_arch_metrics",
    "card_from_gguf",
    "evaluate_model",
    "load_cards",
    "load_rig",
    "probe_rig",
    "register_arch",
    "sanity_check_card",
]
