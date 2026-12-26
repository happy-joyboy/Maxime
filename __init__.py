"""Maxime: portable, stdlib-only local LLM fit & roofline estimator."""

__version__ = "0.2.0"

from .architectures import ARCH_HANDLERS, ArchMetrics, calc_arch_metrics, register_arch
from .gguf_card import card_from_gguf
from .probe import DEFAULT_RIG_PATH, init_rig_interactive, probe_rig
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
    "DEFAULT_RIG_PATH",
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
    "init_rig_interactive",
    "load_cards",
    "load_rig",
    "probe_rig",
    "register_arch",
    "sanity_check_card",
]
