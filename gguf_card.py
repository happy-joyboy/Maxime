"""Minimal stdlib GGUF v2/v3 header reader to build a ModelCard."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
from typing import Any, BinaryIO

from .schema import ModelCard

_GGUF_MAGIC = b"GGUF"
_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # uint8
    1: ("<b", 1),   # int8
    2: ("<H", 2),   # uint16
    3: ("<h", 2),   # int16
    4: ("<I", 4),   # uint32
    5: ("<i", 4),   # int32
    6: ("<f", 4),   # float32
    7: ("<?", 1),   # bool
    10: ("<Q", 8),  # uint64
    11: ("<q", 8),  # int64
    12: ("<d", 8),  # float64
}
_SKIP_ARRAY_LIMIT = 1024


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF in GGUF header (wanted {n} bytes, got {len(data)})")
    return data


def _read_u32(fh: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fh, 4))[0]


def _read_u64(fh: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fh, 8))[0]


def _read_str(fh: BinaryIO) -> str:
    length = _read_u64(fh)
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_str(fh: BinaryIO) -> None:
    length = _read_u64(fh)
    fh.seek(length, os.SEEK_CUR)


def _read_value(fh: BinaryIO, vtype: int) -> Any:
    if vtype in _SCALAR_FMTS:
        fmt, size = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(fh, size))[0]
    if vtype == 8:
        return _read_str(fh)
    if vtype == 9:
        elem_type = _read_u32(fh)
        count = _read_u64(fh)
        if elem_type in _SCALAR_FMTS:
            _, size = _SCALAR_FMTS[elem_type]
            if count > _SKIP_ARRAY_LIMIT:
                fh.seek(count * size, os.SEEK_CUR)
                return None
            return [_read_value(fh, elem_type) for _ in range(count)]
        if elem_type == 8:
            if count > _SKIP_ARRAY_LIMIT:
                for _ in range(count):
                    _skip_str(fh)
                return None
            return [_read_str(fh) for _ in range(count)]
        # Nested array fallback: skip elements without retaining.
        for _ in range(count):
            _read_value(fh, elem_type)
        return None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _is_hex_hash(name: str) -> bool:
    return len(name) >= 24 and all(ch in "0123456789abcdefABCDEF" for ch in name)


def _is_routed_expert_tensor(name: str) -> bool:
    low = name.lower()
    if "shexp" in low or "shared_exp" in low:
        return False
    return ("_exps." in low) or ("_exp." in low) or low.endswith("exps.weight")


def _compute_tensor_sizes(tensors: list[tuple[str, int]], data_bytes: int) -> dict[str, int]:
    """Compute byte size of each tensor from sorted data offsets."""
    if not tensors:
        return {}
    ordered = sorted(tensors, key=lambda item: item[1])
    sizes: dict[str, int] = {}
    for idx, (name, offset) in enumerate(ordered):
        next_off = ordered[idx + 1][1] if idx + 1 < len(ordered) else data_bytes
        sizes[name] = max(0, next_off - offset)
    return sizes


def _map_arch(
    raw_arch: str,
    n_experts: int,
    swa_window: int,
    full_attn_interval: int,
    ssm_state: int,
    num_loops: int,
) -> str:
    low = raw_arch.lower()
    if "deepseek" in low or low == "mla":
        return "mla"
    if n_experts > 0 or any(tok in low for tok in ("moe", "mixtral", "dbrx")):
        return "moe"
    if any(tok in low for tok in ("mamba", "rwkv", "jamba", "qwen3next")) or full_attn_interval > 1 or ssm_state > 0:
        return "hybrid_linear"
    if swa_window > 0 or low in ("gemma2", "gemma3", "gemma4"):
        return "swa"
    if num_loops > 1:
        return "looped"
    return "dense"


def card_from_gguf(path: str | Path) -> ModelCard:
    """Read GGUF v2/v3 metadata and tensor shapes into a ModelCard."""
    p = Path(path)
    file_size = os.path.getsize(p)
    meta: dict[str, Any] = {}
    tensors: list[tuple[str, int]] = []
    total_params = 0

    with p.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{p} is not a GGUF file (magic={magic!r})")
        version = _read_u32(fh)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {p} (expected 2 or 3)")
        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)

        for _ in range(kv_count):
            key = _read_str(fh)
            vtype = _read_u32(fh)
            val = _read_value(fh, vtype)
            if val is not None:
                meta[key] = val

        for _ in range(tensor_count):
            tname = _read_str(fh)
            n_dims = _read_u32(fh)
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, n_dims * 8)) if n_dims else ()
            total_params += math.prod(dims) if dims else 0
            fh.seek(4, os.SEEK_CUR)  # ggml_type (u32)
            offset = _read_u64(fh)
            tensors.append((tname, offset))

        alignment = int(meta.get("general.alignment", 32) or 32)
        pos = fh.tell()
        data_base = ((pos + alignment - 1) // alignment) * alignment

    data_bytes = max(0, file_size - data_base)
    tensor_sizes = _compute_tensor_sizes(tensors, data_bytes)
    has_output = "output.weight" in tensor_sizes
    unstreamed_bytes = tensor_sizes.get("token_embd.weight", 0) if has_output else 0
    unstreamed_bytes += sum(sz for name, sz in tensor_sizes.items() if "per_layer" in name.lower())
    routed_expert_bytes = sum(sz for name, sz in tensor_sizes.items() if _is_routed_expert_tensor(name))

    raw_arch = str(meta.get("general.architecture", "dense"))
    raw_name = str(meta.get("general.name", p.stem))
    name = p.stem if (not raw_name or _is_hex_hash(raw_name)) else raw_name

    def _get(suffix: str, default: Any = 0) -> Any:
        return meta.get(f"{raw_arch}.{suffix}", default)

    n_layers = int(_get("block_count", 0))
    nextn = int(_get("nextn_predict_layers", 0) or 0)
    eff_layers = max(1, n_layers - nextn) if n_layers > 0 else 0

    n_heads = int(_get("attention.head_count", 0))
    n_heads_kv_raw = _get("attention.head_count_kv", n_heads)
    full_attn_layers: int | None = None
    if isinstance(n_heads_kv_raw, list):
        nonzero = [int(x) for x in n_heads_kv_raw if int(x) > 0]
        if not nonzero:
            n_heads_kv = 0
            full_attn_layers = 0
        else:
            n_heads_kv = max(nonzero)
            if len(nonzero) < eff_layers:
                full_attn_layers = len(nonzero)
    else:
        n_heads_kv = int(n_heads_kv_raw or n_heads)

    embd = int(_get("embedding_length", 0))
    default_dim = (embd // n_heads) if (embd > 0 and n_heads > 0) else 0
    head_dim_k = int(_get("attention.key_length", default_dim) or default_dim)
    head_dim_v_raw = _get("attention.value_length", None)
    head_dim_v = int(head_dim_v_raw) if head_dim_v_raw else None
    swa_k_raw = _get("attention.key_length_swa", None)
    swa_head_dim_k = int(swa_k_raw) if swa_k_raw else None
    swa_v_raw = _get("attention.value_length_swa", None)
    swa_head_dim_v = int(swa_v_raw) if swa_v_raw else None

    max_ctx = int(_get("context_length", 4096) or 4096)
    n_experts = int(_get("expert_count", 0) or 0)
    n_experts_used = int(_get("expert_used_count", 0) or 0)
    swa_window = int(_get("attention.sliding_window", 0) or 0)
    shared_kv_layers = int(_get("attention.shared_kv_layers", 0) or 0)
    kv_lora_rank = int(_get("attention.kv_lora_rank", 0) or 0)
    qk_rope_head_dim = int(_get("attention.qk_rope_head_dim", 0) or 0)
    full_attn_interval = int(_get("full_attention_interval", 0) or 0)
    ssm_state = int(_get("ssm.state_size", 0) or 0)
    ssm_inner = int(_get("ssm.inner_size", 0) or 0)
    num_loops = max(1, int(_get("num_loops", 1) or 1))

    if full_attn_interval > 1 and full_attn_layers is None:
        full_attn_layers = eff_layers // full_attn_interval

    swa_pattern = _get("attention.sliding_window_pattern", None)
    swa_layers = 0
    if isinstance(swa_pattern, list) and swa_pattern:
        swa_layers = sum(1 for flag in swa_pattern if flag)
        full_attn_layers = sum(1 for flag in swa_pattern if not flag)
    elif swa_window > 0:
        swa_layers = eff_layers // 2
        if full_attn_layers is None:
            full_attn_layers = max(0, eff_layers - swa_layers)

    recurrent_state_bytes = 0
    if ssm_state > 0 and ssm_inner > 0:
        rec_layers = max(0, eff_layers - (full_attn_layers if full_attn_layers is not None else 0))
        recurrent_state_bytes = rec_layers * ssm_inner * ssm_state * 4  # FP32 recurrent state.

    arch = _map_arch(raw_arch, n_experts, swa_window, full_attn_interval, ssm_state, num_loops)

    return ModelCard(
        name=name,
        arch=arch,
        file_size_bytes=file_size,
        total_params=total_params,
        n_layers=n_layers,
        n_heads_kv=n_heads_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
        max_ctx=max_ctx,
        quant=str(meta.get("general.file_type", "unknown")),
        swa_layers=swa_layers,
        swa_window=swa_window,
        full_attn_layers=full_attn_layers,
        recurrent_state_bytes=recurrent_state_bytes,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        n_experts=n_experts,
        n_experts_used=n_experts_used,
        unstreamed_bytes=unstreamed_bytes,
        routed_expert_bytes=routed_expert_bytes,
        shared_kv_layers=shared_kv_layers,
        swa_head_dim_k=swa_head_dim_k,
        swa_head_dim_v=swa_head_dim_v,
        num_loops=num_loops,
    )
