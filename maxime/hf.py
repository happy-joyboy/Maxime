"""Zero-download Hugging Face Hub client (stdlib only, HTTP Range GGUF reader + ETag cache)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from .gguf_card import card_from_stream
from .schema import ModelCard

DEFAULT_HF_CACHE = Path.home() / ".cache" / "maxime" / "hf"
_HF_API = "https://huggingface.co/api/models"
_HF_BASE = "https://huggingface.co"
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"(IQ\d_[A-Z]+|UD-[A-Z0-9_]+|Q\d_[A-Z0-9_]+|MXFP4|BF16|F16|F32)", re.IGNORECASE)

QUANT_BPW: dict[str, float] = {
    "Q2_K": 3.00,
    "IQ3_XXS": 3.06,
    "Q3_K_M": 3.90,
    "IQ4_XS": 4.25,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.65,
    "Q6_K": 6.56,
    "Q8_0": 8.50,
    "BF16": 16.0,
    "F16": 16.0,
}


def _auth_headers() -> dict[str, str]:
    headers = {"User-Agent": "maxime/0.3.0"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _emit(log_fn: Callable[[str], None] | None, msg: str) -> None:
    if log_fn is not None:
        log_fn(msg)


def _http_get_bytes(
    url: str,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    log_fn: Callable[[str], None] | None = None,
) -> bytes:
    headers = _auth_headers()
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(url, headers=headers)
    t0 = time.monotonic()
    rng_hdr = extra_headers.get("Range") if extra_headers else None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            ms = (time.monotonic() - t0) * 1000.0
            tag = f"Range {rng_hdr}" if rng_hdr else "GET"
            _emit(log_fn, f"[HF] {tag} {url} -> {resp.status} ({len(data) / 1024:.1f} KiB, {ms:.0f} ms)")
            return data
    except urllib.error.HTTPError as exc:
        ms = (time.monotonic() - t0) * 1000.0
        _emit(log_fn, f"[HF] ERROR HTTP {exc.code} {url} ({ms:.0f} ms)")
        if exc.code in (401, 403):
            raise ValueError(f"Hugging Face HTTP {exc.code} for {url} (set HF_TOKEN for gated repos)") from exc
        raise ValueError(f"Hugging Face HTTP {exc.code} for {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        ms = (time.monotonic() - t0) * 1000.0
        _emit(log_fn, f"[HF] ERROR Network {url} ({ms:.0f} ms): {exc.reason}")
        raise ValueError(f"Network error contacting Hugging Face ({url}): {exc.reason}") from exc


def _http_get_json(url: str, timeout: float = 20.0, log_fn: Callable[[str], None] | None = None) -> Any:
    return json.loads(_http_get_bytes(url, timeout=timeout, log_fn=log_fn).decode("utf-8"))


class HTTPRangeReader:
    """Lazy seekable binary reader backed by HTTP Range requests (skips tokenizer bloat)."""

    def __init__(
        self,
        url: str,
        total_size: int,
        chunk_size: int = 256 * 1024,
        fetch_range: Callable[[int, int], bytes] | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.url = url
        self.total_size = max(0, total_size)
        self.chunk_size = max(4096, chunk_size)
        self._pos = 0
        self._cache: dict[int, bytes] = {}
        self.bytes_fetched = 0
        self._log_fn = log_fn
        self._fetch_range = fetch_range or self._default_fetch

    def _default_fetch(self, start: int, end_inclusive: int) -> bytes:
        return _http_get_bytes(
            self.url,
            extra_headers={"Range": f"bytes={start}-{end_inclusive}"},
            log_fn=self._log_fn,
        )

    def _get_chunk(self, idx: int) -> bytes:
        if idx not in self._cache:
            start = idx * self.chunk_size
            if start >= self.total_size:
                return b""
            end = min(self.total_size - 1, start + self.chunk_size - 1)
            data = self._fetch_range(start, end)
            self._cache[idx] = data
            self.bytes_fetched += len(data)
        return self._cache[idx]

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self.total_size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        if target < 0:
            raise ValueError(f"Negative seek position: {target}")
        self._pos = min(target, self.total_size)
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.total_size or size == 0:
            return b""
        remaining = self.total_size - self._pos
        want = remaining if size < 0 else min(size, remaining)
        parts: list[bytes] = []
        while want > 0 and self._pos < self.total_size:
            idx = self._pos // self.chunk_size
            off = self._pos % self.chunk_size
            chunk = self._get_chunk(idx)
            if not chunk or off >= len(chunk):
                break
            take = min(want, len(chunk) - off)
            parts.append(chunk[off : off + take])
            self._pos += take
            want -= take
        return b"".join(parts)


def _extract_quant_label(filename: str) -> str:
    m = _QUANT_RE.search(filename)
    return m.group(1).upper() if m else "UNKNOWN"


def group_gguf_shards(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter .gguf entries (ignoring mmproj) and collapse multi-shard sets into one logical item."""
    singles: list[dict[str, Any]] = []
    shards: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    for entry in entries:
        path = str(entry.get("path", ""))
        low = path.lower()
        if not low.endswith(".gguf") or "mmproj" in low:
            continue
        m = _SHARD_RE.match(path)
        if m:
            prefix, idx_s, _ = m.groups()
            shards.setdefault(prefix, []).append((int(idx_s), entry))
        else:
            size = int(entry.get("size") or 0)
            singles.append(
                {
                    "primary_path": path,
                    "primary_size": size,
                    "total_size": size,
                    "shard_count": 1,
                    "oid": str(entry.get("oid") or ""),
                    "quant_label": _extract_quant_label(path),
                }
            )

    for prefix, items in sorted(shards.items()):
        items.sort(key=lambda pair: pair[0])
        primary = items[0][1]
        total_size = sum(int(it.get("size") or 0) for _, it in items)
        singles.append(
            {
                "primary_path": str(primary.get("path", "")),
                "primary_size": int(primary.get("size") or 0),
                "total_size": total_size,
                "shard_count": len(items),
                "oid": str(primary.get("oid") or ""),
                "quant_label": _extract_quant_label(prefix),
            }
        )
    return singles


def search_hf_models(
    query: str,
    sort: str = "downloads",
    limit: int = 15,
    author: str | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Search Hugging Face Hub for GGUF repositories."""
    params: dict[str, str] = {
        "search": query,
        "filter": "gguf",
        "sort": sort,
        "direction": "-1",
        "limit": str(max(1, min(100, limit))),
    }
    if author:
        params["author"] = author
    url = f"{_HF_API}?{urllib.parse.urlencode(params)}"
    data = _http_get_json(url, log_fn=log_fn)
    out = [
        {
            "id": str(item.get("id", "")),
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "lastModified": str(item.get("lastModified") or "")[:10],
        }
        for item in data
        if isinstance(item, dict)
    ]
    _emit(log_fn, f"[HF] Search '{query}' (sort={sort}) -> {len(out)} repo(s)")
    return out


def list_repo_ggufs(
    repo_id: str,
    revision: str = "main",
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """List GGUF files (with multi-shard grouping) inside a Hugging Face repository."""
    safe_repo = urllib.parse.quote(repo_id, safe="/")
    safe_rev = urllib.parse.quote(revision, safe="")
    url = f"{_HF_API}/{safe_repo}/tree/{safe_rev}?recursive=true"
    entries = _http_get_json(url, log_fn=log_fn)
    grouped = group_gguf_shards(entries if isinstance(entries, list) else [])
    _emit(log_fn, f"[HF] Tree {repo_id}: found {len(grouped)} GGUF quant(s)")
    return grouped


def _estimate_params_from_config(cfg: dict[str, Any]) -> int:
    n_layers = int(cfg.get("num_hidden_layers") or 0)
    hidden = int(cfg.get("hidden_size") or 0)
    vocab = int(cfg.get("vocab_size") or 32000)
    inter = int(cfg.get("intermediate_size") or hidden * 4)
    n_exp = int(cfg.get("num_local_experts") or cfg.get("num_experts") or 0)
    if n_layers <= 0 or hidden <= 0:
        return 0
    attn_params = 4 * hidden * hidden
    ffn_per_expert = 3 * hidden * inter
    ffn_params = ffn_per_expert * max(1, n_exp)
    embd = vocab * hidden * (1 if cfg.get("tie_word_embeddings") else 2)
    return int(embd + n_layers * (attn_params + ffn_params))


def card_from_hf_config(
    repo_id: str,
    quant: str = "Q4_K_M",
    revision: str = "main",
    config: dict[str, Any] | None = None,
    total_params_hint: int | None = None,
) -> ModelCard:
    """Estimate a ModelCard from a repo's config.json before a GGUF exists."""
    if config is None:
        safe_repo = urllib.parse.quote(repo_id, safe="/")
        safe_rev = urllib.parse.quote(revision, safe="")
        config = _http_get_json(f"{_HF_BASE}/{safe_repo}/raw/{safe_rev}/config.json")
    cfg = config.get("text_config", config) if isinstance(config, dict) else {}

    n_layers = int(cfg.get("num_hidden_layers") or 0)
    n_heads = int(cfg.get("num_attention_heads") or 0)
    n_heads_kv = int(cfg.get("num_key_value_heads") or n_heads)
    hidden = int(cfg.get("hidden_size") or 0)
    head_dim = int(cfg.get("head_dim") or ((hidden // n_heads) if n_heads > 0 else 0))
    max_ctx = int(cfg.get("max_position_embeddings") or 4096)
    n_experts = int(cfg.get("num_local_experts") or cfg.get("num_experts") or 0)
    n_experts_used = int(cfg.get("num_experts_per_tok") or cfg.get("num_experts_per_token") or 0)
    swa_window = int(cfg.get("sliding_window") or 0)
    kv_lora_rank = int(cfg.get("kv_lora_rank") or 0)
    qk_rope_head_dim = int(cfg.get("qk_rope_head_dim") or 0)

    if kv_lora_rank > 0:
        arch = "moe" if n_experts > 0 else "mla"
    elif n_experts > 0:
        arch = "moe"
    elif swa_window > 0:
        arch = "swa"
    else:
        arch = "dense"

    bpw = QUANT_BPW.get(quant.upper(), 4.85)
    total_params = total_params_hint if (total_params_hint and total_params_hint > 0) else _estimate_params_from_config(cfg)
    file_size_bytes = int((total_params * bpw) / 8.0)
    swa_layers = (n_layers // 2) if (arch == "swa" and swa_window > 0) else 0

    return ModelCard(
        name=f"{repo_id.split('/')[-1]}-{quant.upper()}",
        arch=arch,
        file_size_bytes=file_size_bytes,
        total_params=total_params,
        n_layers=n_layers,
        n_heads_kv=n_heads_kv,
        head_dim_k=head_dim,
        max_ctx=max_ctx,
        quant=f"{quant.upper()} (est)",
        swa_layers=swa_layers,
        swa_window=swa_window,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        n_experts=n_experts,
        n_experts_used=n_experts_used,
    )


def _cache_key(repo_id: str, path: str, oid: str) -> str:
    digest = hashlib.sha256(f"{repo_id}|{path}|{oid}".encode("utf-8")).hexdigest()[:16]
    return f"{digest}.json"


def _derive_quant_card(template: ModelCard, g: dict[str, Any]) -> ModelCard:
    """Derive a sibling quant's ModelCard from an already-parsed GGUF header in the same repo."""
    base_size = max(1, template.file_size_bytes)
    new_size = int(g["total_size"])
    scale = new_size / base_size
    data = template.to_dict()
    data["name"] = Path(g["primary_path"]).stem
    data["file_size_bytes"] = new_size
    if g["quant_label"] != "UNKNOWN":
        data["quant"] = g["quant_label"]
    data["unstreamed_bytes"] = min(new_size, int(template.unstreamed_bytes * scale))
    data["routed_expert_bytes"] = min(new_size, int(template.routed_expert_bytes * scale))
    return ModelCard.from_dict(data)


def cards_from_hf(
    repo_id: str,
    quant_filter: str | None = None,
    quant_fallback: str = "Q4_K_M",
    revision: str = "main",
    cache_dir: Path | None = None,
    entries: list[dict[str, Any]] | None = None,
    range_fetcher: Callable[[str, int, int], bytes] | None = None,
    log_fn: Callable[[str], None] | None = None,
    fast_repo_quants: bool = True,
) -> list[ModelCard]:
    """Load ModelCard(s) from a Hugging Face repo without downloading full GGUF weights."""
    cache_root = cache_dir if cache_dir is not None else DEFAULT_HF_CACHE
    ggufs = list_repo_ggufs(repo_id, revision=revision, log_fn=log_fn) if entries is None else group_gguf_shards(entries)
    if quant_filter:
        qf = quant_filter.lower()
        ggufs = [g for g in ggufs if qf in g["primary_path"].lower() or qf in g["quant_label"].lower()]
        _emit(log_fn, f"[HF] Quant filter '{quant_filter}' -> {len(ggufs)} quant(s)")

    if not ggufs:
        _emit(log_fn, f"[HF] No GGUF files in {repo_id}; falling back to config.json ({quant_fallback})")
        return [card_from_hf_config(repo_id, quant=quant_fallback, revision=revision)]

    cards: list[ModelCard] = []
    template_card: ModelCard | None = None
    safe_repo = urllib.parse.quote(repo_id, safe="/")
    safe_rev = urllib.parse.quote(revision, safe="")

    for g in ggufs:
        cpath = cache_root / _cache_key(repo_id, g["primary_path"], g["oid"])
        if cpath.is_file():
            try:
                loaded = ModelCard.from_dict(json.loads(cpath.read_text(encoding="utf-8")))
                _emit(log_fn, f"[CACHE] HIT {g['primary_path']} -> {cpath.name}")
                cards.append(loaded)
                if template_card is None and loaded.file_size_bytes > 0:
                    template_card = loaded
                continue
            except (OSError, json.JSONDecodeError, TypeError):
                pass

        if fast_repo_quants and template_card is not None:
            card = _derive_quant_card(template_card, g)
            cache_root.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(card.to_dict(), indent=2) + "\n", encoding="utf-8")
            _emit(log_fn, f"[HF] Derived {card.name} ({card.quant}, {card.file_size_bytes / 1e9:.2f} GB) from header template")
            cards.append(card)
            continue

        _emit(log_fn, f"[CACHE] MISS {g['primary_path']} -> reading remote GGUF header...")
        safe_file = urllib.parse.quote(g["primary_path"], safe="/")
        url = f"{_HF_BASE}/{safe_repo}/resolve/{safe_rev}/{safe_file}"
        fetcher = (lambda s, e, u=url: range_fetcher(u, s, e)) if range_fetcher else None
        reader = HTTPRangeReader(url=url, total_size=g["primary_size"], fetch_range=fetcher, log_fn=log_fn)
        stem = Path(g["primary_path"]).stem
        t0 = time.monotonic()
        card = card_from_stream(
            reader,
            stream_size=g["primary_size"],
            name=stem,
            total_file_size=g["total_size"],
        )
        ms = (time.monotonic() - t0) * 1000.0
        if g["quant_label"] != "UNKNOWN":
            card.quant = g["quant_label"]
        cache_root.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(card.to_dict(), indent=2) + "\n", encoding="utf-8")
        _emit(
            log_fn,
            f"[HF] Parsed {card.name} ({card.arch}, {card.n_layers}L) in {ms:.0f} ms "
            f"({reader.bytes_fetched / 1024:.1f} KiB fetched)",
        )
        if template_card is None and card.file_size_bytes > 0:
            template_card = card
        cards.append(card)
    return cards
