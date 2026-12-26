# Maxime `v0.1.0`

A minimal, stdlib-only Python 3.10+ estimator for **whether a local LLM fits on a rig, how much context it can hold, and how fast it can decode**.

Zero third-party dependencies. Zero hardcoded model catalogs. Portable across Linux and macOS (with basic Windows probing).

## Philosophy & Margin of Error

Maxime computes a **bandwidth-roofline ceiling** from real GGUF tensor sizes and architecture math — separating base-10 `GB` (bandwidth & traffic) from binary `GiB` (VRAM & RAM capacities).

- **Dense, SWA, Hybrid Linear, MLA, and Looped models:** typically within **±5–15%** of real `llama.cpp` decode speed.
- **Ultra-tiny active MoEs (`<1.5 GB/tok` active):** roofline is an upper bound; real speed is often **20–40% lower** due to kernel-launch/dispatch overhead (Maxime flags this automatically).
- **What math alone cannot predict:** effective needle-recall depth (VRAM capacity ≠ usable recall), desktop compositor spikes, or exact MoE expert layer placement (`--n-cpu-moe` vs `-ot exps=CPU`).

## Quick Start

Probe your current machine into an editable JSON file (review `bw_gbs` for exact accuracy):

```bash
python3 -m maxime --probe-rig --json > my_rig.json
```

Evaluate one or more `.gguf` files, model-card `.json` files, or directories:

```bash
python3 -m maxime --rig my_rig.json --models model_a.gguf model_b.gguf --ctx 16384 --kv q8_0/q4_0
```

Export a standalone JSON model card from any local `.gguf`:

```bash
python3 -m maxime --from-gguf path/to/model.gguf > card.json
```

Show models gated as `SWAP_OOM` (hidden by default):

```bash
python3 -m maxime --rig my_rig.json --models examples/models.json --show-oom
```

## Key Flags

- `--rig PATH` — Rig JSON profile (omit with `--probe-rig` to probe live).
- `--models PATH [PATH ...]` — One or more `.json` cards, `.gguf` files, or directories.
- `--ctx INT` — Target context length (default `8192`).
- `--kv SPEC` — KV cache quant: `f16`, `bf16`, `q8_0`, `q4_0`, or asymmetric `q8_0/q4_0` (default `q8_0/q8_0`).
- `--max-ram-spill FLOAT` — Cap host RAM offload in GiB (`0` = strict zero-offload).
- `--slots INT` — Concurrent KV slots (default `1`).
- `--include-mmproj` — Include vision projector bytes.
- `--json` — Emit structured JSON output.

## Example Rig Profiles (`examples/`)

- `rtx3090_32gb_win.json` — Single 24 GB GPU + 32 GB DDR4-3200
- `dual_3090_server.json` — Dual 24 GB GPUs (`-sm layer` sequential split) + 128 GB RAM
- `rtx4050_15arh7.json` — 6 GB laptop GPU + 14.81 GiB RAM (`51.5 GB/s` calibrated DDR5)
- `mac_m3_max_64gb.json` — Apple Silicon 64 GB unified memory (no double-counting)

## Adding a New Architecture

The math core (`schema.py`, `architectures.py`, `solver.py`) has zero OS/subprocess imports. Register a new architecture with one short function:

```python
from maxime import ArchMetrics, register_arch

def calc_my_arch(card, ctx, k_bpe, v_bpe):
    kv = int(card.n_layers * card.n_heads_kv * card.head_dim_k * (k_bpe + v_bpe) * ctx)
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=0, active_weight_bytes=card.file_size_bytes)

register_arch("my_arch", calc_my_arch)
```

## Module Map

- `schema.py` — Flat `@dataclass` records (`HostRAM`, `Device`, `Rig`, `ModelCard`, `FitReport`), base-10 `GB` vs binary `GiB` constants, `ggml` KV block sizes, JSON loaders, and `bytes/params` sanity checks.
- `architectures.py` — Flat dict registry (`dense`, `moe`, `swa`, `hybrid_linear`, `mla`, `looped`) + `register_arch()`.
- `solver.py` — Pure OS-free placement solver (`-sm layer` multi-GPU, unified memory, KV-first hybrid MoE) & roofline speed estimator (`D0 t/s` + `Ctx t/s`).
- `gguf_card.py` — Stdlib GGUF v2/v3 header reader (offset-based untied/PLE/routed-expert byte extraction, per-layer `head_count_kv` arrays, `full_attention_interval`, `sliding_window_pattern`, `num_loops`).
- `probe.py` — Cross-platform hardware prober (Linux `nvidia-smi` + `amdgpu` sysfs + `/proc/meminfo`, macOS `sysctl` + Metal wired cap, basic Windows fallback).
- `cli.py` — Thin `argparse` CLI (`--version`, `--probe-rig`, `--rig`, `--models`, `--from-gguf`).

## Roadmap (`v0.2+`)

- **v0.2** — Interactive `--init-rig` wizard prompting for missing GPU/RAM `bw_gbs` + editable external `gpu_specs.json`.
- **v0.3** — Live Hugging Face search & remote GGUF header reader (`hf.py`: `/api/models?filter=gguf` + HTTP `Range` header reads + local JSON cache).
- **v0.4** — Interactive TUI browser backed by `maxime` + `hf.py`.

## Tests

```bash
python3 -m unittest discover -s maxime/tests -v
```
