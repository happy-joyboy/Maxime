# Maxime `v0.5.0`

A minimal, **zero-dependency** Python 3.10+ estimator for **whether a local LLM fits on your hardware, how much context it can hold, and how fast it can decode** — before you waste 15 GB downloading the wrong quant.

- **Core:** 100% Python stdlib (`urllib`, `struct`, `json`, `dataclasses`). Zero `pip install`.
- **Zero hardcoded model catalogs:** Reads real `.gguf` headers locally or **remotely from Hugging Face via HTTP `Range` requests** (~100–300 KB, zero weight download).
- **Optional mouse + keyboard TUI:** Install `textual` for a guided interface with **`+ Model`**, **`Rig` setup**, live **HF search**, and a **`Debug` console**.
- **Portable:** Linux, macOS, and Windows. Single GPU, multi-GPU (`-sm layer`), Apple Silicon unified memory, and hybrid GPU + CPU RAM rigs.

![Maxime engineering blueprint — 200 KB GGUF header inspection to GPU/RAM roofline](assets/maxime_hero.jpg)

---

## Real-Hardware Validation (`RTX 4050 6 GB` + `16 GB DDR5-4800`)

![Maxime predicted vs. real llama.cpp decode speed on RTX 4050 6 GB](assets/maxime_receipts.png)

Validated against live **`llama.cpp 1.2.0`** telemetry on a Lenovo IdeaPad 15ARH7 (`rtx4050_15arh7.json`: RTX 4050 Laptop 6 GB @ `192 GB/s ×0.90`, `2×8 GiB` DDR5-4800 @ `51.5 GB/s ×0.95`, `reserved_gib=0.25`) — **zero hardcoded model lookup tables**:

- **20 standard `CUDA0` models:** **2.8% median absolute error** (`14/20` within ±5%, `18/20` within ±10%).
- **Tiny-active VRAM MoEs** (now modeled with a per-layer kernel launch floor): `Granite-4.0-H-Tiny` improved `+26.5% → +2.4%`, `Ling-3.0-tiny` improved `+37.1% → +7.4%`.
- **Dynamic MoE cache (`--moe-mode dynamic_cache`):** `Qwen3.6-35B-A3B` (`+6.2%`), `gpt-oss-20b` (`+6.3%`), `LFM2.5-24B-A2B` (`+14.6%`).

### Reading the Numbers

| Column | Meaning |
| :--- | :--- |
| **`D0 t/s`** | Decode speed (tokens/sec) at **empty context** (`0` prompt tokens) — pure weight & state bandwidth. |
| **`Ctx t/s`** | Decode speed at the full target context (`--ctx`), including per-token **KV cache** reads. |
| **`MaxCtx0` / `MaxCtxH`** | Max context fitting **100% in VRAM** (`ZERO_OFFLOAD`) vs. **GPU + host RAM** (`SAFE_HYBRID`). |
| **`Tier`** | `ZERO_OFFLOAD` (100% VRAM), `SAFE_HYBRID` (GPU + RAM offload), or `SWAP_OOM` (exceeds safe budget). |
| **`Error`** | `(Predicted − Measured) / Measured`. Negative = conservative (hardware ran faster). |

### Architecture-Diverse Results

| Model | Arch | Tier | Ctx | Predicted `D0` | Measured `D0` | Error |
| :--- | :--- | :--- | :---: | ---: | ---: | :---: |
| **Qwen3.5-4B** | `hybrid_linear` | `ZERO_OFFLOAD` | `32K` | **47.6** t/s | **47.6** t/s | **`0.0%`** |
| **Spark-X2.6-4B** | `swa` | `ZERO_OFFLOAD` | `32K` | **71.1** t/s | **71.3** t/s | **`-0.3%`** |
| **Qwen3.5-2B** | `hybrid_linear` | `ZERO_OFFLOAD` | `32K` | **131.1** t/s | **128.1** t/s | **`+2.3%`** |
| **Granite-4.0-H-Tiny** | `moe (VRAM)` | `ZERO_OFFLOAD` | `32K` | **135.8** t/s | **132.6** t/s | **`+2.4%`** |
| **Qwen2.5-Coder-7B** | `dense` | `ZERO_OFFLOAD` | `32K` | **38.8** t/s | **40.8** t/s | **`-4.9%`** |
| **Qwen3.6-35B-A3B** | `moe (dyn cache)` | `SAFE_HYBRID` | `32K` | **52.8** t/s | **49.7** t/s | **`+6.2%`** |
| **gpt-oss-20b** | `moe (dyn cache)` | `SAFE_HYBRID` | `32K` | **37.0** t/s | **34.8** t/s | **`+6.3%`** |
| **Ling-3.0-tiny** | `moe (VRAM + MLA)` | `ZERO_OFFLOAD` | `32K` | **191.4** t/s | **178.2** t/s | **`+7.4%`** |
| **Gemma-4-E4B** | `swa` | `ZERO_OFFLOAD` | `131K` | **56.3** t/s | **52.3** t/s | **`+7.6%`** |
| **Aegis-SecOps-3B** | `looped (2×)` | `ZERO_OFFLOAD` | `32K` | **28.3** t/s | **31.5** t/s | **`-10.1%`** |
| **LFM2.5-24B-A2B** | `moe (dyn cache)` | `SAFE_HYBRID` | `32K` | **60.3** t/s | **52.6** t/s | **`+14.6%`** |

> **Why this matters:** On the exact same 6 GB laptop GPU, a **35B hybrid MoE** runs at **~50 t/s**, a **7B dense** runs at **~41 t/s**, and a **3B looped** model runs at **~31 t/s**. Parameter count alone lies; active byte traffic and KV architecture tell the truth.

---

## Install & Quick Start

### Option 1: Interactive TUI (Recommended for Most Users)

```bash
git clone https://github.com/happy-joyboy/Maxime.git
cd Maxime
pip install -e ".[tui]"   # or: uv pip install -e ".[tui]"
maxime --tui
```

If you want to watch every Hugging Face API call, HTTP `Range` request, and solver timing live:

```bash
maxime --tui --debug
```

**What happens inside the TUI:**
1. **First run (`Rig` / `r`):** If no saved rig exists yet, Maxime auto-probes your machine and opens **Hardware / Rig Setup** with explicit search hints under every field (e.g., *`Search "<GPU model> TechPowerUp memory bandwidth"`* and DDR4/DDR5 dual-channel presets) plus a **Re-Probe** button.
2. **Add your local models (`+ Model` / `a`):** Paste any `.gguf`, `.json` card, or models folder. Maxime scans subfolders recursively, skips `mmproj*.gguf` (attaching projector size to sibling models), groups multi-shard GGUFs, and saves your catalog to `~/.config/maxime/models.json`.
3. **Zero-download Hugging Face search (`HF`):** Type a model name, press **Enter** or click **HF**, highlight any repo, and press **Enter** / **Inspect Quants** to read remote GGUF headers in ~100–300 KB (cached by OID in `~/.cache/maxime/hf/`).
4. **Live Debug Console (`Debug` / `d`):** Toggles the scrolling log pane at the bottom; press **`?`** anytime for inline help.

### Option 2: Zero-Install CLI (100% Python Stdlib)

No `pip install` needed — run straight from the repo:

```bash
# 1. Interactive setup wizard (saves ~/.config/maxime/rig.json)
python3 -m maxime --init-rig

# 2. Scan a local models folder into ~/.config/maxime/models.json
python3 -m maxime --scan-models /path/to/your/models

# 3. Evaluate your saved catalog
python3 -m maxime --catalog ~/.config/maxime/models.json --ctx 16384 --kv q8_0/q4_0

# 4. Search & inspect Hugging Face repos with zero weight download
python3 -m maxime --search "GLM-4.7-Flash" --sort downloads --limit 10
python3 -m maxime --hf unsloth/GLM-4.7-Flash-GGUF --ctx 16384 --kv q8_0/q4_0 --show-oom

# 5. Export a standalone JSON card or machine-readable report
python3 -m maxime --from-gguf path/to/model.gguf > card.json
python3 -m maxime --rig my_rig.json --models card.json --json
```

For gated repos (Llama, Gemma), set the `HF_TOKEN` environment variable.

---

## For AI Agents (Non-Interactive & JSON Workflow)

An AI assistant (Claude Code, Codex, Cursor, Antigravity, etc.) can **cruise Maxime end-to-end without interactive prompts** — probe hardware, ask the user (or look up) missing bandwidths, search Hugging Face, inspect remote GGUF headers (zero weight download), scan local folders, parse `--json` output, and return exact copy-paste commands (or launch `--tui` in a visible terminal for the user).

1. **Probe hardware (non-interactive):**
   ```bash
   mkdir -p ~/.config/maxime
   python3 -m maxime --probe-rig --json > ~/.config/maxime/rig.json
   ```
   Clean `Rig` JSON prints to `stdout`; warnings/notes print to `stderr`.

2. **Verify or fill missing bandwidths:**
   Read the `stderr` notes. If GPU or RAM bandwidth was guessed (common on AMD/Windows or unlisted GPUs), **ask the user** for their GPU model + RAM DDR speed/channel count (or look up TechPowerUp GPU memory bandwidth and dual-channel DDR bandwidth) and update `bw_gbs` in `rig.json`:
   ```json
   {
     "name": "My-Rig",
     "host_ram": { "total_gib": 32.0, "usable_gib": 28.0, "bw_gbs": 38.4, "os_reserve_gib": 2.0, "efficiency": 0.80 },
     "devices": [
       { "name": "AMD RX 7800 XT", "backend": "ROCm/Vulkan", "total_gib": 16.0, "usable_gib": 15.5, "bw_gbs": 624.0, "unified": false, "pcie_bw_gbs": 24.0 }
     ]
   }
   ```

3. **Search Hugging Face, inspect remote quants, or scan local models:**
   ```bash
   # Search HF for GGUF repos (no rig required)
   python3 -m maxime --search "<query>" --sort downloads --limit 10 --json

   # Inspect every quant in a repo (zero weight download via HTTP Range)
   python3 -m maxime --rig ~/.config/maxime/rig.json --hf <owner/repo> --ctx 16384 --kv q8_0/q4_0 --show-oom --json

   # Recursively scan a local models folder into the persistent catalog
   python3 -m maxime --scan-models /path/to/models --json

   # Evaluate the saved local catalog
   python3 -m maxime --rig ~/.config/maxime/rig.json --catalog ~/.config/maxime/models.json --ctx 16384 --kv q8_0/q4_0 --json
   ```

4. **Interpret `--json` output (`reports[]`):**
   - `tier`: `ZERO_OFFLOAD` (100% VRAM), `SAFE_HYBRID` (GPU + RAM offload within budget), `SWAP_OOM` (exceeds RAM or `--max-ram-spill` — suggest a smaller quant or lower `--ctx`).
   - `est_tps_d0` / `est_tps`: estimated decode tok/s at empty context vs `ctx_target`.
   - `max_ctx_zero_offload` / `max_ctx_hybrid`: max context before spilling to RAM / before OOM.
   - `ram_spill_gib`, `vram_headroom_gib`, `ram_headroom_gib`, `bottleneck`, `warnings`, and `hints`.
   - `moe_mode`, `moe_cache_est_tps_d0`, `moe_cache_est_tps`, `moe_cache_hit_pct`, `moe_cache_cpu_share`, `moe_cache_tok_slots` (populated for hybrid MoEs).

5. **Exit codes & agent tips:**
   - `0` = success, `2` = bad args, missing file/rig, or missing optional `textual`.
   - Never run `--init-rig` or `--tui` inside a non-interactive shell; give the user `maxime --tui` (or `python3 -m maxime --tui`) as a copy-paste command if they want the interactive UI.
   - Pass `--debug` to stream HF API calls, HTTP `Range` offsets, and timings to `stderr` when troubleshooting.

---

## AMD, Apple Silicon & Windows Support

The solver math is **100% vendor-agnostic** — bandwidth physics (`bytes / (GB/s × eff)`) works identically on **CUDA, ROCm, Vulkan, and Metal**.

- **Linux:** Auto-probes **NVIDIA** (`nvidia-smi` max PCIe gen/width), **AMD discrete GPUs & APUs** (`/sys/class/drm/card*/device` vendor `0x1002`), and host RAM (`/proc/meminfo`). Enter exact VRAM bandwidth in `--init-rig` or the `Rig` modal if your card isn't listed in `gpu_specs.json`.
- **macOS:** Auto-probes **Apple Silicon** (`sysctl` + `iogpu.wired_limit_mb`) as unified memory (no double-counting).
- **Windows:** Auto-probes NVIDIA GPUs + PowerShell RAM. AMD/Intel Windows users can enter VRAM, bandwidth, and RAM in 30 seconds via the TUI **`Rig`** modal or by copying a file from `examples/`.

---

## How Roofline & Architecture Math Works

![Why parameter count lies on 6 GB VRAM — 4 architectures & roofline equations](assets/maxime_xray.png)

Maxime separates base-10 **`GB` (`10⁹`)** for bandwidth & traffic from binary **`GiB` (`2³⁰`)** for VRAM/RAM capacities:

1. **Architecture-aware KV & state sizing:** Computes exact KV footprint for `dense`, `swa` (capped sliding-window layers), `hybrid_linear` (full-attention layers + fixed SSM/DeltaNet state), `mla` (compressed latent cache), and `looped` (`num_loops` compute passes).
2. **Per-layer kernel launch floor:** Applies a hardware-agnostic launch latency floor (`15 µs/layer` dense, `35 µs/layer` MoE) to estimated decode time when real byte traffic is present, keeping tiny-active MoEs honest without GPU-specific constants.
3. **Static vs. Dynamic MoE caching:**
   - **Static (`--moe-mode static`):** Mirrors `--n-cpu-moe` — pins KV + scratch first, splits active experts by VRAM fraction, and adds per-offloaded-layer graph-split sync (`2 × 0.12 ms`).
   - **Dynamic cache (`--moe-mode dynamic_cache`):** Models per-expert VRAM caching (`h = min(0.95, f^0.30)`), splits cache misses between host RAM and PCIe (`--moe-cpu-share`, auto-selecting `0.90` when `ram_bw_eff > pcie_bw_eff` else `0.0`), and warns when `< 1.5` token-slots fit.
4. **Hardware-agnostic guardrails:** Flags tight host RAM (`< 4.0 GiB` headroom on hybrid offload, advising `-nr -lm none --cache-ram 0`), tight `ZERO_OFFLOAD` VRAM (`< 0.25 GiB`), `IQ*` LUT overhead, and speculative decoding viability (`ngram-mod` vs. embedded MTP).

### Honest Margins of Error
- **Dense, SWA, Hybrid Linear, MLA, Looped:** typically within **±5–10%** of real `llama.cpp` decode speed.
- **Speculative decoding (`ngram-mod` / MTP):** Maxime models **1 token per weight pass** (raw decode), giving a clean baseline separate from speculative edit bursts.
- **Recall quality:** VRAM capacity ≠ effective needle-in-a-haystack recall depth.

---

## Key Flags

| Flag | Description |
| :--- | :--- |
| `--tui` | Launch the interactive Textual TUI (optional `textual`; core stays 100% stdlib). |
| `--debug` | Verbose tracing (stderr in CLI; live Debug Console in `--tui`). |
| `--init-rig [PATH]` | Interactive hardware wizard (default: `~/.config/maxime/rig.json`). |
| `--probe-rig` | Probe RAM/GPUs live (combine with `--json` to save an editable rig file). |
| `--rig PATH` | Rig JSON profile (omit to use saved default; `--tui` opens setup modal if missing). |
| `--scan-models PATH [...]` | Recursively scan GGUF/JSON files or folders and merge into the catalog. |
| `--catalog PATH` | Local model catalog JSON (default: `~/.config/maxime/models.json`). |
| `--models PATH [...]` | Evaluate one or more `.json` cards, `.gguf` files, or directories. |
| `--from-gguf PATH` | Read a single GGUF header directly. |
| `--search QUERY` | Live Hugging Face Hub GGUF search (with `--sort`, `--limit`, `--author`). |
| `--hf REPO_ID` | Zero-download HF repo inspection (falls back to `config.json` with `--hf-quant`). |
| `--quant-filter SUBSTR` | Substring filter for `--hf` GGUF quants (e.g. `IQ4_XS`, `Q4_K_M`). |
| `--ctx INT` | Target context length (default `8192`). |
| `--kv SPEC` | KV cache quant: `f16`, `bf16`, `q8_0`, `f8_e4m3`, `q5_1`, `q5_0`, `q4_0`, or asymmetric `q8_0/q4_0`. |
| `--moe-mode MODE` | Hybrid MoE decode model: `static` (`--n-cpu-moe`) or `dynamic_cache` (`--moe-cache-mib`). |
| `--moe-cpu-share FLOAT` | Override CPU miss share (`0.0–1.0`) for `dynamic_cache` (default: auto from RAM vs. PCIe BW). |
| `--max-ram-spill FLOAT` | Cap host RAM offload in GiB (`0` = strict zero-offload). |
| `--slots INT` | Concurrent KV slots (default `1`). |
| `--include-mmproj` | Include vision projector bytes. |
| `--show-oom` | Include `SWAP_OOM` rows in CLI table output. |
| `--json` | Emit structured JSON output. |

---

## Example Rig Profiles (`maxime/examples/`)

- `rtx3090_32gb_win.json` — Single 24 GB GPU + 32 GB DDR4-3200
- `dual_3090_server.json` — Dual 24 GB GPUs (`-sm layer` sequential split) + 128 GB RAM
- `rtx4050_15arh7.json` — 6 GB laptop GPU + 14.81 GiB RAM (`51.5 GB/s` calibrated DDR5)
- `mac_m3_max_64gb.json` — Apple Silicon 64 GB unified memory (no double-counting)

---

## Adding a New Architecture

The math core (`schema.py`, `architectures.py`, `solver.py`) has zero OS/subprocess imports. Register a new architecture with one short function:

```python
from maxime import ArchMetrics, register_arch

def calc_my_arch(card, ctx, k_bpe, v_bpe):
    kv = int(card.n_layers * card.n_heads_kv * card.head_dim_k * (k_bpe + v_bpe) * ctx)
    return ArchMetrics(kv_bytes=kv, fixed_state_bytes=0, active_weight_bytes=card.file_size_bytes)

register_arch("my_arch", calc_my_arch)
```

---

## Module Map

- `schema.py` — Flat `@dataclass` records (`HostRAM`, `Device`, `Rig`, `ModelCard`, `FitReport`), base-10 `GB` vs binary `GiB` constants, `ggml` KV block sizes, recursive `scan_models()`, catalog merge/save, and sanity checks.
- `architectures.py` — Flat dict registry (`dense`, `moe`, `swa`, `hybrid_linear`, `mla`, `looped`) + `register_arch()`.
- `solver.py` — Pure OS-free placement solver (`-sm layer` multi-GPU, unified memory, KV-first hybrid MoE, offloaded-MoE sync) & roofline estimator (`D0 t/s` + `Ctx t/s`).
- `gguf_card.py` — Stdlib GGUF v2/v3 header reader (`card_from_stream()` + `card_from_gguf()`, offset-based untied/PLE/routed-expert byte extraction, per-layer `head_count_kv`, `sliding_window_pattern`, `num_loops`).
- `probe.py` — Cross-platform hardware prober (Linux NVIDIA + AMD sysfs + `/proc/meminfo`, macOS `sysctl` + Metal wired cap, basic Windows fallback).
- `gpu_specs.json` — Community-editable GPU bandwidth lookup table & host RAM DDR presets.
- `hf.py` — Zero-download Hugging Face Hub client (search, multi-shard grouping, `HTTPRangeReader`, `config.json` fallback, ETag cache).
- `tui.py` — Optional mouse-first Textual TUI (`+ Model` modal, guided `Rig` setup modal, live HF search, quant drill-down, `Debug` console).
- `cli.py` — Thin `argparse` CLI.

---

## Roadmap (`v0.6+`)

- **v0.6** — Self-calibration (`--calibrate`) from `llama-bench -o json` or external benchmark/YAML workflows to tune `efficiency` / `bw_gbs` in `rig.json` without coupling Maxime to any specific harness.

## Feature Requests (On Demand)

- **Anonymous community calibration export/import (`--export-calibration`):** Deferred to avoid bloat. No phone-home telemetry will ever be added; if users want a shareable anonymized format for `gpu_specs.json` PRs, we'll add it then.

## Tests & Fuzzing

```bash
python3 -m unittest discover -s maxime/tests -v
python3 maxime/tests/fuzz_maxime.py --runs 500 --seed 42
```

Contributions welcome — especially **real `predicted vs measured tok/s` reports** on AMD ROCm/Vulkan, Apple Silicon, and multi-GPU rigs!
