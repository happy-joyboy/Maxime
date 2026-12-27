# Maxime `v0.4.0`

A minimal, **zero-dependency** Python 3.10+ estimator for **whether a local LLM fits on your hardware, how much context it can hold, and how fast it can decode** — before you waste 15 GB downloading the wrong quant.

- **Core:** 100% Python stdlib (`urllib`, `struct`, `json`, `dataclasses`). Zero `pip install`.
- **Zero hardcoded model catalogs:** Reads real `.gguf` headers locally or **remotely from Hugging Face via HTTP `Range` requests** (~100–300 KB, zero weight download).
- **Optional mouse + keyboard TUI:** Install `textual` for a guided interface with **`+ Model`**, **`Rig` setup**, live **HF search**, and a **`Debug` console**.
- **Portable:** Linux, macOS, and Windows. Single GPU, multi-GPU (`-sm layer`), Apple Silicon unified memory, and hybrid GPU + CPU RAM rigs.

---

## Real-Hardware Showcase & Validation Benchmarks (RTX 4050 6 GB + 16 GB DDR5-4800)

Validated on **2026-12-27** on a Lenovo IdeaPad 15ARH7 (`rtx4050_15arh7.json`: RTX 4050 Laptop 6 GB @ `192 GB/s ×0.90`, `2×8 GiB` DDR5-4800 @ `51.5 GB/s ×0.95`, `reserved_gib=0.25`) vs live `llama.cpp` / `llama-swap` telemetry (`scorecard_latest.json`) and **Tuna** tuned winners — **zero hardcoded model lookup tables**:

- **20 standard `CUDA0` models (no `<1.5 GB/tok` dispatch warning):** **2.8% median absolute error** (`4.2%` mean, `10.5%` max) — **14/20 within ±5%**, **18/20 within ±10%**, **20/20 within ±10.6%**.
- **All 25 unique runnable `CUDA0` models (incl. auto-flagged `<1.5 GB/tok` MoEs):** **16/25 within ±5%**, **23/25 within ±10.6%**. The only 2 outliers (`Granite-4.0-H-Tiny` `+26.5%`, `Ling-3.0-tiny` `+37.1%`) are both **automatically flagged** by Maxime's `<1.5 GB/tok` kernel-launch/dispatch overhead warning.
- **Offloaded MoE Tuna winners:** `LFM2.5-24B-A2B-Heretic` (`46.0` vs `45.8 t/s`, **`+0.4%`**) and `Qwen3.6-35B-A3B` (`40.5` vs `39.5 t/s`, **`+2.6%`**).

| Model | Arch | Ctx / KV | Maxime Tier | Maxime `D0` | Real `D0` (Hardware / Tuna) | Error | Notes |
| :--- | :--- | :---: | :--- | ---: | ---: | :---: | :--- |
| **Qwen3.5-4B** (`Q6_K`) | `hybrid_linear` | `32K q8/q4` | `ZERO_OFFLOAD` | **47.6** t/s | **47.6** t/s | **`+0.1%`** | Gated DeltaNet |
| **LFM2.5-24B-A2B-Heretic** (`IQ4_XS`) | `moe` (CPU+GPU) | `64K q8/q4` | `SAFE_HYBRID` | **46.0** t/s | **45.8** t/s *(Tuna)* | **`+0.4%`** | `--n-cpu-moe 27` (`34.8` pre-Tuna) |
| **Qwen2.5-Coder-3B** (`Q6_K`) | `dense` | `16K q8/q8` | `ZERO_OFFLOAD` | **68.1** t/s | **67.7** t/s | **`+0.5%`** | Dense 3B |
| **Qwensploit-V2-4B** (`Q4_K_M`) | `hybrid_linear` | `131K q8/q4` | `ZERO_OFFLOAD` | **59.9** t/s | **59.3** t/s | **`+1.0%`** | Verified `131K` zero-offload |
| **Qwen3-4B-Thinking-2507** (`Q8_0`) | `dense` | `16K q8/q4` | `ZERO_OFFLOAD` | **40.4** t/s | **39.8** t/s | **`+1.4%`** | Dense 4B `Q8_0` |
| **Phi-4-mini-instruct** (`Q6_K`) | `swa` | `32K q8/q4` | `ZERO_OFFLOAD` | **54.8** t/s | **55.6** t/s | **`-1.5%`** | SWA |
| **Ministral-3-3B** (`Q6_K`) | `dense` | `32K q8/q4` | `ZERO_OFFLOAD` | **61.2** t/s | **60.2** t/s | **`+1.7%`** | Dense 3B |
| **DeepSeek-R1-Qwen3-8B** (`IQ4_XS`) | `dense` | `16K q8/q4` | `ZERO_OFFLOAD` | **40.8** t/s | **41.6** t/s | **`-1.8%`** | Dense 8B |
| **DeepHat-V1-7B** (`Q4_K_M`) | `dense` | `32K q8/q4` | `ZERO_OFFLOAD` | **39.5** t/s | **40.4** t/s | **`-2.3%`** | Dense 7B |
| **Qwen3.6-35B-A3B** (`UD-IQ3_XXS`) | `moe` (CPU+GPU) | `131K q8/q4` | `SAFE_HYBRID` | **40.5** t/s | **39.5** t/s *(Tuna)* | **`+2.6%`** | `--n-cpu-moe 33` (`35.7` pre-Tuna) |
| **CyberSecQwen-4B** (`Q6_K`) | `dense` | `32K q8/q4` | `ZERO_OFFLOAD` | **52.3** t/s | **50.9** t/s | **`+2.7%`** | Dense 4B |
| **Qwen2.5-Coder-7B** (`Q4_K_M`) | `dense` | `32K q8/q4` | `ZERO_OFFLOAD` | **39.5** t/s | **40.8** t/s | **`-3.2%`** | `MaxCtx0=32,768` exact |
| **LFM2.5-8B-A1B** (`Q4_K_M`) | `moe` (VRAM) | `87K q8/q4` | `ZERO_OFFLOAD` | **160.7** t/s | **154.8** t/s | **`+3.8%`** | 100% VRAM hybrid MoE |
| **Granite-4.0-H-Micro** (`Q4_K_M`) | `hybrid_linear` | `131K q8/q4` | `ZERO_OFFLOAD` | **82.5** t/s | **79.0** t/s | **`+4.5%`** | Hybrid Mamba2 |
| **Qwen3.5-2B** (`Q4_K_M`) | `hybrid_linear` | `131K q8/q8` | `ZERO_OFFLOAD` | **131.1** t/s | **124.8** t/s | **`+5.0%`** | `MaxCtx0=262,144` exact |
| **Spark-X2.6-4B** (`IQ4_XS`) | `swa` | `64K q8/q8` | `ZERO_OFFLOAD` | **73.9** t/s | **68.1** t/s | **`+8.5%`** | SWA 4B |
| **Gemma-4-E4B-It** (`Q4_K_M`) | `swa` | `131K q8/q4` | `SAFE_HYBRID` | **56.3** t/s | **51.8** t/s | **`+8.6%`** | SWA + PLE unstreamed |
| **Qwen3.5-9B** (`IQ4_XS`) | `hybrid_linear` | `40K q8/q4` | `SAFE_HYBRID` | **33.6** t/s | **37.1** t/s | **`-9.5%`** | Conservative (`540 MB` CPU-mapped embd) |
| **Aegis-SecOps-3B** (`Q6_K`) | `looped` (`2×`) | `32K q8/q4` | `SAFE_HYBRID` | **28.3** t/s | **31.5** t/s | **`-10.1%`** | Looped (`num_loops=2`) detected from GGUF |
| **gpt-oss-20b** (`MXFP4`) | `moe` (CPU+GPU) | `131K q8/q4` | `SAFE_HYBRID` | **29.3** t/s | **32.8** t/s | **`-10.5%`** | Conservative MoE sync overhead |
| **Granite-4.0-H-Tiny** (`Q4_K_M`) | `moe` (VRAM) | `131K q8/q4` | `ZERO_OFFLOAD` | **167.7** t/s | **132.6** t/s | `+26.5%` | Auto-flagged `<1.5 GB/tok` dispatch bound |
| **Ling-3.0-tiny** (`Q4_K_M`) | `moe` (MLA+VRAM) | `32K q8/q8` | `ZERO_OFFLOAD` | **228.1** t/s | **166.4** t/s | `+37.1%` | Auto-flagged `<1.5 GB/tok` dispatch bound |

> **Why this matters:** On the exact same 6 GB laptop GPU, a **35B hybrid MoE** runs at ~40 t/s while a **7B dense** runs at ~40 t/s and a **3B looped** model runs at ~31 t/s. Parameter count alone lies; active byte traffic and KV architecture tell the truth.
>
> **Honest Edge Cases & TUI Performance:**
> - **Ultra-tiny active MoEs (`<1.5 GB/tok`):** automatically warned (`20–40%` dispatch ceiling).
> - **Conservative safety margins:** `Qwen3-Coder-30B-A3B` at `102K` is flagged `SWAP_OOM` (`-0.50 GiB` over conservative `10.94 GiB` RAM cap), advising `≤89K` `SAFE_HYBRID`.
> - **`Vulkan0` iGPU models (`fim-coder-1.5b`, `embed`, `rerank`):** evaluate against an iGPU/Vulkan rig profile rather than a CUDA-only rig.
> - **TUI responsiveness (29 local models):** `1×` mount refresh (`eval=9.0 ms`, `render=16.8 ms`); cached filter/sort/page/debug refreshes run in **`eval=0.0 ms`, `render=2.0–4.1 ms`**.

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
   - `ram_spill_gib`, `vram_headroom_gib`, `ram_headroom_gib`, `bottleneck`, and `warnings` (always surface `<1.5 GB/tok` dispatch-bound warnings to the user).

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

## How MoE & Roofline Physics Work

Maxime separates base-10 **`GB` (`10⁹`)** for bandwidth & traffic from binary **`GiB` (`2³⁰`)** for VRAM/RAM capacities:

1. **Exact active weight bytes (from GGUF tensor offsets):** Splits every model into `unstreamed_bytes` (untied `token_embd` / PLE lookup tables), `routed_expert_bytes` (`ffn_*_exps`), and `shared_w_bytes`:
   ```
   active_w_bytes = shared_w_bytes + routed_expert_bytes * (n_experts_used / n_experts)
   ```
2. **KV-first hybrid placement:** When an MoE overflows VRAM, Maxime mirrors `llama.cpp` (`-ot "exps=CPU"` / `--n-cpu-moe`) by pinning **KV + scratch** to VRAM first, then **shared layers**, then filling leftover VRAM with routed experts.
3. **Split VRAM + DDR5 decode:** Spilled experts execute directly on host DDR5 (no full-weight PCIe streaming per token); only the small residual vector crosses PCIe.
4. **Graph-split sync penalty:** Every CPU-offloaded MoE layer forces 2 syncs per token (`GPU attn → CPU experts → GPU residual`): `offloaded_layers × 2 × 0.12 ms`.

### Honest Margins of Error (What Math Alone Doesn't Predict)
- **Dense, SWA, Hybrid Linear, MLA, Looped:** typically within **±5–15%** of real `llama.cpp` decode speed.
- **Tiny-active MoEs (`<1.5 GB/tok`):** kernel-launch/dispatch latency dominates below peak VRAM bandwidth — Maxime flags these explicitly instead of faking a GPU-specific constant.
- **Dynamic expert caching (`--moe-cache-mib`) & speculative decoding (`ngram-mod` / MTP):** Maxime models **static placement** and **1 token per weight pass**, giving a clean baseline to measure whether dynamic caching or speculation actually wins.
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
| `--kv SPEC` | KV cache quant: `f16`, `bf16`, `q8_0`, `q4_0`, or asymmetric `q8_0/q4_0`. |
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

## Roadmap (`v0.5+`)

- **v0.5** — Self-calibration (`--calibrate`) from `llama-bench -o json` or external benchmark/YAML workflows to tune `efficiency` / `bw_gbs` in `rig.json` without coupling Maxime to any specific harness.

## Feature Requests (On Demand)

- **Anonymous community calibration export/import (`--export-calibration`):** Deferred to avoid bloat. No phone-home telemetry will ever be added; if users want a shareable anonymized format for `gpu_specs.json` PRs, we'll add it then.

## Tests & Fuzzing

```bash
python3 -m unittest discover -s maxime/tests -v
python3 maxime/tests/fuzz_maxime.py --runs 500 --seed 42
```

Contributions welcome — especially **real `predicted vs measured tok/s` reports** on AMD ROCm/Vulkan, Apple Silicon, and multi-GPU rigs!
