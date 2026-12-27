"""Cross-platform live hardware prober (Linux, macOS, Windows)."""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Callable

from .schema import GIB, Device, HostRAM, Rig

DEFAULT_RIG_PATH = Path.home() / ".config" / "maxime" / "rig.json"
_SPECS_PATH = Path(__file__).with_name("gpu_specs.json")


def load_gpu_specs(path: Path | None = None) -> tuple[list[tuple[str, float]], list[dict[str, Any]]]:
    """Load editable GPU bandwidth entries and RAM presets from gpu_specs.json."""
    target = path or _SPECS_PATH
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], []
    gpus = [(str(item[0]).lower(), float(item[1])) for item in data.get("gpus", []) if len(item) >= 2]
    presets = [
        {"label": str(p["label"]), "bw_gbs": float(p["bw_gbs"])}
        for p in data.get("ram_presets", [])
        if isinstance(p, dict) and "label" in p and "bw_gbs" in p
    ]
    return gpus, presets

_PCIE_GBS_PER_LANE: dict[int, float] = {
    1: 0.250,
    2: 0.500,
    3: 0.985,
    4: 1.969,
    5: 3.938,
    6: 7.877,
}


def _pcie_bw_from_link(gen: int, width: int) -> float:
    """Estimate sustained uni-directional PCIe DMA bandwidth (GB/s) from link gen & width."""
    per_lane = _PCIE_GBS_PER_LANE.get(gen)
    if per_lane is None or width <= 0:
        return 16.0
    return round(per_lane * width * 0.75, 2)


def _read_sysfs_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        return int(raw, 0)
    except (OSError, ValueError):
        return None


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _guess_bw_gbs(name: str, default: float = 200.0) -> tuple[float, bool]:
    low = name.lower()
    gpus, _ = load_gpu_specs()
    for token, bw in gpus:
        if token in low:
            return bw, True
    return default, False


def _probe_host_ram() -> tuple[HostRAM, list[str]]:
    notes: list[str] = []
    system = platform.system()
    total_gib = 16.0
    usable_gib = 12.0
    bw_gbs = 45.0

    if system == "Linux":
        try:
            info: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        info[parts[0].rstrip(":")] = int(parts[1]) * 1024
            if "MemTotal" in info:
                total_gib = info["MemTotal"] / GIB
            avail = info.get("MemAvailable", info.get("MemFree", 0))
            if avail > 0:
                usable_gib = max(0.0, avail / GIB - 1.0)
            else:
                usable_gib = max(0.0, total_gib - 2.0)
        except OSError:
            notes.append("Could not read /proc/meminfo; using default 16 GiB RAM estimate")
        notes.append("Host RAM bandwidth estimated at 45 GB/s (set explicitly in rig JSON for accuracy)")
    elif system == "Darwin":
        mem_raw = _run(["sysctl", "-n", "hw.memsize"])
        if mem_raw.isdigit():
            total_gib = int(mem_raw) / GIB
            usable_gib = max(0.0, total_gib - 4.0)
        else:
            notes.append("sysctl hw.memsize unavailable; using default 16 GiB RAM estimate")
        chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        bw_gbs, matched = _guess_bw_gbs(chip, default=100.0)
        if not matched:
            notes.append(f"Unknown Apple chip '{chip}'; using default {bw_gbs:.0f} GB/s unified bandwidth")
    elif system == "Windows":
        out = _run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]
        )
        if out.isdigit():
            total_gib = int(out) / GIB
            usable_gib = max(0.0, total_gib - 4.0)
        else:
            notes.append("PowerShell RAM probe unavailable; using default 16 GiB RAM estimate")
        notes.append("Host RAM bandwidth estimated at 45 GB/s (set explicitly in rig JSON for accuracy)")
    else:
        notes.append(f"Unsupported OS '{system}' for RAM probe; using default 16 GiB / 45 GB/s")

    return (
        HostRAM(
            total_gib=round(total_gib, 2),
            usable_gib=round(usable_gib, 2),
            bw_gbs=bw_gbs,
            os_reserve_gib=round(max(0.0, total_gib - usable_gib), 2),
        ),
        notes,
    )


def _probe_nvidia_gpus() -> tuple[list[Device], list[str]]:
    devices: list[Device] = []
    notes: list[str] = []
    if shutil.which("nvidia-smi") is None:
        return devices, notes
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader,nounits",
        ]
    )
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        try:
            total_mib = float(parts[1])
            free_mib = float(parts[2])
        except ValueError:
            continue
        pcie_bw_gbs = 16.0
        if len(parts) >= 5 and parts[3].isdigit() and parts[4].isdigit():
            pcie_bw_gbs = _pcie_bw_from_link(int(parts[3]), int(parts[4]))
        total_gib = total_mib / 1024.0
        # No extra buffer subtracted here; solver.py subtracts scratch_bytes once.
        usable_gib = max(0.0, free_mib / 1024.0)
        bw_gbs, matched = _guess_bw_gbs(name, default=200.0)
        if not matched:
            notes.append(f"Unknown NVIDIA GPU '{name}'; bandwidth estimated at {bw_gbs:.0f} GB/s")
        devices.append(
            Device(
                name=name,
                backend="CUDA",
                total_gib=round(total_gib, 2),
                usable_gib=round(usable_gib, 2),
                bw_gbs=bw_gbs,
                unified=False,
                pcie_bw_gbs=pcie_bw_gbs,
            )
        )
    return devices, notes


def _probe_linux_amd_gpus(host_ram: HostRAM) -> tuple[list[Device], list[str]]:
    devices: list[Device] = []
    notes: list[str] = []
    for card_dir in sorted(glob.glob("/sys/class/drm/card*/device")):
        d = Path(card_dir)
        vendor = _read_sysfs_int(d / "vendor")
        if vendor != 0x1002:
            continue
        vram_total = _read_sysfs_int(d / "mem_info_vram_total") or 0
        vram_used = _read_sysfs_int(d / "mem_info_vram_used") or 0
        gtt_total = _read_sysfs_int(d / "mem_info_gtt_total") or 0
        gtt_used = _read_sysfs_int(d / "mem_info_gtt_used") or 0
        if vram_total <= 0 and gtt_total <= 0:
            continue
        label = d.parent.name
        if gtt_total > vram_total * 1.5:
            total_gib = gtt_total / GIB
            free_gib = max(0.0, (gtt_total - gtt_used) / GIB)
            devices.append(
                Device(
                    name=f"AMD APU/iGPU ({label})",
                    backend="Vulkan",
                    total_gib=round(total_gib, 2),
                    usable_gib=round(min(free_gib, host_ram.usable_gib), 2),
                    bw_gbs=host_ram.bw_gbs,
                    unified=True,
                    pcie_bw_gbs=host_ram.bw_gbs,
                )
            )
        else:
            total_gib = vram_total / GIB
            free_gib = max(0.0, (vram_total - vram_used) / GIB)
            bw_gbs, matched = _guess_bw_gbs(label, default=384.0)
            if not matched:
                notes.append(f"AMD dGPU '{label}' detected; set exact bw_gbs in rig JSON (default {bw_gbs:.0f} GB/s)")
            devices.append(
                Device(
                    name=f"AMD GPU ({label})",
                    backend="ROCm/Vulkan",
                    total_gib=round(total_gib, 2),
                    usable_gib=round(free_gib, 2),
                    bw_gbs=bw_gbs,
                    unified=False,
                    pcie_bw_gbs=16.0,
                )
            )
    return devices, notes


def _probe_apple_gpu(host_ram: HostRAM) -> tuple[list[Device], list[str]]:
    chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    if not chip or not re.search(r"\bapple\s+m[1-9]", chip, re.IGNORECASE):
        return [], []
    bw_gbs, matched = _guess_bw_gbs(chip, default=100.0)
    notes = [] if matched else [f"Unknown Apple GPU '{chip}'; bandwidth estimated at {bw_gbs:.0f} GB/s"]
    wired_raw = _run(["sysctl", "-n", "iogpu.wired_limit_mb"])
    if wired_raw.isdigit() and int(wired_raw) > 0:
        gpu_cap = round(int(wired_raw) / 1024.0, 2)
    else:
        gpu_cap = round(host_ram.total_gib * 0.75, 2)
    return (
        [
            Device(
                name=f"{chip} GPU",
                backend="Metal",
                total_gib=gpu_cap,
                usable_gib=min(gpu_cap, host_ram.usable_gib),
                bw_gbs=bw_gbs,
                unified=True,
                pcie_bw_gbs=bw_gbs,
            )
        ],
        notes,
    )


def probe_rig_with_notes() -> tuple[Rig, list[str]]:
    """Probe the current machine and return (Rig, notes)."""
    host_ram, notes = _probe_host_ram()
    devices: list[Device] = []
    if platform.system() == "Darwin":
        apple_devs, apple_notes = _probe_apple_gpu(host_ram)
        devices.extend(apple_devs)
        notes.extend(apple_notes)
    nv_devs, nv_notes = _probe_nvidia_gpus()
    devices.extend(nv_devs)
    notes.extend(nv_notes)
    if platform.system() == "Linux":
        amd_devs, amd_notes = _probe_linux_amd_gpus(host_ram)
        devices.extend(amd_devs)
        notes.extend(amd_notes)
    if not devices:
        notes.append("No discrete GPU or Apple Silicon detected; CPU-only mode")
    name = f"{platform.node() or 'local'}-{platform.system().lower()}"
    return Rig(name=name, host_ram=host_ram, devices=devices), notes


def probe_rig() -> Rig:
    """Probe the current machine and return a Rig."""
    rig, _ = probe_rig_with_notes()
    return rig


def _parse_positive_float(raw: str) -> float | None:
    try:
        val = float(raw)
        return val if (math.isfinite(val) and val > 0) else None
    except ValueError:
        return None


def _prompt(input_fn: Callable[[str], str], msg: str) -> str:
    try:
        return input_fn(msg).strip()
    except EOFError:
        return ""


def init_rig_interactive(
    output_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[Rig, Path]:
    """Probe live hardware, prompt for missing bandwidth numbers, and save rig JSON."""
    rig, notes = probe_rig_with_notes()
    _, ram_presets = load_gpu_specs()
    target = Path(output_path) if output_path is not None else DEFAULT_RIG_PATH

    output_fn(f"Detected rig: {rig.name}")
    output_fn(f"  Host RAM: {rig.host_ram.total_gib:.2f} GiB total, {rig.host_ram.usable_gib:.2f} GiB usable")
    for note in notes:
        output_fn(f"  Note: {note}")

    entered_name = _prompt(input_fn, f"Rig name [{rig.name}]: ")
    if entered_name:
        rig.name = entered_name

    # Prompt for host RAM bandwidth (with presets from gpu_specs.json).
    output_fn("\nHost RAM sustained bandwidth:")
    for idx, preset in enumerate(ram_presets, start=1):
        output_fn(f"  [{idx}] {preset['label']} — {preset['bw_gbs']:.1f} GB/s")
    ram_raw = _prompt(
        input_fn,
        f"Choose preset [1-{len(ram_presets)}], enter GB/s, or Enter to keep [{rig.host_ram.bw_gbs:.1f}]: ",
    )
    if ram_raw:
        if ram_raw.isdigit() and 1 <= int(ram_raw) <= len(ram_presets):
            rig.host_ram.bw_gbs = float(ram_presets[int(ram_raw) - 1]["bw_gbs"])
        else:
            parsed = _parse_positive_float(ram_raw)
            if parsed is not None:
                rig.host_ram.bw_gbs = parsed

    # Confirm or override bandwidth for each detected device.
    for dev in rig.devices:
        output_fn(
            f"\nDevice: {dev.name} ({dev.backend}) — "
            f"{dev.usable_gib:.2f} GiB usable, PCIe {dev.pcie_bw_gbs:.1f} GB/s"
        )
        if dev.unified and dev.backend == "Vulkan":
            dev.bw_gbs = rig.host_ram.bw_gbs
            dev.pcie_bw_gbs = rig.host_ram.bw_gbs
            output_fn(f"  Unified APU synced to Host RAM bandwidth: {dev.bw_gbs:.1f} GB/s")
            continue
        dev_raw = _prompt(input_fn, f"  Memory bandwidth in GB/s [Enter to keep {dev.bw_gbs:.1f}]: ")
        if dev_raw:
            parsed = _parse_positive_float(dev_raw)
            if parsed is not None:
                dev.bw_gbs = parsed

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rig.to_dict(), indent=2) + "\n", encoding="utf-8")
    return rig, target
