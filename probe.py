"""Cross-platform live hardware prober (Linux, macOS, Windows)."""

from __future__ import annotations

import glob
from pathlib import Path
import platform
import re
import shutil
import subprocess

from .schema import GIB, Device, HostRAM, Rig

# Approximate peak memory bandwidths (GB/s) for common GPUs / Apple Silicon.
# Fallback only: users can override exact bw_gbs in their rig JSON.
_GPU_BW_GBS: list[tuple[str, float]] = [
    ("h100", 3350.0),
    ("a100", 1935.0),
    ("5090", 1792.0),
    ("4090", 1008.0),
    ("5080", 960.0),
    ("3090", 936.0),
    ("3080 ti", 912.0),
    ("7900 xtx", 960.0),
    ("7900 xt", 800.0),
    ("3080", 760.0),
    ("4080 super", 736.0),
    ("4080", 717.0),
    ("5070 ti", 896.0),
    ("5070", 672.0),
    ("7800 xt", 624.0),
    ("6800 xt", 512.0),
    ("4070 ti", 504.0),
    ("4070", 504.0),
    ("3070", 448.0),
    ("3060 ti", 448.0),
    ("6700 xt", 384.0),
    ("3060", 360.0),
    ("4060 ti", 288.0),
    ("4060", 272.0),
    ("4050", 192.0),
    ("3050", 224.0),
    ("m4 ultra", 800.0),
    ("m4 max", 546.0),
    ("m4 pro", 273.0),
    ("m4", 120.0),
    ("m3 max", 400.0),
    ("m3 pro", 150.0),
    ("m3", 100.0),
    ("m2 ultra", 800.0),
    ("m2 max", 400.0),
    ("m2 pro", 200.0),
    ("m2", 100.0),
    ("m1 ultra", 800.0),
    ("m1 max", 400.0),
    ("m1 pro", 200.0),
    ("m1", 68.0),
]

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
    for token, bw in _GPU_BW_GBS:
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
