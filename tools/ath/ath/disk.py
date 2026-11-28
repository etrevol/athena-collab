"""Disk budget. Under WSL `df /` reports the virtual disk's maximum, not the free space
of the Windows drive that holds it; a full host drive hangs the shell and truncates
.hst files with NULs, which looks exactly like a timestep collapse.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess

from .notify import POWERSHELL

GB = 1024**3


class DiskFull(RuntimeError):
    pass


def detect_host_disk() -> str | None:
    """Mount point of the Windows drive that physically holds this distro's ext4.vhdx."""
    if not pathlib.Path(POWERSHELL).exists():
        return None
    distro = os.environ.get("WSL_DISTRO_NAME", "Ubuntu")
    script = (
        "$d = Get-ChildItem HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Lxss | "
        "ForEach-Object { Get-ItemProperty $_.PSPath } | "
        f"Where-Object {{ $_.DistributionName -eq '{distro}' }} | Select-Object -First 1; "
        "$i = Get-Item $d.BasePath; if ($i.LinkType) { $i.Target } else { $d.BasePath }")
    try:
        out = subprocess.run([POWERSHELL, "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"([A-Za-z]):\\", out)
    return f"/mnt/{m.group(1).lower()}" if m else None


def free(tree) -> dict:
    out = {"wsl": shutil.disk_usage(tree.root).free}
    host = tree.config.get("host_disk")
    if host and pathlib.Path(host).is_dir():
        out["host"] = shutil.disk_usage(host).free
        out["host_disk"] = host
    return out


def require(tree, need_bytes: float) -> None:
    f = free(tree)
    have = min(v for k, v in f.items() if k in ("wsl", "host"))
    reserve = float(tree.config.get("min_free_gb", 5.0)) * GB
    if need_bytes > have - reserve:
        where = f.get("host_disk", "/")
        raise DiskFull(f"this needs ~{need_bytes / GB:.1f} GB; {where} has {have / GB:.1f} GB free "
                       f"and {reserve / GB:.0f} GB is kept in reserve. Ask for fewer frames "
                       f"(frames=, uov_frames=) or prune old runs (ath prune).")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)
