"""Optional Windows toast when a run or a sweep ends (config: notify = "windows")."""

from __future__ import annotations

import os
import shutil
import subprocess

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"

_SCRIPT = r"""
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null
$t = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$n = $t.GetElementsByTagName('text')
$n.Item(0).AppendChild($t.CreateTextNode('{title}')) > $null
$n.Item(1).AppendChild($t.CreateTextNode('{body}')) > $null
$toast = [Windows.UI.Notifications.ToastNotification]::new($t)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{app}').Show($toast)
"""
# a registered AppUserModelID is required for a toast to show; PowerShell's own is
APP = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"


def send(title: str, body: str) -> bool:
    exe = POWERSHELL if os.path.exists(POWERSHELL) else shutil.which("powershell.exe")
    if not exe:
        return False
    clean = [s.replace("'", "''").replace("\n", " ")[:200] for s in (title, body)]
    script = _SCRIPT.format(title=clean[0], body=clean[1], app=APP)
    try:
        r = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", script],
                           capture_output=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def enabled(tree) -> bool:
    return tree.config.get("notify") == "windows"


def run_finished(tree, run) -> None:
    spec = run.spec()
    if not enabled(tree) or spec.get("sweep"):
        return
    st = run.status()
    verdict = ""
    hp = run.dir / "health.json"
    if hp.is_file():
        import json
        verdict = json.loads(hp.read_text()).get("verdict", "")
    send(f"ath: {run.id}", f"{st.get('status')} {verdict} - {st.get('reason') or ''}")


def sweep_finished(tree, sweep_dir, summary: str) -> None:
    if enabled(tree):
        send(f"ath: {sweep_dir.name}", summary)
