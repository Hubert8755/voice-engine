"""Put the shortcut "Voice Engine" on the desktop, or in the folder that you give.

    python tools/make_shortcut.py [folder]

You can drop audio files on the shortcut.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / ".venv" / "Scripts" / "voice-app.exe"
ICON = ROOT / "src" / "voice_engine" / "app.ico"
SCRIPT = """
param($program, $icon, $folder, $target)
if (-not $target) { $target = [Environment]::GetFolderPath('Desktop') }
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $target 'Voice Engine.lnk'))
$shortcut.TargetPath = $program
$shortcut.WorkingDirectory = $folder
$shortcut.IconLocation = $icon
$shortcut.Description = 'Speak with the voice of a recording'
$shortcut.Save()
Write-Output $shortcut.FullName
"""

if not PROGRAM.exists():
    sys.exit(f"{PROGRAM} is not there. Run `uv sync` first.")
target = [str(Path(sys.argv[1]).resolve())] if len(sys.argv) > 1 else []
if target and not Path(target[0]).is_dir():
    sys.exit(f"{target[0]} is not a folder.")
result = subprocess.run(["powershell", "-NoProfile", "-Command", f"& {{{SCRIPT}}} @args", str(PROGRAM), str(ICON), str(ROOT), *target],
                        capture_output=True, text=True, check=False)
if result.returncode != 0:
    sys.exit(result.stderr.strip() or "PowerShell cannot make the shortcut.")
print(f"Saved {result.stdout.strip()}")
