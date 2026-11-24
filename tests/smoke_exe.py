"""Release smoke test: run the EXE from a fresh extraction of the submission ZIP.

1. ``DIP_Midterm.exe --self-test`` must exit with 0 (every tool and codec works
   inside the frozen bundle, so no required DLL was excluded).
2. A normal launch must create the real application window without an
   exception dialog. PATH is reduced to the Windows folders so the EXE cannot
   borrow Python or Qt from the build machine.
"""

import ctypes
import ctypes.wintypes
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def visible_windows():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    result = {}
    callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

    def read_window(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            length = user32.GetWindowTextLengthW(hwnd)
            if length:
                buffer = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buffer, length + 1)
                result[int(hwnd)] = buffer.value
        return True

    user32.EnumWindows(callback_type(read_window), 0)
    return result


def clean_environment():
    env = os.environ.copy()
    if "--ambient-path" not in sys.argv:
        env["PATH"] = r"C:\Windows\System32;C:\Windows"
    for name in ("PYTHONPATH", "PYTHONHOME", "QT_QPA_PLATFORM", "QT_PLUGIN_PATH"):
        env.pop(name, None)
    return env


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        with zipfile.ZipFile(ROOT / "DIP_Midterm_MuhammetDemir.zip") as archive:
            archive.extractall(folder)
        exe = Path(folder) / "dist" / "DIP_Midterm.exe"
        env = clean_environment()

        started = time.monotonic()
        code = subprocess.run([str(exe), "--self-test"], cwd=folder, env=env, timeout=180).returncode
        if code != 0:
            raise RuntimeError(f"--self-test failed with exit code {code}; see %LOCALAPPDATA%\\Prismovex\\logs")
        print(f"PASS: --self-test in {time.monotonic() - started:.1f} s")

        baseline = set(visible_windows())
        started = time.monotonic()
        process = subprocess.Popen([str(exe)], cwd=folder, env=env)
        try:
            while time.monotonic() - started < 40:
                windows = {hwnd: title for hwnd, title in visible_windows().items() if hwnd not in baseline}
                if any("Unhandled exception" in title for title in windows.values()):
                    raise RuntimeError("Frozen application showed an exception dialog: " + str(windows))
                if any("Prismovex Studio" in title for title in windows.values()):
                    print(f"PASS: application window appeared after {time.monotonic() - started:.1f} s")
                    return
                if process.poll() is not None:
                    raise RuntimeError(f"Frozen application exited with {process.returncode}")
                time.sleep(0.25)
            raise TimeoutError("Application window did not appear within 40 seconds")
        finally:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
