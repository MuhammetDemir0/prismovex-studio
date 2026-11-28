"""Capture the real application window for the README (and for visual review).

Usage: python src/capture_ui.py [scenario] [output.png] [--light] [--tr] [--size=1366x768]
Scenarios use only the generated samples in ``samples/``:
home, edit, measure, inspect, document, batch.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtWidgets import QApplication  # noqa: E402

from app import MainWindow, configure_application  # noqa: E402
import shell  # noqa: E402

# Home cards rotate their samples at random; captures always use each card's main sample.
shell.random.choice = lambda options: options[0]


def settle(app, window, seconds=0.8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    window.state.jobs.wait(30000)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)


def prepare(window, app, scenario: str):
    if scenario == "edit":
        window.run_solution("explore", own_image=False)
        settle(app, window)
        edit = window.workspaces["edit"]
        edit.choose_tool("white_balance")
        settle(app, window)
        edit.apply()
        settle(app, window)
        edit.choose_tool("gamma")
        edit.param_panel.set_values({"gamma": 0.7})
        settle(app, window, 1.0)
        window.show_pixel("Result", 400, 300)
    elif scenario == "measure":
        window.run_solution("count_cells", own_image=False)
        settle(app, window, 1.5)
    elif scenario == "inspect":
        window.run_solution("inspect_part", own_image=False)
        settle(app, window, 1.5)
    elif scenario == "document":
        window.run_solution("clean_document", own_image=False)
        settle(app, window, 1.5)
    elif scenario == "batch":
        window.switch("batch")
        settle(app, window, 0.3)
    elif scenario != "home":
        raise SystemExit(f"unknown scenario {scenario}")


def main():
    args = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    scenario = args[0] if args else "edit"
    output = Path(args[1]) if len(args) > 1 else ROOT / "src" / "ui_overview.png"
    size = next((argument.split("=", 1)[1] for argument in sys.argv if argument.startswith("--size=")), "1500x900")
    width, height = (int(value) for value in size.lower().split("x"))
    app = QApplication.instance() or QApplication(sys.argv)
    configure_application(app)
    window = MainWindow()
    window.resize(width, height)
    window.show()
    if "--tr" in sys.argv:
        window.set_language("tr")
    if "--light" in sys.argv:
        window.set_theme("light")
    settle(app, window, 0.3)
    prepare(window, app, scenario)
    app.processEvents()
    window.grab().save(str(output))
    print(output)
    window.state.document.mark_saved()
    window.close()


if __name__ == "__main__":
    main()
