"""Capture the real application window for the README (and for visual review).

Usage: python src/capture_ui.py [scenario] [output.png] [--light] [--tr]
Scenarios use only the generated samples in ``samples/``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtWidgets import QApplication  # noqa: E402

from app import MainWindow, configure_application  # noqa: E402


SCENARIOS = {
    # name: (sample, [(tool, params, apply?)], view mode, expanded group)
    "overview": ("color_scene.jpg", [("white_balance", {}, True), ("gamma", {"gamma": 0.7}, False)], "compare", "Intensity"),
    "split": ("color_scene.jpg", [("kmeans", {"clusters": 6}, False)], "split", "Color processing"),
    "watershed": ("touching_discs.png", [("watershed", {}, False)], "compare", "Segmentation"),
    "morphology": ("shapes_noise.png", [("median", {"kernel": 5}, True), ("threshold", {}, True), ("skeleton", {}, False)], "compare", "Binary morphology"),
    "text": ("uneven_text.png", [("local_threshold", {}, False)], "compare", "Segmentation"),
}


def settle(app, window, seconds=0.6):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline or window.preview_pending:
        app.processEvents()
        time.sleep(0.02)
        if time.monotonic() > deadline + 20:
            break


def main():
    args = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    scenario = args[0] if args else "overview"
    output = Path(args[1]) if len(args) > 1 else ROOT / "src" / "ui_overview.png"
    app = QApplication.instance() or QApplication(sys.argv)
    configure_application(app)
    window = MainWindow()
    window.resize(1500, 900)
    window.show()
    if "--tr" in sys.argv:
        window.language_combo.setCurrentIndex(1)
    if "--light" in sys.argv:
        window.theme_combo.setCurrentIndex(1)
    if scenario == "welcome" or scenario.startswith("solution:"):
        if scenario != "welcome":
            window.start_solution(scenario.split(":", 1)[1])
            settle(app, window, 1.0)
            window.analysis_pool.waitForDone(30000)
            settle(app, window, 1.5)
        app.processEvents()
        window.grab().save(str(output))
        print(output)
        window.document.mark_saved()
        window.close()
        return
    sample, steps, mode, group = SCENARIOS[scenario]
    window.open_path(str(ROOT / "samples" / sample))
    for key, params, apply in steps:
        window.tree.setCurrentItem(window.operation_items[key])
        if params:
            window.param_panel.set_values(params)
        settle(app, window)
        if apply:
            window.apply_current()
            settle(app, window)
    window.group_items[group].setExpanded(True)
    window.set_view_mode(mode)
    settle(app, window, 1.0)
    window.show_pixel("Result", 400, 300)
    app.processEvents()
    window.grab().save(str(output))
    print(output)
    window.document.mark_saved()
    window.close()


if __name__ == "__main__":
    main()
