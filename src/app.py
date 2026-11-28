"""Entry point of Prismovex Studio (``DIP_Midterm.exe``).

``--self-test`` runs the headless bundle check; otherwise the window opens,
optionally with an image path given on the command line.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from diagnostics import install_exception_hooks, log_directory, setup_logging
from i18n import translate
from shell import ASSET_ROOT, MainWindow
from version import APP_NAME, APP_VERSION
from widgets.theme import STYLE, palette

__all__ = ["MainWindow", "configure_application", "main"]


def show_error_dialog(text: str):
    app = QApplication.instance()
    if app is None:
        return
    window = app.activeWindow()
    language = getattr(window, "language", "en")
    message = translate("An unexpected error occurred. Your source images were not changed.", language)
    QMessageBox.critical(window, APP_NAME, f"{message}\n\n{text}\n\n{log_directory()}")


def configure_application(app: QApplication) -> None:
    """Identical look on every Windows version: Fusion widgets plus our style sheet."""
    app.setStyle("Fusion")
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setPalette(palette("dark"))
    app.setStyleSheet(STYLE)
    icon_path = ASSET_ROOT / "assets" / "lab.png"
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))


def main():
    if "--self-test" in sys.argv:
        from selftest import run_self_test
        return run_self_test()
    setup_logging()
    app = QApplication(sys.argv)
    configure_application(app)
    install_exception_hooks(show_error_dialog)
    window = MainWindow()
    window.show()
    for argument in sys.argv[1:]:
        if not argument.startswith("-") and Path(argument).is_file():
            window.open_path(argument)
            break
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
