"""The main window: navigation rail, top bar, work area and status line.

The shell owns no workflow logic. It switches workspaces, forwards viewer
events to the active one, keeps the region of interest and handles the
document-level commands (open, save, close, undo, preferences).
"""

from __future__ import annotations

import ctypes
import random
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QPushButton, QSizePolicy, QSplitter,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from diagnostics import log_directory
from engine import save_image
from i18n import translate
from engine import OPEN_EXTENSIONS
from presets import BY_SOLUTION, PUZZLE, sample_folder, sample_path
from puzzles import generate as generate_puzzle, save_pair as save_puzzle
from state import AppState
from version import APP_NAME, APP_VERSION
from widgets.theme import LIGHT_STYLE, STYLE, palette
from widgets.viewer import LabelItem, ViewerPanel, path_item
from workspaces.batch import BatchWorkspace
from workspaces.edit import EditWorkspace
from workspaces.home import HomeWorkspace
from workspaces.inspect import InspectWorkspace
from workspaces.measure import MeasureWorkspace
from workspaces.scan import DocumentWorkspace

ASSET_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
ROI_COLOR = "#FFD54A"
SAVE_FILTERS = (("PNG (*.png)", ".png"), ("JPEG (*.jpg)", ".jpg"), ("TIFF (*.tif)", ".tif"),
                ("WebP (*.webp)", ".webp"), ("BMP (*.bmp)", ".bmp"))
IMAGE_FILTER = " (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)"
SHORTCUTS = (("Ctrl+O", "Open image"), ("Ctrl+S", "Save result"), ("Ctrl+W", "Close image"), ("Ctrl+Z", "Undo"),
             ("Ctrl+Y", "Redo"), ("Ctrl+Enter", "Apply / run the workspace's main action"), ("Esc", "Cancel drawing or preview"),
             ("Ctrl+0", "Fit to window"), ("Ctrl++ / Ctrl+-", "Zoom in / out"), ("Ctrl+1…4", "Compare, Split, Original only, Result only"),
             ("Ctrl+F", "Search tools"), ("F1", "About"))


class RailButton(QPushButton):
    def __init__(self, glyph: str):
        super().__init__()
        self.setObjectName("railButton")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(68, 62)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 5, 2, 4)
        layout.setSpacing(1)
        self.glyph = QLabel(glyph)
        self.glyph.setObjectName("railGlyph")
        self.text = QLabel()
        self.text.setObjectName("railText")
        self.text.setWordWrap(True)              # two-word titles such as "Find differences"
        for label in (self.glyph, self.text):
            label.setAlignment(Qt.AlignCenter)
            label.setAttribute(Qt.WA_TransparentForMouseEvents)
            layout.addWidget(label)
        self.toggled.connect(self._mark)

    def _mark(self, checked: bool):
        for label in (self.glyph, self.text):
            label.setProperty("active", "true" if checked else "false")
            label.style().unpolish(label)
            label.style().polish(label)


class EmptyState(QWidget):
    def __init__(self, open_callback):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.addStretch()
        self.title = QLabel()
        self.title.setObjectName("pageTitle")
        self.text = QLabel()
        self.text.setObjectName("muted")
        self.button = QPushButton()
        self.button.setObjectName("primary")
        self.button.clicked.connect(open_callback)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        for widget in (self.title, self.text, self.button, self.hint):
            layout.addWidget(widget, 0, Qt.AlignHCenter)
        layout.addStretch()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.state = AppState(self)
        self.viewer = ViewerPanel()
        self.active = None
        self.exporting = False
        self.last_sample: dict[str, tuple[str, str | None]] = {}   # Home card -> sample opened last
        self.drawer_open: dict[str, bool] = {}
        self.status_message: tuple[str, dict, dict] = ("", {}, {})
        self.setAcceptDrops(True)
        self._size_window()
        self._make_ui()
        self.workspaces = {}
        for cls in (HomeWorkspace, EditWorkspace, MeasureWorkspace, InspectWorkspace, DocumentWorkspace, BatchWorkspace):
            self._add_workspace(cls(self))
        self._connect()
        self._make_shortcuts()
        self.switch("home")
        self.apply_preferences()

    # ================================================================== layout
    def _size_window(self):
        available = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(min(980, max(760, available.width() - 40)), min(620, max(540, available.height() - 40)))
        self.resize(min(1480, int(available.width() * 0.92)), min(900, int(available.height() * 0.9)))
        self.move(available.x() + (available.width() - self.width()) // 2, available.y() + (available.height() - self.height()) // 2)

    def _make_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.rail = QFrame()
        self.rail.setObjectName("rail")
        self.rail.setFixedWidth(80)
        self.rail_layout = QVBoxLayout(self.rail)
        self.rail_layout.setContentsMargins(6, 10, 6, 10)
        self.rail_layout.setSpacing(4)
        logo = QLabel()
        logo.setFixedSize(68, 40)
        logo.setAlignment(Qt.AlignCenter)
        icon_path = ASSET_ROOT / "assets" / "lab.png"
        if icon_path.is_file():
            logo.setPixmap(QPixmap(str(icon_path)).scaled(32, 32, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.rail_layout.addWidget(logo)
        self.rail_layout.addSpacing(6)
        self.rail_buttons: dict[str, RailButton] = {}
        outer.addWidget(self.rail)

        main = QWidget()
        column = QVBoxLayout(main)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self._make_topbar())
        self.pages = QStackedWidget()
        column.addWidget(self.pages, 1)
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setContentsMargins(14, 3, 14, 5)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        column.addWidget(self.status)
        outer.addWidget(main, 1)

        self.work = QSplitter(Qt.Horizontal)
        self.work.setChildrenCollapsible(False)
        self.work.setContentsMargins(10, 10, 10, 4)
        self.controls_frame = QFrame()
        self.controls_frame.setObjectName("controls")
        self.controls_frame.setMinimumWidth(270)
        self.controls_frame.setMaximumWidth(380)
        box = QVBoxLayout(self.controls_frame)
        box.setContentsMargins(0, 0, 0, 0)
        self.controls_title = QLabel()
        self.controls_title.setObjectName("eyebrow")
        self.controls_title.setContentsMargins(12, 10, 12, 0)
        box.addWidget(self.controls_title)
        self.controls_stack = QStackedWidget()
        box.addWidget(self.controls_stack, 1)
        self.work.addWidget(self.controls_frame)
        self.right = QSplitter(Qt.Vertical)
        self.right.setChildrenCollapsible(False)
        self.stage = QStackedWidget()
        self.empty = EmptyState(self.open_image)
        self.stage.addWidget(self.empty)
        self.stage.addWidget(self.viewer)
        self.right.addWidget(self.stage)
        self.drawer_frame = QFrame()
        self.drawer_frame.setObjectName("drawer")
        self.drawer_frame.setMinimumHeight(150)
        drawer_box = QVBoxLayout(self.drawer_frame)
        drawer_box.setContentsMargins(0, 0, 0, 0)
        self.drawer_stack = QStackedWidget()
        drawer_box.addWidget(self.drawer_stack)
        self.right.addWidget(self.drawer_frame)
        self.right.setStretchFactor(0, 1)
        self.right.setSizes([560, 240])
        self.work.addWidget(self.right)
        self.work.setStretchFactor(1, 1)
        self.work.setSizes([300, 1100])
        self.pages.addWidget(self.work)

    def _make_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 8, 12, 8)
        # The file name opens a menu of the sample images (and a new puzzle).
        self.file_label = QPushButton()
        self.file_label.setObjectName("fileName")
        self.file_label.setCursor(Qt.PointingHandCursor)
        self.file_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.samples_menu = QMenu(self.file_label)
        self.samples_menu.aboutToShow.connect(self._fill_samples_menu)
        self.file_label.clicked.connect(self.show_samples_menu)
        self.samples_arrow = QToolButton()            # the visible cue that the name opens a menu
        self.samples_arrow.setObjectName("samplesArrow")
        self.samples_arrow.setText("▾")
        self.samples_arrow.setFixedSize(24, 26)
        self.samples_arrow.setCursor(Qt.PointingHandCursor)
        self.samples_arrow.clicked.connect(self.show_samples_menu)
        self._thumbnails: dict[str, QIcon] = {}
        self.file_detail = QLabel()
        self.file_detail.setObjectName("muted")
        # The close button sits on the file it closes, like a document tab.
        self.close_button = QPushButton("✕")
        self.close_button.setObjectName("closeFile")
        self.close_button.setCursor(Qt.PointingHandCursor)
        self.close_button.setFixedSize(26, 26)
        self.close_button.clicked.connect(self.close_image)
        row.addWidget(self.file_label)
        row.addWidget(self.samples_arrow)
        row.addSpacing(4)
        row.addWidget(self.close_button)
        row.addSpacing(8)
        row.addWidget(self.file_detail)
        row.addStretch()
        self.open_button = QPushButton()
        self.open_button.clicked.connect(self.open_image)
        self.save_button = QPushButton()
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save_result)
        self.more_button = QPushButton("•••")
        self.more_button.setObjectName("quiet")
        self.more_button.setFixedWidth(40)
        self.menu = QMenu(self.more_button)
        self.close_action = QAction(self)          # Ctrl+W; the visible control is close_button
        self.close_action.triggered.connect(self.close_image)
        self.addAction(self.close_action)
        self.language_menu = self.menu.addMenu("")
        self.theme_menu = self.menu.addMenu("")
        self.language_actions = self._choice_actions(self.language_menu, (("English", "en"), ("Türkçe", "tr")), self.set_language)
        self.theme_actions = self._choice_actions(self.theme_menu, (("Dark", "dark"), ("Light", "light")), self.set_theme)
        self.menu.addSeparator()
        self.shortcuts_action = self.menu.addAction("", self.show_shortcuts)
        self.about_action = self.menu.addAction("", self.show_about)
        self.more_button.setMenu(self.menu)
        for button in (self.open_button, self.save_button, self.more_button):
            row.addWidget(button)
        return bar

    def show_samples_menu(self):
        """The name and the arrow open the same menu in the same place: under the name."""
        self.samples_menu.popup(self.file_label.mapToGlobal(self.file_label.rect().bottomLeft()))

    def _fill_samples_menu(self):
        """List the images in the samples folder; picking one opens it in the current workspace."""
        menu = self.samples_menu
        menu.clear()
        title = menu.addAction(self.t("Sample images"))
        title.setEnabled(False)
        folder = sample_folder()
        files = sorted((path for path in folder.glob("*") if path.suffix.lower() in OPEN_EXTENSIONS), key=lambda path: path.name.lower())
        for path in files:
            icon = self._thumbnails.get(path.name)
            if icon is None:
                icon = QIcon(QPixmap(str(path)).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self._thumbnails[path.name] = icon
            action = menu.addAction(icon, path.name)
            action.triggered.connect(lambda _checked=False, target=str(path): self.open_path(target))
        if not files:
            empty = menu.addAction(self.t("No sample images found."))
            empty.setEnabled(False)
        menu.addSeparator()
        menu.addAction(self.t("New spot-the-difference puzzle"), lambda: self.new_puzzle("inspect"))

    def _choice_actions(self, menu: QMenu, choices, callback) -> dict[str, QAction]:
        group = QActionGroup(menu)
        actions = {}
        for label, value in choices:
            action = menu.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(lambda _checked=False, choice=value: callback(choice))
            group.addAction(action)
            actions[value] = action
        return actions

    def _add_workspace(self, workspace):
        self.workspaces[workspace.key] = workspace
        button = RailButton(workspace.glyph)
        button.clicked.connect(lambda _checked=False, key=workspace.key: self.switch(key))
        self.rail_buttons[workspace.key] = button
        if workspace.key == "batch":
            self.rail_layout.addStretch()
        self.rail_layout.addWidget(button)
        if workspace.full_page:
            self.pages.addWidget(workspace.controls)
        else:
            self.controls_stack.addWidget(workspace.controls)
            if workspace.drawer is not None:
                self.drawer_stack.addWidget(workspace.drawer)

    def _connect(self):
        state, viewer = self.state, self.viewer
        state.image_changed.connect(self._image_changed)
        state.roi_changed.connect(self._roi_changed)
        state.calibration_changed.connect(self._settings_changed)
        state.settings_changed.connect(self._settings_changed)
        state.reference_changed.connect(self._settings_changed)
        state.status.connect(self._show_status)
        viewer.image_dropped.connect(self.open_path)
        viewer.pixel_hovered.connect(self.show_pixel)
        viewer.point_clicked.connect(lambda name, fx, fy: self.active.point_clicked(name, fx, fy))
        viewer.line_drawn.connect(lambda name, *line: self.active.line_drawn(name, *line))
        viewer.roi_drawn.connect(self._roi_drawn)
        viewer.roi_mode_toggled.connect(self._roi_mode)
        viewer.clear_roi_requested.connect(self.state.clear_roi)
        viewer.drawer_toggled.connect(self.show_drawer)

    def _make_shortcuts(self):
        bindings = (
            (("Ctrl+O",), self.open_image), (("Ctrl+W",), self.close_image), (("Ctrl+S",), self.save_result),
            (("Ctrl+Z",), self.undo), (("Ctrl+Y", "Ctrl+Shift+Z"), self.redo),
            (("Ctrl+Return", "Ctrl+Enter"), lambda: self.active.apply()),
            (("Ctrl+0",), self.viewer.fit_all), (("Ctrl+=", "Ctrl++"), lambda: self.viewer.zoom_all(1.25)),
            (("Ctrl+-",), lambda: self.viewer.zoom_all(1 / 1.25)), (("Ctrl+F",), self.focus_search),
            (("Escape",), self.escape), (("F1",), self.show_about),
        ) + tuple(((f"Ctrl+{index}",), lambda mode=mode: self.set_view_mode(mode))
                  for index, mode in enumerate(("compare", "split", "original", "result"), start=1))
        for keys, callback in bindings:
            action = QAction(self)
            action.setShortcuts([QKeySequence(key) for key in keys])
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    # ================================================================== helpers
    def t(self, text: str) -> str:
        return translate(text, self.state.language)

    @property
    def language(self) -> str:
        return self.state.language

    def _show_status(self, template: str, info: dict, values: dict):
        self.status_message = (template, info, values)
        translated = {key: self.t(value) if isinstance(value, str) and key in ("operation", "error", "corner") else value
                      for key, value in values.items()}
        text = self.t(template).format(**translated) if template else ""
        if info and "message" in info:
            text += " · " + self.t(info["message"]).format(**{k: v for k, v in info.items() if k != "message"})
        self.status.setText(text)

    def show_pixel(self, name: str, x: int, y: int):
        left, right = self.active.images()
        images = {"Original": left, "Result": right}
        hovered = images["Original" if name == "Original" else "Result"]
        if hovered is None or y >= hovered.shape[0] or x >= hovered.shape[1]:
            return
        parts = []
        for label, image in zip(self.active.headings, (left, right)):
            if image is not None and image.shape[:2] == hovered.shape[:2]:
                parts.append(f"{self.t(label)} {self._pixel_text(image[y, x], image)}")
        self.state.notify("x={x}, y={y} · {value}", x=x, y=y, value="  |  ".join(parts))

    def _pixel_text(self, value, image) -> str:
        if image.ndim == 2:
            return f"{self.t('Gray')} {int(value)}"
        text = f"R {int(value[2])} G {int(value[1])} B {int(value[0])}"
        return text + (f" A {int(value[3])}" if image.shape[2] == 4 else "")

    # ================================================================== workspaces
    def switch(self, key: str):
        workspace = self.workspaces[key]
        if workspace is self.active:
            return
        if self.active is not None:
            self.active.deactivate()
            self.active.active = False
            self.viewer.roi_button.setChecked(False)
            self.viewer.set_tool_mode("pan")
            self.viewer.clear_overlays()
        self.active = workspace
        workspace.active = True
        for name, button in self.rail_buttons.items():
            button.setChecked(name == key)
        if workspace.full_page:
            self.pages.setCurrentWidget(workspace.controls)
        else:
            self.pages.setCurrentWidget(self.work)
            self.controls_stack.setCurrentWidget(workspace.controls)
            self.controls_title.setText(self.t(workspace.title).upper())
            if workspace.drawer is not None:
                self.drawer_stack.setCurrentWidget(workspace.drawer)
            self.viewer.set_modes(workspace.modes, workspace.default_mode)
            self.viewer.set_headings(*workspace.headings)
            self._update_chrome()
        workspace.activate()
        self.refresh_views()

    def workspace(self, key: str):
        return self.workspaces[key]

    def set_view_mode(self, mode: str):
        if self.active is not None and not self.active.full_page and mode in self.active.modes:
            self.viewer.set_mode(mode)

    def show_drawer(self, visible: bool):
        if self.active is None or self.active.full_page:
            return
        self.drawer_open[self.active.key] = visible
        self._update_chrome()
        if visible:
            self.active.redraw()

    def _update_chrome(self):
        """Empty state, drawer and ROI button for the active workspace."""
        workspace, has_image = self.active, self.state.has_image
        if workspace is None or workspace.full_page:
            return
        self.stage.setCurrentWidget(self.viewer if has_image else self.empty)
        has_drawer = workspace.drawer is not None
        open_ = self.drawer_open.get(workspace.key, True)
        self.drawer_frame.setVisible(has_drawer and has_image and open_)
        self.viewer.set_drawer_available(has_drawer)
        self.viewer.drawer_button.blockSignals(True)
        self.viewer.drawer_button.setChecked(has_drawer and open_)
        self.viewer.drawer_button.blockSignals(False)
        self.viewer.set_roi_available(workspace.roi_enabled, self.state.roi is not None)
        self.empty.title.setText(self.t(workspace.title))
        self.empty.text.setText(self.t(workspace.tip))
        self.empty.button.setText(self.t("Open image"))
        self.empty.hint.setText(self.t("or drop an image here"))

    def refresh_views(self):
        workspace = self.active
        self._update_title()
        if workspace is None or workspace.full_page:
            return
        self._update_chrome()
        left, right = workspace.images()
        self.viewer.set_images(left, right)
        self._draw_roi()
        workspace.redraw()

    def _image_changed(self):
        for workspace in self.workspaces.values():
            workspace.image_changed()
        self.refresh_views()

    def _settings_changed(self):
        for workspace in self.workspaces.values():
            workspace.settings_changed()
        if self.active is not None and not self.active.full_page:
            self.refresh_views()

    # ================================================================== region of interest
    def _roi_mode(self, checked: bool):
        if checked and not self.state.has_image:
            self.viewer.roi_button.setChecked(False)
            return
        self.viewer.set_tool_mode("roi" if checked else "pan")
        if checked:
            self.state.notify("Drag a rectangle on an image to set the region of interest.")

    def _roi_drawn(self, name: str, x: float, y: float, w: float, h: float):
        base = self.state.current
        left, right = self.active.images()
        drawn_on = left if name == "Original" else right
        self.viewer.roi_button.setChecked(False)
        if base is None or drawn_on is None:
            return
        sx, sy = base.shape[1] / drawn_on.shape[1], base.shape[0] / drawn_on.shape[0]
        self.state.set_roi((x * sx, y * sy, w * sx, h * sy))
        if self.state.roi:
            rx, ry, rw, rh = self.state.roi
            self.state.notify("Region of interest: {w} × {h} px at ({x}, {y}). Tools, measurements and inspection use it.",
                              x=rx, y=ry, w=rw, h=rh)

    def _roi_changed(self):
        for workspace in self.workspaces.values():
            workspace.roi_changed()
        if self.state.roi is None:
            self.state.notify("Region of interest cleared.")
        self._update_chrome()
        self._draw_roi()

    def _draw_roi(self):
        roi, shape = self.state.roi, self.state.roi_shape
        for view in self.viewer.views.values():
            image = view.image
            if roi is None or shape is None or image is None or not (self.active and self.active.roi_enabled):
                view.clear_overlay("roi")
                continue
            sx, sy = image.shape[1] / shape[1], image.shape[0] / shape[0]
            x, y, w, h = roi
            box = [(x * sx, y * sy), ((x + w) * sx, y * sy), ((x + w) * sx, (y + h) * sy), (x * sx, (y + h) * sy)]
            view.set_overlay("roi", [path_item([box], ROI_COLOR, 2, dashed=True),
                                     LabelItem(x * sx + 22, y * sy - 10, "ROI", "#1A1400", ROI_COLOR)])

    # ================================================================== commands
    def escape(self):
        if any(view.tool_mode != "pan" for view in self.viewer.views.values()):
            self.viewer.roi_button.setChecked(False)
            self.viewer.set_tool_mode("pan")
            self.active.tool_cancelled()
            self.state.notify("Drawing cancelled.")
            return
        self.active.discard()

    def undo(self):
        if not self.active.discard():
            self.state.undo()

    def redo(self):
        self.active.discard()
        self.state.redo()

    def focus_search(self):
        self.switch("edit")
        self.workspaces["edit"].focus_search()

    def _folder(self) -> Path:
        """Where file dialogs start: next to the open image, else the samples/ folder
        shipped beside the program (ZIP: dist/DIP_Midterm.exe + samples/), else home."""
        path = self.state.path
        bundled = getattr(sys, "frozen", False) and path is not None and ASSET_ROOT in path.resolve().parents
        if path and not bundled:          # a built-in sample lives in the EXE's temporary folder: never suggest it
            return path.parent
        program = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
        samples = program.parent / "samples"
        return samples if samples.is_dir() else Path.home()

    def ask_image_path(self, title: str = "Open image") -> str | None:
        path, _ = QFileDialog.getOpenFileName(self, self.t(title), str(self._folder()),
                                              self.t("Images") + IMAGE_FILTER + ";;" + self.t("All files") + " (*)")
        return path or None

    def open_image(self):
        path = self.ask_image_path()
        if path:
            self.open_path(path)

    def open_path(self, path: str, workspace: str | None = None) -> bool:
        if not self._confirm_discard():
            return False
        for view in (*self.viewer.views.values(), self.viewer.split_view):
            view.fit_mode = True
        try:
            self.state.open_path(path)
        except Exception as exc:
            QMessageBox.critical(self, self.t("Open failed"), self.t(str(exc)))
            return False
        if workspace:
            self.switch(workspace)
        elif self.active.full_page:
            self.switch("edit")
        image = self.state.original
        self.state.notify("Loaded {name} · {w} × {h}", name=Path(path).name, w=image.shape[1], h=image.shape[0])
        return True

    def run_solution(self, key: str, own_image: bool):
        """A Home card: open the user's image (or the sample) in the job's workspace."""
        solution = BY_SOLUTION[key]
        if solution.mode:
            self.workspaces[solution.workspace].set_mode(solution.mode)
        if own_image:
            # A comparison needs two pictures: the first one (reference), then the one to compare.
            reference = self.ask_image_path("Choose the first picture") if solution.reference else None
            if solution.reference and not reference:
                return
            path = self.ask_image_path("Choose the second picture" if solution.reference else "Open image")
            if not path or not self.open_path(path, solution.workspace):
                return
            if reference and not self.workspaces["inspect"].set_reference_path(reference):
                self.state.set_reference(None)     # never compare with a leftover sample
            # Settings that only fit the sample are not carried over to the user's image.
            if solution.calibration is not None and self.state.calibration == solution.calibration:
                self.state.set_calibration(type(solution.calibration)())
        else:
            image, reference = self._pick_sample(solution)
            if image == PUZZLE:
                if not self.new_puzzle(solution.workspace):
                    return
            else:
                if not self.open_path(str(sample_path(image)), solution.workspace):
                    return
                if reference:
                    self.workspaces["inspect"].set_reference_path(sample_path(reference))
            if solution.calibration is not None:
                # The scale belongs to the main sample only (its scale bar); others are measured in pixels.
                if image == solution.sample:
                    self.state.set_calibration(solution.calibration)
                elif self.state.calibration == solution.calibration:
                    self.state.set_calibration(type(solution.calibration)())
        if solution.analysis is not None or solution.inspection is not None:
            self.state.set_settings(solution.analysis, solution.inspection)
        if solution.tool:
            self.workspaces["edit"].choose_tool(solution.tool)
        follow_up = {"measure": self.workspaces["measure"].run, "inspect": self.workspaces["inspect"].run}.get(solution.workspace)
        if solution.steps and not own_image:
            def finished():
                self.state.document.mark_saved()   # a demo recipe on a sample is not unsaved work
                self._update_title()
                if follow_up:
                    follow_up()
            self.workspaces["edit"].run_steps(list(solution.steps), after=finished)
        elif follow_up:
            follow_up()

    def _pick_sample(self, solution) -> tuple[str, str | None]:
        """A random sample of the solution, never the same picture twice in a row."""
        choices = solution.choices()
        last = self.last_sample.get(solution.key)
        options = [choice for choice in choices if choice[0] == PUZZLE or choice != last] or list(choices)
        choice = random.choice(options)
        self.last_sample[solution.key] = choice
        return choice

    def new_puzzle(self, workspace: str = "inspect") -> bool:
        """Draw a new spot-the-difference pair and play it (the generator knows the answers)."""
        if not self._confirm_discard():
            return False
        puzzle = generate_puzzle(random.randrange(1, 2 ** 31))
        first, second = save_puzzle(puzzle)
        if not self.open_path(str(second), workspace):
            return False
        game = self.workspaces["inspect"]
        if not game.set_reference_path(first):
            return False
        game.set_mode("game")
        game.set_answer_key(self.state.reference, self.state.current, puzzle.changes)
        return True

    def close_image(self):
        if not self.state.has_image or not self._confirm_discard():
            return
        self.active.discard()
        self.state.close()
        self.state.notify("Image closed. Open or drop another image to begin.")

    def _confirm_discard(self) -> bool:
        """Ask before unsaved edits are lost. Returns True to continue."""
        if not self.state.document.is_modified:
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle(APP_NAME)
        box.setText(self.t("The result has unsaved changes."))
        box.setInformativeText(self.t("Save the result before continuing?"))
        save = box.addButton(self.t("Save…"), QMessageBox.AcceptRole)
        discard = box.addButton(self.t("Discard"), QMessageBox.DestructiveRole)
        box.addButton(self.t("Cancel"), QMessageBox.RejectRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is discard:
            return True
        if box.clickedButton() is save:
            return self._save_now()
        return False

    def _ask_save_path(self, suffix: str = "_result") -> str | None:
        path = self.state.path
        suggested = (path.stem if path else "image") + suffix + ".png"
        filters = ";;".join(label for label, _ in SAVE_FILTERS)
        target, chosen = QFileDialog.getSaveFileName(self, self.t("Save processed image"), str(self._folder() / suggested), filters)
        if not target:
            return None
        if not Path(target).suffix:
            target += dict(SAVE_FILTERS).get(chosen, ".png")
        return target

    def _save_now(self) -> bool:
        target = self._ask_save_path()
        if not target:
            return False
        try:
            save_image(target, self.state.current)
        except Exception as exc:
            QMessageBox.critical(self, self.t("Save failed"), self.t(str(exc)))
            return False
        self.state.document.mark_saved()
        self._update_title()
        return True

    def save_result(self):
        """Save writes exactly what the result side shows, at full resolution.

        An unapplied preview (an Edit tool, a flattened document page) is
        applied first, so it also lands in the history and can be undone.
        """
        if self.state.current is None or self.exporting:
            return
        workspace = self.active
        target = self._ask_save_path(workspace.save_suffix)
        if not target:
            return
        self.exporting = True
        self._update_title()
        if workspace.unapplied():
            self.state.notify("Applying the result before saving…")
        workspace.commit_visible(lambda ok: self._export(target) if ok else self._export_cancelled())

    def _export(self, target: str):
        image = self.state.current
        if image is None:
            self._export_cancelled()
            return
        self.state.notify("Saving result…")
        self.state.jobs.submit("export", lambda: save_image(target, image), lambda _result, error: self._saved(target, image, error))

    def _export_cancelled(self):
        self.exporting = False
        self._update_title()
        self.state.notify("Not saved: the result could not be prepared.")

    def _saved(self, target: str, image, error: str):
        self.exporting = False
        if error:
            self._update_title()
            QMessageBox.critical(self, self.t("Save failed"), self.t(error))
            return
        if self.state.document.history and image is self.state.current:
            self.state.document.mark_saved()
        self._update_title()
        self.state.notify("Saved full-resolution result · {path}", path=target)

    def _update_title(self):
        path, image = self.state.path, self.state.current
        modified = self.state.document.is_modified
        self.file_label.setText((path.name if path else self.t("No image")) + (" •" if modified else ""))
        unsaved = "\n• " + self.t("Unsaved changes") if modified else ""
        self.file_label.setToolTip(self.t("Sample images: open another one") + unsaved)
        self.file_detail.setText(f"{image.shape[1]} × {image.shape[0]}" if image is not None else "")
        self.save_button.setEnabled(image is not None and not self.exporting)
        self.close_action.setEnabled(image is not None)
        self.close_button.setVisible(image is not None)
        title = f"{path.name}{' •' if modified else ''} — {APP_NAME}" if path else APP_NAME
        self.setWindowTitle(title)

    # ================================================================== preferences
    def set_language(self, language: str):
        self.state.set_preferences(language=language)
        self.apply_preferences()

    def set_theme(self, theme: str):
        self.state.set_preferences(theme=theme)
        self.apply_preferences()

    def apply_preferences(self):
        app = QApplication.instance()
        theme = self.state.theme
        style = LIGHT_STYLE if theme == "light" else STYLE
        if app is not None and app.styleSheet() != style:      # restyling every widget is slow; only on a real change
            app.setPalette(palette(theme))
            app.setStyleSheet(style)
        self._sync_native_titlebar()
        t = self.t
        self.language_actions[self.state.language].setChecked(True)
        self.theme_actions[theme].setChecked(True)
        self.open_button.setText(t("Open image"))
        self.open_button.setToolTip(t("Open a PNG, JPEG, BMP, TIFF or WebP image") + " (Ctrl+O)")
        self.save_button.setText(t("Save"))
        self.save_button.setToolTip(t("Save the full-resolution result") + " (Ctrl+S)")
        self.more_button.setToolTip(t("More"))
        self.close_action.setText(t("Close image"))
        self.close_button.setToolTip(t("Close image") + " (Ctrl+W)")
        self.close_action.setShortcut(QKeySequence("Ctrl+W"))
        self.language_menu.setTitle(t("Language"))
        self.theme_menu.setTitle(t("Appearance"))
        self.theme_actions["dark"].setText(t("Dark"))
        self.theme_actions["light"].setText(t("Light"))
        self.shortcuts_action.setText(t("Keyboard shortcuts"))
        self.about_action.setText(t("About"))
        for key, workspace in self.workspaces.items():
            self.rail_buttons[key].text.setText(t(workspace.title))
            self.rail_buttons[key].setToolTip(t(workspace.tip))
            workspace.set_theme(theme)
            workspace.retranslate()
        self.viewer.set_language(self.state.language)
        self.viewer.set_theme(theme)
        if self.active is not None and not self.active.full_page:
            self.controls_title.setText(t(self.active.title).upper())
        self._update_chrome()
        self._update_title()
        self._show_status(*self.status_message)
        if not self.status_message[0]:
            self.status.setText(t("Choose a job, or open an image."))
        self.refresh_views()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_native_titlebar()

    def _sync_native_titlebar(self):
        """Match the Windows caption to the selected theme (Windows 11)."""
        if sys.platform != "win32" or not self.isVisible():
            return
        try:
            setter = ctypes.WinDLL("dwmapi").DwmSetWindowAttribute
            setter.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint)
            setter.restype = ctypes.c_long
            hwnd = ctypes.c_void_p(int(self.winId()))
            dark = ctypes.c_int(self.state.theme == "dark")
            setter(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
            caption = QColor("#0D1420" if self.state.theme == "dark" else "#DFE2ED")
            title = QColor("#E6EFF9" if self.state.theme == "dark" else "#252B42")
            for attribute, color in ((35, caption), (36, title)):
                colorref = ctypes.c_uint32(color.red() | color.green() << 8 | color.blue() << 16)
                setter(hwnd, attribute, ctypes.byref(colorref), ctypes.sizeof(colorref))
        except (OSError, AttributeError, ValueError):
            pass

    # ================================================================== dialogs and window events
    def show_shortcuts(self):
        rows = "".join(f"<tr><td><b>{keys}</b>&nbsp;&nbsp;</td><td>{self.t(text)}</td></tr>" for keys, text in SHORTCUTS)
        QMessageBox.information(self, self.t("Keyboard shortcuts"), f"<table>{rows}</table>")

    def show_about(self):
        """Version, licences and where this user's log files are (``%LOCALAPPDATA%`` of whoever runs it)."""
        folder = log_directory()
        text = (f"<b>{APP_NAME}</b> {self.t('Version')} {APP_VERSION}<br>{self.t('Image processing workspace')}<br><br>"
                f"{self.t('Built with PySide6 / Qt (LGPL-3.0), OpenCV (Apache-2.0) and NumPy (BSD-3-Clause).')}<br><br>"
                f"{self.t('Log files (on this computer, for the signed-in user)')}:<br>{folder}")
        box = QMessageBox(self)
        box.setWindowTitle(APP_NAME)
        box.setIconPixmap(self.windowIcon().pixmap(48, 48))
        box.setText(text)
        open_logs = box.addButton(self.t("Open log folder"), QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is open_logs:
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def dragEnterEvent(self, event):
        data = event.mimeData()
        if data.hasUrls() and data.urls() and data.urls()[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        data = event.mimeData()
        if data.hasUrls() and data.urls() and data.urls()[0].isLocalFile():
            event.acceptProposedAction()
            self.open_path(data.urls()[0].toLocalFile())

    def closeEvent(self, event):
        if not self._confirm_discard():
            event.ignore()
            return
        if self.active is not None:
            self.active.deactivate()            # stops timers and background requests
            self.active.active = False
            self.active = None
        self.workspaces["batch"].wait()
        self.state.jobs.wait()
        event.accept()


def status_values(window: MainWindow) -> dict[str, Any]:
    """The values of the last status message (used by tests)."""
    return window.status_message[2]
