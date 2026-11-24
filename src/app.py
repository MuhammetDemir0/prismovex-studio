"""Desktop interface for Prismovex Studio."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QKeySequence, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMainWindow, QMenu, QMessageBox, QPushButton, QScrollArea, QSplitter, QStackedWidget, QTabWidget, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from batch import InspectJob, MeasureJob
from batch_dialog import BatchDialog
from catalog import BY_KEY, GROUPS, OPERATIONS
from diagnostics import LOGGER, install_exception_hooks, log_directory, setup_logging
from document import ImageDocument, recipe_from_json, recipe_to_json, run_recipe
from engine import channel_histograms, histogram, is_point_operation, load_image, run_operation, save_image, transfer_curve
from i18n import translate
from presets import SOLUTIONS
from ui_components import (
    LIGHT_STYLE, STYLE, CurveView, HistogramView, ImageView, ParameterPanel, SplitView,
)
from version import APP_NAME, APP_VERSION
from workbench import InspectPanel, MeasurePanel, QualityPanel, WelcomePage
from workflows import WorkflowMixin

ASSET_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
VIEW_MODES = (("compare", "Compare", "Ctrl+1"), ("split", "Split", "Ctrl+2"),
              ("original", "Original only", "Ctrl+3"), ("result", "Result only", "Ctrl+4"))
SAVE_FILTERS = (("PNG (*.png)", ".png"), ("JPEG (*.jpg)", ".jpg"), ("TIFF (*.tif)", ".tif"),
                ("WebP (*.webp)", ".webp"), ("BMP (*.bmp)", ".bmp"))


def preview_job(image, key, params, original, roi=None):
    """Run in a worker thread: the operation and, for point operations, its curve."""
    result = run_operation(image, key, params, original=original, roi=roi)
    return result, transfer_curve(image, key, params) if is_point_operation(key) else None


class TaskSignals(QObject):
    finished = Signal(object, object, str)      # tag, result, error


class Task(QRunnable):
    """Run a function in a worker thread and report back on the UI thread."""

    def __init__(self, tag, function: Callable[[], Any]):
        super().__init__()
        self.tag = tag
        self.function = function
        self.signals = TaskSignals()

    def run(self):
        try:
            result = self.function()
        except Exception as exc:
            LOGGER.warning("Background task %s failed: %s", self.tag, exc)
            self.signals.finished.emit(self.tag, None, str(exc) or type(exc).__name__)
            return
        self.signals.finished.emit(self.tag, result, "")


class MainWindow(WorkflowMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        self.language = "en"
        self.theme = "dark"
        self.status_template = "Open an image to begin. Select a tool to preview it; Apply commits the result."
        self.status_values: dict[str, Any] = {}
        self.status_info: dict[str, Any] = {}
        self.document = ImageDocument()
        self.processor = preview_job
        self.current_key: str | None = None
        # Preview state: every parameter change gets a new serial; only the
        # newest finished job may be shown or committed.
        self.preview: np.ndarray | None = None
        self.preview_info: dict[str, Any] = {}
        self.preview_params: dict[str, Any] = {}
        self.preview_for: int | None = None          # serial of the visible preview
        self.preview_serial = 0
        self.preview_done_serial = 0
        self.preview_worker_serial: int | None = None
        self._apply_serial: int | None = None
        self.last_info: dict[str, Any] = {}
        self.active_panel = "Result"
        self.view_mode = "compare"
        self.histogram_visible = True
        self._hist_cache: dict[int, tuple[np.ndarray, Any]] = {}
        self._syncing_views = False
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.export_pool = QThreadPool(self)
        self.export_pool.setMaxThreadCount(1)
        self._exporting = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.run_preview)
        self.setAcceptDrops(True)
        self._init_workflows()
        self._size_window()
        self._make_ui()
        self._make_shortcuts()
        self.select_operation(None)
        self.apply_preferences()

    # ------------------------------------------------------------------ helpers
    def t(self, value: str) -> str:
        return translate(value, self.language)

    def set_status(self, template: str, info: dict[str, Any] | None = None, **values):
        """Show a translatable status; values named operation/error are translated too."""
        self.status_template, self.status_values, self.status_info = template, values, info or {}
        translated = {key: self.t(value) if isinstance(value, str) and key in ("operation", "error") else value
                      for key, value in values.items()}
        extra = self.info_text(self.status_info)
        self.status.setText(self.t(template).format(**translated) + (f" · {extra}" if extra else ""))

    @property
    def current(self) -> np.ndarray | None:
        return self.document.current

    @property
    def shown(self) -> np.ndarray | None:
        return self.preview if self.preview is not None else self.current

    @property
    def preview_fresh(self) -> bool:
        return self.preview is not None and self.preview_for == self.preview_serial

    @property
    def preview_pending(self) -> bool:
        return self.current is not None and self.current_key is not None and self.preview_done_serial != self.preview_serial

    def info_text(self, info: dict[str, Any]) -> str:
        if not info or "message" not in info:
            return ""
        return self.t(info["message"]).format(**{k: v for k, v in info.items() if k != "message"})

    def _size_window(self):
        available = QApplication.primaryScreen().availableGeometry()
        self.setMinimumSize(min(1000, max(780, available.width() - 40)), min(640, max(560, available.height() - 40)))
        self.resize(min(1440, int(available.width() * 0.92)), min(860, int(available.height() * 0.9)))
        self.move(available.x() + (available.width() - self.width()) // 2, available.y() + (available.height() - self.height()) // 2)

    def _button(self, label, callback, primary=False, name=None):
        button = QPushButton(label)
        if primary:
            button.setObjectName("primary")
        elif name:
            button.setObjectName(name)
        button.clicked.connect(callback)
        return button

    def make_task(self, tag, function: Callable[[], Any]) -> Task:
        return Task(tag, function)

    # ------------------------------------------------------------------ layout
    def _make_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 10, 16, 8)
        outer.setSpacing(8)
        outer.addLayout(self._make_header())
        main = QSplitter(Qt.Horizontal)
        main.setChildrenCollapsible(False)
        outer.addWidget(main, 1)
        main.addWidget(self._make_sidebar())
        main.addWidget(self._make_workspace())
        main.setStretchFactor(1, 1)
        main.setSizes([310, 1100])

    def _make_header(self):
        header = QHBoxLayout()
        brand_icon = QLabel()
        brand_icon.setFixedSize(40, 40)
        icon_path = ASSET_ROOT / "assets" / "lab.png"
        if icon_path.is_file():
            brand_icon.setPixmap(QPixmap(str(icon_path)).scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        header.addWidget(brand_icon)
        header.addSpacing(6)
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        self.eyebrow = QLabel()
        self.eyebrow.setObjectName("eyebrow")
        self.title_label = QLabel(APP_NAME)
        self.title_label.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title_box.addWidget(self.eyebrow)
        title_box.addWidget(self.title_label)
        header.addLayout(title_box)
        header.addStretch()
        self.language_label = QLabel()
        self.language_label.setObjectName("muted")
        self.language_combo = QComboBox()
        self.language_combo.addItem("English", "en")
        self.language_combo.addItem("Türkçe", "tr")
        self.language_combo.currentIndexChanged.connect(self.change_language)
        self.theme_label = QLabel()
        self.theme_label.setObjectName("muted")
        self.theme_combo = QComboBox()
        self.theme_combo.addItem("Dark", "dark")
        self.theme_combo.addItem("Light", "light")
        self.theme_combo.currentIndexChanged.connect(self.change_theme)
        for widget in (self.language_label, self.language_combo, self.theme_label, self.theme_combo):
            header.addWidget(widget)
        header.addSpacing(14)
        self.header_buttons: dict[str, QPushButton] = {}
        for label, callback in (("Open image", self.open_image), ("Batch…", self.open_batch),
                                ("Close image", self.close_image), ("Save result", self.save_result)):
            button = self._button(label, callback, label == "Save result")
            self.header_buttons[label] = button
            header.addWidget(button)
        return header

    def _make_sidebar(self):
        left = QFrame()
        left.setObjectName("card")
        left.setProperty("section", "tools")
        left.setMinimumWidth(275)
        left.setMaximumWidth(380)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)
        self.sidebar_splitter = splitter

        # Tools -----------------------------------------------------------
        tools = QWidget()
        tools_layout = QVBoxLayout(tools)
        tools_layout.setContentsMargins(0, 0, 0, 4)
        tools_layout.setSpacing(6)
        actions = QHBoxLayout()
        for label, callback in (("Fit both", self.fit_both), ("Reset", self.reset)):
            button = self._button(label, callback)
            self.header_buttons[label] = button
            actions.addWidget(button)
        tools_layout.addLayout(actions)
        tools_head = QHBoxLayout()
        self.tools_label = QLabel()
        self.tools_label.setObjectName("eyebrow")
        tools_head.addWidget(self.tools_label)
        tools_head.addStretch()
        self.tool_count = QLabel()
        self.tool_count.setObjectName("muted")
        tools_head.addWidget(self.tool_count)
        tools_layout.addLayout(tools_head)
        self.tool_search = QLineEdit()
        self.tool_search.setClearButtonEnabled(True)
        self.tool_search.textChanged.connect(self.filter_tools)
        tools_layout.addWidget(self.tool_search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        # The style sheet paints the selected row; keep the indentation strip unpainted.
        palette = self.tree.palette()
        palette.setColor(QPalette.Highlight, Qt.transparent)
        self.tree.setPalette(palette)
        self.group_items: dict[str, QTreeWidgetItem] = {}
        self.operation_items: dict[str, QTreeWidgetItem] = {}
        for group in GROUPS:
            parent = QTreeWidgetItem([group])
            parent.setFlags(parent.flags() & ~Qt.ItemIsSelectable)
            self.tree.addTopLevelItem(parent)
            self.group_items[group] = parent
        for op in OPERATIONS:
            item = QTreeWidgetItem([op.label])
            item.setData(0, Qt.UserRole, op.key)
            self.group_items[op.group].addChild(item)
            self.operation_items[op.key] = item
        self.tree.collapseAll()
        self.tree.currentItemChanged.connect(self._tree_changed)
        self.tree.itemClicked.connect(self._tree_clicked)
        tools_layout.addWidget(self.tree, 1)
        splitter.addWidget(tools)

        # Parameters --------------------------------------------------------
        params = QWidget()
        params_layout = QVBoxLayout(params)
        params_layout.setContentsMargins(0, 6, 0, 4)
        params_layout.setSpacing(5)
        params_head = QHBoxLayout()
        self.parameters_label = QLabel()
        self.parameters_label.setObjectName("section")
        params_head.addWidget(self.parameters_label)
        params_head.addStretch()
        self.tool_name = QLabel()
        self.tool_name.setObjectName("eyebrow")
        params_head.addWidget(self.tool_name)
        params_layout.addLayout(params_head)
        self.explanation = QLabel()
        self.explanation.setWordWrap(True)
        self.explanation.setObjectName("muted")
        params_layout.addWidget(self.explanation)
        self.param_panel = ParameterPanel()
        self.param_panel.changed.connect(self.queue_preview)
        self.param_scroll = QScrollArea()
        self.param_scroll.setWidgetResizable(True)
        self.param_scroll.setWidget(self.param_panel)
        self.param_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        params_layout.addWidget(self.param_scroll, 1)
        params_layout.addStretch()               # takes the space when a tool has no parameters
        self.info_label = QLabel()
        self.info_label.setObjectName("info")
        self.info_label.setWordWrap(True)
        params_layout.addWidget(self.info_label)
        self.apply_button = self._button("Apply to result", self.apply_current, True)
        params_layout.addWidget(self.apply_button)
        splitter.addWidget(params)

        # History -----------------------------------------------------------
        history = QWidget()
        history_layout = QVBoxLayout(history)
        history_layout.setContentsMargins(0, 6, 0, 0)
        history_layout.setSpacing(5)
        history_head = QHBoxLayout()
        self.history_label = QLabel()
        self.history_label.setObjectName("section")
        history_head.addWidget(self.history_label)
        history_head.addStretch()
        self.history_counter = QLabel()
        self.history_counter.setObjectName("muted")
        history_head.addWidget(self.history_counter)
        self.recipe_button = QPushButton()
        self.recipe_button.setObjectName("quiet")
        self.recipe_menu = QMenu(self)
        self.save_recipe_action = self.recipe_menu.addAction("Save recipe…", self.save_recipe)
        self.load_recipe_action = self.recipe_menu.addAction("Apply recipe…", self.load_recipe)
        self.recipe_menu.addSeparator()
        self.solutions_menu = self.recipe_menu.addMenu("Built-in solutions")
        self.solution_actions = {}
        for solution in SOLUTIONS:
            if solution.steps or solution.analysis or solution.inspection:
                self.solution_actions[solution.key] = self.solutions_menu.addAction(
                    solution.title, lambda key=solution.key: self.apply_solution(key))
        self.recipe_button.setMenu(self.recipe_menu)
        history_head.addWidget(self.recipe_button)
        history_layout.addLayout(history_head)
        history_actions = QHBoxLayout()
        self.undo_button = self._button("← Undo", self.undo)
        self.redo_button = self._button("Redo →", self.redo)
        history_actions.addWidget(self.undo_button)
        history_actions.addWidget(self.redo_button)
        history_layout.addLayout(history_actions)
        self.history_empty = QLabel()
        self.history_empty.setObjectName("muted")
        self.history_empty.setWordWrap(True)
        history_layout.addWidget(self.history_empty)
        self.history_list = QListWidget()
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history_list.setTextElideMode(Qt.ElideRight)
        self.history_list.itemClicked.connect(lambda item: self.jump_history(self.history_list.row(item)))
        self.history_list.currentRowChanged.connect(self.jump_history)
        history_layout.addWidget(self.history_list, 1)
        splitter.addWidget(history)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([320, 310, 180])
        return left

    def _panel_card(self, name: str, view):
        card = QFrame()
        card.setObjectName("panelCard")
        card.setProperty("panel", "Result" if name == "Split" else name)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(9, 7, 9, 9)
        top = QHBoxLayout()
        heading = QLabel()
        heading.setObjectName("eyebrow")
        heading.setProperty("panel", "Result" if name == "Split" else name)
        top.addWidget(heading)
        badge = QLabel()
        badge.setObjectName("badge")
        badge.setVisible(False)
        top.addWidget(badge)
        top.addStretch()
        detail = QLabel()
        detail.setObjectName("muted")
        top.addWidget(detail)
        if name != "Split":
            focus = self._button("Focus", lambda _checked=False, panel=name: self.toggle_focus(panel), name="quiet")
            self.focus_buttons[name] = focus
            top.addWidget(focus)
        layout.addLayout(top)
        layout.addWidget(view, 1)
        self.panel_headings[name] = heading
        self.panel_badges[name] = badge
        self.details[name] = detail
        self.panel_cards[name] = card
        return card

    def _make_workspace(self):
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(7)
        view_bar = QHBoxLayout()
        self.view_label = QLabel()
        self.view_label.setObjectName("eyebrow")
        view_bar.addWidget(self.view_label)
        self.view_buttons: dict[str, QPushButton] = {}
        for mode, _label, _shortcut in VIEW_MODES:
            button = self._button("", lambda _checked=False, choice=mode: self.set_view_mode(choice), name="viewMode")
            button.setCheckable(True)
            self.view_buttons[mode] = button
            view_bar.addWidget(button)
        view_bar.addSpacing(14)
        self.roi_button = QPushButton()
        self.roi_button.setObjectName("viewMode")
        self.roi_button.setCheckable(True)
        self.roi_button.toggled.connect(self.toggle_roi_mode)
        self.clear_roi_button = self._button("×", self.clear_roi, name="quiet")
        self.clear_roi_button.setFixedWidth(30)
        view_bar.addWidget(self.roi_button)
        view_bar.addWidget(self.clear_roi_button)
        view_bar.addStretch()
        self.zoom_out_button = self._button("−", lambda: self.zoom_both(1 / 1.25), name="quiet")
        self.zoom_label = QLabel("—")
        self.zoom_label.setObjectName("muted")
        self.zoom_label.setMinimumWidth(48)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_in_button = self._button("+", lambda: self.zoom_both(1.25), name="quiet")
        self.actual_size_button = self._button("1:1", self.actual_size, name="quiet")
        for widget in (self.zoom_out_button, self.zoom_label, self.zoom_in_button, self.actual_size_button):
            view_bar.addWidget(widget)
        self.zoom_out_button.setFixedWidth(34)
        self.zoom_in_button.setFixedWidth(34)
        layout.addLayout(view_bar)

        self.views: dict[str, ImageView] = {}
        self.details: dict[str, QLabel] = {}
        self.panel_headings: dict[str, QLabel] = {}
        self.panel_badges: dict[str, QLabel] = {}
        self.panel_cards: dict[str, QFrame] = {}
        self.focus_buttons: dict[str, QPushButton] = {}
        self.panel_splitter = QSplitter(Qt.Horizontal)
        for name in ("Original", "Result"):
            view = ImageView(name)
            self.views[name] = view
            self.panel_splitter.addWidget(self._panel_card(name, view))
        self.split_view = SplitView()
        self.split_card = self._panel_card("Split", self.split_view)
        self.panel_splitter.addWidget(self.split_card)
        self.split_card.setVisible(False)
        for view in (*self.views.values(), self.split_view):
            view.selected.connect(self.set_active)
            view.zoom_requested.connect(self.zoom_both)
            view.pixel_hovered.connect(self.show_pixel)
            view.image_dropped.connect(self.open_path)
            view.point_clicked.connect(self.pick_point)
            view.zoom_changed.connect(self._zoom_changed)
        for view in self.views.values():
            view.viewport_moved.connect(self._sync_pan)
            view.roi_drawn.connect(self.on_roi_drawn)
            view.line_drawn.connect(self.on_line_drawn)
        self.welcome = WelcomePage()
        self.welcome.solution_chosen.connect(self.start_solution)
        self.welcome.open_requested.connect(self.open_image)
        self.stage = QStackedWidget()
        self.stage.addWidget(self.welcome)
        self.stage.addWidget(self.panel_splitter)
        self.workspace_splitter = QSplitter(Qt.Vertical)
        self.workspace_splitter.setChildrenCollapsible(False)
        self.workspace_splitter.addWidget(self.stage)
        layout.addWidget(self.workspace_splitter, 1)

        hist_card = QFrame()
        hist_card.setObjectName("card")
        hist_card.setProperty("section", "histogram")
        hist_layout = QVBoxLayout(hist_card)
        hist_layout.setContentsMargins(10, 6, 10, 6)
        dock_head = QHBoxLayout()
        self.hist_label = QLabel()
        self.hist_label.setObjectName("eyebrow")
        dock_head.addWidget(self.hist_label)
        dock_head.addStretch()
        hist_layout.addLayout(dock_head)
        histogram_tab = QWidget()
        histogram_layout = QVBoxLayout(histogram_tab)
        histogram_layout.setContentsMargins(0, 4, 0, 0)
        hist_head = QHBoxLayout()
        hist_head.addStretch()
        self.hist_mode = QComboBox()
        self.hist_mode.addItem("Luminance", "Luminance")
        self.hist_mode.addItem("RGB channels", "RGB")
        self.hist_mode.currentIndexChanged.connect(lambda _index: self.refresh_histogram())
        self.hist_log = QCheckBox()
        self.hist_log.setObjectName("muted")
        self.hist_log.toggled.connect(lambda checked: self.histogram_view.set_log_scale(checked))
        self.hist_toggle = self._button("Hide", self.toggle_histogram, name="quiet")
        dock_head.addWidget(self.hist_toggle)
        for widget in (self.hist_mode, self.hist_log):
            hist_head.addWidget(widget)
        histogram_layout.addLayout(hist_head)
        body = QHBoxLayout()
        self.histogram_view = HistogramView()
        self.curve_view = CurveView()
        body.addWidget(self.histogram_view, 1)
        body.addWidget(self.curve_view)
        histogram_layout.addLayout(body, 1)
        self.measure_panel = MeasurePanel()
        self.inspect_panel = InspectPanel()
        self.quality_panel = QualityPanel()
        self.measure_panel.measure_requested.connect(self.run_measure)
        self.measure_panel.export_requested.connect(self.export_measurement)
        self.measure_panel.draw_scale_requested.connect(self.start_scale_line)
        self.measure_panel.object_selected.connect(self.highlight_object)
        self.inspect_panel.load_reference.connect(self.load_reference)
        self.inspect_panel.use_original.connect(self.use_original_reference)
        self.inspect_panel.inspect_requested.connect(self.run_inspection)
        self.inspect_panel.difference_toggled.connect(self.toggle_difference)
        self.inspect_panel.defect_selected.connect(self.highlight_defect)
        self.bottom_tabs = QTabWidget()
        self.tab_widgets = {"histogram": histogram_tab, "measure": self.measure_panel,
                            "inspect": self.inspect_panel, "quality": self.quality_panel}
        for widget in self.tab_widgets.values():
            self.bottom_tabs.addTab(widget, "")
        self.bottom_tabs.currentChanged.connect(lambda _index: self.update_quality())
        self.hist_body = self.bottom_tabs
        hist_layout.addWidget(self.bottom_tabs, 1)
        hist_card.setMinimumHeight(190)
        self.workspace_splitter.addWidget(hist_card)
        self.workspace_splitter.setStretchFactor(0, 1)
        self.workspace_splitter.setSizes([520, 300])
        self.status = QLabel()
        self.status.setObjectName("muted")
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        return workspace

    # ------------------------------------------------------------------ shortcuts
    def _make_shortcuts(self):
        bindings = (
            (("Ctrl+O",), self.open_image), (("Ctrl+W",), self.close_image), (("Ctrl+S",), self.save_result),
            (("Ctrl+Z",), self.undo), (("Ctrl+Y", "Ctrl+Shift+Z"), self.redo), (("Ctrl+Return", "Ctrl+Enter"), self.apply_current),
            (("Ctrl+0",), self.fit_both), (("Ctrl+=", "Ctrl++"), lambda: self.zoom_both(1.25)), (("Ctrl+-",), lambda: self.zoom_both(1 / 1.25)),
            (("Ctrl+F",), self.focus_search), (("Ctrl+B",), self.open_batch), (("Escape",), self.escape), (("F1",), self.show_about),
        ) + tuple(((shortcut,), lambda mode=mode: self.set_view_mode(mode)) for mode, _label, shortcut in VIEW_MODES)
        for keys, callback in bindings:
            action = QAction(self)
            action.setShortcuts([QKeySequence(key) for key in keys])
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(callback)
            self.addAction(action)

    def escape(self):
        """Esc leaves a drawing mode first, then discards a preview."""
        if any(view.tool_mode != "pan" for view in self.views.values()):
            self.roi_button.setChecked(False)
            for view in self.views.values():
                view.set_tool_mode("pan")
            self.set_status("Drawing cancelled.")
            return
        self.cancel_preview()

    def focus_search(self):
        self.tool_search.setFocus()
        self.tool_search.selectAll()

    # ------------------------------------------------------------------ preferences
    def change_language(self, _index):
        self.language = self.language_combo.currentData()
        self.apply_preferences()

    def change_theme(self, _index):
        self.theme = self.theme_combo.currentData()
        self.apply_preferences()

    def apply_preferences(self):
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(LIGHT_STYLE if self.theme == "light" else STYLE)
        self._sync_native_titlebar()
        t = self.t
        self.eyebrow.setText(t("CREATE · ANALYZE · TRANSFORM"))
        self.title_label.setText(APP_NAME)
        self.language_label.setText(t("Language"))
        self.theme_label.setText(t("Appearance"))
        self.theme_combo.blockSignals(True)
        self.theme_combo.setItemText(0, t("Dark"))
        self.theme_combo.setItemText(1, t("Light"))
        self.theme_combo.blockSignals(False)
        for label, button in self.header_buttons.items():
            button.setText(t(label))
        tips = {
            "Open image": t("Open a PNG, JPEG, BMP, TIFF or WebP image") + " (Ctrl+O)",
            "Batch…": t("Apply the current recipe to every image in a folder") + " (Ctrl+B)",
            "Close image": t("Remove the loaded image and all edits without deleting the file") + " (Ctrl+W)",
            "Save result": t("Save the full-resolution result") + " (Ctrl+S)",
            "Fit both": t("Fit both images inside their panels.") + " (Ctrl+0)",
            "Reset": t("Return to the original image and clear history."),
        }
        for label, tip in tips.items():
            self.header_buttons[label].setToolTip(tip)
        self.tools_label.setText(t("TOOLS"))
        self.tool_count.setText(t("{count} tools").format(count=len(OPERATIONS)))
        self.tool_search.setPlaceholderText(t("Search tools…") + "  (Ctrl+F)")
        for group, item in self.group_items.items():
            item.setText(0, t(group).upper())
        for op in OPERATIONS:
            self.operation_items[op.key].setText(0, t(op.label))
            self.operation_items[op.key].setToolTip(0, t(op.explanation))
        self.parameters_label.setText(t("PARAMETERS"))
        self.param_panel.set_language(self.language)
        self.apply_button.setText(t("Apply to result"))
        self.apply_button.setToolTip(t("Add the previewed step to the history") + " (Ctrl+Enter)")
        self.history_label.setText(t("HISTORY"))
        self.recipe_button.setText(t("Recipe"))
        self.save_recipe_action.setText(t("Save recipe…"))
        self.load_recipe_action.setText(t("Apply recipe…"))
        self.redo_button.setText(t("Redo →"))
        self.redo_button.setToolTip("Ctrl+Y")
        self.history_empty.setText(t("Open an image to start a workflow"))
        self.view_label.setText(t("VIEW"))
        for mode, label, shortcut in VIEW_MODES:
            self.view_buttons[mode].setText(t(label))
            self.view_buttons[mode].setToolTip(shortcut)
        self.zoom_in_button.setToolTip(t("Zoom in") + " (Ctrl++)")
        self.zoom_out_button.setToolTip(t("Zoom out") + " (Ctrl+-)")
        self.actual_size_button.setToolTip(t("Actual pixels (100%)"))
        self.hist_label.setText(t("ANALYSIS"))
        for index, label in enumerate(("Histogram", "Measure", "Inspect", "Quality")):
            self.bottom_tabs.setTabText(index, t(label))
        self.roi_button.setText(t("ROI"))
        self.roi_button.setToolTip(t("Draw a region of interest: tools, measurements and inspection use only that area"))
        self.clear_roi_button.setToolTip(t("Clear the region of interest"))
        self.solutions_menu.setTitle(t("Built-in solutions"))
        for key, action in self.solution_actions.items():
            action.setText(t(next(item.title for item in SOLUTIONS if item.key == key)))
        for panel in (self.measure_panel, self.inspect_panel, self.quality_panel, self.welcome):
            panel.set_language(self.language)
        self.hist_mode.setItemText(0, t("Luminance"))
        self.hist_mode.setItemText(1, t("RGB channels"))
        self.hist_log.setText(t("Log scale"))
        self.hist_toggle.setText(t("Hide") if self.histogram_visible else t("Show"))
        self.panel_headings["Original"].setText(t("Original").upper())
        self.panel_headings["Result"].setText(t("Result").upper())
        self.panel_headings["Split"].setText(t("Before / after").upper())
        self.panel_badges["Result"].setText(t("Updating…"))
        self.panel_badges["Split"].setText(t("Updating…"))
        self.histogram_view.set_preferences(self.language, self.theme)
        self.curve_view.set_preferences(self.language, self.theme)
        for view in (*self.views.values(), self.split_view):
            view.set_theme(self.theme)
            view.set_language(self.language)
        self._update_view_controls()
        self._update_tool_text()
        self.filter_tools(self.tool_search.text())
        self.set_status(self.status_template, self.status_info, **self.status_values)
        self.refresh()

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
            dark = ctypes.c_int(self.theme == "dark")
            setter(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
            caption = QColor("#0D1420" if self.theme == "dark" else "#DFE2ED")
            title = QColor("#E6EFF9" if self.theme == "dark" else "#252B42")
            for attribute, color in ((35, caption), (36, title)):
                colorref = ctypes.c_uint32(color.red() | color.green() << 8 | color.blue() << 16)
                setter(hwnd, attribute, ctypes.byref(colorref), ctypes.sizeof(colorref))
        except (OSError, AttributeError, ValueError):
            pass

    # ------------------------------------------------------------------ tools
    def filter_tools(self, query: str):
        query = query.strip().casefold()
        for group, parent in self.group_items.items():
            visible = 0
            for op in OPERATIONS:
                if op.group != group:
                    continue
                haystack = " ".join((op.label, self.t(op.label), group, self.t(group), op.explanation, self.t(op.explanation))).casefold()
                match = not query or query in haystack
                self.operation_items[op.key].setHidden(not match)
                visible += int(match)
            parent.setHidden(visible == 0)
            parent.setExpanded(bool(query) and visible > 0)

    def _tree_changed(self, current, _previous):
        if current is not None and current.data(0, Qt.UserRole):
            self.select_operation(current.data(0, Qt.UserRole))

    def _tree_clicked(self, item, _column):
        if not item.data(0, Qt.UserRole):
            item.setExpanded(not item.isExpanded())

    def select_operation(self, key: str | None):
        if key == self.current_key and key is not None:
            return
        self.current_key = key
        self._point_index = 0
        op = BY_KEY[key] if key else None
        self.param_panel.build(op)
        self.param_scroll.setVisible(bool(op and op.parameters))
        self._update_tool_text()
        self.curve_view.set_curve(None)
        self.curve_view.setVisible(bool(key) and is_point_operation(key))
        if key is None:
            self._discard_preview()
            self.refresh()
        else:
            self.queue_preview()

    def _update_tool_text(self):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        self.tool_name.setText(self.t(op.label) if op else "")
        if op is None:
            self.explanation.setText(self.t("Select a tool from the list to preview it with live parameters."))
        else:
            text = self.t(op.explanation)
            if not op.parameters:
                text += " " + self.t("This tool has no parameters")
            self.explanation.setText(text)

    def parameters(self) -> dict[str, Any]:
        return self.param_panel.values()

    # ------------------------------------------------------------------ preview
    def queue_preview(self, *_args):
        self.preview_serial += 1
        self._apply_serial = None
        if self.current is None or self.current_key is None:
            self.preview_done_serial = self.preview_serial
            return
        self.set_status("Rendering preview…")
        self.refresh_controls()
        self.preview_timer.start(140)

    def run_preview(self):
        if self.current is None or self.current_key is None or self.preview_worker_serial is not None:
            return
        serial, key, params = self.preview_serial, self.current_key, self.parameters()
        image, original = self.current, self.document.original
        roi = self.roi if self.roi_shape == image.shape[:2] else None
        task = Task(("preview", serial, key, params), lambda: self.processor(image, key, params, original, roi))
        task.signals.finished.connect(self.preview_done)
        self.preview_worker_serial = serial
        self.pool.start(task)

    def preview_done(self, tag, payload, error):
        _kind, serial, key, params = tag
        self.preview_worker_serial = None
        if serial != self.preview_serial:
            if self.preview_pending:
                self.preview_timer.start(0)      # only the newest request runs next
            return
        self.preview_done_serial = serial
        applying = self._apply_serial == serial
        self._apply_serial = None
        if error:
            self.preview, self.preview_for, self.preview_info = None, None, {}
            self.curve_view.set_curve(None)
            self.refresh()
            if applying:
                QMessageBox.warning(self, self.t("Operation failed"), self.t(error))
            self.set_status("Preview: {error}", error=error)
            return
        result, curve = payload
        self.curve_view.set_curve(curve)
        if applying:
            self._commit_operation(key, params, result.image, result.info)
            return
        self.preview, self.preview_for = result.image, serial
        self.preview_info, self.preview_params = result.info, params
        self.refresh()
        self.set_status("Preview only · Apply to add this step to the result history.", result.info)

    def _discard_preview(self):
        self.preview_serial += 1
        self.preview_done_serial = self.preview_serial
        self._apply_serial = None
        self.preview_timer.stop()
        self.preview, self.preview_for, self.preview_info = None, None, {}

    def cancel_preview(self):
        if self.preview is not None or self.preview_pending:
            self._discard_preview()
            self.refresh()
            self.set_status("Preview discarded; result restored to the current history step.")

    def apply_current(self):
        if self.current is None or self.current_key is None or self._apply_serial is not None:
            return
        if self.preview_fresh:
            self._commit_operation(self.current_key, self.preview_params, self.preview, self.preview_info)
            return
        if not self.preview_pending:
            self.queue_preview()
        self._apply_serial = self.preview_serial
        self.preview_timer.stop()
        self.run_preview()
        self.refresh_controls()
        self.set_status("Applying operation…")

    def _commit_operation(self, key, params, image, info):
        before = self.current
        region = self.current_region(before.shape) if image.shape[:2] == before.shape[:2] else None
        self.document.commit(key, params, image, info, region)
        self.last_info = info
        self._discard_preview()
        self.refresh()
        self.set_status("Applied {operation}", info, operation=BY_KEY[key].label)

    # ------------------------------------------------------------------ history
    def _format_value(self, parameter, value) -> str:
        if parameter.kind == "bool":
            return self.t("Yes") if value else self.t("No")
        if parameter.kind == "choice":
            return self.t(value)
        if isinstance(value, float):
            return f"{value:.2f}".rstrip("0").rstrip(".")
        return str(value)

    def _step_title(self, key: str | None) -> str:
        return self.t("Original") if key is None else self.t(BY_KEY[key].label)

    def _step_label(self, key: str | None, params: dict, full: bool) -> str:
        title = self._step_title(key)
        if key is None or not params:
            return title
        op = BY_KEY[key]
        active = [p for p in op.parameters if p.is_enabled(params)]
        if full:
            details = ", ".join(f"{self.t(p.label)} = {self._format_value(p, params[p.name])}" for p in active)
        else:
            details = ", ".join(self._format_value(p, params[p.name]) for p in active)
        return f"{title} · {details}"

    def undo(self):
        if self.preview is not None or self.preview_pending:
            self.cancel_preview()
            return
        if self.document.undo():
            self._discard_preview()
            self.refresh()

    def redo(self):
        if self.document.redo():
            self._discard_preview()
            self.refresh()

    def jump_history(self, row):
        if 0 <= row < len(self.document.history) and (row != self.document.cursor or self.preview is not None or self.preview_pending):
            self.document.jump(row)
            self._discard_preview()
            self.refresh()

    def reset(self):
        if self.document.original is None:
            return
        self._discard_preview()
        self.document.reset()
        self.refresh()
        self.set_status("Reset to original image.")

    # ------------------------------------------------------------------ files
    def _confirm_discard(self) -> bool:
        """Ask before unsaved edits are lost. Returns True to continue."""
        if not self.document.is_modified:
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

    def open_image(self):
        start = str(self.document.path.parent if self.document.path else Path.home())
        path, _ = QFileDialog.getOpenFileName(self, self.t("Open image"), start,
                                              self.t("Images") + " (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;" + self.t("All files") + " (*)")
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        if not self._confirm_discard():
            return
        try:
            image = load_image(path)
        except Exception as exc:
            LOGGER.info("Open failed for %s: %s", path, exc)
            QMessageBox.critical(self, self.t("Open failed"), self.t(str(exc)))
            return
        self._discard_preview()
        self.document.open(image, path)
        self._reset_workflows()
        self.last_info = {}
        for view in (*self.views.values(), self.split_view):
            view.fit_mode = True
        self.refresh()
        self.fit_both()
        self.set_status("Loaded {name} · {w} × {h}", name=self.document.path.name, w=image.shape[1], h=image.shape[0])
        if self.current_key:
            self.queue_preview()

    def close_image(self):
        """Discard the workspace and return to the empty start screen."""
        if self.document.original is None or not self._confirm_discard():
            return
        self._discard_preview()
        self.document.close()
        self._reset_workflows()
        self.active_panel = "Result"
        self.tool_search.clear()
        self.tree.setCurrentItem(None)
        self.tree.clearSelection()
        self.tree.collapseAll()
        self.select_operation(None)
        self.set_view_mode("compare")
        self.histogram_visible = True
        self.hist_body.setVisible(True)
        self.hist_toggle.setText(self.t("Hide"))
        self._hist_cache.clear()
        self.refresh()
        self.set_status("Image closed. Open or drop another image to begin.")

    def _ask_save_path(self) -> str | None:
        folder = self.document.path.parent if self.document.path else Path.home()
        suggested = (self.document.path.stem if self.document.path else "image") + "_result.png"
        filters = ";;".join(label for label, _ in SAVE_FILTERS)
        path, chosen = QFileDialog.getSaveFileName(self, self.t("Save processed image"), str(folder / suggested), filters)
        if not path:
            return None
        if not Path(path).suffix:
            path += dict(SAVE_FILTERS).get(chosen, ".png")
        return path

    def _save_now(self) -> bool:
        """Synchronous save of the committed result (used by the unsaved-changes prompt)."""
        path = self._ask_save_path()
        if not path:
            return False
        try:
            save_image(path, self.current)
        except Exception as exc:
            QMessageBox.critical(self, self.t("Save failed"), self.t(str(exc)))
            return False
        self.document.mark_saved()
        self.refresh_controls()
        return True

    def save_result(self):
        if self.current is None or self._exporting:
            return
        if self.preview is not None or self.preview_pending:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle(self.t("Save result"))
            box.setText(self.t("A preview is visible but has not been applied."))
            apply = box.addButton(self.t("Apply and save"), QMessageBox.AcceptRole) if self.preview_fresh else None
            applied = box.addButton(self.t("Save last applied result"), QMessageBox.AcceptRole)
            box.addButton(self.t("Cancel"), QMessageBox.RejectRole)
            box.setDefaultButton(apply or applied)
            box.exec()
            clicked = box.clickedButton()
            if apply is not None and clicked is apply:
                self.apply_current()
            elif clicked is applied:
                self.cancel_preview()
            else:
                return
        path = self._ask_save_path()
        if not path:
            return
        image = self.current
        self._exporting = True
        self.refresh_controls()
        task = Task(("export", path, image), lambda: save_image(path, image))
        task.signals.finished.connect(self.export_done)
        self.export_pool.start(task)
        self.set_status("Saving result…")

    def export_done(self, tag, _result, error):
        _kind, path, image = tag
        self._exporting = False
        if error:
            self.refresh_controls()
            QMessageBox.critical(self, self.t("Save failed"), self.t(error))
            return
        if self.document.history and image is self.current:
            self.document.mark_saved()
        self.refresh_controls()
        self.set_status("Saved full-resolution result · {path}", path=path)

    # ------------------------------------------------------------------ recipes and batch
    def save_recipe(self):
        steps = self.document.recipe() if self.document.history else []
        if not steps:
            QMessageBox.information(self, self.t("Recipe"), self.t("Apply at least one operation to create a recipe."))
            return
        folder = self.document.path.parent if self.document.path else Path.home()
        path, _ = QFileDialog.getSaveFileName(self, self.t("Save recipe…"), str(folder / "recipe.prismovex.json"), self.t("Recipe") + " (*.json)")
        if not path:
            return
        try:
            Path(path).write_text(recipe_to_json(steps), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, self.t("Save failed"), str(exc))
            return
        self.set_status("Recipe saved · {path}", path=path)

    def _read_recipe(self):
        folder = self.document.path.parent if self.document.path else Path.home()
        path, _ = QFileDialog.getOpenFileName(self, self.t("Apply recipe…"), str(folder), self.t("Recipe") + " (*.json)")
        if not path:
            return None
        try:
            return recipe_from_json(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            QMessageBox.critical(self, self.t("Recipe"), self.t(str(exc)))
            return None

    def load_recipe(self):
        if self.current is None:
            QMessageBox.information(self, self.t("Recipe"), self.t("Open an image first."))
            return
        steps = self._read_recipe()
        if not steps:
            return
        self._discard_preview()
        image = self.current
        task = Task(("recipe", len(steps)), lambda: run_recipe(image, steps))
        task.signals.finished.connect(self._recipe_done)
        self.pool.start(task)
        self.apply_button.setEnabled(False)
        self.set_status("Applying recipe…")

    def _recipe_done(self, tag, outputs, error):
        if error:
            self.refresh()
            QMessageBox.critical(self, self.t("Operation failed"), self.t(error))
            return
        if self.current is None:
            return
        for step, image, info in outputs:
            self.document.commit(step.key, step.params, image, info)
        self.refresh()
        self.set_status("Applied recipe with {count} steps", count=tag[1])

    def open_batch(self):
        steps = self.document.recipe() if self.document.history else []
        if not steps:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle(self.t("Batch process"))
            box.setText(self.t("There is no applied step to reuse."))
            box.setInformativeText(self.t("Load a recipe file, or continue to only measure or inspect the images."))
            load = box.addButton(self.t("Load recipe…"), QMessageBox.AcceptRole)
            proceed = box.addButton(self.t("Continue"), QMessageBox.AcceptRole)
            box.addButton(self.t("Cancel"), QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is load:
                steps = self._read_recipe()
                if not steps:
                    return
            elif box.clickedButton() is not proceed:
                return
        calibration = self.measure_panel.calibration()
        region = self.current_region(self.current.shape) if self.current is not None else None
        measure_job = MeasureJob(self.measure_panel.settings(), calibration, region)
        inspect_job = None
        if self.reference is not None:
            inspect_job = InspectJob(self.reference, self.inspect_panel.settings(), calibration,
                                     self.current_region(self.reference.shape), self.reference_name)
        folder = self.document.path.parent if self.document.path else Path.home()
        BatchDialog(self, steps, self.language, folder, measure_job, inspect_job).exec()

    # ------------------------------------------------------------------ views
    def set_view_mode(self, mode: str):
        if mode not in self.view_buttons:
            raise ValueError(mode)
        self.view_mode = mode
        self.panel_cards["Original"].setVisible(mode in ("compare", "original"))
        self.panel_cards["Result"].setVisible(mode in ("compare", "result"))
        self.split_card.setVisible(mode == "split")
        if mode == "compare":
            self.panel_splitter.setSizes([500, 500, 0])
        for key, button in self.view_buttons.items():
            button.setChecked(key == mode)
        self._update_view_controls()
        self.refresh_images()
        QTimer.singleShot(0, self._refit_visible)

    def _refit_visible(self):
        for view in self._visible_views():
            if view.fit_mode:
                view.fit_image()

    def _visible_views(self):
        views = [view for name, view in self.views.items() if self.panel_cards[name].isVisible()]
        return views + ([self.split_view] if self.split_card.isVisible() else [])

    def toggle_focus(self, name: str):
        self.set_view_mode("compare" if self.view_mode == name.lower() else name.lower())

    def _update_view_controls(self):
        for name, button in self.focus_buttons.items():
            button.setText(self.t("Compare") if self.view_mode == name.lower() else self.t("Focus"))

    def toggle_histogram(self):
        self.histogram_visible = not self.histogram_visible
        self.hist_body.setVisible(self.histogram_visible)
        self.hist_toggle.setText(self.t("Hide") if self.histogram_visible else self.t("Show"))

    def zoom_both(self, factor: float):
        for view in (*self.views.values(), self.split_view):
            view.set_zoom(factor)

    def actual_size(self):
        for view in (*self.views.values(), self.split_view):
            view.set_absolute_zoom(1.0)

    def fit_both(self):
        for view in (*self.views.values(), self.split_view):
            view.fit_image()

    def _zoom_changed(self, name: str, zoom: float):
        visible = self._visible_views()
        if visible and name == visible[-1].name:       # hidden panels never drive the label
            self.zoom_label.setText(f"{zoom * 100:.0f}%")

    def _sync_pan(self, name: str, fx: float, fy: float):
        """Keep Original and Result looking at the same part of the image."""
        if self._syncing_views:
            return
        self._syncing_views = True
        for other_name, view in self.views.items():
            if other_name != name:
                view.center_on_fraction(fx, fy)
        self._syncing_views = False

    def set_active(self, name: str):
        self.active_panel = "Original" if name == "Original" else "Result"
        self.refresh_histogram()

    def show_pixel(self, name: str, x: int, y: int):
        """Read the hovered pixel; when both panels have the same size, show both values."""
        images = {"Original": self.document.original, "Result": self.shown}
        hovered = images["Original" if name == "Original" else "Result"]
        if hovered is None or y >= hovered.shape[0] or x >= hovered.shape[1]:
            return
        parts = []
        for label, image in images.items():
            if image is not None and image.shape[:2] == hovered.shape[:2]:
                parts.append(f"{self.t(label)} {self._pixel_text(image[y, x], image)}")
        self.set_status("x={x}, y={y} · {value}", x=x, y=y, value="  |  ".join(parts))

    def _pixel_text(self, value, image) -> str:
        if image.ndim == 2:
            return f"{self.t('Gray')} {int(value)}"
        text = f"R {int(value[2])} G {int(value[1])} B {int(value[0])}"
        return text + (f" A {int(value[3])}" if image.shape[2] == 4 else "")

    # ------------------------------------------------------------------ refresh
    def _cached(self, kind: str, image: np.ndarray, function):
        key = (kind, id(image))
        hit = self._hist_cache.get(key)
        if hit is not None and hit[0] is image:
            return hit[1]
        if len(self._hist_cache) > 8:
            self._hist_cache.clear()
        value = function(image)
        self._hist_cache[key] = (image, value)
        return value

    def refresh(self):
        self.refresh_images()
        self.refresh_histogram()
        self.refresh_history()
        self.refresh_controls()
        self.sync_workflow_overlays()

    def refresh_images(self):
        shown = self.shown
        self.views["Original"].set_image(self.document.original)
        self.views["Result"].set_image(self.display_override if self.display_override is not None else shown)
        if self.view_mode == "split":
            self.split_view.set_images(self.document.original, shown)
        for name, image in (("Original", self.document.original), ("Result", shown), ("Split", shown)):
            if image is None:
                self.details[name].setText(self.t("No image"))
            else:
                kind = "Gray" if image.ndim == 2 else "BGRA" if image.shape[2] == 4 else "Color"
                self.details[name].setText(f"{image.shape[1]} × {image.shape[0]} · {self.t(kind)}")

    def refresh_histogram(self):
        original, shown = self.document.original, self.shown
        if original is None:
            self.histogram_view.set_series({}, "LUMINANCE · ORIGINAL vs RESULT")
            return
        if self.hist_mode.currentData() == "RGB":
            image = original if self.active_panel == "Original" or shown is None else shown
            series = self._cached("rgb", image, channel_histograms)
            ordered = {name: series[name] for name in ("R", "G", "B", "L") if name in series}
            title = "RGB CHANNELS · ORIGINAL" if image is original and self.active_panel == "Original" else "RGB CHANNELS · RESULT"
            self.histogram_view.set_series(ordered, title, None)
        else:
            series = {"Original": self._cached("lum", original, histogram)}
            if shown is not None:
                series["Result"] = self._cached("lum", shown, histogram)
            self.histogram_view.set_series(series, "LUMINANCE · ORIGINAL vs RESULT", self.active_panel)

    def refresh_history(self):
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for index, step in enumerate(self.document.history):
            self.history_list.addItem(f"{index:02d}  {self._step_label(step.key, step.params, False)}")
            tooltip = self._step_label(step.key, step.params, True)
            info = self.info_text(step.info)
            self.history_list.item(index).setToolTip(f"{index:02d}  {tooltip}" + (f"\n{info}" if info else ""))
        self.history_list.setCurrentRow(self.document.cursor if self.document.history else -1)
        self.history_list.blockSignals(False)
        has_history = bool(self.document.history)
        self.history_empty.setVisible(not has_history)
        self.history_list.setVisible(has_history)

    def refresh_controls(self):
        has_image = self.document.original is not None
        self.stage.setCurrentIndex(1 if has_image else 0)
        self.roi_button.setEnabled(has_image)
        self.clear_roi_button.setEnabled(self.roi is not None)
        self.solutions_menu.setEnabled(has_image)
        preview_active = self.preview is not None or self.preview_pending
        updating = self.preview_pending and has_image
        for name in ("Result", "Split"):
            self.panel_badges[name].setVisible(updating)
        if not self.document.history:
            self.history_counter.setText(self.t("No steps"))
        elif preview_active:
            self.history_counter.setText(self.t("Preview"))
        else:
            self.history_counter.setText(self.t("Step {step} of {total}").format(step=self.document.cursor, total=len(self.document.history) - 1))
        self.undo_button.setText(self.t("← Cancel preview") if preview_active else self.t("← Undo"))
        self.undo_button.setToolTip("Esc" if preview_active else "Ctrl+Z")
        self.undo_button.setEnabled(preview_active or self.document.cursor > 0)
        self.redo_button.setEnabled(self.document.cursor < len(self.document.history) - 1)
        self.apply_button.setEnabled(has_image and self.current_key is not None and self._apply_serial is None)
        self.header_buttons["Close image"].setEnabled(has_image)
        self.header_buttons["Save result"].setEnabled(has_image and not self._exporting)
        self.header_buttons["Reset"].setEnabled(has_image and len(self.document.history) > 1)
        self.header_buttons["Fit both"].setEnabled(has_image)
        self.save_recipe_action.setEnabled(bool(self.document.history) and self.document.cursor > 0)
        self.load_recipe_action.setEnabled(has_image)
        info = self.preview_info if self.preview is not None else (self.document.current_step.info if self.document.current_step else {})
        text = self.info_text(info)
        self.info_label.setText(text)
        self.info_label.setVisible(bool(text))
        self.curve_view.setVisible(has_image and self.current_key is not None and is_point_operation(self.current_key))
        title = APP_NAME
        if self.document.path:
            title = f"{self.document.path.name}{' •' if self.document.is_modified else ''} — {APP_NAME}"
        self.setWindowTitle(title)

    # ------------------------------------------------------------------ window events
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
        self.preview_timer.stop()
        self.export_pool.waitForDone()
        event.accept()

    def show_about(self):
        text = (f"<b>{APP_NAME}</b> {self.t('Version')} {APP_VERSION}<br>{self.t('Image processing workspace')}<br><br>"
                f"{self.t('Built with PySide6 / Qt (LGPL-3.0), OpenCV (Apache-2.0) and NumPy (BSD-3-Clause).')}<br>"
                f"{self.t('Log files')}: {log_directory()}")
        QMessageBox.about(self, APP_NAME, text)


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
