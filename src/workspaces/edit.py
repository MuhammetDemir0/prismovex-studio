"""Edit: pick a tool, tune it with a live preview, apply it to the history."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMenu, QMessageBox,
    QPushButton, QSplitter, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from catalog import BY_KEY, GROUPS, OPERATIONS
from document import recipe_from_json, recipe_to_json, run_recipe
from engine import channel_histograms, histogram, is_point_operation, run_operation, transfer_curve
from metrics import comparable, quality
from presets import SOLUTIONS
from widgets.charts import CurveView, HistogramView
from widgets.common import Debouncer, InfoTip, column, scrolling
from widgets.params import ParameterPanel
from widgets.viewer import LabelItem, path_item
from workspaces.base import Workspace

POINT_COLOR = "#7CF29C"
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")


def preview_job(image, key, params, original, roi=None):
    """Worker thread: the operation and, for point operations, its curve."""
    result = run_operation(image, key, params, original=original, roi=roi)
    return result, transfer_curve(image, key, params) if is_point_operation(key) else None


def info_text(t, info: dict[str, Any] | None) -> str:
    if not info or "message" not in info:
        return ""
    return t(info["message"]).format(**{k: v for k, v in info.items() if k != "message"})


class EditWorkspace(Workspace):
    key, title, glyph = "edit", "Edit", "✎"
    tip = "64 tools with live preview, history and recipes"

    def __init__(self, host):
        self.current_key: str | None = None
        self.preview: np.ndarray | None = None
        self.preview_info: dict[str, Any] = {}
        self.preview_params: dict[str, Any] = {}
        self.dirty = False                 # parameters changed since the last request
        self.waiting = False               # a request is running
        self.apply_when_ready = False
        self.after_apply: list = []          # commit_visible callbacks waiting for the full result
        self.point_index = 0
        self._hist_cache: dict[tuple[str, int], tuple[np.ndarray, Any]] = {}
        self._quality_for: tuple[int, int] | None = None
        super().__init__(host)
        self.debounce = Debouncer(self, 70, self.run_preview, throttle=True)   # live while a slider is dragged

    # ================================================================== controls
    def build_controls(self) -> QWidget:
        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(False)

        tools, layout = column((10, 8, 10, 4))
        head = QHBoxLayout()
        self.tools_label = QLabel()
        self.tools_label.setObjectName("eyebrow")
        self.tool_count = QLabel()
        self.tool_count.setObjectName("muted")
        head.addWidget(self.tools_label)
        head.addStretch()
        head.addWidget(self.tool_count)
        layout.addLayout(head)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter_tools)
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        palette = self.tree.palette()
        palette.setColor(QPalette.Highlight, Qt.transparent)     # the style sheet paints the selected row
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
        self.tree.currentItemChanged.connect(self._tree_changed)
        self.tree.itemClicked.connect(self._tree_clicked)
        layout.addWidget(self.tree, 1)
        splitter.addWidget(tools)

        params, layout = column((10, 6, 10, 4))
        head = QHBoxLayout()
        self.tool_name = QLabel()
        self.tool_name.setObjectName("stepTitle")
        self.tool_tip = InfoTip()
        head.addWidget(self.tool_name)
        head.addWidget(self.tool_tip)
        head.addStretch()
        layout.addLayout(head)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.param_panel = ParameterPanel()
        self.param_panel.changed.connect(self.queue_preview)
        self.param_scroll = scrolling(self.param_panel)
        layout.addWidget(self.param_scroll, 1)
        layout.addStretch()
        self.info_label = QLabel()
        self.info_label.setObjectName("info")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        self.apply_button = QPushButton()
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply)
        layout.addWidget(self.apply_button)
        splitter.addWidget(params)

        history, layout = column((10, 6, 10, 10))
        head = QHBoxLayout()
        self.history_label = QLabel()
        self.history_label.setObjectName("eyebrow")
        self.history_counter = QLabel()
        self.history_counter.setObjectName("muted")
        self.recipe_button = QPushButton()
        self.recipe_button.setObjectName("quiet")
        self.recipe_menu = QMenu(self.recipe_button)
        self.save_recipe_action = self.recipe_menu.addAction("", self.save_recipe)
        self.load_recipe_action = self.recipe_menu.addAction("", self.load_recipe)
        self.recipe_menu.addSeparator()
        self.solutions_menu = self.recipe_menu.addMenu("")
        self.solution_actions = {}
        for solution in SOLUTIONS:
            if solution.steps and solution.workspace == "edit":
                self.solution_actions[solution.key] = self.solutions_menu.addAction(
                    "", lambda steps=solution.steps: self.run_steps(list(steps)))
        self.recipe_button.setMenu(self.recipe_menu)
        head.addWidget(self.history_label)
        head.addWidget(self.history_counter)
        head.addStretch()
        head.addWidget(self.recipe_button)
        layout.addLayout(head)
        actions = QHBoxLayout()
        self.undo_button = QPushButton()
        self.redo_button = QPushButton()
        self.reset_button = QPushButton("⟲")
        self.reset_button.setObjectName("quiet")
        self.reset_button.setFixedWidth(34)
        self.undo_button.clicked.connect(self.host.undo)
        self.redo_button.clicked.connect(self.host.redo)
        self.reset_button.clicked.connect(self.reset)
        actions.addWidget(self.undo_button, 1)
        actions.addWidget(self.redo_button, 1)
        actions.addWidget(self.reset_button)
        layout.addLayout(actions)
        self.history_list = QListWidget()
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history_list.setTextElideMode(Qt.ElideRight)
        self.history_list.currentRowChanged.connect(self.jump)
        self.history_list.itemClicked.connect(lambda item: self.jump(self.history_list.row(item)))
        layout.addWidget(self.history_list, 1)
        splitter.addWidget(history)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)
        splitter.setSizes([300, 260, 170])
        return splitter

    def build_drawer(self) -> QWidget:
        drawer, layout = column((10, 6, 10, 8))
        head = QHBoxLayout()
        self.drawer_title = QLabel()
        self.drawer_title.setObjectName("eyebrow")
        self.quality_label = QLabel()
        self.quality_label.setObjectName("info")
        self.quality_tip = InfoTip()
        self.hist_mode = QComboBox()
        self.hist_mode.addItem("", "Luminance")
        self.hist_mode.addItem("", "RGB")
        self.hist_mode.currentIndexChanged.connect(lambda _index: self.refresh_histogram())
        self.hist_log = QCheckBox()
        self.hist_log.setObjectName("muted")
        self.hist_log.toggled.connect(lambda checked: self.histogram_view.set_log_scale(checked))
        head.addWidget(self.drawer_title)
        head.addSpacing(12)
        head.addWidget(self.quality_label)
        head.addWidget(self.quality_tip)
        head.addStretch()
        head.addWidget(self.hist_mode)
        head.addWidget(self.hist_log)
        layout.addLayout(head)
        body = QHBoxLayout()
        self.histogram_view = HistogramView()
        self.curve_view = CurveView()
        body.addWidget(self.histogram_view, 1)
        body.addWidget(self.curve_view)
        layout.addLayout(body, 1)
        return drawer

    # ================================================================== shell hooks
    def images(self):
        return self.state.original, self.shown

    @property
    def shown(self) -> np.ndarray | None:
        return self.preview if self.preview is not None else self.state.current

    @property
    def pending(self) -> bool:
        return self.dirty or self.waiting

    def activate(self):
        self.viewer.active_changed.connect(self._panel_selected)
        if self.current_key:
            self.queue_preview()
        self.refresh_panel()

    def deactivate(self):
        self.viewer.active_changed.disconnect(self._panel_selected)
        self.drop_preview()
        for view in self.viewer.views.values():
            view.clear_overlay("points")

    def image_changed(self):
        self._hist_cache.clear()
        self.drop_preview()
        self.point_index = 0
        if self.state.current is None:
            self.search.clear()
            self.tree.setCurrentItem(None)
            self.tree.collapseAll()
            self.select_operation(None)
        self.refresh_panel()

    def roi_changed(self):
        if self.active and self.current_key:
            self.queue_preview()

    def redraw(self):
        self._draw_points()
        self.refresh_histogram()
        self.update_quality()

    def apply(self):
        if self.state.current is None or self.current_key is None or self.apply_when_ready:
            return
        if self.commit_now():
            return
        self.apply_when_ready = True
        self.debounce.stop()
        self.dirty = True
        self.run_preview()
        self.refresh_panel()
        self.state.notify("Applying operation…")

    def unapplied(self) -> bool:
        return self.preview is not None or self.pending

    def ready_to_commit(self) -> bool:
        return self.preview is not None and not self.pending

    def commit_now(self) -> bool:
        if not self.ready_to_commit():
            return False
        self._commit(self.current_key, self.preview_params, self.preview, self.preview_info)
        return True

    def commit_visible(self, done):
        if not self.unapplied() or self.commit_now():
            done(True)
            return
        self.after_apply.append(done)
        self.apply()

    def _finish_apply(self, ok: bool):
        callbacks, self.after_apply = self.after_apply, []
        for callback in callbacks:
            callback(ok)

    def discard(self) -> bool:
        if self.preview is None and not self.pending:
            return False
        self.drop_preview()
        self.host.refresh_views()
        self.refresh_panel()
        self.state.notify("Preview discarded; result restored to the current history step.")
        return True

    def busy(self) -> bool:
        return self.apply_when_ready

    def set_theme(self, theme: str):
        self.histogram_view.set_preferences(self.state.language, theme)
        self.curve_view.set_preferences(self.state.language, theme)

    def point_clicked(self, name, fx, fy):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        if op is None or not op.picks_point or self.state.current is None:
            return
        pairs = op.point_params
        x_name, y_name = pairs[self.point_index % len(pairs)]
        self.param_panel.set_values({x_name: round(fx * 100, 1), y_name: round(fy * 100, 1)})
        self.point_index = (self.point_index + 1) % len(pairs)
        if len(pairs) == 4:
            self.state.notify("Corner set. Next: click the {corner} corner.", corner=self.t(CORNERS[self.point_index]))

    # ================================================================== tools
    def filter_tools(self, query: str):
        query = query.strip().casefold()
        t = self.t
        for group, parent in self.group_items.items():
            visible = 0
            for op in OPERATIONS:
                if op.group != group:
                    continue
                haystack = " ".join((op.label, t(op.label), group, t(group), op.explanation, t(op.explanation))).casefold()
                match = not query or query in haystack
                self.operation_items[op.key].setHidden(not match)
                visible += int(match)
            parent.setHidden(visible == 0)
            parent.setExpanded(bool(query) and visible > 0)

    def focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def _tree_changed(self, current, _previous):
        if current is not None and current.data(0, Qt.UserRole):
            self.select_operation(current.data(0, Qt.UserRole))

    def _tree_clicked(self, item, _column):
        if not item.data(0, Qt.UserRole):
            item.setExpanded(not item.isExpanded())

    def choose_tool(self, key: str):
        self.group_items[BY_KEY[key].group].setExpanded(True)
        self.tree.setCurrentItem(self.operation_items[key])

    def select_operation(self, key: str | None):
        if key == self.current_key and key is not None:
            return
        self.current_key = key
        self.point_index = 0
        op = BY_KEY[key] if key else None
        self.param_panel.build(op)
        self.param_scroll.setVisible(bool(op and op.parameters))
        self.curve_view.set_curve(None)
        self.curve_view.setVisible(bool(key) and is_point_operation(key))
        self._update_tool_text()
        if key is None:
            self.drop_preview()
            if self.active:
                self.host.refresh_views()
        else:
            self.queue_preview()
        self.refresh_panel()

    def _update_tool_text(self):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        self.tool_name.setText(self.t(op.label) if op else self.t("No tool selected"))
        self.tool_tip.setToolTip(self.t(op.explanation) if op else "")
        self.tool_tip.setVisible(op is not None)
        if op is None:
            self.hint.setText(self.t("Pick a tool above to preview it."))
        elif not op.parameters:
            self.hint.setText(self.t("This tool has no parameters"))
        else:
            self.hint.setText("")
        self.hint.setVisible(bool(self.hint.text()))

    # ================================================================== preview
    def queue_preview(self, *_args):
        self.apply_when_ready = False
        self._finish_apply(False)           # a parameter changed: the pending apply is void
        if self.state.current is None or self.current_key is None or not self.active:
            self.dirty = False
            return
        self.dirty = True
        self.viewer.set_updating(True)
        self.refresh_panel()
        self.debounce()

    def run_preview(self):
        if not self.dirty or self.state.current is None or self.current_key is None:
            return
        image, original, key, params = self.state.current, self.state.original, self.current_key, self.param_panel.values()
        roi = self.state.roi_for(image.shape)
        self.dirty, self.waiting = False, True
        self.state.jobs.submit("preview", lambda: preview_job(image, key, params, original, roi),
                               lambda payload, error: self._preview_done(image, key, params, payload, error))

    def _preview_done(self, image, key, params, payload, error):
        self.waiting = False
        if image is not self.state.current or key != self.current_key:
            return
        if self.dirty:
            # A newer value follows (a slider being dragged): show this result in the
            # meantime so the picture moves with the slider. It is never applied:
            # ready_to_commit stays False until the newest value has been computed.
            if not error and payload is not None and not self.apply_when_ready:
                result, curve = payload
                self.preview, self.preview_info, self.preview_params = result.image, result.info, params
                self.curve_view.set_curve(curve)
                self.host.refresh_views()
            return
        self.viewer.set_updating(False)
        applying, self.apply_when_ready = self.apply_when_ready, False
        if error:
            self.preview, self.preview_info = None, {}
            self.curve_view.set_curve(None)
            self.host.refresh_views()
            self.refresh_panel()
            if applying:
                QMessageBox.warning(self.host, self.t("Operation failed"), self.t(error))
                self._finish_apply(False)
            self.state.notify("Preview: {error}", error=error)
            return
        result, curve = payload
        self.curve_view.set_curve(curve)
        if applying:
            self._commit(key, params, result.image, result.info)
            self._finish_apply(True)
            return
        self.preview, self.preview_info, self.preview_params = result.image, result.info, params
        self.host.refresh_views()
        self.refresh_panel()
        self.state.notify("Preview · Apply adds this step to the history.", result.info)

    def drop_preview(self, cancel: bool = True):
        self.debounce.stop()
        self.state.jobs.cancel("preview")
        self.dirty = self.waiting = self.apply_when_ready = False
        self.preview, self.preview_info = None, {}
        self.viewer.set_updating(False)
        if cancel:
            self._finish_apply(False)

    def _commit(self, key, params, image, info):
        before = self.state.current
        region = self.state.region_for(before.shape) if image.shape[:2] == before.shape[:2] else None
        self.drop_preview(cancel=False)
        self.state.commit(key, params, image, info, region)
        self.state.notify("Applied {operation}", info, operation=BY_KEY[key].label)

    # ================================================================== history
    def jump(self, row: int):
        document = self.state.document
        if 0 <= row < len(document.history) and (row != document.cursor or self.unapplied()):
            self.drop_preview()
            if row == document.cursor:
                self.host.refresh_views()
                self.refresh_panel()
            else:
                self.state.jump(row)

    def reset(self):
        if self.state.has_image:
            self.drop_preview()
            self.state.reset()
            self.state.notify("Reset to original image.")

    def _format_value(self, parameter, value) -> str:
        if parameter.kind == "bool":
            return self.t("Yes") if value else self.t("No")
        if parameter.kind == "choice":
            return self.t(value)
        if isinstance(value, float):
            return f"{value:.2f}".rstrip("0").rstrip(".")
        return str(value)

    def _step_label(self, key: str | None, params: dict, full: bool) -> str:
        title = self.t("Original") if key is None else self.t(BY_KEY[key].label)
        if key is None or not params:
            return title
        active = [p for p in BY_KEY[key].parameters if p.is_enabled(params)]
        if full:
            details = ", ".join(f"{self.t(p.label)} = {self._format_value(p, params[p.name])}" for p in active)
        else:
            details = ", ".join(self._format_value(p, params[p.name]) for p in active)
        return f"{title} · {details}"

    def refresh_panel(self):
        """Buttons, history list and labels (cheap; called after every change)."""
        document = self.state.document
        has_image = self.state.has_image
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for index, step in enumerate(document.history):
            self.history_list.addItem(f"{index:02d}  {self._step_label(step.key, step.params, False)}")
            info = info_text(self.t, step.info)
            tooltip = f"{index:02d}  {self._step_label(step.key, step.params, True)}" + (f"\n{info}" if info else "")
            self.history_list.item(index).setToolTip(tooltip)
        self.history_list.setCurrentRow(document.cursor if document.history else -1)
        self.history_list.blockSignals(False)
        previewing = self.unapplied()
        if not document.history:
            self.history_counter.setText("")
        elif previewing:
            self.history_counter.setText(self.t("Preview"))
        else:
            self.history_counter.setText(self.t("Step {step} of {total}").format(step=document.cursor, total=len(document.history) - 1))
        self.undo_button.setText(self.t("← Cancel preview") if previewing else self.t("← Undo"))
        self.undo_button.setToolTip("Esc" if previewing else "Ctrl+Z")
        self.undo_button.setEnabled(previewing or document.cursor > 0)
        self.redo_button.setEnabled(document.cursor < len(document.history) - 1)
        self.reset_button.setEnabled(has_image and len(document.history) > 1)
        self.apply_button.setEnabled(has_image and self.current_key is not None and not self.apply_when_ready)
        self.save_recipe_action.setEnabled(bool(document.history) and document.cursor > 0)
        self.load_recipe_action.setEnabled(has_image)
        self.solutions_menu.setEnabled(has_image)
        step = document.current_step
        text = info_text(self.t, self.preview_info if self.preview is not None else (step.info if step else {}))
        self.info_label.setText(text)
        self.info_label.setVisible(bool(text))
        self.curve_view.setVisible(has_image and self.current_key is not None and is_point_operation(self.current_key))

    # ================================================================== recipes
    def _folder(self) -> Path:
        return self.state.path.parent if self.state.path else Path.home()

    def save_recipe(self):
        steps = self.state.document.recipe() if self.state.document.history else []
        if not steps:
            QMessageBox.information(self.host, self.t("Recipe"), self.t("Apply at least one operation to create a recipe."))
            return
        path, _ = QFileDialog.getSaveFileName(self.host, self.t("Save recipe…"), str(self._folder() / "recipe.prismovex.json"),
                                              self.t("Recipe") + " (*.json)")
        if not path:
            return
        try:
            Path(path).write_text(recipe_to_json(steps), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self.host, self.t("Save failed"), str(exc))
            return
        self.state.notify("Recipe saved · {path}", path=path)

    def read_recipe(self):
        path, _ = QFileDialog.getOpenFileName(self.host, self.t("Apply recipe…"), str(self._folder()), self.t("Recipe") + " (*.json)")
        if not path:
            return None
        try:
            return recipe_from_json(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            QMessageBox.critical(self.host, self.t("Recipe"), self.t(str(exc)))
            return None

    def load_recipe(self):
        if self.state.current is None:
            return
        steps = self.read_recipe()
        if steps:
            self.run_steps(steps)

    def run_steps(self, steps, after=None):
        """Replay recipe steps on the current image in the background and commit them."""
        self.drop_preview()
        image = self.state.current
        self.apply_button.setEnabled(False)
        self.state.notify("Applying recipe…")
        self.state.jobs.submit("recipe", lambda: run_recipe(image, steps),
                               lambda outputs, error: self._recipe_done(image, len(steps), outputs, error, after))

    def _recipe_done(self, image, count, outputs, error, after):
        self.refresh_panel()
        if error:
            QMessageBox.critical(self.host, self.t("Operation failed"), self.t(error))
            return
        if self.state.current is not image:
            return                                   # the user moved on meanwhile
        for step, result, info in outputs:
            self.state.commit(step.key, step.params, result, info, step.region)
        self.state.notify("Applied recipe with {count} steps", count=count)
        if after:
            after()

    # ================================================================== drawer
    def _panel_selected(self, _name: str):
        self.refresh_histogram()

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

    def refresh_histogram(self):
        if self.drawer is None or not self.drawer.isVisible():
            return
        original, shown = self.state.original, self.shown
        if original is None:
            self.histogram_view.set_series({}, "LUMINANCE · ORIGINAL vs RESULT")
            return
        active = self.viewer.active
        if self.hist_mode.currentData() == "RGB":
            image = original if active == "Original" or shown is None else shown
            series = self._cached("rgb", image, channel_histograms)
            ordered = {name: series[name] for name in ("R", "G", "B", "L") if name in series}
            title = "RGB CHANNELS · ORIGINAL" if image is original and active == "Original" else "RGB CHANNELS · RESULT"
            self.histogram_view.set_series(ordered, title, None)
        else:
            series = {"Original": self._cached("lum", original, histogram)}
            if shown is not None:
                series["Result"] = self._cached("lum", shown, histogram)
            self.histogram_view.set_series(series, "LUMINANCE · ORIGINAL vs RESULT", active)

    def update_quality(self):
        if self.drawer is None or not self.drawer.isVisible():
            return
        original, shown = self.state.original, self.shown
        if not comparable(original, shown) or shown is original:
            self._quality_for = None
            self.quality_label.setText("")
            return
        key = (id(original), id(shown))
        if key == self._quality_for:
            return
        self._quality_for = key
        self.state.jobs.submit("quality", lambda: quality(original, shown),
                               lambda value, error: self._quality_done(shown, value, error))

    def _quality_done(self, shown, value, error):
        if error or shown is not self.shown or value is None:
            self.quality_label.setText("")
            return
        psnr = "∞" if math.isinf(value.psnr) else f"{value.psnr:.1f}"
        self.quality_label.setText(f"PSNR {psnr} dB · SSIM {value.ssim:.3f} · MSE {value.mse:.1f}")

    # ================================================================== language
    def retranslate(self):
        t = self.t
        self.tools_label.setText(t("TOOLS"))
        self.tool_count.setText(t("{count} tools").format(count=len(OPERATIONS)))
        self.search.setPlaceholderText(t("Search tools…"))
        self.search.setToolTip("Ctrl+F")
        for group, item in self.group_items.items():
            item.setText(0, t(group).upper())
        for op in OPERATIONS:
            self.operation_items[op.key].setText(0, t(op.label))
            self.operation_items[op.key].setToolTip(0, t(op.explanation))
        self.param_panel.set_language(self.state.language)
        self.apply_button.setText(t("Apply"))
        self.apply_button.setToolTip(t("Add the previewed step to the history") + " (Ctrl+Enter)")
        self.history_label.setText(t("HISTORY"))
        self.recipe_button.setText(t("Recipe"))
        self.save_recipe_action.setText(t("Save recipe…"))
        self.load_recipe_action.setText(t("Apply recipe…"))
        self.solutions_menu.setTitle(t("Built-in recipes"))
        for key, action in self.solution_actions.items():
            action.setText(t(next(item.title for item in SOLUTIONS if item.key == key)))
        self.redo_button.setText(t("Redo →"))
        self.redo_button.setToolTip("Ctrl+Y")
        self.reset_button.setToolTip(t("Return to the original image and clear history."))
        self.drawer_title.setText(t("HISTOGRAM"))
        self.quality_tip.setToolTip(t("Original vs Result. PSNR above 30 dB and SSIM near 1 mean the result stays close to the original."))
        self.hist_mode.setItemText(0, t("Luminance"))
        self.hist_mode.setItemText(1, t("RGB channels"))
        self.hist_log.setText(t("Log scale"))
        self.set_theme(self.state.theme)
        self._update_tool_text()
        self.filter_tools(self.search.text())
        self.refresh_panel()
        self.refresh_histogram()

    # ================================================================== overlays
    def _draw_points(self):
        op = BY_KEY.get(self.current_key) if self.current_key else None
        for name, view in self.viewer.views.items():
            image = self.state.original if name == "Original" else self.state.current
            if op is None or len(op.point_params) < 2 or image is None:
                view.clear_overlay("points")
                continue
            values = self.param_panel.values()
            points = [(values[x] / 100 * (image.shape[1] - 1), values[y] / 100 * (image.shape[0] - 1)) for x, y in op.point_params]
            items = [path_item([points], POINT_COLOR, 2)]
            items += [LabelItem(x, y, str(index), "#04210F", POINT_COLOR) for index, (x, y) in enumerate(points, start=1)]
            view.set_overlay("points", items)
