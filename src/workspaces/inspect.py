"""Find differences: compare two images, as a game or for quality control.

The two images are lined up (ECC alignment), subtracted and the changes above
a tolerance are found. Two modes use the same comparison:

* Game: "spot the differences". The differences stay hidden; the player
  clicks where the two pictures differ. Hits are circled on both pictures,
  misses cost a mistake; a counter, a timer, hints and "show all" make it a
  game. Nearby pieces of one change count as one difference.
* Quality control: every difference is boxed and listed (a produced part
  against a flawless one, before / after, two document versions), with
  optional PASS / FAIL rules.

The comparison is live: as soon as both images exist, any change (image,
reference, settings, region) compares again in the background.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QElapsedTimer, Qt, QTimer
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSizePolicy,
    QTableWidgetItem, QWidget,
)

from engine import load_image
from inspection import InspectionResult, Spot, group_differences, heatmap, inspect, spot_at, test_scale, to_reference, to_test
from widgets.common import Debouncer, NumericItem, StepHeader, column, scrolling, selected_id, spin, table
from widgets.viewer import LabelItem, path_item
from workspaces.base import Workspace

DEFECT_COLOR, HIGHLIGHT_COLOR = "#FF4D4D", "#FFFFFF"
FOUND_COLOR, REVEAL_COLOR, MISS_COLOR, HINT_COLOR = "#3DDC84", "#FFB020", "#FF4D4D", "#FFD54A"
MODES = ("game", "check")
MISS_SECONDS, HINT_SECONDS = 1.4, 2.5


def circle(cx: float, cy: float, radius: float, points: int = 48) -> np.ndarray:
    angles = np.linspace(0, 2 * math.pi, points, endpoint=False)
    return np.stack([cx + radius * np.cos(angles), cy + radius * np.sin(angles)], axis=1)


class InspectWorkspace(Workspace):
    key, title, glyph = "inspect", "Find differences", "≠"
    tip = "Spot the differences between two pictures, or check a part against a flawless one"
    modes = ("compare", "result", "split")
    default_mode = "compare"
    headings = ("Reference (correct)", "Image to check")
    game_headings = ("First picture", "Second picture")

    def __init__(self, host):
        self.result: InspectionResult | None = None
        self.inspected_image = None
        self.opened_for = None
        self.error = ""
        self.mode = "game"
        # game state
        self.spots: tuple[Spot, ...] = ()
        self.found: list[int] = []            # spot indexes in the order they were found
        self.misses: list[tuple[float, float, float]] = []   # (x, y) in reference pixels, time shown
        self.mistakes = 0
        self.hints = 0
        self.hint: int | None = None
        self.revealed = False
        self.clock = QElapsedTimer()
        self.finished_ms = 0
        self.answer_key = None                # (reference, picture, spots) of a generated puzzle
        super().__init__(host)
        self.debounce = Debouncer(self, 300, self.run)
        self.ticker = QTimer(self)
        self.ticker.setInterval(250)
        self.ticker.timeout.connect(self._tick)

    # ================================================================== controls
    def build_controls(self) -> QWidget:
        content, layout = column()
        switch = QHBoxLayout()
        switch.setSpacing(4)
        self.mode_buttons: dict[str, QPushButton] = {}
        self.mode_group = QButtonGroup(content)
        for mode in MODES:
            button = QPushButton()
            button.setObjectName("viewMode")
            button.setCheckable(True)
            button.clicked.connect(lambda _checked=False, choice=mode: self.set_mode(choice))
            self.mode_group.addButton(button)
            self.mode_buttons[mode] = button
            switch.addWidget(button, 1)
        self.mode_buttons[self.mode].setChecked(True)
        layout.addLayout(switch)

        self.step_reference = StepHeader(1)
        layout.addWidget(self.step_reference)
        self.reference_label = QLabel()
        self.reference_label.setObjectName("muted")
        self.reference_label.setWordWrap(True)
        layout.addWidget(self.reference_label)
        row = QHBoxLayout()
        self.load_button = QPushButton()
        self.load_button.clicked.connect(self.load_reference)
        self.original_button = QPushButton()
        self.original_button.setObjectName("quiet")
        self.original_button.clicked.connect(self.use_original)
        row.addWidget(self.load_button, 1)
        row.addWidget(self.original_button)
        layout.addLayout(row)

        self.step_test = StepHeader(2)
        layout.addWidget(self.step_test)
        self.test_label = QLabel()
        self.test_label.setObjectName("muted")
        self.test_label.setWordWrap(True)
        layout.addWidget(self.test_label)
        self.open_test_button = QPushButton()
        self.open_test_button.clicked.connect(self.host.open_image)
        layout.addWidget(self.open_test_button)

        # ---- the game
        self.game_box, game = column((0, 6, 0, 0))
        self.score = QLabel()
        self.score.setObjectName("pageTitle")
        game.addWidget(self.score)
        self.game_info = QLabel()
        self.game_info.setObjectName("muted")
        game.addWidget(self.game_info)
        self.game_tip = QLabel()
        self.game_tip.setObjectName("tip")
        self.game_tip.setWordWrap(True)
        game.addWidget(self.game_tip)
        buttons = QHBoxLayout()
        self.hint_button = QPushButton()
        self.hint_button.clicked.connect(self.give_hint)
        self.reveal_button = QPushButton()
        self.reveal_button.setObjectName("quiet")
        self.reveal_button.clicked.connect(self.reveal_all)
        buttons.addWidget(self.hint_button, 1)
        buttons.addWidget(self.reveal_button, 1)
        game.addLayout(buttons)
        more = QHBoxLayout()
        self.puzzle_button = QPushButton()
        self.puzzle_button.setObjectName("primary")
        self.puzzle_button.clicked.connect(lambda: self.host.new_puzzle(self.key))
        self.restart_button = QPushButton()
        self.restart_button.setObjectName("quiet")
        self.restart_button.clicked.connect(self.new_game)
        more.addWidget(self.puzzle_button, 1)
        more.addWidget(self.restart_button, 1)
        game.addLayout(more)
        layout.addWidget(self.game_box)

        self.step_settings = StepHeader(3)
        layout.addWidget(self.step_settings)
        form = QFormLayout()
        form.setSpacing(5)
        self.tolerance, self.min_area = spin(1, 254, 45), spin(1, 1_000_000, 25)
        self.labels = [QLabel(), QLabel()]
        form.addRow(self.labels[0], self.tolerance)
        form.addRow(self.labels[1], self.min_area)
        layout.addLayout(form)
        self.align = QCheckBox()
        self.align.setChecked(True)
        layout.addWidget(self.align)

        # ---- quality control: PASS / FAIL rules stay folded away until asked for
        self.check_box, check = column((0, 6, 0, 0))
        self.decide = QCheckBox()
        self.decide.setObjectName("section")
        check.addWidget(self.decide)
        self.rules = QWidget()
        rules_form = QFormLayout(self.rules)
        rules_form.setContentsMargins(22, 0, 0, 0)
        rules_form.setSpacing(5)
        self.max_defects, self.max_area = spin(0, 10_000, 0), spin(0, 10_000_000, 0)
        self.rule_labels = [QLabel(), QLabel()]
        rules_form.addRow(self.rule_labels[0], self.max_defects)
        rules_form.addRow(self.rule_labels[1], self.max_area)
        check.addWidget(self.rules)
        check.addSpacing(8)
        self.difference = QCheckBox()
        self.difference.toggled.connect(self._difference_toggled)
        check.addWidget(self.difference)
        layout.addWidget(self.check_box)
        layout.addStretch()

        for widget in (self.tolerance, self.min_area, self.max_defects, self.max_area):
            widget.valueChanged.connect(self._controls_changed)
        self.align.toggled.connect(self._controls_changed)
        self.decide.toggled.connect(self._controls_changed)
        return scrolling(content)

    def build_drawer(self) -> QWidget:
        drawer, layout = column((10, 6, 10, 8))
        head = QHBoxLayout()
        self.verdict = QLabel("—")
        self.verdict.setObjectName("verdict")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumWidth(120)
        self.verdict.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.details = QLabel()
        self.details.setObjectName("muted")
        self.details.setWordWrap(True)
        head.addWidget(self.verdict)
        head.addWidget(self.details, 1)
        layout.addLayout(head)
        self.table = table(5)
        self.table.itemSelectionChanged.connect(self._row_selected)
        layout.addWidget(self.table, 1)
        layout.addStretch(0)                # takes the space only while the table is hidden (game)
        self._layout_mode()
        return drawer

    # ================================================================== mode
    def set_mode(self, mode: str):
        if mode not in MODES:
            return
        self.mode_buttons[mode].setChecked(True)
        if mode == self.mode:
            return
        self.mode = mode
        self._layout_mode()
        self.retranslate()                  # step titles differ per mode
        self.refresh_buttons()
        if self.active:
            self.viewer.set_headings(*self.headings)
            self.host.show_drawer(mode == "check")
            if mode == "check":
                self.ticker.stop()
            elif self._playing():
                self.ticker.start()
            self.host.refresh_views()
        self.show_result()

    def _layout_mode(self):
        game = self.mode == "game"
        self.headings = self.game_headings if game else type(self).headings
        self.game_box.setVisible(game)
        self.check_box.setVisible(not game)
        self.table.setVisible(not game)                # the list would give the answers away
        self.original_button.setVisible(not game)
        self.step_settings.number.setText("3")

    # ================================================================== settings
    def _controls_changed(self, *_args):
        self.state.inspection = replace(self.state.inspection, tolerance=self.tolerance.value(), min_defect_area=self.min_area.value(),
                                        max_defects=self.max_defects.value(), max_defect_area=self.max_area.value(),
                                        align=self.align.isChecked(), decide=self.decide.isChecked())
        self.rules.setVisible(self.decide.isChecked())
        self.show_result()                  # the verdict appears or hides at once
        self.queue()

    def settings_changed(self):
        settings = self.state.inspection
        widgets = (self.tolerance, self.min_area, self.max_defects, self.max_area, self.align, self.decide)
        for widget in widgets:
            widget.blockSignals(True)
        self.tolerance.setValue(settings.tolerance)
        self.min_area.setValue(settings.min_defect_area)
        self.max_defects.setValue(settings.max_defects)
        self.max_area.setValue(settings.max_defect_area)
        self.align.setChecked(settings.align)
        self.decide.setChecked(settings.decide)
        for widget in widgets:
            widget.blockSignals(False)
        self.rules.setVisible(settings.decide)
        if self.result is not None and self.state.reference is not self._reference_used:
            self._forget()
        self._labels_text()
        self.refresh_buttons()
        self.queue()

    # ================================================================== shell hooks
    _reference_used = None
    _heat = (None, None)          # (result, heat map) cache

    def heat_map(self):
        if self._heat[0] is not self.result:
            self._heat = (self.result, heatmap(self.result))
        return self._heat[1]

    def images(self):
        reference = self.state.reference if self.state.reference is not None else self.state.original
        current = self.state.current
        if (self.mode == "check" and self.difference.isChecked() and self.result is not None
                and self.inspected_image is current):
            return reference, self.heat_map()
        return reference, current

    def activate(self):
        self.viewer.set_headings(*self.headings)
        self.settings_changed()
        if self.inspected_image is not self.state.current or self._reference_used is not self.state.reference:
            self.run()
        elif self.mode == "game" and self._playing():
            self.ticker.start()

    def deactivate(self):
        self.debounce.stop()
        self.ticker.stop()
        self.state.jobs.cancel("inspect")
        self.viewer.set_updating(False)
        self.viewer.result_view.clear_overlay("defects")
        for view in self.viewer.views.values():
            view.clear_overlay("game")

    def image_changed(self):
        if self.result is not None and self.inspected_image is not self.state.current:
            self._forget()
        self.error = ""
        self._labels_text()
        self.refresh_buttons()
        self.queue()

    def roi_changed(self):
        self.queue()

    def queue(self):
        if self.active and self.state.current is not None and self.state.reference is not None:
            self.viewer.set_updating(True)
            self.debounce()

    def redraw(self):
        self._draw()

    def apply(self):
        self.run()

    def busy(self) -> bool:
        return self.state.jobs.busy("inspect")

    def point_clicked(self, name, fx, fy):
        if self.mode == "game":
            self.guess(name, fx, fy)

    # ================================================================== reference
    def load_reference(self):
        start = str(self.host._folder())
        title = "Load the first picture…" if self.mode == "game" else "Load reference…"
        path, _ = QFileDialog.getOpenFileName(self.host, self.t(title), start,
                                              self.t("Images") + " (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)")
        if path:
            self.set_reference_path(path)

    def set_reference_path(self, path: str | Path) -> bool:
        try:
            image = load_image(path)
        except Exception as exc:
            QMessageBox.critical(self.host, self.t("Open failed"), self.t(str(exc)))
            return False
        self.state.set_reference(image, Path(path).name)
        return True

    def use_original(self):
        if self.state.original is not None:
            name = self.t("Original") + (f" ({self.state.path.name})" if self.state.path else "")
            self.state.set_reference(self.state.original, name)

    def _labels_text(self):
        reference, current, path = self.state.reference, self.state.current, self.state.path
        game = self.mode == "game"
        if reference is None:
            self.reference_label.setText(self.t("Load the first version of the picture.") if game else
                                         self.t("Load a photo of the correct state, e.g. a flawless part."))
        else:
            self.reference_label.setText(f"{self.state.reference_name} · {reference.shape[1]} × {reference.shape[0]}")
        if current is None:
            self.test_label.setText(self.t("Open the second version, the one with the changes.") if game else
                                    self.t("Open the image to compare with the reference."))
        else:
            name = path.name if path else self.t("Result")
            self.test_label.setText(f"{name} · {current.shape[1]} × {current.shape[0]}")

    # ================================================================== comparing
    def run(self):
        test, reference = self.state.current, self.state.reference
        self.debounce.stop()
        if test is None or reference is None or not self.active:
            self.viewer.set_updating(False)
            return
        settings, calibration = self.state.inspection, self.state.calibration
        roi = self.state.roi_for(reference.shape)
        self.viewer.set_updating(True)
        self.state.notify("Looking for differences…")
        self.state.jobs.submit("inspect", lambda: inspect(reference, test, settings, calibration, roi),
                               lambda result, error: self._done(test, reference, result, error))

    def _done(self, test, reference, result, error):
        self.viewer.set_updating(False)
        self.refresh_buttons()
        if test is not self.state.current or reference is not self.state.reference:
            return
        if error:
            self.error = error
            self._forget()
            self.state.notify("Comparison failed: {error}", error=error)
            return
        first = self.opened_for is not test
        self.result, self.inspected_image, self._reference_used, self.error = result, test, reference, ""
        self.opened_for = test
        key = self.answer_key
        if key is not None and key[0] is reference and key[1] is test:
            spots = key[2]                          # a generated puzzle: the generator knows the answers
        else:
            spots = group_differences(result)
        if spots != self.spots or first:
            self._start_game(spots)                 # new pictures or new settings: a new round
        if first:
            self.host.show_drawer(self.mode == "check")    # the game keeps the room for the pictures
        self.show_result()
        self.host.refresh_views()
        self.refresh_buttons()
        if self.mode == "game":
            self.state.notify("Find the {count} differences: click where the pictures differ.", count=len(self.spots))
        elif self.state.inspection.decide:
            self.state.notify("Quality control: {verdict} · {count} differences", verdict="PASS" if result.passed else "FAIL",
                              count=len(result.defects))
        else:
            self.state.notify("{count} differences found.", count=len(result.defects))

    def _forget(self):
        self.result, self.inspected_image, self._reference_used = None, None, None
        self._start_game(())
        self.show_result()
        if self.active:
            self.host.refresh_views()

    def refresh_buttons(self):
        self.original_button.setEnabled(self.state.original is not None)
        self.difference.setEnabled(self.result is not None)
        playing = self._playing()
        self.hint_button.setEnabled(playing)
        self.reveal_button.setEnabled(playing)
        self.restart_button.setEnabled(bool(self.spots))

    # ================================================================== game
    def set_answer_key(self, reference, picture, changes):
        """The true differences of a generated puzzle: (what, (x0, y0, x1, y1)) boxes in the first picture."""
        height, width = reference.shape[:2]
        spots = []
        for _what, (x0, y0, x1, y1) in changes:
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(width, int(x1)), min(height, int(y1))
            spots.append(Spot(x0, y0, max(1, x1 - x0), max(1, y1 - y0), max(1, (x1 - x0) * (y1 - y0))))
        ordered = tuple(sorted(spots, key=lambda spot: (round(spot.center[1] / 60), spot.center[0])))
        self.answer_key = (reference, picture, ordered)

    def _start_game(self, spots: tuple[Spot, ...]):
        self.spots, self.found, self.misses = spots, [], []
        self.mistakes = self.hints = 0
        self.hint, self.revealed, self.finished_ms = None, False, 0
        self.clock.start()
        if self.active and self.mode == "game" and spots:
            self.ticker.start()
        else:
            self.ticker.stop()

    def new_game(self):
        self._start_game(self.spots)
        self.show_result()
        self._draw()
        self.refresh_buttons()

    def _playing(self) -> bool:
        return bool(self.spots) and not self.revealed and len(self.found) < len(self.spots)

    def _elapsed_ms(self) -> int:
        return self.finished_ms or (self.clock.elapsed() if self.clock.isValid() else 0)

    def guess(self, name: str, fx: float, fy: float):
        """A click on either picture: a hit if it lands on (or near) a difference not found yet."""
        result, reference, current = self.result, self.state.reference, self.state.current
        if not self._playing() or result is None or reference is None or current is None:
            return
        if name == "Original":
            x, y = fx * reference.shape[1], fy * reference.shape[0]
        else:
            x, y = to_reference(result, fx * current.shape[1], fy * current.shape[0])
        tolerance = max(10.0, 0.025 * math.hypot(*reference.shape[:2]))
        hit = spot_at(self.spots, x, y, tolerance)
        if hit is None:
            self.mistakes += 1
            self.misses.append((x, y, self.clock.elapsed() / 1000))
            QTimer.singleShot(int(MISS_SECONDS * 1000) + 50, self._expire_misses)
            self.state.notify("Not there. Mistakes: {count}", count=self.mistakes)
        elif hit in self.found:
            self.state.notify("Already found.")
        else:
            self.found.append(hit)
            if self.hint == hit:
                self.hint = None
            if len(self.found) == len(self.spots):
                self.finished_ms = self.clock.elapsed()
                self.ticker.stop()
                self.state.notify("All {count} differences found in {time} with {mistakes} mistakes!",
                                  count=len(self.spots), time=self._time_text(), mistakes=self.mistakes)
            else:
                self.state.notify("Found! {found} / {total}", found=len(self.found), total=len(self.spots))
        self.show_result()
        self._draw()
        self.refresh_buttons()

    def give_hint(self):
        remaining = [index for index in range(len(self.spots)) if index not in self.found]
        if not remaining or not self._playing():
            return
        self.hint = random.choice(remaining)
        self.hints += 1
        QTimer.singleShot(int(HINT_SECONDS * 1000), self._clear_hint)
        self.show_result()
        self._draw()

    def _clear_hint(self):
        self.hint = None
        self._draw()

    def reveal_all(self):
        if not self.spots:
            return
        self.revealed = True
        self.finished_ms = self.clock.elapsed()
        self.ticker.stop()
        self.show_result()
        self._draw()
        self.refresh_buttons()

    def _expire_misses(self):
        now = self.clock.elapsed() / 1000
        before = len(self.misses)
        self.misses = [miss for miss in self.misses if now - miss[2] < MISS_SECONDS]
        if len(self.misses) != before:
            self._draw()

    def _tick(self):
        if self.active and self.mode == "game":
            self._game_text()

    def _time_text(self) -> str:
        seconds = self._elapsed_ms() // 1000
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _game_text(self):
        t = self.t
        total = len(self.spots)
        self.score.setText(t("Found {found} / {total}").format(found=len(self.found), total=total) if total else "—")
        self.game_info.setText(t("Mistakes {mistakes} · Hints {hints} · {time}").format(
            mistakes=self.mistakes, hints=self.hints, time=self._time_text()) if total else "")

    # ================================================================== results
    def show_result(self):
        if self.mode == "game":
            self._show_game()
        else:
            self._show_check()
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)

    def _waiting_text(self) -> str:
        t = self.t
        if self.error:
            return t("Comparison failed: {error}").format(error=t(self.error))
        if self.state.reference is None:
            return t("Step 1: load the first picture.") if self.mode == "game" else \
                t("Step 1: load the reference (the correct image).")
        if self.state.current is None:
            return t("Step 2: open the second picture.") if self.mode == "game" else t("Step 2: open the image to check.")
        return t("Looking for differences…")

    def _show_game(self):
        t = self.t
        self._game_text()
        total = len(self.spots)
        if self.result is None:
            self.verdict.setText("—")
            self.verdict.setProperty("state", "none")
            self.details.setText(self._waiting_text())
            self.game_tip.setText(self._waiting_text())
            return
        if total == 0:
            self.verdict.setText(t("No differences"))
            self.verdict.setProperty("state", "pass")
            text = t("The two pictures look the same. Lower the tolerance to find smaller changes.")
        elif len(self.found) == total:
            self.verdict.setText(f"{total} / {total} ✓")
            self.verdict.setProperty("state", "pass")
            text = t("Well done! All {count} differences found in {time} with {mistakes} mistakes and {hints} hints.").format(
                count=total, time=self._time_text(), mistakes=self.mistakes, hints=self.hints)
        elif self.revealed:
            self.verdict.setText(f"{len(self.found)} / {total}")
            self.verdict.setProperty("state", "found")
            text = t("Orange circles show the differences you missed. Press New puzzle for another game.")
        else:
            self.verdict.setText(f"{len(self.found)} / {total}")
            self.verdict.setProperty("state", "found" if self.found else "none")
            text = t("There are {count} differences. Click on either picture where they differ.").format(count=total)
        self.details.setText(text)
        self.game_tip.setText(text)

    def _show_check(self):
        result, t = self.result, self.t
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        unit = result.calibration.unit if result else self.state.calibration.unit
        if result is None:
            self.verdict.setText("—")
            self.verdict.setProperty("state", "none")
            self.details.setText(self._waiting_text())
        else:
            count = len(result.defects)
            if self.state.inspection.decide:
                self.verdict.setText("PASS" if result.passed else "FAIL")
                self.verdict.setProperty("state", "pass" if result.passed else "fail")
            else:
                self.verdict.setText(t("No differences") if count == 0 else t("{count} differences").format(count=count))
                self.verdict.setProperty("state", "pass" if count == 0 else "found")
            self.table.setRowCount(count)
            for row, defect in enumerate(result.defects):
                cells = (NumericItem(defect.id), NumericItem(defect.area, 2), NumericItem(defect.mean_difference, 1),
                         QTableWidgetItem(f"{defect.x}, {defect.y}"), QTableWidgetItem(f"{defect.width} × {defect.height}"))
                for col, cell in enumerate(cells):
                    self.table.setItem(row, col, cell)
            self.table.sortByColumn(0, Qt.AscendingOrder)
            # Rule reasons only matter when a verdict is asked for; an alignment problem always does.
            reasons = [t(reason["message"]).format(**{k: v for k, v in reason.items() if k != "message"})
                       for reason in result.reasons if self.state.inspection.decide or "Alignment" in reason["message"]]
            score = "—" if not math.isfinite(result.alignment_score) else f"{result.alignment_score:.4f}"
            lines = [t("Differences are boxed in red on the image to check; click a row to find one."),
                     t("Alignment {score} (1 = identical framing)").format(score=score)]
            self.details.setText("\n".join(lines + reasons))
        self.table.setSortingEnabled(True)
        self.table.setHorizontalHeaderLabels(["ID", f"{t('Area')} ({unit}²)", t("Mean difference"), "x, y", t("Size")])
        if result is None and self.difference.isChecked():
            self.difference.blockSignals(True)
            self.difference.setChecked(False)
            self.difference.blockSignals(False)

    def _difference_toggled(self, _checked: bool):
        self.host.refresh_views()

    def _row_selected(self):
        defect_id = selected_id(self.table)
        if defect_id is not None and self.result is not None:
            self._draw(defect_id)
            defect = self.result.defects[defect_id - 1]
            if self.difference.isChecked():
                self.viewer.result_view.centerOn(defect.x + defect.width / 2, defect.y + defect.height / 2)
            else:
                center = defect.polygon.mean(axis=0)
                self.viewer.result_view.centerOn(float(center[0]), float(center[1]))

    # ================================================================== overlays
    def _draw(self, highlight: int | None = None):
        view = self.viewer.result_view
        current_result = self.active and self.result is not None and self.inspected_image is self.state.current
        if not current_result or self.mode != "check":
            view.clear_overlay("defects")
        if not current_result or self.mode != "game":
            for image_view in self.viewer.views.values():
                image_view.clear_overlay("game")
        if not current_result:
            return
        if self.mode == "game":
            self._draw_game()
            return
        heat = self.difference.isChecked()            # the heat map is in reference coordinates
        defects = self.result.defects
        if heat:
            boxes = [[(d.x, d.y), (d.x + d.width, d.y), (d.x + d.width, d.y + d.height), (d.x, d.y + d.height)] for d in defects]
            items = [path_item(boxes, "#FFFFFF", 2.0)]
        else:
            boxes = [d.polygon for d in defects]
            items = [path_item(boxes, DEFECT_COLOR, 2.4)]
        for defect, box in zip(defects, boxes):
            x, y = box[0]
            items.append(LabelItem(float(x) + 8, float(y) - 10, str(defect.id), "#FFFFFF", "#B3261E"))
        if highlight is not None and 0 < highlight <= len(defects):
            items.append(path_item([boxes[highlight - 1]], HIGHLIGHT_COLOR, 4))
        view.set_overlay("defects", items)

    def _draw_game(self):
        """Circles on both pictures: found (green, numbered), missed after Show all (orange), hint, wrong clicks."""
        result, reference = self.result, self.state.reference
        if reference is None:
            return
        margin = max(6.0, 0.012 * math.hypot(*reference.shape[:2]))
        scale = test_scale(result)
        for name, image_view in self.viewer.views.items():
            to_view = (lambda x, y: (x, y)) if name == "Original" else (lambda x, y: to_test(result, x, y))
            size = 1.0 if name == "Original" else scale
            items = []
            for order, index in enumerate(self.found, start=1):
                spot = self.spots[index]
                cx, cy = to_view(*spot.center)
                radius = (spot.radius + margin) * size
                items.append(path_item([circle(cx, cy, radius)], "#0B1220", 5.0))
                items.append(path_item([circle(cx, cy, radius)], FOUND_COLOR, 2.6))
                items.append(LabelItem(cx + radius * 0.75, cy - radius * 0.75, str(order), "#0B1220", FOUND_COLOR))
            if self.revealed:
                for index, spot in enumerate(self.spots):
                    if index not in self.found:
                        cx, cy = to_view(*spot.center)
                        items.append(path_item([circle(cx, cy, (spot.radius + margin) * size)], REVEAL_COLOR, 2.6, dashed=True))
            if self.hint is not None and self.hint not in self.found:
                spot = self.spots[self.hint]
                cx, cy = to_view(*spot.center)
                # A wide circle around the area, not the exact spot: a hint, not the answer.
                items.append(path_item([circle(cx, cy, (spot.radius * 2.5 + margin * 3) * size)], HINT_COLOR, 2.2, dashed=True))
            for x, y, _shown in self.misses:
                cx, cy = to_view(x, y)
                arm = margin * size
                items.append(path_item([[(cx - arm, cy - arm), (cx + arm, cy + arm)], [(cx - arm, cy + arm), (cx + arm, cy - arm)]],
                                       MISS_COLOR, 3.0, closed=False))
            image_view.set_overlay("game", items)

    # ================================================================== language
    def retranslate(self):
        t = self.t
        self.mode_buttons["game"].setText(t("Game"))
        self.mode_buttons["game"].setToolTip(t("Spot the differences between two versions of a picture"))
        self.mode_buttons["check"].setText(t("Quality control"))
        self.mode_buttons["check"].setToolTip(t("List every difference, with optional PASS / FAIL rules"))
        if self.mode == "game":
            self.step_reference.set_text(t("First picture"), t("The original version of the picture."))
            self.load_button.setText(t("Load the first picture…"))
            self.step_test.set_text(t("Second picture"), t("The version with the changes. Both pictures can differ a little in "
                                                           "size or framing: they are lined up first."))
            self.open_test_button.setText(t("Open the second picture…"))
        else:
            self.step_reference.set_text(t("Reference (correct image)"), t("A photo of the correct state, e.g. a flawless part. Take "
                                                                           "both photos the same way: same camera, distance and light."))
            self.load_button.setText(t("Load reference…"))
            self.step_test.set_text(t("Image to check"), t("The photo that may contain differences: a new part, the after photo, "
                                                           "a later version of the document."))
            self.open_test_button.setText(t("Open image to check…"))
        self.original_button.setText(t("Use Original"))
        self.original_button.setToolTip(t("Use the loaded Original as the reference"))
        self.hint_button.setText(t("Hint"))
        self.hint_button.setToolTip(t("Circles the area of one difference for a moment"))
        self.reveal_button.setText(t("Show all"))
        self.restart_button.setText(t("Start over"))
        self.restart_button.setToolTip(t("Play the same pictures again"))
        self.puzzle_button.setText(t("New puzzle"))
        self.puzzle_button.setToolTip(t("Draws a new pair of pictures with new differences"))
        self.step_settings.set_text(t("What counts as a difference"), t("Brightness changes below the tolerance and spots smaller "
                                                                        "than the minimum area are ignored. Lining up corrects small "
                                                                        "shifts and turns between the two photos."))
        self.labels[0].setText(t("Tolerance (gray levels)"))
        self.labels[1].setText(t("Smallest difference (px)"))
        self.align.setText(t("Line up the two images first"))
        self.decide.setText(t("Quality control: decide PASS / FAIL"))
        self.decide.setToolTip(t("FAIL when there are more differences than allowed, or one is larger than the limit (0 = no limit)."))
        self.rule_labels[0].setText(t("Allowed differences"))
        self.rule_labels[1].setText(t("Largest allowed (px)"))
        self.difference.setText(t("Show difference map"))
        self.difference.setToolTip(t("Bright = large difference, in the reference's framing"))
        self._labels_text()
        self.show_result()
