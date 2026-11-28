"""Parameter controls generated from catalogue descriptors."""

from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QSlider, QSpinBox, QWidget

from catalog import Operation, Parameter
from i18n import translate



class NumberControl(QWidget):
    """Slider + spin box pair for one numeric parameter."""

    valueChanged = Signal(object)

    def __init__(self, parameter: Parameter):
        super().__init__()
        self.parameter = parameter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.slider = QSlider(Qt.Horizontal)
        self.steps = max(1, round((parameter.maximum - parameter.minimum) / parameter.step))
        self.slider.setRange(0, self.steps)
        if parameter.kind == "int":
            self.spin = QSpinBox()
            self.spin.setRange(int(parameter.minimum), int(parameter.maximum))
            self.spin.setSingleStep(int(parameter.step))
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(2 if parameter.step < 0.1 else 1)
            self.spin.setRange(parameter.minimum, parameter.maximum)
            self.spin.setSingleStep(parameter.step)
        # Recompute only when typing is finished; arrows and the slider update live.
        self.spin.setKeyboardTracking(False)
        self.spin.setLocale(QLocale.c())         # "0.70" in both languages, like the formulas
        self.spin.setValue(parameter.default)
        self.slider.setValue(self._index(parameter.default))
        self.slider.valueChanged.connect(self._slider_moved)
        self.spin.valueChanged.connect(self._spin_changed)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)

    def _index(self, value) -> int:
        return round((value - self.parameter.minimum) / self.parameter.step)

    def _slider_moved(self, index: int):
        value = self.parameter.minimum + index * self.parameter.step
        if self.parameter.kind == "int":
            value = int(round(value))
        if value != self.spin.value():
            self.spin.setValue(value)

    def _spin_changed(self, value):
        if self.parameter.odd and int(value) % 2 == 0:
            # Typed even kernel sizes snap to the next valid odd size.
            snapped = int(value) + 1 if int(value) + 1 <= self.parameter.maximum else int(value) - 1
            self.spin.setValue(snapped)
            return
        self.slider.blockSignals(True)
        self.slider.setValue(self._index(value))
        self.slider.blockSignals(False)
        self.valueChanged.emit(value)

    def value(self):
        value = self.spin.value()
        return int(value) if self.parameter.kind == "int" else round(float(value), 4)

    def setValue(self, value):
        self.spin.setValue(value)


class ParameterPanel(QWidget):
    """Controls generated from an operation descriptor."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.form = QFormLayout(self)
        self.form.setContentsMargins(0, 2, 4, 2)
        self.form.setSpacing(6)
        self.form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.operation: Operation | None = None
        self.controls: dict[str, QWidget] = {}
        self.labels: dict[str, QLabel] = {}
        self.language = "en"

    def t(self, text: str) -> str:
        return translate(text, self.language)

    def build(self, operation: Operation | None, values: dict | None = None):
        while self.form.rowCount():
            self.form.removeRow(0)
        self.controls.clear()
        self.labels.clear()
        self.operation = operation
        if operation is None:
            return
        for parameter in operation.parameters:
            if parameter.kind == "bool":
                # A check box carries its own label and needs a single row.
                control = QCheckBox(self.t(parameter.label))
                control.setChecked(parameter.default)
                control.toggled.connect(self._changed)
                self.form.addRow(control)
                self.controls[parameter.name] = control
                self.labels[parameter.name] = control
                continue
            label = QLabel(self.t(parameter.label))
            label.setObjectName("muted")
            if parameter.kind == "choice":
                control = QComboBox()
                for value in parameter.choices:
                    control.addItem(self.t(value), value)
                control.setCurrentIndex(parameter.choices.index(parameter.default))
                control.currentIndexChanged.connect(self._changed)
            else:
                control = NumberControl(parameter)
                control.valueChanged.connect(self._changed)
            self.form.addRow(label, control)
            self.controls[parameter.name] = control
            self.labels[parameter.name] = label
        if values:
            self.set_values(values, emit=False)
        self._update_enabled()

    def _changed(self, *_args):
        self._update_enabled()
        self.changed.emit()

    def _update_enabled(self):
        if self.operation is None:
            return
        values = self.values()
        for parameter in self.operation.parameters:
            enabled = parameter.is_enabled(values)
            self.controls[parameter.name].setEnabled(enabled)
            self.labels[parameter.name].setEnabled(enabled)
            self.controls[parameter.name].setToolTip("" if enabled else self.t("Not used with the current settings"))

    def values(self) -> dict:
        result = {}
        if self.operation is None:
            return result
        for parameter in self.operation.parameters:
            control = self.controls[parameter.name]
            if parameter.kind == "bool":
                result[parameter.name] = control.isChecked()
            elif parameter.kind == "choice":
                result[parameter.name] = control.currentData()
            else:
                result[parameter.name] = control.value()
        return result

    def set_values(self, values: dict, emit: bool = True):
        if self.operation is None:
            return
        for parameter in self.operation.parameters:
            if parameter.name not in values:
                continue
            control = self.controls[parameter.name]
            control.blockSignals(True)
            if parameter.kind == "bool":
                control.setChecked(bool(values[parameter.name]))
            elif parameter.kind == "choice":
                control.setCurrentIndex(parameter.choices.index(values[parameter.name]))
            else:
                control.spin.blockSignals(True)
                control.setValue(values[parameter.name])
                control.spin.blockSignals(False)
                control.slider.blockSignals(True)
                control.slider.setValue(control._index(values[parameter.name]))
                control.slider.blockSignals(False)
            control.blockSignals(False)
        self._update_enabled()
        if emit:
            self.changed.emit()

    def set_language(self, language: str):
        self.language = language
        if self.operation is None:
            return
        for parameter in self.operation.parameters:
            self.labels[parameter.name].setText(self.t(parameter.label))
            if parameter.kind == "choice":
                control = self.controls[parameter.name]
                control.blockSignals(True)
                for index, value in enumerate(parameter.choices):
                    control.setItemText(index, self.t(value))
                control.blockSignals(False)
