"""Step inspector — renders a parameter form for the selected step.

Re-builds itself from the action catalogue every time a new step is
selected.  Emits :pyattr:`stepEdited(dict)` with a fresh copy of the step
whenever any field changes: the step as it was, with the edited field's key
changed and nothing else.  A key the catalogue does not list, a value a menu
does not offer and a number a spin box cannot show are kept as they are
(the Lab Hub's batch audit, pyFLIC's D9).
"""

from __future__ import annotations

import html
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import ui  # noqa: F401 - pyFLIC's choices for the UI kit
from labkit.ui.icons import icon
from labkit.ui.theme import Category, category_color
from .actions import (EXPERIMENT_REGISTRY, Action, Param, Registry, default_mode_for_metric,
                      metric_choices, param_default, unmet, validation_issues)

#: What a parameter's inherit box says, and its tooltip: where the value
#: comes from when the step leaves it out (the Lab Hub's batch audit,
#: pyFLIC's D28).  ``binsize`` is never the script's: it is the Analyze
#: panel's Bin size box when the script runs from the Scripts panel, else 30
#: minutes.  A parameter not named here inherits from nothing, and its box
#: only leaves it out.
INHERIT_TEXT: dict[str, tuple[str, str]] = {
    "slice": ("use the script's Slice",
              "Left out of the step: the script's own slice:, else the whole "
              "recording."),
    "binsize": ("use the Hub's Bin size",
                "Left out of the step: the Analyze panel's Bin size box when the "
                "script runs from the Scripts panel, else 30 minutes (in "
                "run_in_experiments, and so in a Batch Run)."),
}
LEAVE_UNSET: tuple[str, str] = ("leave unset", "Left out of the step.")

#: How a value the step holds, but a menu does not offer, is shown.
AS_WRITTEN = "{} (as written)"


class Inspector(QWidget):
    """Right-hand parameter form for the currently-selected step."""

    stepEdited = pyqtSignal(dict)

    def __init__(self, parent: QWidget | None = None, *,
                 registry: Registry | None = None) -> None:
        super().__init__(parent)
        #: The script level's actions: an Experiment Script's by default.
        self._registry = registry or EXPERIMENT_REGISTRY
        self._experiment_type: str | None = None
        self._current_step: dict[str, Any] | None = None
        self._current_action: Action | None = None
        self._widgets: dict[str, dict[str, Any]] = {}
        self._is_rebuilding = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        title = QLabel("Step parameters", self)
        title.setStyleSheet("font-size: 12pt; font-weight: 600;")
        self._title_row = QHBoxLayout()
        self._title_row.setContentsMargins(0, 0, 0, 0)
        self._title_row.setSpacing(6)
        self._title_row.addWidget(title)
        self._title_row.addStretch(1)
        outer.addLayout(self._title_row)

        # Header card (shows the action name + blurb)
        self._header = QFrame(self)
        self._header.setObjectName("InspectorHeader")
        self._header.setFrameShape(QFrame.Shape.NoFrame)
        hlay = QHBoxLayout(self._header)
        hlay.setContentsMargins(10, 8, 10, 8)
        hlay.setSpacing(8)
        self._hdr_icon = QLabel(self._header)
        self._hdr_icon.setFixedSize(24, 24)
        hlay.addWidget(self._hdr_icon)
        hdr_text_col = QVBoxLayout()
        hdr_text_col.setContentsMargins(0, 0, 0, 0)
        self._hdr_title = QLabel(self._header)
        self._hdr_title.setStyleSheet("font-weight: 600;")
        self._hdr_blurb = QLabel(self._header)
        self._hdr_blurb.setStyleSheet("color: palette(mid); font-size: 9pt;")
        self._hdr_blurb.setWordWrap(True)
        hdr_text_col.addWidget(self._hdr_title)
        hdr_text_col.addWidget(self._hdr_blurb)
        hlay.addLayout(hdr_text_col, 1)
        outer.addWidget(self._header)

        # Scrollable form area
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._form_host = QWidget()
        self._form_lay = QVBoxLayout(self._form_host)
        self._form_lay.setContentsMargins(0, 0, 0, 0)
        self._form_lay.setSpacing(10)
        scroll.setWidget(self._form_host)
        outer.addWidget(scroll, 1)

        # Validation banner
        self._val_lbl = QLabel(self)
        self._val_lbl.setWordWrap(True)
        self._val_lbl.setStyleSheet(
            f"color: {category_color(Category.QC)}; font-size: 9pt;"
        )
        self._val_lbl.setVisible(False)
        outer.addWidget(self._val_lbl)

        self.setMinimumWidth(280)
        self._clear()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_title_widget(self, widget: QWidget) -> None:
        """Add *widget* (the window's help button) right after the pane's
        title.  The pane knows nothing about help; it offers the slot, as
        :meth:`labkit.ui.widgets.Card.add_title_widget` does."""
        self._title_row.insertWidget(self._title_row.count() - 1, widget, 0,
                                     Qt.AlignmentFlag.AlignVCenter)

    def set_experiment_type(self, et: str | None) -> None:
        self._experiment_type = et
        # Metric dropdowns may depend on experiment type; rebuild.
        if self._current_step is not None:
            self.show_step(self._current_step)

    def show_step(self, step: dict[str, Any] | None) -> None:
        self._current_step = step
        self._current_action = self._registry.get(step.get("action", "")) if step else None
        self._rebuild()

    def clear(self) -> None:
        self._clear()

    # ------------------------------------------------------------------
    # Rebuild
    # ------------------------------------------------------------------

    def _clear_form(self) -> None:
        while self._form_lay.count():
            item = self._form_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            sub = item.layout()
            if sub is not None:
                self._drain_layout(sub)

    @staticmethod
    def _drain_layout(lay) -> None:
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            sub = item.layout()
            if sub is not None:
                Inspector._drain_layout(sub)

    def _clear(self) -> None:
        self._widgets.clear()
        self._clear_form()
        self._hdr_icon.clear()
        self._hdr_title.setText("—")
        self._hdr_blurb.setText("Select a step in the canvas to edit its parameters.")
        self._header.setStyleSheet(
            "QFrame#InspectorHeader { border-left: 4px solid palette(mid);"
            " border-radius: 6px; background: palette(alternate-base); }"
        )
        self._val_lbl.setVisible(False)

    def _rebuild(self) -> None:
        self._widgets.clear()
        self._clear_form()
        step = self._current_step
        act = self._current_action
        if step is None or act is None:
            self._clear()
            return

        # Header
        self._hdr_icon.setPixmap(icon(act.icon, category=act.category).pixmap(24, 24))
        self._hdr_title.setText(act.label)
        self._hdr_blurb.setText(act.blurb)
        col = category_color(act.category)
        self._header.setStyleSheet(
            f"QFrame#InspectorHeader {{ border-left: 4px solid {col};"
            f" border-radius: 6px; background: palette(alternate-base); }}"
        )

        self._is_rebuilding = True
        try:
            for p in act.params:
                self._form_lay.addWidget(self._build_param_widget(p, step))
        finally:
            self._is_rebuilding = False

        self._form_lay.addStretch(1)

        # Validation
        issues = _validate(step, act, self._experiment_type, self._registry)
        if issues:
            self._val_lbl.setText("⚠  " + "<br>⚠  ".join(
                html.escape(issue, quote=False) for issue in issues))
            self._val_lbl.setVisible(True)
        else:
            self._val_lbl.setVisible(False)

    def _build_param_widget(self, p: Param, step: dict[str, Any]) -> QWidget:
        container = QFrame()
        container.setFrameShape(QFrame.Shape.NoFrame)
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)

        lbl = QLabel(p.label)
        lbl.setStyleSheet("font-weight: 500;")
        if p.required:
            lbl.setText(p.label + "  *")
            lbl.setToolTip("Required parameter")
        lay.addWidget(lbl)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        widget, getter, setter = self._build_field(p, step)
        row.addWidget(widget, 1)
        if p.unit:
            unit_lbl = QLabel(p.unit)
            unit_lbl.setStyleSheet("color: palette(mid);")
            row.addWidget(unit_lbl)
        lay.addLayout(row)

        inherit_cb: QCheckBox | None = None
        if p.inheritable:
            text, tip = INHERIT_TEXT.get(p.key, LEAVE_UNSET)
            inherit_cb = QCheckBox(text)
            inherit_cb.setToolTip(tip)
            inherit_cb.setChecked(p.key not in step)
            widget.setEnabled(not inherit_cb.isChecked())
            inherit_cb.toggled.connect(
                lambda checked, w=widget, key=p.key: self._on_inherit_toggled(
                    checked, w, key
                )
            )
            lay.addWidget(inherit_cb)

        if p.note:
            note = QLabel(p.note)
            note.setStyleSheet("color: palette(mid); font-size: 9pt;")
            note.setWordWrap(True)
            lay.addWidget(note)

        self._widgets[p.key] = {
            "param": p,
            "widget": widget,
            "get": getter,
            "set": setter,
            "inherit": inherit_cb,
        }
        return container

    def _build_field(self, p: Param, step: dict[str, Any]):
        """Return (widget, getter, setter) for parameter *p*.

        Each field reports its own key when it changes: an edit writes that
        key and leaves the rest of the step as it was (:meth:`_on_field_changed`).
        """
        value = step.get(p.key, param_default(p, self._experiment_type))

        def changed(*_args, key=p.key) -> None:
            self._on_field_changed(key)

        if p.type == "bool":
            w = QCheckBox()
            if value is not None:
                w.setChecked(bool(value))
            w.toggled.connect(changed)
            return w, (lambda: w.isChecked()), (lambda v: w.setChecked(bool(v)))

        if p.type == "int":
            w = QSpinBox()
            w.setRange(*(int(end) for end in _spin_range(p)))
            if value is not None:
                try:
                    w.setValue(int(value))
                except (TypeError, ValueError):
                    pass
            w.valueChanged.connect(changed)
            return w, (lambda: int(w.value())), (lambda v: w.setValue(int(v)))

        if p.type == "float":
            w = QDoubleSpinBox()
            w.setRange(*_spin_range(p))
            w.setDecimals(3)
            if value is not None:
                try:
                    w.setValue(float(value))
                except (TypeError, ValueError):
                    pass
            w.valueChanged.connect(changed)
            return w, (lambda: float(w.value())), (lambda v: w.setValue(float(v)))

        if p.type == "choice":
            w = QComboBox()
            if p.derived_from:
                ## Left out of the step until one is chosen: the runner works
                ## it out from the field it derives from, so a default pinned
                ## here would outlive a change of that field (D9).
                w.addItem(self._derived_label(p, step), userData=None)
            for choice in (p.choices or []):
                w.addItem(choice, userData=choice)
            if value is not None:
                _select_or_show(w, value)
            w.currentIndexChanged.connect(changed)
            return w, (lambda: w.currentData()), (lambda v: _select_by_data(w, v))

        if p.type in ("metric", "well_metric"):
            w = QComboBox()
            is_two_well = "two_well" in (self._experiment_type or ())
            for label, key in metric_choices(p.type, is_two_well):
                w.addItem(label, userData=key)
            if value is not None:
                _select_or_show(w, value)
            w.currentIndexChanged.connect(changed)
            return (
                w,
                (lambda: w.currentData() or ""),
                (lambda v: _select_by_data(w, v)),
            )

        if p.type == "list_str":
            w = QLineEdit()
            if isinstance(value, list):
                w.setText(", ".join(str(x) for x in value))
            elif isinstance(value, str):
                w.setText(value)
            w.setPlaceholderText("item1, item2, item3")
            w.textChanged.connect(changed)
            return (
                w,
                (lambda: _parse_list_str(w.text())),
                (lambda v: w.setText(", ".join(str(x) for x in (v or [])))),
            )

        if p.type == "list_float":
            w = QLineEdit()
            if isinstance(value, list):
                w.setText(", ".join(str(x) for x in value))
            w.setPlaceholderText("1.0, 2.5, 5.0")
            w.textChanged.connect(changed)
            return (
                w,
                (lambda: _parse_list_float(w.text())),
                (lambda v: w.setText(", ".join(str(x) for x in (v or [])))),
            )

        # string fallback
        w = QLineEdit()
        if value is not None:
            w.setText(str(value))
        w.textChanged.connect(changed)
        return w, (lambda: w.text().strip()), (lambda v: w.setText(str(v)))

    @staticmethod
    def _derived_label(p: Param, step: dict[str, Any]) -> str:
        """The first entry of a menu whose default *p* derives from another
        field: what the run will use while nothing is chosen."""
        source = step.get(p.derived_from)
        derived = default_mode_for_metric(source) if isinstance(source, str) else None
        if derived:
            return f"(the {p.derived_from}'s default: {derived})"
        return f"(the {p.derived_from}'s default)"

    # ------------------------------------------------------------------
    # Field change handling
    # ------------------------------------------------------------------

    def _on_inherit_toggled(self, inherited: bool, widget: QWidget, key: str) -> None:
        widget.setEnabled(not inherited)
        self._on_field_changed(key)

    def _on_field_changed(self, key: str) -> None:
        """The field of *key* changed: the step as it was, with that key
        written from its field, or left out when its field is blank or its
        inherit box ticked.

        Nothing else is rewritten (D9): a key the catalogue does not list, a
        value a menu does not offer, a number a spin box cannot show and a
        default the form only displays all stay as the step had them.  The
        one addition is a required parameter the step lacks, written as its
        field shows it, so that the warning it raised goes away on the first
        edit as it always has.
        """
        if self._is_rebuilding or self._current_step is None or self._current_action is None:
            return
        new_step: dict[str, Any] = dict(self._current_step)
        new_step["action"] = self._current_action.action
        missing = [k for k, entry in self._widgets.items()
                   if entry["param"].required and k not in new_step and k != key]
        for name in [key, *missing]:
            entry = self._widgets.get(name)
            if entry is None:
                continue
            inherit_cb = entry["inherit"]
            if inherit_cb is not None and inherit_cb.isChecked():
                new_step.pop(name, None)
                continue
            value = entry["get"]()
            if value is None or value == "" or (isinstance(value, list) and not value):
                new_step.pop(name, None)
            else:
                new_step[name] = value
        self._refresh_derived_labels(key, new_step)
        self._current_step = new_step
        self.stepEdited.emit(new_step)
        # Re-validate.
        issues = _validate(new_step, self._current_action, self._experiment_type,
                           self._registry)
        if issues:
            self._val_lbl.setText("⚠  " + "<br>⚠  ".join(
                html.escape(issue, quote=False) for issue in issues))
            self._val_lbl.setVisible(True)
        else:
            self._val_lbl.setVisible(False)

    def _refresh_derived_labels(self, changed: str, step: dict[str, Any]) -> None:
        """A menu whose default derives from the field *changed* says the
        new default."""
        for entry in self._widgets.values():
            p = entry["param"]
            if p.type == "choice" and p.derived_from == changed:
                entry["widget"].setItemText(0, self._derived_label(p, step))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _spin_range(p: Param) -> tuple[float, float]:
    """A number box's range: the parameter's own (``Param.minimum`` and
    ``maximum``, D16), else as wide as before."""
    low = p.minimum if getattr(p, "minimum", None) is not None else -1_000_000
    high = p.maximum if getattr(p, "maximum", None) is not None else 1_000_000
    return float(low), float(high)


def _select_by_data(combo: QComboBox, value: Any) -> None:
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return


def _select_or_show(combo: QComboBox, value: Any) -> None:
    """Select *value* in *combo*; one the menu does not offer is added as an
    entry of its own, marked as written, so the form shows the step as it is
    and an edit elsewhere keeps it (D9)."""
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return
    combo.addItem(AS_WRITTEN.format(value), userData=value)
    combo.setCurrentIndex(combo.count() - 1)


def _parse_list_str(text: str) -> list[str]:
    return [tok.strip() for tok in text.split(",") if tok.strip()]


def _parse_list_float(text: str) -> list[float]:
    out: list[float] = []
    for tok in text.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            out.append(float(tok))
        except ValueError:
            pass
    return out


def _validate(step: dict[str, Any], act: Action, experiment_type,
              registry: Registry | None = None) -> list[str]:
    """What the step card on the canvas lists (:func:`.actions.validation_issues`),
    so the form and the card agree: an experiment the step does not fit, which
    a run skips, then everything a run refuses."""
    problem = unmet(act.requires, experiment_type)
    return [f"{issue} The step will be skipped at runtime." if issue == problem else issue
            for issue in validation_issues(step, experiment_type=experiment_type,
                                           registry=registry)]
