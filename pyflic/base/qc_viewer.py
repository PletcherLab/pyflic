#!/usr/bin/env python3
"""
FLIC QC Viewer
==============
Interactive PyQt dashboard for loading experiments, viewing QC results, and
managing per-chamber exclusions that are persisted back to ``flic_config.yaml``.

Usage
-----
    pyflic-qc [experiment_dir]

Workflow
--------
1. **Load tab** — enter the experiment directory, time range, and parallelism
   options, then click "Load".  Loading runs in a background thread and its
   progress (stdout from pyflic) is streamed into the log window.  A member
   of a Project loads through the Project, so the Design's ``global:`` is
   inherited exactly as the Hub loads it (ADR-0005) — a member config that
   states no ``global:`` of its own is normal, not an error.  Opened from the
   Hub with a member already loaded, the viewer starts on that experiment
   without re-parsing the DFM CSVs.  When the design declares **Slices**
   (ADR-0020) a Slice menu loads one in place of the time range; its
   exclusions are saved to the Slice's own group.
2. **Feeding Summary tab** — after loading a table of all chambers is shown.
   The "Excl." checkbox in column 0 marks a chamber for exclusion.
3. **DFM N tabs** — one tab per DFM.  The left side shows the usual QC
   sub-tabs (Integrity, with ``Messages.csv`` under the integrity text, Sim.
   Feeding, Bleeding, Raw Signal …, and Program — the Program timeline and
   each well's Paradigm state — for a DFM with firmware 4.0.0 data or a
   ``Program.txt`` section).  The right side shows a narrow "Exclude Wells"
   panel with one checkbox per well (1-12).

4. **Opto Light QC tab** — for an optogenetic experiment only: the
   optogenetic light QC per Linkage Group, the reasons behind each verdict,
   and the *Light explained by licks* figure, computed from the loaded
   experiment (so a Params recompute updates it).  Its buttons tick the
   chambers of failed groups for exclusion; they save nothing.

Exclusion checkboxes are **bidirectionally synchronised**: toggling a chamber
in the Feeding Summary tab updates the corresponding well checkbox in the DFM
tab and vice versa.

"Save Exclusions…" writes the current state to ``remove_chambers.csv`` under a
named exclusion group (ADR-0010) — the group offered by default is the one the
experiment analyzes with, which inside a Project the Design names.  The config
yaml is never written by this app.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

# ── matplotlib backend must be set before any pyplot import ────────────────
## Agg, not QtAgg: every canvas this window embeds is built explicitly
## (Figure() + FigureCanvasQTAgg), which works under any pyplot backend —
## while the QC plotting (write_qc_reports → dfm.plot_raw and friends) runs
## pyplot in worker threads, where a QtAgg figure is a Qt widget created off
## the GUI thread: the "likely fail" matplotlib warns about.
import matplotlib
matplotlib.use("Agg")

import matplotlib.image as mpimg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from PyQt6 import QtCore, QtWidgets
from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QToolButton

_Checked   = Qt.CheckState.Checked
_Unchecked = Qt.CheckState.Unchecked

import shutil
import subprocess

import pandas as pd
import yaml

from . import ui  # noqa: F401 - pyFLIC's choices for the UI kit
from .ui import error_line, status_bar_errors
from .utils import RESULT_CSV_ENCODING, write_result_csv
from labkit.ui.icons import apply_app_identity, icon
from labkit.ui.theme import (
    Category,
    apply_saved_theme,
    category_color,
    resolved_mode,
    toggle_theme,
)
from labkit.ui.widgets import ActionButton, Card, OutputLog, TopBar
from . import slices as slices_mod
from labkit.ui.excepthook import install_excepthook
from labkit.gui_env import run_event_loop, sanitize_input_method_environment
from labkit.ui.widgets import NoWheelComboBox


# ───────────────────────────────────────────────────────────────────────────
# Utility
# ───────────────────────────────────────────────────────────────────────────

def _resolve_cli(name: str, module: str) -> list[str]:
    """Return a command list for *name*, falling back to ``python -m module``."""
    exe = shutil.which(name)
    if exe:
        return [exe]
    return [sys.executable, "-m", module]


# ───────────────────────────────────────────────────────────────────────────
# Qt helpers (display-only table, CSV widget, text widget, PNG widget)
# ───────────────────────────────────────────────────────────────────────────

#: The two problem tiers' cell colours, ``(background, text)``.  The same in
#: both themes, so "light red" and "dark red" in a legend mean what they say
#: and the text stays readable on either surface.
_TIER_COLORS: dict[str, tuple[str, str]] = {
    "light": ("#fecaca", "#7f1d1d"),
    "dark": ("#b91c1c", "#ffffff"),
}


def _tier_swatch(tier: str) -> str:
    """*tier*'s colour as rich text, for a legend."""
    background, text = _TIER_COLORS[tier]
    return (f'<span style="background-color:{background}; color:{text};">'
            f"&nbsp;{tier} red&nbsp;</span>")


def _tier_legend(text: str) -> QtWidgets.QLabel:
    """A wrapped rich-text line above a coloured table, saying what its colours mean."""
    label = QtWidgets.QLabel(text)
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    return label


#: The Sim. Feeding sub-tab's tiers: the share of a chamber's lick samples
#: that registered on both of its wells at once, before the dual-feeding
#: correction.  Of 384 chambers in the lab's recordings to November 2026, six
#: had any, the most 0.8%.
CROSSTALK_LIGHT_SHARE = 0.001
CROSSTALK_DARK_SHARE = 0.01


def crosstalk_tiers(frame: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Row position → ``(tier, why)`` for the chambers of a simultaneous-feeding
    table whose crosstalk deserves a look: at least :data:`CROSSTALK_LIGHT_SHARE`
    of the chamber's lick samples on both wells at once (``"light"``), or
    :data:`CROSSTALK_DARK_SHARE` (``"dark"``).

    Counted before the dual-feeding correction (``Both_pre``), what the wells
    registered, when the table has it; else ``Both``.  The chamber's lick
    samples are ``Licks1 + Licks2 - Both``, as the report's share is.
    """
    out: dict[int, tuple[str, str]] = {}
    for r, (_label, row) in enumerate(frame.iterrows()):
        try:
            first, second, both = (float(row[c]) for c in ("Licks1", "Licks2", "Both"))
        except (KeyError, TypeError, ValueError):
            continue
        try:
            before = float(row["Both_pre"])
        except (KeyError, TypeError, ValueError):
            before = math.nan
        count = both if math.isnan(before) else before
        samples = first + second - both
        if not (samples > 0 and count > 0):
            continue
        share = count / samples
        if share >= CROSSTALK_DARK_SHARE:
            tier = "dark"
        elif share >= CROSSTALK_LIGHT_SHARE:
            tier = "light"
        else:
            continue
        when = "" if math.isnan(before) else ", before the dual-feeding correction"
        out[r] = (tier, f"{count:.0f} of this chamber's {samples:.0f} lick samples "
                        f"({100 * share:.2f}%) registered on both wells at once{when}.  "
                        f"Look at its two wells' baselined traces.")
    return out


def _well_number(label: object) -> int | None:
    """The well a bleeding-matrix label names (``W3Sig``, ``W3Resp`` → 3)."""
    found = re.match(r"W(\d+)", str(label))
    return int(found.group(1)) if found else None


def bleeding_tiers(matrix: pd.DataFrame, feeding_max: dict[int, float],
                   feeding_min: dict[int, float]) -> dict[tuple[int, int], tuple[str, str]]:
    """``(row, column)`` position → ``(tier, why)`` for the off-diagonal cells
    of a bleeding matrix that could change what detection finds at the
    responding well: above its feeding minimum, enough to lengthen a feeding
    event there (``"light"``), or above its feeding threshold, enough to
    register as licks (``"dark"``, the report's bleeding warning).

    *feeding_max* and *feeding_min* map a well number to its threshold and
    minimum; a well missing from them is not judged.  The diagonal, each
    well responding to itself, never is.
    """
    out: dict[tuple[int, int], tuple[str, str]] = {}
    for r, row_label in enumerate(matrix.index):
        signal = _well_number(row_label)
        for c, column_label in enumerate(matrix.columns):
            well = _well_number(column_label)
            if signal is None or well is None or signal == well:
                continue
            value = pd.to_numeric(matrix.iat[r, c], errors="coerce")
            threshold, minimum = feeding_max.get(well), feeding_min.get(well)
            if pd.isna(value) or threshold is None:
                continue
            said = (f"While W{signal}'s signal was above the bleeding cutoff, W{well}'s "
                    f"averaged {float(value):.1f}")
            if value > threshold:
                out[(r, c)] = ("dark", f"{said}: above its feeding threshold "
                                       f"({threshold:g}), so it would register as licks "
                                       f"at W{well}.")
            elif minimum is not None and minimum < threshold and value > minimum:
                out[(r, c)] = ("light", f"{said}: above its feeding minimum ({minimum:g}), "
                                        f"enough to lengthen a feeding event at W{well}, "
                                        f"though below its feeding threshold "
                                        f"({threshold:g}).")
    return out


def _bleeding_legend(feeding_max: dict[int, float], feeding_min: dict[int, float]) -> str:
    """What the Bleeding matrix's colours mean, with the thresholds' values
    when every well shares them."""
    def value(thresholds: dict[int, float]) -> str:
        values = set(thresholds.values())
        return f" ({values.pop():g})" if len(values) == 1 else ""

    if not feeding_max:
        return ("Not coloured: the feeding thresholds of this DFM's wells are not known "
                "(load the experiment to see them).")
    light = [w for w, m in feeding_min.items() if w in feeding_max and m < feeding_max[w]]
    parts = []
    if light:
        parts.append(f"{_tier_swatch('light')} above its feeding minimum"
                     f"{value({w: feeding_min[w] for w in light})}, enough to lengthen a "
                     f"feeding event")
    parts.append(f"{_tier_swatch('dark')} above its feeding threshold{value(feeding_max)}, "
                 f"so it would register as licks")
    return ("Off the diagonal, a well's mean signal while another well's is above the "
            "bleeding cutoff: " + "; ".join(parts) + ".  Hover a coloured cell for its "
            "numbers.")


def _crosstalk_legend() -> str:
    """What the Sim. Feeding table's colours mean."""
    return (f"A chamber's lick samples that registered on both wells at once (Both_pre, "
            f"before the dual-feeding correction): {_tier_swatch('light')} "
            f"{100 * CROSSTALK_LIGHT_SHARE:g}% or more, worth a look at its baselined "
            f"traces; {_tier_swatch('dark')} {100 * CROSSTALK_DARK_SHARE:g}% or more.  "
            f"Hover a coloured row for its numbers.")


class _MarkedDelegate(QtWidgets.QStyledItemDelegate):
    """Lets a coloured cell's own background show on an alternate row: the
    theme's stylesheet paints alternate rows over it otherwise."""

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt's name
        super().initStyleOption(option, index)
        if index.data(Qt.ItemDataRole.BackgroundRole) is not None:
            option.features &= ~QtWidgets.QStyleOptionViewItem.ViewItemFeature.Alternate


class _DfTableWidget(QtWidgets.QTableWidget):
    """Display a pandas DataFrame as a read-only QTableWidget."""

    def __init__(self, df: pd.DataFrame, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setItemDelegate(_MarkedDelegate(self))
        self._populate(df)

    def mark(self, row: int, column: int | None, tier: str, why: str) -> None:
        """Colour a cell, or with *column* ``None`` its whole row, *tier* red
        (:data:`_TIER_COLORS`), with *why* as the tooltip."""
        background, text = _TIER_COLORS[tier]
        for c in range(self.columnCount()) if column is None else (column,):
            item = self.item(row, c)
            if item is not None:
                item.setBackground(QColor(background))
                item.setForeground(QColor(text))
                item.setToolTip(why)

    def _populate(self, df: pd.DataFrame) -> None:
        self.setRowCount(len(df))
        self.setColumnCount(len(df.columns))
        self.setHorizontalHeaderLabels([str(c) for c in df.columns])
        self.setVerticalHeaderLabels([str(i) for i in df.index])
        for r in range(len(df)):
            for c, col in enumerate(df.columns):
                val = df.iat[r, c]
                text = f"{val:.4g}" if isinstance(val, float) else str(val)
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )
                self.setItem(r, c, item)
        self.resizeColumnsToContents()
        self.resizeRowsToContents()


def _csv_widget(path: Path) -> QtWidgets.QWidget:
    """Load a CSV and return a table widget, or an error label."""
    w = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(w)
    layout.setContentsMargins(8, 8, 8, 8)
    if path.exists():
        try:
            df = pd.read_csv(path, index_col=0, encoding=RESULT_CSV_ENCODING)
            layout.addWidget(_DfTableWidget(df))
        except Exception as exc:
            layout.addWidget(QtWidgets.QLabel(f"Could not load {path.name}:\n{exc}"))
    else:
        layout.addWidget(QtWidgets.QLabel(f"File not found:\n{path.name}"))
    return w


def _text_widget(path: Path) -> QtWidgets.QWidget:
    """Display a plain-text file in a read-only text area."""
    w = QtWidgets.QTextEdit()
    w.setReadOnly(True)
    if path.exists():
        w.setPlainText(path.read_text(encoding="utf-8", errors="replace"))
    else:
        w.setPlainText(f"File not found: {path.name}")
    return w


def _png_widget(path: Path) -> QtWidgets.QWidget:
    """Embed a PNG as a matplotlib image canvas with pan/zoom toolbar."""
    w = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    if not path.exists():
        layout.addWidget(QtWidgets.QLabel(f"Image not found:\n{path.name}"))
        return w
    try:
        img = mpimg.imread(str(path))
        fig = Figure(tight_layout=True)
        ax = fig.add_subplot(111)
        ax.imshow(img)
        ax.axis("off")
        canvas = FigureCanvasQTAgg(fig)
        canvas.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )
        toolbar = NavigationToolbar2QT(canvas, w)
        layout.addWidget(toolbar)
        layout.addWidget(canvas)
    except Exception as exc:
        layout.addWidget(QtWidgets.QLabel(f"Could not render image:\n{exc}"))
    return w


# ───────────────────────────────────────────────────────────────────────────
# Selectable table widget (feeding summary + exclusion checkboxes)
# ───────────────────────────────────────────────────────────────────────────

#: Where a sortable cell keeps the value it sorts by, and where an Excl.
#: checkbox keeps its row of the data frame.
_SORT_ROLE = Qt.ItemDataRole.UserRole
_ROW_ROLE = Qt.ItemDataRole.UserRole + 1


def _sort_key(value: object) -> float | str | None:
    """What a cell sorts by: a number as a number, text case-blind, and
    ``None`` for a blank (NaN, NA, None or empty text)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value.casefold() if value.strip() else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).casefold()


def _sorting_descending(item: QtWidgets.QTableWidgetItem) -> bool:
    table = item.tableWidget()
    return (table is not None and table.horizontalHeader().sortIndicatorOrder()
            == Qt.SortOrder.DescendingOrder)


class _SortItem(QtWidgets.QTableWidgetItem):
    """A cell that sorts by its value (:func:`_sort_key`), not its text:
    numbers as numbers, then text, and blanks last in either direction."""

    def __init__(self, text: str, value: object) -> None:
        super().__init__(text)
        self.setData(_SORT_ROLE, _sort_key(value))

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        a, b = self.data(_SORT_ROLE), other.data(_SORT_ROLE)
        if a is None or b is None:
            if (a is None) == (b is None):
                return False
            ## Qt sorts descending by asking whether other < self, so a blank
            ## is the smallest then and the largest ascending: last both ways.
            return (a is None) == _sorting_descending(self)
        if isinstance(a, str) != isinstance(b, str):
            return not isinstance(a, str)
        return a < b


class _CheckItem(QtWidgets.QTableWidgetItem):
    """An Excl. checkbox: it sorts ticked after unticked, and keeps the row
    of the data frame it belongs to (``_ROW_ROLE``), wherever sorting moves it."""

    def __lt__(self, other: QtWidgets.QTableWidgetItem) -> bool:
        return (self.checkState() == _Checked) < (other.checkState() == _Checked)


class _SelectableTableWidget(QtWidgets.QTableWidget):
    """
    A read-only ``QTableWidget`` that prepends an "Excl." checkbox column.

    Checked = excluded.  Rows listed in *pre_checked* start checked.
    Emits ``row_exclusion_changed(row, is_excluded)`` when the user toggles a
    checkbox.  The programmatic setter :meth:`set_row_excluded` is signal-
    silent (uses ``blockSignals``).

    Clicking a column header sorts the rows by it, and again reverses them.
    Every *row* this class takes or gives is a row of the data frame, not of
    the screen, so exclusions follow their chamber wherever sorting moves it.
    """

    row_exclusion_changed = pyqtSignal(int, bool)

    def __init__(
        self,
        df: pd.DataFrame,
        pre_checked: list[int] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._df = df
        self._pre_checked: set[int] = set(pre_checked or [])
        ## The Excl. checkbox of each data-frame row, by its position.
        self._checks: list[QtWidgets.QTableWidgetItem] = []
        self.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self._populate()

    def _populate(self) -> None:
        cols = ["Excl."] + [str(c) for c in self._df.columns]
        self.setColumnCount(len(cols))
        self.setRowCount(len(self._df))
        self.setHorizontalHeaderLabels(cols)

        _checkable = Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
        _readonly  = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        _align_r   = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

        self.blockSignals(True)
        for r in range(len(self._df)):
            # Col 0: exclusion checkbox
            chk = _CheckItem()
            chk.setFlags(_checkable)
            chk.setCheckState(_Checked if r in self._pre_checked else _Unchecked)
            chk.setData(_ROW_ROLE, r)
            self.setItem(r, 0, chk)
            self._checks.append(chk)

            # Remaining cols: data (read-only)
            for c, col in enumerate(self._df.columns):
                val = self._df.iat[r, c]
                text = f"{val:.4g}" if isinstance(val, float) else str(val)
                item = _SortItem(text, val)
                item.setFlags(_readonly)
                item.setTextAlignment(_align_r)
                self.setItem(r, c + 1, item)
        self.blockSignals(False)

        self.resizeColumnsToContents()
        self.resizeRowsToContents()
        self.itemChanged.connect(self._on_item_changed)
        ## Sorting on, in the order given (DFM, then chamber) until a header
        ## is clicked: no sort indicator, so enabling it sorts nothing.
        self.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.setSortingEnabled(True)

    # ------------------------------------------------------------------

    def sort_state(self) -> tuple[str, Qt.SortOrder] | None:
        """The header the rows are sorted by and the order, or ``None``."""
        section = self.horizontalHeader().sortIndicatorSection()
        item = self.horizontalHeaderItem(section) if 0 <= section < self.columnCount() else None
        return None if item is None else (item.text(), self.horizontalHeader().sortIndicatorOrder())

    def sort_by(self, state: tuple[str, Qt.SortOrder] | None) -> None:
        """Sort by the header :meth:`sort_state` named, if this table has it."""
        if state is None:
            return
        name, order = state
        for c in range(self.columnCount()):
            item = self.horizontalHeaderItem(c)
            if item is not None and item.text() == name:
                self.sortByColumn(c, order)
                return

    def _on_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() == 0:
            row = item.data(_ROW_ROLE)
            if row is not None:
                self.row_exclusion_changed.emit(int(row), item.checkState() == _Checked)

    def set_row_excluded(self, row: int, excluded: bool) -> None:
        """Set the exclusion state of data-frame *row* without emitting
        ``row_exclusion_changed``."""
        if 0 <= row < len(self._checks):
            self.blockSignals(True)
            self._checks[row].setCheckState(_Checked if excluded else _Unchecked)
            self.blockSignals(False)

    def set_all_checked(self, checked: bool) -> None:
        """Mark all rows as excluded (``True``) or included (``False``) silently."""
        state = _Checked if checked else _Unchecked
        self.blockSignals(True)
        for item in self._checks:
            item.setCheckState(state)
        self.blockSignals(False)

    def excluded_rows(self) -> list[int]:
        """The data-frame rows ticked, in the frame's order."""
        return [r for r, item in enumerate(self._checks) if item.checkState() == _Checked]

    def excluded_dataframe(self) -> pd.DataFrame:
        return self._df.iloc[self.excluded_rows()].copy()

    def included_dataframe(self) -> pd.DataFrame:
        excl = set(self.excluded_rows())
        keep = [r for r in range(len(self._df)) if r not in excl]
        return self._df.iloc[keep].copy()


# ───────────────────────────────────────────────────────────────────────────
# Stdout redirect — forwards print() output from a worker thread to a Qt signal
# ───────────────────────────────────────────────────────────────────────────

class _LogRedirect:
    """Context manager: replaces ``sys.stdout`` with a callback-based writer."""

    def __init__(self, callback):
        self._callback = callback

    def write(self, text: str) -> int:
        if text:
            self._callback(text)
        return len(text)

    def flush(self) -> None:
        pass

    def __enter__(self):
        self._orig = sys.stdout
        sys.stdout = self
        return self

    def __exit__(self, *_):
        sys.stdout = self._orig


# ───────────────────────────────────────────────────────────────────────────
# Background load worker
# ───────────────────────────────────────────────────────────────────────────

class _LoadWorker(QtCore.QObject):
    """Loads an experiment on a background thread, emitting progress and result signals."""

    finished = pyqtSignal(object)   # experiment
    errored  = pyqtSignal(str)      # error message
    logged   = pyqtSignal(str)      # stdout text

    def __init__(
        self,
        experiment_dir: Path,
        range_minutes: tuple[float, float],
        parallel: bool,
        parent: QtCore.QObject | None = None,
        *,
        slice_name: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._experiment_dir  = experiment_dir
        self._range_minutes = range_minutes
        self._parallel     = parallel
        #: A Slice the design declares (ADR-0020), loaded in place of the
        #: time range: it states its own minutes.
        self._slice_name   = slice_name

    def run(self) -> None:
        from . import project as project_mod
        from .yaml_config import load_experiment_yaml

        ## Exclusions are what the viewer exists to decide, so none is
        ## applied (exclusion_group=None).  The experiment still names the
        ## group its removals are written to: a Slice's own, else the
        ## design's (global.exclusion_group).
        if self._slice_name is not None:
            window: dict = {"slice": self._slice_name}
        else:
            window = {"range_minutes": self._range_minutes}
        with _LogRedirect(self.logged.emit):
            try:
                exp_dir = Path(self._experiment_dir)
                parent = exp_dir.parent
                if self._slice_name is not None:
                    print(f"Loading Slice {self._slice_name}.", flush=True)
                if project_mod.is_project_dir(parent) \
                        and not project_mod.is_project_dir(exp_dir):
                    ## A member loads through its Project so the Design's
                    ## global: is inherited (ADR-0005) — loading the config
                    ## directly fails on a member that states no global of
                    ## its own, which is the normal case.
                    print(f"Member of Project {parent.name} — loading "
                          "through the Project design.", flush=True)
                    project = project_mod.Project(str(parent))
                    exp = project.load_member(
                        exp_dir.name,
                        parallel=self._parallel,
                        exclusion_group=None,
                        **window,
                    )
                else:
                    exp = load_experiment_yaml(
                        self._experiment_dir,
                        parallel=self._parallel,
                        exclusion_group=None,
                        **window,
                    )
                print("Writing QC reports...", flush=True)
                exp.write_qc_reports()
                # Print integrity report text for each DFM
                qc = exp.qc_results or {}
                for dfm_id in sorted(qc.keys()):
                    text = qc[dfm_id].get("integrity_text")
                    if text:
                        print(f"\n--- DFM {dfm_id} integrity report ---", flush=True)
                        print(text, flush=True)
                self.finished.emit(exp)
            except Exception as exc:
                self.errored.emit(str(exc))


class _QCWorker(QtCore.QObject):
    """Runs ``write_qc_reports`` on an already-loaded experiment.

    The point of the Hub handoff is skipping the re-load; this is the other
    half — computing the QC bundle in the viewer so the plots appear without
    a round-trip back to the Hub.
    """

    finished = pyqtSignal(object)   # qc directory (Path)
    errored  = pyqtSignal(str)      # error message
    logged   = pyqtSignal(str)      # stdout text

    def __init__(self, exp, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._exp = exp

    def run(self) -> None:
        with _LogRedirect(self.logged.emit):
            try:
                out = self._exp.write_qc_reports()
                self.finished.emit(out)
            except Exception as exc:  # noqa: BLE001
                self.errored.emit(str(exc))


# ───────────────────────────────────────────────────────────────────────────
# Slices (ADR-0020)
# ───────────────────────────────────────────────────────────────────────────

def _declared_slices(experiment_dir: Path) -> list:
    """The Slices *experiment_dir* can be loaded as: its Project design's for
    a member, its own ``flic_config.yaml``'s otherwise — none when neither
    reads, or under a type that has no Slices.  Read before any load, so the
    menu offers what the Load button can do."""
    from . import experiment_types
    from . import project as project_mod

    exp_dir = Path(experiment_dir)
    try:
        parent = exp_dir.parent
        if project_mod.is_project_dir(parent) and not project_mod.is_project_dir(exp_dir):
            return list(project_mod.Project(str(parent)).slices)
        from .layout import config_path

        config = yaml.safe_load(Path(config_path(exp_dir)).read_text(encoding="utf-8"))
        g = dict((config or {}).get("global") or {})
        etype = experiment_types.get_experiment_type(g.get("experiment_type"), exp_dir)
        return slices_mod.usable_slices(g, etype)
    except Exception:  # noqa: BLE001 - no readable design, no Slices to offer
        return []


def _slices_of(exp) -> list:
    """The Slices a loaded experiment's design declares that it can run."""
    g = getattr(exp, "global_config", None)
    if not isinstance(g, dict):
        return []
    return slices_mod.usable_slices(g, getattr(exp, "experiment_type", None))


def _slice_of(exp):
    """The :class:`~pyflic.base.slices.Slice` *exp* was loaded as, or ``None``
    for the whole recording."""
    found = getattr(exp, "slice", None)
    return found if isinstance(found, slices_mod.Slice) else None


# ───────────────────────────────────────────────────────────────────────────
# Load tab
# ───────────────────────────────────────────────────────────────────────────

class LoadTab(QtWidgets.QWidget):
    """
    Form for loading an experiment.

    Emits ``experiment_loaded(exp)`` on the main thread after a successful
    background load.
    """

    experiment_loaded = pyqtSignal(object)

    def __init__(self, experiment_dir: Path, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._experiment_dir = experiment_dir
        self._thread: QtCore.QThread | None = None
        self._worker: _LoadWorker | None = None
        self._build()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        # ── Settings card ─────────────────────────────────────────────
        settings_card = Card("Load Experiment", Category.LOAD)
        _add_card_help(settings_card, "app-qc-viewer#the-load-tab")
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        form.setContentsMargins(0, 0, 0, 0)

        self._project_edit = QtWidgets.QLineEdit(str(self._experiment_dir))
        browse_btn = ActionButton("Browse…", Category.TOOLS, icon_name="browse")
        browse_btn.setMaximumWidth(110)
        browse_btn.clicked.connect(self._browse_project)
        dir_row = QtWidgets.QHBoxLayout()
        dir_row.setContentsMargins(0, 0, 0, 0)
        dir_row.addWidget(self._project_edit, stretch=1)
        dir_row.addWidget(browse_btn)
        form.addRow("Experiment directory:", dir_row)
        ## A typed path has no signal of its own until it is finished.
        self._project_edit.editingFinished.connect(self._refresh_slice_choices)

        # ── Slice ─────────────────────────────────────────────────────
        ## A Slice the design declares (ADR-0020) loads as itself — its own
        ## minutes and its own exclusion group, the one Save Exclusions…
        ## then offers — in place of the time range below, which stays for
        ## a window of the whole recording picked by hand.  The row is
        ## hidden while the design declares none.
        self._form = form
        ## The wheel scrolls the form, never the Slice.
        self._slice_combo = NoWheelComboBox()
        self._slice_combo.addItem(slices_mod.WHOLE_RECORDING_LABEL, None)
        self._slice_combo.setToolTip(
            "Load the whole recording, or a Slice the design declares: its "
            "own minutes, and its own exclusion group, which Save "
            "Exclusions… writes to.")
        form.addRow("Slice:", self._slice_combo)

        # ── Time range ────────────────────────────────────────────────
        self._start_spin = QtWidgets.QDoubleSpinBox()
        self._start_spin.setRange(0.0, 100_000.0)
        self._start_spin.setDecimals(1)
        self._start_spin.setValue(0.0)
        self._start_spin.setSuffix(" min")

        self._end_spin = QtWidgets.QDoubleSpinBox()
        self._end_spin.setRange(0.0, 100_000.0)
        self._end_spin.setDecimals(1)
        self._end_spin.setValue(0.0)
        self._end_spin.setSuffix(" min  (0 = load all)")

        form.addRow("Start time:", self._start_spin)
        form.addRow("End time:",   self._end_spin)
        self._slice_combo.currentIndexChanged.connect(self._sync_range_spins)
        self._refresh_slice_choices()

        # ── Parallel ──────────────────────────────────────────────────
        self._parallel_cb = QtWidgets.QCheckBox("Load DFMs in parallel")
        self._parallel_cb.setChecked(True)
        form.addRow("", self._parallel_cb)

        settings_card.add_body(form)
        root.addWidget(settings_card)

        # ── Action buttons row ────────────────────────────────────────
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(6)

        self._load_btn = ActionButton("Load", Category.LOAD, icon_name="load", primary=True)
        self._load_btn.setFixedWidth(130)
        self._load_btn.clicked.connect(self._on_load_clicked)
        btn_row.addWidget(self._load_btn)

        edit_cfg_btn = ActionButton("Edit Config", Category.TOOLS, icon_name="config")
        edit_cfg_btn.setToolTip("Open flic_config.yaml in the pyflic-config editor")
        edit_cfg_btn.clicked.connect(self._on_edit_config)
        btn_row.addWidget(edit_cfg_btn)

        reload_cfg_btn = ActionButton("Reload Config", Category.NEUTRAL, icon_name="open")
        reload_cfg_btn.setToolTip("Re-read flic_config.yaml and show a summary in the log")
        reload_cfg_btn.clicked.connect(self._on_reload_config)
        btn_row.addWidget(reload_cfg_btn)

        self._status_label = QtWidgets.QLabel("Ready.")
        btn_row.addWidget(self._status_label, stretch=1)
        root.addLayout(btn_row)

        # ── Progress bar ──────────────────────────────────────────────
        self._progress = QtWidgets.QProgressBar()
        self._progress.setRange(0, 0)   # indeterminate
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        # ── Log window ────────────────────────────────────────────────
        self._log = OutputLog()
        root.addWidget(self._log, stretch=1)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse_project(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select experiment directory", str(self._experiment_dir)
        )
        if d:
            self._project_edit.setText(d)
            self._refresh_slice_choices()

    def _current_experiment_dir(self) -> Path:
        return Path(self._project_edit.text().strip()).expanduser().resolve()

    # ── Slices (ADR-0020) ─────────────────────────────────────────────

    def selected_slice(self) -> str | None:
        """The Slice the Load button loads; ``None`` is the whole recording."""
        data = self._slice_combo.currentData()
        return data if isinstance(data, str) and data else None

    def set_slices(self, declared: list, selected: str | None = None) -> None:
        """Offer the whole recording and *declared*, choosing *selected*
        (else keeping the choice, while it is still offered)."""
        keep = selected if selected is not None else self.selected_slice()
        combo = self._slice_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(slices_mod.WHOLE_RECORDING_LABEL, None)
            for item in declared:
                combo.addItem(item.label(), item.name)
            index = combo.findData(keep) if keep is not None else 0
            combo.setCurrentIndex(max(index, 0))
        finally:
            combo.blockSignals(False)
        self._form.setRowVisible(combo, bool(declared))
        self._sync_range_spins()

    def show_loaded(self, exp) -> None:
        """Show the Slice *exp* was loaded as — the Hub hands over the Slice
        it shows — so Load reloads the same one."""
        loaded = _slice_of(exp)
        declared = _slices_of(exp) or _declared_slices(self._current_experiment_dir())
        self.set_slices(declared, None if loaded is None else loaded.name)
        if loaded is None:
            ## set_slices keeps a choice it is not told to change.
            self._slice_combo.setCurrentIndex(0)

    def _refresh_slice_choices(self) -> None:
        self.set_slices(_declared_slices(self._current_experiment_dir()))

    def _sync_range_spins(self, *_args) -> None:
        """The time range is the whole recording's: a Slice states its own."""
        whole = self.selected_slice() is None
        for spin in (self._start_spin, self._end_spin):
            spin.setEnabled(whole)
            spin.setToolTip("" if whole else
                            "A Slice loads its own minutes.  Choose Whole recording "
                            "to load a window of your own.")

    def _on_edit_config(self) -> None:
        """Launch pyflic-config in the current experiment directory."""
        p = self._current_experiment_dir()
        if not p.is_dir():
            self._status_label.setText(f"Not a directory: {p}")
            return
        cmd = _resolve_cli("pyflic-config", "pyflic.base.config_editor")
        try:
            subprocess.Popen(cmd, cwd=str(p))   # noqa: S603
            self._status_label.setText(f"Launched pyflic-config in {p.name}/")
        except OSError as exc:
            self._status_label.setText(f"Could not launch pyflic-config: {exc}")

    def _on_reload_config(self) -> None:
        """Re-read flic_config.yaml and print a summary to the log.

        Read as a load reads it: the config the folder's layout names (its
        own, or its recording's through ``flic_member.yaml``), a ``dfms:``
        written as a list or keyed by DFM id, and for a Project's member the
        design's ``global:`` with the member's own keys on top.  The Chamber
        Layout is the one the Experiment Type gives; exclusions live in
        ``remove_chambers.csv``, not here.  Nothing loaded changes.
        """
        p = self._current_experiment_dir()
        from . import analysis_settings
        from . import experiment_types as _experiment_types
        from .layout import config_path as _config_path
        from .project import design_for_member

        config_path = Path(_config_path(p))
        if not config_path.exists():
            self._append_log(f"[Reload] flic_config.yaml not found in {p}")
            return
        try:
            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            self._append_log(f"[Reload] Could not parse flic_config.yaml: {exc}")
            return
        if not isinstance(cfg, dict):
            self._append_log(f"[Reload] {config_path} is not a mapping at its top")
            return

        own = analysis_settings.stated_global(cfg.get("global"))
        design_global, project_yaml = design_for_member(p)
        merged = dict(design_global or {})
        merged.update(own)

        def where(key: str) -> str:
            if key in own or not design_global or key not in design_global:
                return ""
            return "  (from the Project's design)"

        type_name = merged.get("experiment_type")
        try:
            exp_type = _experiment_types.get_experiment_type(type_name, p)
            layout = exp_type.resolve_chamber_layout(merged)
        except Exception as exc:  # noqa: BLE001 - a summary, not a check
            layout = f"(unknown: {exc})"
        params = merged.get("params", merged.get("parameters")) or {}
        params = params if isinstance(params, dict) else {}
        layout_from = "chamber_layout" if "chamber_layout" in merged else "experiment_type"
        own_params = own.get("params", own.get("parameters")) or {}
        own_params = own_params if isinstance(own_params, dict) else {}

        nodes = cfg.get("dfms", cfg.get("DFMs")) or []
        if isinstance(nodes, dict):
            dfms = [(key, node) for key, node in nodes.items()]
        elif isinstance(nodes, list):
            dfms = [((node.get("id", node.get("ID", "?")) if isinstance(node, dict) else "?"),
                     node) for node in nodes]
        else:
            dfms = []

        lines = [f"[Reload] {config_path}"]
        if project_yaml:
            lines.append(f"  design          : {project_yaml}")
        lines += [
            f"  experiment_type : {type_name if type_name else '(not set: Custom)'}"
            f"{where('experiment_type')}",
            f"  chamber_layout  : {layout}{where(layout_from)}",
            f"  pi_direction    : {params.get('pi_direction', '(not set)')}"
            f"{'' if 'pi_direction' in own_params or 'pi_direction' not in params else where('params')}",
            f"  DFMs defined    : {len(dfms)}",
        ]
        for dfm_id, node in dfms:
            if not isinstance(node, dict):
                continue
            chambers = node.get("chambers", {}) or {}
            n_ch = len(chambers) if isinstance(chambers, (dict, list)) else 0
            dfm_params = node.get("params") or {}
            side = (dfm_params.get("pi_direction")
                    if isinstance(dfm_params, dict) else None)
            extra = f"  pi_direction: {side}" if side else ""
            lines.append(f"    DFM {dfm_id}: {n_ch} chamber(s){extra}")

        self._append_log("\n".join(lines))
        self._status_label.setText("Config reloaded — see log.")

    def _on_load_clicked(self) -> None:
        experiment_dir = self._current_experiment_dir()
        if not experiment_dir.is_dir():
            self._status_label.setText(f"Not a directory: {experiment_dir}")
            return

        self._experiment_dir = experiment_dir
        range_minutes = (float(self._start_spin.value()), float(self._end_spin.value()))
        parallel = self._parallel_cb.isChecked()
        slice_name = self.selected_slice()

        self._log.clear()
        self._status_label.setText("Loading…" if slice_name is None
                                   else f"Loading Slice {slice_name}…")
        self._load_btn.setEnabled(False)
        self._progress.setVisible(True)

        self._worker = _LoadWorker(experiment_dir, range_minutes, parallel,
                                   slice_name=slice_name)
        self._thread = QtCore.QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.logged.connect(self._append_log)
        self._worker.finished.connect(self._on_finished)
        self._worker.errored.connect(self._on_errored)
        self._worker.finished.connect(self._thread.quit)
        self._worker.errored.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _append_log(self, text: str) -> None:
        self._log.append_line(text)

    def _on_finished(self, exp) -> None:
        self._progress.setVisible(False)
        self._load_btn.setEnabled(True)
        self._status_label.setText("Loaded successfully.")
        self.experiment_loaded.emit(exp)

    def _on_errored(self, msg: str) -> None:
        self._progress.setVisible(False)
        self._load_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        self._log.append_line(f"\n[ERROR] {msg}")


# ───────────────────────────────────────────────────────────────────────────
# Feeding Summary tab
# ───────────────────────────────────────────────────────────────────────────

class FeedingSummaryTab(QtWidgets.QWidget):
    """
    Displays the feeding summary as a table with an "Excl." checkbox column.

    Checked = excluded.  Pre-checks rows whose ``(DFM, Chamber)`` pair appears
    in *excluded_by_dfm*.

    Emits ``exclusion_changed(dfm_id, chamber, is_excluded)`` when the user
    toggles a row.  Provides :meth:`set_chamber_excluded` for the reverse
    (DFM-tab → Feeding Summary) sync; that setter is signal-silent.
    """

    exclusion_changed      = pyqtSignal(int, int, bool)  # dfm_id, chamber, excluded
    auto_filter_requested  = pyqtSignal()
    view_criteria_requested = pyqtSignal()
    save_requested         = pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._df: pd.DataFrame | None = None
        self._table: _SelectableTableWidget | None = None
        self._root = QtWidgets.QVBoxLayout(self)
        self._root.setContentsMargins(8, 8, 8, 8)

    # ------------------------------------------------------------------

    def populate(
        self,
        df: pd.DataFrame,
        excluded_by_dfm: dict[int, list[int]] | None = None,
    ) -> None:
        """Populate (or re-populate) the table from *df*, sorted as the table
        it replaces was."""
        sort = self._table.sort_state() if self._table is not None else None
        # Clear any existing content
        while self._root.count():
            item = self._root.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # Sort by DFM then Chamber before display
        sort_cols = [c for c in ("DFM", "Chamber") if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols, ascending=True)
        self._df = df.reset_index(drop=True)

        # Determine pre-checked rows
        pre_checked: list[int] = []
        if excluded_by_dfm:
            for r in range(len(self._df)):
                row = self._df.iloc[r]
                dfm_id  = int(row.get("DFM",     -1)) if "DFM"     in self._df.columns else -1
                chamber = int(row.get("Chamber", -1)) if "Chamber" in self._df.columns else -1
                if dfm_id >= 0 and chamber in (excluded_by_dfm.get(dfm_id) or []):
                    pre_checked.append(r)

        self._table = _SelectableTableWidget(self._df, pre_checked=pre_checked)
        self._table.row_exclusion_changed.connect(self._on_row_changed)
        self._table.sort_by(sort)
        self._table.horizontalHeader().setToolTip(
            "Click a column header to sort the rows by it; click again to reverse.")

        # Button bar
        btn_bar = QtWidgets.QHBoxLayout()
        btn_bar.setSpacing(6)
        mark_all_btn = ActionButton("Mark All Excluded", Category.QC, icon_name="stop")
        mark_all_btn.clicked.connect(lambda: self._set_all_and_sync(True))
        clear_all_btn = ActionButton("Clear All", Category.LOAD, icon_name="new")
        clear_all_btn.clicked.connect(lambda: self._set_all_and_sync(False))
        auto_filter_btn = ActionButton("Auto Filter", Category.QC, icon_name="qc")
        auto_filter_btn.setToolTip(
            "Apply the auto-removal cutoffs under global.constants in flic_config.yaml, "
            "or for a Project's member under design.global.constants in project.yaml "
            "(or the type's defaults), to tick the chambers that fail them."
        )
        auto_filter_btn.clicked.connect(self.auto_filter_requested)
        criteria_btn = ActionButton("View Criteria", Category.TOOLS, icon_name="info")
        criteria_btn.setToolTip("Show the criteria used by the last Auto Filter run.")
        criteria_btn.clicked.connect(self.view_criteria_requested)
        export_btn = ActionButton("Export CSV…", Category.ANALYZE, icon_name="csv")
        export_btn.clicked.connect(self._export_included)
        save_btn = ActionButton("Save Exclusions…", Category.LOAD, icon_name="save")
        save_btn.setToolTip(
            "Save the current exclusion state to remove_chambers.csv under a named group."
        )
        save_btn.clicked.connect(self.save_requested)
        btn_bar.addWidget(mark_all_btn)
        btn_bar.addWidget(clear_all_btn)
        btn_bar.addWidget(auto_filter_btn)
        btn_bar.addWidget(criteria_btn)
        btn_bar.addWidget(export_btn)
        btn_bar.addWidget(save_btn)
        help_btn = _help_button(
            "app-qc-viewer#the-feeding-summary-tab",
            "The Feeding Summary tab: its columns, exclusions and Auto Filter")
        if help_btn is not None:
            btn_bar.addWidget(help_btn)
        btn_bar.addStretch()

        self._root.addLayout(btn_bar)
        self._root.addWidget(self._table, stretch=1)

    def _set_all_and_sync(self, excluded: bool) -> None:
        """Set all rows to *excluded* and propagate the change to DFM tabs."""
        if self._table is None or self._df is None:
            return
        self._table.set_all_checked(excluded)
        for r in range(len(self._df)):
            row     = self._df.iloc[r]
            dfm_id  = int(row.get("DFM",     -1)) if "DFM"     in self._df.columns else -1
            chamber = int(row.get("Chamber", -1)) if "Chamber" in self._df.columns else -1
            if dfm_id >= 0 and chamber >= 0:
                self.exclusion_changed.emit(dfm_id, chamber, excluded)

    def set_chamber_excluded(self, dfm_id: int, chamber: int, excluded: bool) -> None:
        """Programmatically set the exclusion state of a (DFM, Chamber) row (signal-silent)."""
        if self._df is None or self._table is None:
            return
        for r in range(len(self._df)):
            row = self._df.iloc[r]
            rd  = int(row.get("DFM",     -1)) if "DFM"     in self._df.columns else -1
            rc  = int(row.get("Chamber", -1)) if "Chamber" in self._df.columns else -1
            if rd == dfm_id and rc == chamber:
                self._table.set_row_excluded(r, excluded)
                return

    def _on_row_changed(self, row: int, excluded: bool) -> None:
        if self._df is None:
            return
        r       = self._df.iloc[row]
        dfm_id  = int(r.get("DFM",     -1)) if "DFM"     in self._df.columns else -1
        chamber = int(r.get("Chamber", -1)) if "Chamber" in self._df.columns else -1
        if dfm_id >= 0 and chamber >= 0:
            self.exclusion_changed.emit(dfm_id, chamber, excluded)

    def _export_included(self) -> None:
        if self._table is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export included chambers", "", "CSV files (*.csv)"
        )
        if path:
            write_result_csv(self._table.included_dataframe(), path, index=False)


# ───────────────────────────────────────────────────────────────────────────
# Per-DFM Program sub-tab  (the Program timeline + the per-well state)
# ───────────────────────────────────────────────────────────────────────────

class _ProgramPanel(QtWidgets.QWidget):
    """A DFM tab's **Program** sub-tab: the Program timeline
    (:func:`pyflic.base.program_timeline.plot_dfm`) above two tables, each
    Well's state at the end of the loaded range
    (:func:`~pyflic.base.program_timeline.well_table`) and, on a firmware 4.0.0
    recording, the DFM's *Activations*, the ledger's rows of
    ``opto_light_events.csv`` (:func:`~pyflic.base.program_timeline.activations_table`).

    Computed from the loaded experiment, not read from ``qc/``, and drawn the
    first time the sub-tab is shown: a viewer with many DFMs does not draw
    every timeline at load.  :meth:`refresh` after a Params recompute redraws
    it from the DFMs the recompute put in place.
    """

    def __init__(self, exp, dfm_id: int, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._exp = exp
        self._dfm_id = int(dfm_id)
        self._stale = True
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        figure_widget = QtWidgets.QWidget()
        self._figure_host = QtWidgets.QVBoxLayout(figure_widget)
        self._figure_host.setContentsMargins(0, 0, 0, 0)
        table_widget = QtWidgets.QWidget()
        self._table_host = QtWidgets.QVBoxLayout(table_widget)
        self._table_host.setContentsMargins(0, 4, 0, 0)
        splitter.addWidget(figure_widget)
        splitter.addWidget(table_widget)
        splitter.setSizes([520, 300])
        root.addWidget(splitter, 1)
        self.table: _DfTableWidget | None = None
        self.activations: _DfTableWidget | None = None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.ensure_rendered()

    def refresh(self) -> None:
        """Redraw from the experiment as it now stands — now if the sub-tab
        is showing, else the next time it is."""
        self._stale = True
        if self.isVisible():
            self.ensure_rendered()

    def ensure_rendered(self) -> None:
        if not self._stale:
            return
        self._stale = False
        from . import program_timeline

        for host in (self._figure_host, self._table_host):
            while host.count():
                item = host.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
        self.table = None
        self.activations = None
        try:
            import io

            from PyQt6.QtGui import QPixmap

            from labkit.ui.zoom import ZoomableImageView

            buf = io.BytesIO()
            program_timeline.plot_dfm(self._exp, self._dfm_id).savefig(
                buf, format="png", dpi=110, facecolor="white")
            pixmap = QPixmap()
            pixmap.loadFromData(buf.getvalue())
            figure: QtWidgets.QWidget = ZoomableImageView(pixmap)
        except Exception as exc:  # noqa: BLE001 - a view must not take the window down
            figure = QtWidgets.QLabel(f"Could not draw the Program timeline: {exc}")
        self._figure_host.addWidget(figure)
        try:
            frame = program_timeline.well_table(self._exp, self._dfm_id)
        except Exception as exc:  # noqa: BLE001
            self._table_host.addWidget(QtWidgets.QLabel(f"Could not compute the wells: {exc}"))
            return
        tabs = QtWidgets.QTabWidget()
        wells = QtWidgets.QWidget()
        wells_layout = QtWidgets.QVBoxLayout(wells)
        wells_layout.setContentsMargins(0, 4, 0, 0)
        wells_layout.addWidget(QtWidgets.QLabel(
            "<b>Each well at the end of the loaded range</b> — Activations and LitSec "
            "over the whole range"))
        self.table = _DfTableWidget(frame.astype(object).where(frame.notna(), "—"))
        wells_layout.addWidget(self.table)
        tabs.addTab(wells, "Wells")
        ## The DFM's Activations, one row each (firmware 4.0.0 only).
        try:
            activations = program_timeline.activations_table(self._exp, self._dfm_id)
        except Exception as exc:  # noqa: BLE001 - a view must not take the window down
            activations = None
            tabs.addTab(QtWidgets.QLabel(f"Could not list the Activations: {exc}"),
                        "Activations")
        if activations is not None and not activations.empty:
            page = QtWidgets.QWidget()
            page_layout = QtWidgets.QVBoxLayout(page)
            page_layout.setContentsMargins(0, 4, 0, 0)
            page_layout.addWidget(QtWidgets.QLabel(
                f"<b>{len(activations)} Activations</b> of this DFM's trigger wells, as "
                f"qc/opto/opto_light_events.csv has them: K is the Main Activation's "
                f"number in its Paradigm-state run, LitMs its lit time, EndedBy what "
                f"ended it; Overlap means other light merged with it"))
            self.activations = _DfTableWidget(
                activations.astype(object).where(activations.notna(), "—"))
            page_layout.addWidget(self.activations)
            tabs.addTab(page, "Activations")
        self._table_host.addWidget(tabs)


# ───────────────────────────────────────────────────────────────────────────
# Per-DFM tab  (QC sub-tabs + exclusion sidebar)
# ───────────────────────────────────────────────────────────────────────────

class DfmTab(QtWidgets.QWidget):
    """
    Displays QC sub-tabs for a single DFM, plus an "Exclude Wells" sidebar.

    The QC side shows whatever pre-computed files are present in *qc_dir*
    (integrity, simultaneous feeding, bleeding, signal plots).  Given the
    loaded experiment (*exp*), the Integrity sub-tab also lists the
    recording's ``Messages.csv`` for this DFM and the MCU, and a DFM with a
    Paradigm state (generation 3) or a ``Program.txt`` section gets a
    **Program** sub-tab (:class:`_ProgramPanel`), computed from *exp*.

    The sidebar has checkboxes for wells 1-12 (checked = excluded).

    Emits ``exclusion_changed(dfm_id, well_num, is_excluded)`` when a checkbox
    is toggled by the user.  Provides :meth:`set_well_excluded` for the
    reverse (Feeding Summary → DFM) sync; that setter is signal-silent.
    """

    exclusion_changed = pyqtSignal(int, int, bool)   # dfm_id, well_num, excluded

    def __init__(
        self,
        dfm_id: int,
        qc_dir: Path,
        excluded_wells: list[int] | None = None,
        parent: QtWidgets.QWidget | None = None,
        *,
        exp=None,
    ) -> None:
        super().__init__(parent)
        self._dfm_id = dfm_id
        ## The loaded experiment, when there is one: the Program sub-tab and
        ## the Integrity sub-tab's messages are computed from it, not read
        ## from qc/.
        self._exp = exp
        self._program_panel: _ProgramPanel | None = None
        self._checkboxes: dict[int, QtWidgets.QCheckBox] = {}
        self._build(dfm_id, qc_dir, excluded_wells or [])

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self, dfm_id: int, qc_dir: Path, excluded_wells: list[int]) -> None:
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        # Left: QC sub-tabs, with one ``?`` that follows the sub-tab showing
        self._tabs = QtWidgets.QTabWidget()
        outer.addWidget(self._tabs, stretch=1)
        self._help_corner = _follow_tabs(self._tabs, _DFM_SUBTAB_HELP,
                                         "app-qc-viewer#the-dfm-tabs")
        self._build_qc_tabs(dfm_id, qc_dir)

        # Right: exclusion panel
        excl_panel = self._build_exclusion_panel(excluded_wells)
        outer.addWidget(excl_panel, stretch=0)

    @staticmethod
    def _resolve(qc_dir: Path, subdir: str, filename: str) -> Path:
        p = qc_dir / subdir / filename
        if p.exists():
            return p
        return qc_dir / filename

    def _build_qc_tabs(self, dfm_id: int, qc_dir: Path) -> None:
        tabs = self._tabs

        # ── Integrity ─────────────────────────────────────────────────
        integ_csv = self._resolve(qc_dir, "integrity", f"DFM{dfm_id}_integrity_report.csv")
        integ_txt = self._resolve(qc_dir, "integrity", f"DFM{dfm_id}_integrity_report.txt")

        integ_widget = QtWidgets.QWidget()
        integ_outer = QtWidgets.QVBoxLayout(integ_widget)
        integ_outer.setContentsMargins(8, 8, 8, 8)

        messages_panel = self._messages_widget(dfm_id)
        if not integ_csv.exists() and not integ_txt.exists():
            integ_outer.addWidget(QtWidgets.QLabel("No integrity files found."))
            if messages_panel is not None:
                integ_outer.addWidget(messages_panel, 1)
        else:
            splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)
            integ_outer.addWidget(splitter)

            top = QtWidgets.QWidget()
            top_layout = QtWidgets.QVBoxLayout(top)
            top_layout.setContentsMargins(0, 0, 0, 4)
            if integ_csv.exists():
                try:
                    df = pd.read_csv(integ_csv, encoding=RESULT_CSV_ENCODING)
                    top_layout.addWidget(_DfTableWidget(df))
                except Exception as exc:
                    top_layout.addWidget(QtWidgets.QLabel(f"Error reading CSV: {exc}"))
            else:
                top_layout.addWidget(QtWidgets.QLabel("Integrity CSV not found."))
            splitter.addWidget(top)

            txt = QtWidgets.QTextEdit()
            txt.setReadOnly(True)
            if integ_txt.exists():
                txt.setPlainText(integ_txt.read_text(encoding="utf-8", errors="replace"))
            else:
                txt.setPlainText("Integrity text report not found.")
            splitter.addWidget(txt)
            if messages_panel is not None:
                splitter.addWidget(messages_panel)
                splitter.setSizes([100, 330, 200])
            else:
                splitter.setSizes([100, 330])

        tabs.addTab(integ_widget, "Integrity")

        # ── Simultaneous Feeding + Bleeding (two-well only) ───────────
        sim_path = self._resolve(
            qc_dir, "simultaneous_feeding", f"DFM{dfm_id}_simultaneous_feeding_matrix.csv"
        )
        if sim_path.exists():
            sim_widget = QtWidgets.QWidget()
            sim_layout = QtWidgets.QVBoxLayout(sim_widget)
            sim_layout.setContentsMargins(8, 8, 8, 8)
            try:
                df = pd.read_csv(sim_path, index_col=0, encoding=RESULT_CSV_ENCODING)
                table = _DfTableWidget(df)
                for r, (tier, why) in crosstalk_tiers(df).items():
                    table.mark(r, None, tier, why)
                sim_layout.addWidget(_tier_legend(_crosstalk_legend()))
                sim_layout.addWidget(table)
            except Exception as exc:
                sim_layout.addWidget(QtWidgets.QLabel(f"Error reading CSV: {exc}"))
            sim_layout.addStretch()
            tabs.addTab(sim_widget, "Sim. Feeding")

            bleed_mat  = self._resolve(qc_dir, "bleeding", f"DFM{dfm_id}_bleeding_matrix.csv")
            bleed_all  = self._resolve(qc_dir, "bleeding", f"DFM{dfm_id}_bleeding_alldata.csv")
            bleed_w    = QtWidgets.QWidget()
            bleed_outer = QtWidgets.QVBoxLayout(bleed_w)
            bleed_outer.setContentsMargins(8, 8, 8, 8)
            found = False

            splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)

            if bleed_mat.exists():
                found = True
                top = QtWidgets.QWidget()
                top_lay = QtWidgets.QVBoxLayout(top)
                top_lay.setContentsMargins(0, 0, 0, 0)
                top_lay.addWidget(QtWidgets.QLabel("<b>Bleeding matrix:</b>"))
                try:
                    df = pd.read_csv(bleed_mat, index_col=0, encoding=RESULT_CSV_ENCODING)
                    table = _DfTableWidget(df)
                    feeding_max, feeding_min = self._feeding_thresholds(dfm_id)
                    for (r, c), (tier, why) in bleeding_tiers(
                            df, feeding_max, feeding_min).items():
                        table.mark(r, c, tier, why)
                    top_lay.addWidget(_tier_legend(_bleeding_legend(feeding_max, feeding_min)))
                    top_lay.addWidget(table)
                except Exception as exc:
                    top_lay.addWidget(QtWidgets.QLabel(f"Error: {exc}"))
                splitter.addWidget(top)

            if bleed_all.exists():
                found = True
                bot = QtWidgets.QWidget()
                bot_lay = QtWidgets.QVBoxLayout(bot)
                bot_lay.setContentsMargins(0, 0, 0, 0)
                bot_lay.addWidget(QtWidgets.QLabel("<b>All data:</b>"))
                try:
                    df = pd.read_csv(bleed_all, index_col=0, encoding=RESULT_CSV_ENCODING)
                    bot_lay.addWidget(_DfTableWidget(df))
                except Exception as exc:
                    bot_lay.addWidget(QtWidgets.QLabel(f"Error: {exc}"))
                splitter.addWidget(bot)

            if found:
                bleed_outer.addWidget(splitter)
            else:
                bleed_outer.addWidget(QtWidgets.QLabel("No bleeding data found."))
                bleed_outer.addStretch()
            tabs.addTab(bleed_w, "Bleeding")

        # ── Signal plots ──────────────────────────────────────────────
        for label, subdir, suffix in [
            ("Raw Signal",       "raw_signal",       f"DFM{dfm_id}_raw.png"),
            ("Baselined",        "baselined",        f"DFM{dfm_id}_baselined.png"),
            ("Cumulative Licks", "cumulative_licks", f"DFM{dfm_id}_cumulative_licks.png"),
        ]:
            tabs.addTab(_png_widget(self._resolve(qc_dir, subdir, suffix)), label)

        # ── Program (a Paradigm state or a Program.txt section) ────────
        self._program_panel = None
        if self._exp is not None:
            from .program_timeline import has_timeline

            if has_timeline(self._exp, dfm_id):
                self._program_panel = _ProgramPanel(self._exp, dfm_id)
                tabs.addTab(self._program_panel, "Program")

    def _feeding_thresholds(self, dfm_id: int) -> tuple[dict[int, float], dict[int, float]]:
        """Each well's feeding threshold and minimum, well number → value, for
        the Bleeding colours: the loaded DFM's own, as detection used them
        (per well when the thresholds are proportional), else from its
        parameters, else the two-well defaults; empty when none is known."""
        from .parameters import Parameters

        dfms = getattr(self._exp, "dfms", None) if self._exp is not None else None
        dfm = dfms.get(dfm_id) if isinstance(dfms, dict) else None
        table = getattr(dfm, "thresholds", None)
        feeding_max: dict[int, float] = {}
        feeding_min: dict[int, float] = {}
        for well in range(1, 13):
            frame = table.get(f"W{well}") if isinstance(table, dict) else None
            if isinstance(frame, pd.DataFrame) and len(frame):
                feeding_max[well] = float(frame["FeedingMax"].iloc[0])
                feeding_min[well] = float(frame["FeedingMin"].iloc[0])
        if feeding_max:
            return feeding_max, feeding_min
        params = getattr(dfm, "params", None)
        if not isinstance(params, Parameters):
            params = Parameters.two_well()
        ## A negative threshold is a share of each well's largest signal,
        ## unknown without the data.
        if params.feeding_threshold < 0:
            return {}, {}
        return ({w: float(params.feeding_threshold) for w in range(1, 13)},
                {w: float(params.feeding_minimum) for w in range(1, 13)})

    def _messages_widget(self, dfm_id: int) -> QtWidgets.QWidget | None:
        """The recording's ``Messages.csv`` for this DFM and the MCU (DFM 0),
        or ``None`` when there is no loaded experiment or no such file."""
        from . import messages

        ## Beside the DFM's own data files, where integrity_report reads it.
        dfms = getattr(self._exp, "dfms", None)
        files = getattr(dfms.get(dfm_id), "source_files", None) if isinstance(dfms, dict) else None
        if not files or messages.find_messages(Path(files[0]).parent) is None:
            return None
        data_dir = Path(files[0]).parent
        try:
            frame = messages.for_dfm(messages.read(data_dir), dfm_id)
        except Exception as exc:  # noqa: BLE001 - a view must not take the window down
            return QtWidgets.QLabel(f"Could not read {messages.MESSAGES_FILENAME}: {exc}")
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        ## Counted with the repeats PyMCU folds into one line.
        n_errors = messages.count(messages.errors(frame))
        layout.addWidget(QtWidgets.QLabel(
            f"<b>{messages.MESSAGES_FILENAME}</b> — DFM {dfm_id} and the MCU (DFM 0): "
            f"{messages.count(frame)} message(s), {n_errors} error(s)"))
        if not frame.empty:
            shown = frame.assign(Time=frame["Time"].dt.strftime("%m/%d/%Y %H:%M:%S.%f")
                                 .str[:-3].fillna(""))
            shown = shown.astype(object).where(shown.notna(), "")
            layout.addWidget(_DfTableWidget(shown))
        else:
            layout.addStretch(1)
        return panel

    def help_ref(self) -> str:
        """The help for the sub-tab showing, as its corner ``?`` has it."""
        index = self._tabs.currentIndex()
        label = self._tabs.tabText(index) if index >= 0 else ""
        return _DFM_SUBTAB_HELP.get(label, "app-qc-viewer#the-dfm-tabs")

    def sync_help(self) -> None:
        """Re-point the corner ``?`` after a sub-tab set with signals blocked."""
        if self._help_corner is not None:
            self._help_corner.set_ref(self.help_ref())

    def refresh_program(self) -> None:
        """Recompute the Program sub-tab from the experiment as it now
        stands (after a Params recompute replaced the DFMs)."""
        if self._program_panel is not None:
            self._program_panel.refresh()

    def _build_exclusion_panel(self, excluded_wells: list[int]) -> Card:
        panel = Card("Exclude Wells", Category.QC)
        _add_card_help(panel, "app-qc-viewer#the-exclude-wells-panel")
        ## Narrow, but never narrower than the title and its ``?`` side by
        ## side: a fixed 160 px clipped the title once the ``?`` joined it.
        panel.setFixedWidth(max(160, panel.minimumSizeHint().width()))

        excluded_set = set(excluded_wells)
        for well_num in range(1, 13):
            cb = QtWidgets.QCheckBox(f"Well {well_num}")
            cb.setChecked(well_num in excluded_set)
            cb.toggled.connect(
                lambda checked, w=well_num: self.exclusion_changed.emit(self._dfm_id, w, checked)
            )
            self._checkboxes[well_num] = cb
            panel.add_body(cb)

        panel.body_layout().addStretch()
        return panel

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reload_qc(self, qc_dir: Path) -> None:
        """Rebuild the QC sub-tabs from *qc_dir* — after a fresh QC run.

        Only the report side: the Exclude Wells panel keeps its (possibly
        unsaved) checkbox state, which a full tab rebuild would throw away.
        """
        current = self._tabs.currentIndex()
        while self._tabs.count():
            widget = self._tabs.widget(0)
            self._tabs.removeTab(0)
            if widget is not None:
                widget.deleteLater()
        self._build_qc_tabs(self._dfm_id, qc_dir)
        if 0 <= current < self._tabs.count():
            self._tabs.setCurrentIndex(current)

    def set_well_excluded(self, well_num: int, excluded: bool) -> None:
        """Set the exclusion state of a well checkbox without emitting a signal."""
        cb = self._checkboxes.get(well_num)
        if cb is not None:
            cb.blockSignals(True)
            cb.setChecked(excluded)
            cb.blockSignals(False)

    def get_excluded_wells(self) -> list[int]:
        """Return the sorted list of currently checked (excluded) well numbers."""
        return sorted(n for n, cb in self._checkboxes.items() if cb.isChecked())


# ───────────────────────────────────────────────────────────────────────────
# Main window
# ───────────────────────────────────────────────────────────────────────────

# ───────────────────────────────────────────────────────────────────────────
# Optogenetic light QC tab
# ───────────────────────────────────────────────────────────────────────────

class OptoTab(QtWidgets.QWidget):
    """
    The optogenetic light QC of the loaded experiment — was the light where
    the licks were? — one row per Linkage Group (``exp.opto.qc_table()``).

    Selecting a group shows why it got its verdict, its scheduled intervals,
    its light events and the program behind it, and draws its DFM's
    *Light explained by licks* figure.  Everything is computed from
    ``exp.opto`` rather than read from ``qc/opto/``, so :meth:`refresh` after a
    Params recompute shows the verdicts under the new parameters.

    Excluding stays the user's call, as the light QC leaves it: the two
    buttons only tick chambers in the Feeding Summary and DFM tabs, through
    ``exclude_requested([(dfm_id, chamber), …])``, and **Save Exclusions…**
    records them.
    """

    exclude_requested = pyqtSignal(list)   # [(dfm_id, chamber), ...]

    #: (header, qc_table column) for the verdict table.  The rule checks'
    #: columns (firmware 4.0.0) are blank where a group's Paradigms have no
    #: such rule, and on generations 1 and 2.
    _COLUMNS: tuple[tuple[str, str], ...] = (
        ("DFM", "DFM"), ("Group", "Group"), ("Wells", "Wells"),
        ("Chambers", "Chambers"), ("Roles", "Roles"), ("Treatment", "Treatment"),
        ("Paradigm", "Paradigm"), ("Lit (s)", "LitSec"),
        ("Unexplained", "UnexplainedFraction"), ("From (min)", "UnexplainedOnsetMin"),
        ("Contact, no lick (min)", "ContactWithoutActivitySec"),
        ("Short", "ShortActivations"), ("Over MaxOn", "OverMaxOnActivations"),
        ("Cut-offs", "CutOffs"), ("Wrong length", "WrongLengthActivations"),
        ("Lockout broken", "LockoutViolations"), ("Missed contacts", "MissedContacts"),
        ("Series wrong", "SeriesMismatches"), ("Non-feeding dark (s)", "NonFeedingDarkSec"),
        ("Relight (ms)", "RelightDelayMs"), ("Open loop lit", "OpenLoopLitFraction"),
        ("Interval lag (s)", "IntervalLagSec"), ("Restarts", "Restarts"),
        ("Verdict", "Flags"), ("Likely cause", "LikelyCause"),
    )

    def __init__(self, exp, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._exp = exp
        self._rows: list[dict] = []
        self._figure_key: tuple | None = None
        self._build()
        self.refresh()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        head = QtWidgets.QHBoxLayout()
        self._program_label = QtWidgets.QLabel("")
        self._program_label.setWordWrap(True)
        head.addWidget(self._program_label, 1)
        self._btn_exclude_failed = ActionButton(
            "Mark Failed Groups Excluded", Category.QC, icon_name="stop")
        self._btn_exclude_failed.setToolTip(
            "Tick every chamber of every linkage group the opto light QC failed, in "
            "the Feeding Summary and DFM tabs.  Nothing is saved until you click "
            "Save Exclusions… on the Feeding Summary tab.")
        self._btn_exclude_failed.clicked.connect(self._exclude_failed)
        self._btn_exclude_selected = ActionButton(
            "Mark Selected Group Excluded", Category.QC, icon_name="stop")
        self._btn_exclude_selected.setToolTip(
            "Tick the chambers of the selected linkage group for exclusion.")
        self._btn_exclude_selected.clicked.connect(self._exclude_selected)
        head.addWidget(self._btn_exclude_selected)
        head.addWidget(self._btn_exclude_failed)
        help_btn = _help_button(
            "app-qc-viewer#the-opto-light-qc-tab",
            "The Opto Light QC tab: its columns, panes and buttons")
        if help_btn is not None:
            head.addWidget(help_btn)
        root.addLayout(head)

        splitter = QtWidgets.QSplitter(Qt.Orientation.Vertical)

        self._table = QtWidgets.QTableWidget()
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.verticalHeader().setVisible(False)
        self._table.itemSelectionChanged.connect(self._on_selection)
        splitter.addWidget(self._table)

        lower = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self._details = QtWidgets.QTabWidget()
        _follow_tabs(self._details, _OPTO_DETAIL_HELP, "concepts-optogenetics#the-checks")
        self._why = QtWidgets.QTextEdit()
        self._why.setReadOnly(True)
        self._details.addTab(self._why, "Why")
        self._hosts: dict[str, QtWidgets.QVBoxLayout] = {}
        for label in ("Intervals", "Light events", "Program"):
            host = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(host)
            layout.setContentsMargins(0, 0, 0, 0)
            self._hosts[label] = layout
            self._details.addTab(host, label)
        lower.addWidget(self._details)

        figure_panel = QtWidgets.QWidget()
        figure_layout = QtWidgets.QVBoxLayout(figure_panel)
        figure_layout.setContentsMargins(0, 0, 0, 0)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Figure for DFM:"))
        self._dfm_combo = QtWidgets.QComboBox()
        self._dfm_combo.currentIndexChanged.connect(self._render_figure)
        controls.addWidget(self._dfm_combo)
        controls.addSpacing(12)
        controls.addWidget(QtWidgets.QLabel("Bin (min):"))
        self._bin_spin = QtWidgets.QDoubleSpinBox()
        self._bin_spin.setRange(1.0, 240.0)
        self._bin_spin.setSingleStep(5.0)
        self._bin_spin.setDecimals(0)
        self._bin_spin.setValue(10.0)
        self._bin_spin.setKeyboardTracking(False)
        self._bin_spin.valueChanged.connect(self._render_figure)
        controls.addWidget(self._bin_spin)
        controls.addSpacing(12)
        ## One group's two panels read at a glance; the whole DFM needs the
        ## zoom, so the selected group is the default.
        self._only_selected = QtWidgets.QCheckBox("Selected group only")
        self._only_selected.setChecked(True)
        self._only_selected.toggled.connect(self._render_figure)
        controls.addWidget(self._only_selected)
        help_btn = _help_button(
            "concepts-optogenetics#explained-light",
            "Reading the Light explained by licks figure")
        if help_btn is not None:
            controls.addWidget(help_btn)
        controls.addStretch(1)
        figure_layout.addLayout(controls)
        self._figure_host = QtWidgets.QVBoxLayout()
        figure_layout.addLayout(self._figure_host, 1)
        lower.addWidget(figure_panel)
        lower.setSizes([520, 760])

        splitter.addWidget(lower)
        splitter.setSizes([260, 560])
        root.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Recompute the verdicts from the experiment as it now stands."""
        from .opto_light import verdict_text

        opto = self._exp.opto
        try:
            table = opto.qc_table()
            chambers = {(int(d), g["Group"]): tuple(g["_chambers"])
                        for d in opto.dfm_ids() for g in opto.result(d).groups}
        except Exception as exc:  # noqa: BLE001 - a view must not take the window down
            self._program_label.setText(f"The opto light QC could not be computed: {exc}")
            return
        self._rows = [dict(r, _chambers=chambers.get((int(r["DFM"]), r["Group"]), ()))
                      for r in table.to_dict("records")]

        line = opto.program_line()
        notes = opto.experiment_notes()
        self._program_label.setText(
            f"<b>Program:</b> {line}" + ("".join(f"<br>· {n}" for n in notes[:4])
                                         if notes else ""))
        self._program_label.setToolTip("\n".join(notes))

        self._table.blockSignals(True)
        self._table.clear()
        self._table.setColumnCount(len(self._COLUMNS))
        self._table.setHorizontalHeaderLabels([h for h, _c in self._COLUMNS])
        self._table.setRowCount(len(self._rows))
        tones = {"failed": category_color(Category.QC),
                 "warning": category_color(Category.PLOTS),
                 "ok": category_color(Category.ANALYZE)}
        for r, row in enumerate(self._rows):
            for c, (_header, column) in enumerate(self._COLUMNS):
                value = row.get(column)
                if column == "Flags":
                    text = verdict_text(value)
                    if row.get("Excluded"):
                        text = "excluded — " + text
                elif column in ("UnexplainedFraction", "OpenLoopLitFraction"):
                    text = "—" if pd.isna(value) else f"{100 * float(value):.0f}%"
                elif column == "ContactWithoutActivitySec":
                    text = "—" if pd.isna(value) else f"{float(value) / 60.0:.0f}"
                elif column in ("LitSec", "UnexplainedOnsetMin", "NonFeedingDarkSec",
                                "RelightDelayMs"):
                    text = "—" if pd.isna(value) else f"{float(value):.0f}"
                elif column == "IntervalLagSec":
                    text = "—" if pd.isna(value) else f"{float(value):.1f}"
                else:
                    ## A nullable count's NA reads blank, not <NA>.
                    text = "" if value is None or (pd.api.types.is_scalar(value)
                                                   and not isinstance(value, str)
                                                   and pd.isna(value)) else str(value)
                item = QtWidgets.QTableWidgetItem(text)
                if column == "Flags":
                    item.setForeground(QColor(tones.get(row.get("Verdict"), tones["ok"])))
                    item.setToolTip(str(row.get("Notes") or ""))
                elif column == "LikelyCause" and text:
                    item.setToolTip(text)
                self._table.setItem(r, c, item)
        self._table.resizeColumnsToContents()
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.blockSignals(False)

        current = self._dfm_combo.currentData()
        self._dfm_combo.blockSignals(True)
        self._dfm_combo.clear()
        for dfm_id in opto.dfm_ids():
            self._dfm_combo.addItem(f"DFM {dfm_id}", int(dfm_id))
        index = self._dfm_combo.findData(current)
        self._dfm_combo.setCurrentIndex(max(index, 0))
        self._dfm_combo.blockSignals(False)

        self._btn_exclude_failed.setEnabled(
            any(row.get("Verdict") == "failed" and row["_chambers"] for row in self._rows))
        self._figure_key = None
        ## Open on the worst group: that is the one to look at first.
        order = sorted(range(len(self._rows)),
                       key=lambda i: {"failed": 0, "warning": 1}.get(
                           self._rows[i].get("Verdict"), 2))
        if order:
            self._table.selectRow(order[0])
        else:
            self._on_selection()
        self._render_figure()

    def _selected(self) -> dict | None:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        if not rows:
            return None
        index = rows[0].row()
        return self._rows[index] if 0 <= index < len(self._rows) else None

    def _on_selection(self) -> None:
        row = self._selected()
        self._btn_exclude_selected.setEnabled(bool(row and row["_chambers"]))
        for layout in self._hosts.values():
            while layout.count():
                item = layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
        if row is None:
            self._why.setPlainText("Select a linkage group.")
            return
        opto = self._exp.opto
        dfm_id, group = int(row["DFM"]), row["Group"]
        lines = [f"DFM {dfm_id} linkage group {group} — {row['Wells']}; "
                 f"chamber(s) {row['Chambers']}"
                 + (f"; {row['Treatment']}" if row.get("Treatment") else ""), ""]
        lines += opto.group_lines(dfm_id, group)
        notes = opto.experiment_notes()
        if notes:
            lines += ["", "Experiment", *[f"· {n}" for n in notes]]
        self._why.setPlainText("\n".join(lines))

        def rows_of(frame: pd.DataFrame, *, by_group: bool = True) -> pd.DataFrame:
            keep = frame["DFM"] == dfm_id
            if by_group:
                keep &= frame["Group"] == group
            return frame[keep].drop(columns=[c for c in ("DFM", "Group") if c in frame])

        for label, frame, by_group in (
            ("Intervals", opto.interval_table(), True),
            ("Light events", opto.events_table(), True),
            ("Program", opto.program_table(), False),
        ):
            ## A column with nothing for this group is noise here: a setting
            ## none of the DFM's Paradigms has, or on generations 1 and 2 the
            ## firmware's own columns (Program Interval, Phase, Requirement).
            shown = rows_of(frame, by_group=by_group).dropna(axis=1, how="all")
            layout = self._hosts[label]
            if shown.empty:
                layout.addWidget(QtWidgets.QLabel(f"No {label.lower()} for this group."))
            else:
                layout.addWidget(_DfTableWidget(shown.reset_index(drop=True)))

        index = self._dfm_combo.findData(dfm_id)
        if index >= 0 and index != self._dfm_combo.currentIndex():
            self._dfm_combo.setCurrentIndex(index)       # draws the figure
        else:
            self._render_figure()

    def _render_figure(self, *_args) -> None:
        """Draw the figure — the selected group's, or its whole DFM's — once per
        DFM, group, bin size and QC run."""
        dfm_id = self._dfm_combo.currentData()
        if dfm_id is None:
            return
        groups = None
        if self._only_selected.isChecked():
            row = self._selected()
            if row is not None and int(row["DFM"]) == int(dfm_id):
                groups = [row["Group"]]
        opto = self._exp.opto
        try:
            result = opto.result(int(dfm_id))
        except Exception as exc:  # noqa: BLE001
            self._show_figure(QtWidgets.QLabel(f"Could not compute DFM {dfm_id}: {exc}"))
            return
        key = (int(dfm_id), None if groups is None else tuple(groups),
               float(self._bin_spin.value()), id(result))
        if key == self._figure_key:
            return
        self._figure_key = key
        try:
            import io
            import matplotlib.pyplot as plt
            from PyQt6.QtGui import QPixmap

            from labkit.ui.zoom import ZoomableImageView

            figure = opto.plot_dfm(int(dfm_id), binsize_min=float(self._bin_spin.value()),
                                   base_font_size=9.0, groups=groups).draw()
            buf = io.BytesIO()
            try:
                figure.savefig(buf, format="png", dpi=110, bbox_inches="tight")
            finally:
                plt.close(figure)
            pixmap = QPixmap()
            pixmap.loadFromData(buf.getvalue())
            widget: QtWidgets.QWidget = ZoomableImageView(pixmap)
        except Exception as exc:  # noqa: BLE001
            widget = QtWidgets.QLabel(f"Could not draw the figure: {exc}")
        self._show_figure(widget)

    def _show_figure(self, widget: QtWidgets.QWidget) -> None:
        while self._figure_host.count():
            item = self._figure_host.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._figure_host.addWidget(widget)

    # ------------------------------------------------------------------
    # Exclusions (ticked, never saved, here)
    # ------------------------------------------------------------------

    def _exclude_failed(self) -> None:
        pairs = sorted({(int(row["DFM"]), int(c)) for row in self._rows
                        if row.get("Verdict") == "failed" for c in row["_chambers"]})
        if pairs:
            self.exclude_requested.emit(pairs)

    def _exclude_selected(self) -> None:
        row = self._selected()
        if row is not None and row["_chambers"]:
            self.exclude_requested.emit(sorted((int(row["DFM"]), int(c))
                                               for c in row["_chambers"]))


def _param_help_button(key: str, parent: QtWidgets.QWidget | None = None):
    """A ``?`` opening the parameter reference at *key*, or ``None``."""
    try:
        from labkit.help import HelpButton
    except Exception:  # noqa: BLE001 - help is optional, the viewer is not
        return None
    return HelpButton(
        f"reference-parameters#{key}", parent,
        tooltip=f"What does {key} do?",
    )


def _add_card_help(card: Card, ref: str) -> None:
    """Put a ``?`` in *card*'s title row, if help is available."""
    try:
        from labkit.help import HelpButton
    except Exception:  # noqa: BLE001
        return
    card.add_title_widget(HelpButton(ref, card))


def _help_button(ref: str, tooltip: str, parent: QtWidgets.QWidget | None = None):
    """A ``?`` opening *ref* for a row or a tab bar, or ``None``."""
    try:
        from labkit.help import HelpButton
    except Exception:  # noqa: BLE001 - help is optional, the viewer is not
        return None
    return HelpButton(ref, parent, tooltip=tooltip)


#: A DFM tab's sub-tab label → its help.  The three signal plots share one.
_DFM_SUBTAB_HELP: dict[str, str] = {
    "Integrity": "app-qc-viewer#the-integrity-sub-tab",
    "Sim. Feeding": "app-qc-viewer#the-sim-feeding-sub-tab",
    "Bleeding": "app-qc-viewer#the-bleeding-sub-tab",
    "Raw Signal": "app-qc-viewer#the-signal-plot-sub-tabs",
    "Baselined": "app-qc-viewer#the-signal-plot-sub-tabs",
    "Cumulative Licks": "app-qc-viewer#the-signal-plot-sub-tabs",
    "Program": "app-qc-viewer#the-program-sub-tab",
}

#: The Opto Light QC tab's detail-pane label → its help.
_OPTO_DETAIL_HELP: dict[str, str] = {
    "Why": "concepts-optogenetics#the-checks",
    "Intervals": "concepts-optogenetics#outputs",
    "Light events": "concepts-optogenetics#outputs",
    "Program": "concepts-optogenetics#what-pyflic-takes-from-it",
}


class _CornerFittingTabBar(QtWidgets.QTabBar):
    """A tab bar whose tabs are at least as tall as its tab widget's corner.

    QTabWidget gives a corner widget no more height than the tab bar's, so the
    36-pixel ``?`` (pyLabKit's since 2026-12-20) lost its top pixel and hung
    over the pane below the 29-pixel tabs.  The tabs grow to the corner's
    height instead; a corner no taller than a tab leaves them as they were.

    The idea is pyLabKit's ``labkit.ui.widgets._CornerFittingTabBar`` (the
    ``PlotDock``'s tab bar, HI1), which is private there; copied small, and
    listed in ``MIRRORED.md``.  One difference: the corner here is the button
    itself, whose fixed size (36) is larger than its size hint (35), so the
    height asked for is the larger of the two.
    """

    def tabSizeHint(self, index: int) -> QSize:  # noqa: N802 (Qt naming)
        hint = super().tabSizeHint(index)
        tabs = self.parentWidget()
        corner = (tabs.cornerWidget(Qt.Corner.TopRightCorner)
                  if isinstance(tabs, QtWidgets.QTabWidget) else None)
        if corner is not None and not corner.isHidden():
            # QTabWidget bounds its corner by the tab bar's height less the tab
            # bar base's, which differs between styles (1 in Fusion, 2 in Windows).
            base = tabs.style().pixelMetric(
                QtWidgets.QStyle.PixelMetric.PM_TabBarBaseHeight, None, tabs)
            wanted = corner.sizeHint().expandedTo(corner.minimumSize()).height()
            hint.setHeight(max(hint.height(), wanted + base))
        return hint


def _follow_tabs(tabs: QtWidgets.QTabWidget, refs: dict[str, str],
                 default: str):
    """One ``?`` in *tabs*' corner that opens the help of the tab showing;
    the button, or ``None``.  A tab set with its signals blocked is not
    followed: the caller re-points the button itself.  Called before any
    tab is added, it gives *tabs* a tab bar as tall as the ``?``."""
    button = _help_button(default, "Help for the tab showing", tabs)
    if button is None:
        return None
    if tabs.count() == 0:
        # Before any tab, which a replaced tab bar would lose.
        tabs.setTabBar(_CornerFittingTabBar(tabs))
    tabs.setCornerWidget(button, Qt.Corner.TopRightCorner)

    def follow(index: int) -> None:
        button.set_ref(refs.get(tabs.tabText(index), default) if index >= 0
                       else default)

    tabs.currentChanged.connect(follow)
    return button


class ParamsTab(QtWidgets.QWidget):
    """
    Live parameter editor: tweak feeding/tasting thresholds and link gap,
    then click "Recompute" to rebuild every DFM in place without re-reading
    the data files.

    Emits ``recompute_requested(dict)`` where the dict maps param name → value.
    """

    recompute_requested = pyqtSignal(dict)

    _PARAM_FIELDS: tuple[tuple[str, str, float, float, float, float, int], ...] = (
        # (param_name, label, min, max, step, default, decimals)
        ("baseline_window_minutes", "Baseline window (min)", 0.1, 60.0, 0.5, 3.0, 2),
        ("feeding_threshold",       "Feeding threshold",     -5.0, 1000.0, 1.0, 20.0, 1),
        ("feeding_minimum",         "Feeding minimum",       -5.0, 1000.0, 1.0, 10.0, 1),
        ("tasting_minimum",         "Tasting minimum",       -5.0, 1000.0, 1.0, 5.0, 1),
        ("tasting_maximum",         "Tasting maximum",       -5.0, 1000.0, 1.0, 20.0, 1),
        ("feeding_event_link_gap",  "Feeding event link gap (samples)", 0, 100, 1, 5, 0),
        ("feeding_minevents",       "Feeding min events (samples)", 1, 100, 1, 1, 0),
    )

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._spins: dict[str, QtWidgets.QDoubleSpinBox] = {}
        self._build()

    def _build(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        params_card = Card(
            "Analysis Parameters",
            Category.ANALYZE,
            subtitle=(
                "Adjust parameters and click Recompute to re-run feeding/tasting extraction "
                "without re-reading CSVs. Changes do NOT modify flic_config.yaml."
            ),
        )
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        for name, label, lo, hi, step, default, decimals in self._PARAM_FIELDS:
            sb = QtWidgets.QDoubleSpinBox()
            sb.setRange(float(lo), float(hi))
            sb.setSingleStep(float(step))
            sb.setDecimals(int(decimals))
            sb.setValue(float(default))
            self._spins[name] = sb
            help_btn = _param_help_button(name, self)
            if help_btn is None:
                form.addRow(label + ":", sb)
            else:
                row = QtWidgets.QWidget()
                rl = QtWidgets.QHBoxLayout(row)
                rl.setContentsMargins(0, 0, 0, 0)
                rl.setSpacing(4)
                rl.addWidget(sb, 1)
                rl.addWidget(help_btn)
                form.addRow(label + ":", row)
        _add_card_help(params_card, "reference-parameters")
        params_card.add_body(form)
        root.addWidget(params_card)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(8)
        self._btn_recompute = ActionButton(
            "Recompute", Category.ANALYZE, icon_name="basic", primary=True
        )
        self._btn_recompute.setFixedWidth(150)
        self._btn_recompute.clicked.connect(self._on_recompute)
        btn_row.addWidget(self._btn_recompute)
        self._status = QtWidgets.QLabel("")
        btn_row.addWidget(self._status, stretch=1)
        root.addLayout(btn_row)

        root.addStretch()

    def populate_from_params(self, params) -> None:
        """Set spinbox values from a Parameters object."""
        for name, sb in self._spins.items():
            try:
                v = float(getattr(params, name))
            except Exception:
                continue
            sb.blockSignals(True)
            sb.setValue(v)
            sb.blockSignals(False)

    def _on_recompute(self) -> None:
        overrides = {
            "baseline_window_minutes": float(self._spins["baseline_window_minutes"].value()),
            "feeding_threshold":       float(self._spins["feeding_threshold"].value()),
            "feeding_minimum":         float(self._spins["feeding_minimum"].value()),
            "tasting_minimum":         float(self._spins["tasting_minimum"].value()),
            "tasting_maximum":         float(self._spins["tasting_maximum"].value()),
            "feeding_event_link_gap":  int(self._spins["feeding_event_link_gap"].value()),
            "feeding_minevents":       int(self._spins["feeding_minevents"].value()),
        }
        self._status.setText("Recomputing...")
        self._btn_recompute.setEnabled(False)
        try:
            self.recompute_requested.emit(overrides)
        finally:
            self._btn_recompute.setEnabled(True)
            self._status.setText("Done.")


class MainWindow(QtWidgets.QMainWindow):
    """
    Top-level window.

    Tab order after loading: Load | Feeding Summary | DFM 1 | DFM 2 | … |
    Opto Light QC (optogenetic experiments only) | Params

    Exclusion checkboxes in the Feeding Summary tab and DFM tabs are kept in
    sync via the ``_syncing`` flag and two cross-wired signal handlers.
    """

    def __init__(self, experiment_dir: Path, qc_dir: Path | None = None,
                 experiment=None) -> None:
        super().__init__()
        self.resize(1380, 900)
        self.setWindowTitle(f"FLIC QC Viewer  —  {experiment_dir}")

        self._experiment_dir: Path = experiment_dir
        self._initial_qc_dir: Path | None = qc_dir
        self._exp = None
        self._syncing = False                        # prevents exclusion sync feedback loops
        self._dfm_tab_widgets: dict[int, DfmTab] = {}
        self._dfm_chamber_sizes: dict[int, int] = {}  # dfm_id → chamber_size
        self._feeding_tab: FeedingSummaryTab | None = None
        self._params_tab: ParamsTab | None = None
        self._opto_tab: OptoTab | None = None
        self._active_subtab_idx: int = 0

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ── Top bar ───────────────────────────────────────────────────
        self._top_bar = TopBar("FLIC QC Viewer")
        self._qc_thread: QtCore.QThread | None = None
        self._qc_worker: _QCWorker | None = None
        ## Global, because write_qc_reports covers every DFM at once — and in
        ## the top bar so it exists for an experiment handed over by the Hub,
        ## whose fast path skips the Load tab (and its QC run) entirely.
        self._btn_run_qc = ActionButton("Run QC", Category.QC, icon_name="qc")
        self._btn_run_qc.setToolTip(
            "Write the QC reports of the loaded experiment into its qc/ "
            "folder — integrity, data breaks, the Raw / Baselined / "
            "Cumulative Licks plots, and, where the experiment has them, "
            "simultaneous feeding, bleeding, the opto light QC and its "
            "figures, and the Program timeline — and refresh the DFM tabs.  "
            "Progress streams to the Load tab's log.")
        self._btn_run_qc.setEnabled(False)
        self._btn_run_qc.clicked.connect(self._on_run_qc)
        self._top_bar.add_right(self._btn_run_qc)
        self._btn_theme = QToolButton()
        self._btn_theme.setIcon(icon("theme_dark" if resolved_mode() == "light" else "theme_light"))
        self._btn_theme.setIconSize(QSize(18, 18))
        self._btn_theme.setToolTip("Toggle light / dark theme")
        self._btn_theme.setAutoRaise(True)
        self._btn_theme.clicked.connect(self._toggle_theme)
        self._install_help_button()
        self._top_bar.add_right(self._btn_theme)
        root_layout.addWidget(self._top_bar)

        self._tabs = QtWidgets.QTabWidget()
        self._tabs.currentChanged.connect(self._on_tab_changed_for_help)
        root_layout.addWidget(self._tabs, 1)

        # ── Load tab (always first) ───────────────────────────────────
        self._load_tab = LoadTab(experiment_dir)
        self._load_tab.experiment_loaded.connect(self._on_experiment_loaded)
        self._tabs.addTab(self._load_tab, icon("load"), "Load")

        ## Opened from the Hub with a member already loaded: start on it
        ## instead of asking for a second multi-minute parse of the same DFM
        ## CSVs.  The Load tab stays for reloading with a different window.
        if experiment is not None:
            self._on_experiment_loaded(experiment)

    # ------------------------------------------------------------------
    # After experiment is loaded
    # ------------------------------------------------------------------

    def _on_experiment_loaded(self, exp) -> None:
        self._exp = exp
        self._experiment_dir = Path(exp.experiment_dir)
        ## The Slice it was loaded as (ADR-0020) is in every title: its
        ## exclusions are its own, and saved to its own group.
        the_slice = _slice_of(exp)
        shown = "" if the_slice is None else (
            f" · Slice {the_slice.name} {the_slice.bounds_label()}")
        self.setWindowTitle(f"FLIC QC Viewer  —  {self._experiment_dir}{shown}")
        self._top_bar.set_title(f"FLIC QC Viewer — {self._experiment_dir.name}{shown}")
        self._load_tab.show_loaded(exp)

        # Remove any previously-loaded tabs (keep only Load tab at index 0)
        while self._tabs.count() > 1:
            w = self._tabs.widget(1)
            self._tabs.removeTab(1)
            if w:
                w.deleteLater()
        self._dfm_tab_widgets.clear()
        self._dfm_chamber_sizes.clear()
        self._feeding_tab = None
        self._params_tab = None
        self._opto_tab = None

        # Cache chamber_size per DFM
        for dfm_id, dfm in exp.dfms.items():
            self._dfm_chamber_sizes[dfm_id] = int(dfm.params.chamber_size)

        # Read the experiment's own exclusion group — inside a Project the
        # Design names it (ADR-0010) — from remove_chambers.csv.
        excluded_by_dfm = self._read_excluded_from_file()

        # Feeding summary tab
        try:
            fs = exp.feeding_summary()
        except Exception as exc:
            fs = pd.DataFrame()
            self.statusBar().showMessage(f"Could not compute feeding summary: {exc}")

        self._feeding_tab = FeedingSummaryTab()
        self._feeding_tab.populate(fs, excluded_by_dfm=excluded_by_dfm)
        self._feeding_tab.exclusion_changed.connect(self._on_feeding_exclusion_changed)
        self._feeding_tab.auto_filter_requested.connect(self._on_auto_filter)
        self._feeding_tab.view_criteria_requested.connect(self._on_view_filter_criteria)
        self._feeding_tab.save_requested.connect(self._on_save_exclusions)
        self._tabs.addTab(self._feeding_tab, icon("feeding", category=Category.PLOTS), "Feeding Summary")

        # DFM tabs — convert excluded chamber numbers to well numbers
        if self._initial_qc_dir is not None:
            qc_dir = self._initial_qc_dir
        elif exp.qc_dir is not None and exp.qc_dir.exists():
            qc_dir = exp.qc_dir
        else:
            # Fallback: scan the output root for any qc* directory that exists
            root = exp._output_root or self._experiment_dir
            candidates = sorted(root.glob("qc*")) if root.exists() else []
            qc_dir = candidates[0] if candidates else (root / "qc")
        for dfm_id in sorted(exp.dfms.keys()):
            excl_chambers = excluded_by_dfm.get(dfm_id, [])
            excl_wells = [
                w
                for c in excl_chambers
                for w in self._wells_for_chamber(dfm_id, c)
            ]
            tab = DfmTab(dfm_id, qc_dir, excluded_wells=excl_wells, exp=exp)
            tab.exclusion_changed.connect(self._on_dfm_exclusion_changed)
            tab._tabs.currentChanged.connect(self._on_subtab_changed)
            tab._tabs.currentChanged.connect(self._on_tab_changed_for_help)
            self._dfm_tab_widgets[dfm_id] = tab
            self._tabs.addTab(tab, icon("qc", category=Category.QC), f"DFM {dfm_id}")

        # Opto Light QC tab — only for an optogenetic experiment.  ``is True``
        # rather than truthiness: a stand-in experiment (a mock) answers every
        # attribute with something truthy.
        try:
            optogenetic = getattr(exp, "is_optogenetic", False) is True
        except Exception:  # noqa: BLE001 - no opto layer, no tab
            optogenetic = False
        if optogenetic:
            self._opto_tab = OptoTab(exp)
            self._opto_tab.exclude_requested.connect(self._on_opto_exclude)
            self._tabs.addTab(self._opto_tab, icon("qc", category=Category.QC),
                              "Opto Light QC")

        # Params tab (live recompute)
        self._params_tab = ParamsTab()
        # Seed from the first DFM's params (all DFMs share most params in practice)
        first_dfm = next(iter(exp.dfms.values()), None)
        if first_dfm is not None:
            self._params_tab.populate_from_params(first_dfm.params)
        self._params_tab.recompute_requested.connect(self._on_params_recompute)
        self._tabs.addTab(self._params_tab, icon("sensitivity", category=Category.ANALYZE), "Params")

        self._tabs.currentChanged.connect(self._on_top_tab_changed)

        self._btn_run_qc.setEnabled(True)
        n_dfms = len(self._dfm_tab_widgets)
        message = f"Loaded {n_dfms} DFM(s) from {self._experiment_dir}"
        if the_slice is not None:
            message += (f" as Slice {the_slice.name}: exclusions are saved to its own "
                        f"group, '{self._active_group()}'")
        if not qc_dir.exists():
            ## Handed a loaded experiment whose QC was never written: the
            ## signal-plot tabs will say "not found" — name the fix.
            message += ("  —  no QC reports on disk yet: click 'Run QC' to "
                        "compute them and fill the plot tabs.")
        self.statusBar().showMessage(message)
        self._tabs.setCurrentIndex(1)   # switch to Feeding Summary

    # ------------------------------------------------------------------
    # Subtab synchronisation (same as original viewer)
    # ------------------------------------------------------------------

    def _on_subtab_changed(self, idx: int) -> None:
        self._active_subtab_idx = idx

    def _on_top_tab_changed(self, new_idx: int) -> None:
        tab = self._tabs.widget(new_idx)
        if isinstance(tab, DfmTab):
            target = min(self._active_subtab_idx, tab._tabs.count() - 1)
            tab._tabs.blockSignals(True)
            tab._tabs.setCurrentIndex(target)
            tab._tabs.blockSignals(False)
            tab.sync_help()
        self._on_tab_changed_for_help()

    # ------------------------------------------------------------------
    # Live parameter recompute
    # ------------------------------------------------------------------

    def _on_params_recompute(self, overrides: dict) -> None:
        """Apply *overrides* to every DFM's Parameters and rebuild caches in place."""
        if self._exp is None:
            return
        try:
            new_dfms = {}
            for dfm_id, dfm in self._exp.dfms.items():
                # cast to original field types
                cast: dict = {}
                for k, v in overrides.items():
                    cur = getattr(dfm.params, k)
                    cast[k] = type(cur)(v)
                new_params = dfm.params.with_updates(**cast)
                new_dfms[dfm_id] = dfm.with_params(new_params)
        except Exception as exc:
            self.statusBar().showMessage(f"Recompute failed: {exc}")
            return

        self._exp.dfms = new_dfms
        ## The treatments' chambers too: a serial summary reads them.
        self._exp.design = self._exp.design.with_dfms(new_dfms)
        self._exp._feeding_summary_cache.clear()

        try:
            fs = self._exp.feeding_summary()
        except Exception as exc:
            self.statusBar().showMessage(f"Could not refresh feeding summary: {exc}")
            return

        excluded_by_dfm = self._read_excluded_from_file()
        if self._feeding_tab is not None:
            self._feeding_tab.populate(fs, excluded_by_dfm=excluded_by_dfm)
        ## The opto light QC is computed from the licks, so it moves with them.
        if self._opto_tab is not None:
            self._opto_tab.refresh()
        for tab in self._dfm_tab_widgets.values():
            tab.refresh_program()
        self.statusBar().showMessage(
            "Recomputed feeding/tasting with new parameters"
            + (" and the opto light QC" if self._opto_tab is not None else "")
            + ".  QC plots reflect original disk-cached images; press "
              "Run QC to refresh them."
        )

    # ------------------------------------------------------------------
    # Chamber ↔ well mapping helpers
    # ------------------------------------------------------------------

    def _wells_for_chamber(self, dfm_id: int, chamber: int) -> list[int]:
        """Return the well numbers that belong to *chamber* in *dfm_id*."""
        cs = self._dfm_chamber_sizes.get(dfm_id, 1)
        start = cs * (chamber - 1) + 1
        return list(range(start, start + cs))

    def _chamber_for_well(self, dfm_id: int, well_num: int) -> int:
        """Return the chamber number that contains *well_num* in *dfm_id*."""
        cs = self._dfm_chamber_sizes.get(dfm_id, 1)
        return (well_num - 1) // cs + 1

    # ------------------------------------------------------------------
    # Bidirectional exclusion sync
    # ------------------------------------------------------------------

    def _on_feeding_exclusion_changed(self, dfm_id: int, chamber: int, excluded: bool) -> None:
        """Feeding Summary checkbox toggled → check all wells for that chamber in the DFM tab."""
        if self._syncing:
            return
        self._syncing = True
        try:
            tab = self._dfm_tab_widgets.get(dfm_id)
            if tab is not None:
                for w in self._wells_for_chamber(dfm_id, chamber):
                    tab.set_well_excluded(w, excluded)
        finally:
            self._syncing = False

    def _on_dfm_exclusion_changed(self, dfm_id: int, well_num: int, excluded: bool) -> None:
        """DFM tab well checkbox toggled → exclude the parent chamber in Feeding Summary
        and sync any sibling wells in the same chamber."""
        if self._syncing:
            return
        self._syncing = True
        try:
            chamber = self._chamber_for_well(dfm_id, well_num)
            # Sync the Feeding Summary row for this chamber
            if self._feeding_tab is not None:
                self._feeding_tab.set_chamber_excluded(dfm_id, chamber, excluded)
            # Sync sibling wells in the same chamber (e.g. well 2 when well 1 is toggled)
            tab = self._dfm_tab_widgets.get(dfm_id)
            if tab is not None:
                for w in self._wells_for_chamber(dfm_id, chamber):
                    if w != well_num:
                        tab.set_well_excluded(w, excluded)
        finally:
            self._syncing = False

    def _on_opto_exclude(self, pairs: list) -> None:
        """Tick the ``(dfm, chamber)`` pairs the Opto Light QC tab names, in
        the Feeding Summary and DFM tabs; nothing is saved here."""
        ticked = 0
        self._syncing = True
        try:
            for dfm_id, chamber in pairs:
                dfm_id, chamber = int(dfm_id), int(chamber)
                if self._feeding_tab is not None:
                    self._feeding_tab.set_chamber_excluded(dfm_id, chamber, True)
                tab = self._dfm_tab_widgets.get(dfm_id)
                if tab is not None:
                    for well in self._wells_for_chamber(dfm_id, chamber):
                        tab.set_well_excluded(well, True)
                ticked += 1
        finally:
            self._syncing = False
        self.statusBar().showMessage(
            f"Opto light QC: {ticked} chamber(s) marked excluded.  Click 'Save "
            f"Exclusions…' on the Feeding Summary tab to persist.")

    # ------------------------------------------------------------------
    # Auto filter
    # ------------------------------------------------------------------

    def _apply_exclusions(self, excluded_by_dfm: dict[int, list[int]]) -> None:
        """
        Silently set the exclusion state for all chambers to match *excluded_by_dfm*
        (a mapping of dfm_id → list of excluded chamber numbers).  No signals are
        emitted — updates are applied directly — and nothing is saved.
        """
        # Clear all checkboxes in feeding summary and DFM tabs silently
        if self._feeding_tab is not None and self._feeding_tab._table is not None:
            self._feeding_tab._table.set_all_checked(False)
        for tab in self._dfm_tab_widgets.values():
            for well_num in range(1, 13):
                tab.set_well_excluded(well_num, False)

        # Set excluded chambers
        for dfm_id, chambers in excluded_by_dfm.items():
            for chamber in chambers:
                if self._feeding_tab is not None:
                    self._feeding_tab.set_chamber_excluded(dfm_id, chamber, True)
                tab = self._dfm_tab_widgets.get(dfm_id)
                if tab is not None:
                    for w in self._wells_for_chamber(dfm_id, chamber):
                        tab.set_well_excluded(w, True)

    def _on_view_filter_criteria(self) -> None:
        """Show the filter criteria summary from the last auto_remove_chambers run."""
        summary = (
            getattr(self._exp, "filter_criteria_summary", "") if self._exp is not None else ""
        )
        if not summary:
            summary = (
                "Auto filter has not been run yet.\n\n"
                "Click 'Auto Filter' to apply the auto-removal cutoffs\n"
                "under global.constants in flic_config.yaml, or for a\n"
                "Project's member under design.global.constants in\n"
                "project.yaml."
            )

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Auto Filter Criteria")
        dlg.resize(520, 320)
        ## Window-modal, like the Hub's dialogs, so the help its F1 opens
        ## stays usable beside it.
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        try:
            from labkit.help import install_help_shortcut

            install_help_shortcut(dlg, "app-qc-viewer#auto-filter")
        except Exception:  # noqa: BLE001 - help is optional, the viewer is not
            pass
        layout = QtWidgets.QVBoxLayout(dlg)

        text = QtWidgets.QPlainTextEdit()
        text.setReadOnly(True)
        ## "Monospace" is a family only Linux's fontconfig knows: on Windows
        ## and macOS Qt fell back to the proportional default, and the
        ## summary's columns no longer lined up.
        from PyQt6.QtGui import QFont
        from labkit.ui.fonts import fixed_family

        font = text.font()
        font.setFamily(fixed_family())
        font.setStyleHint(QFont.StyleHint.Monospace)
        text.setFont(font)
        text.setPlainText(summary)
        layout.addWidget(text)

        close_btn = QtWidgets.QPushButton("Close")
        close_btn.clicked.connect(dlg.accept)
        btn_row = QtWidgets.QHBoxLayout()
        help_btn = _help_button("app-qc-viewer#auto-filter",
                                "What Auto Filter applies  (F1)", dlg)
        if help_btn is not None:
            btn_row.addWidget(help_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        dlg.exec()

    def _on_auto_filter(self) -> None:
        """Run ``auto_remove_chambers`` on the loaded experiment and apply results to the UI."""
        if self._exp is None:
            return

        self.statusBar().showMessage("Running auto filter…")
        QtWidgets.QApplication.processEvents()  # let the status bar repaint

        try:
            removed = self._exp.auto_remove_chambers()
        except Exception as exc:
            self.statusBar().showMessage(f"Auto filter failed: {exc}")
            return

        # The chambers the cutoffs remove, from the returned DataFrame
        found: set[tuple[int, int]] = set()
        if removed is not None and not removed.empty:
            for _, row in removed.iterrows():
                found.add((int(row["DFM"]), int(row["Chamber"])))

        ## Added to the ticks already there, never in place of them: a
        ## chamber excluded by hand (a fly found dead) is not let back in
        ## because the cutoffs pass it.  Replacing them dropped every hand
        ## exclusion from the next save without a word.
        ticked = {(dfm_id, chamber)
                  for dfm_id, chambers in self._excluded_chambers_by_dfm().items()
                  for chamber in chambers}
        combined: dict[int, list[int]] = {}
        for dfm_id, chamber in sorted(ticked | found):
            combined.setdefault(dfm_id, []).append(chamber)
        self._apply_exclusions(combined)

        added = len(found - ticked)
        kept = (f"  The {len(ticked)} chamber(s) already ticked stay ticked."
                if ticked else "")
        if added == 0:
            constants = (self._exp.global_constants or {})
            if not constants:
                self.statusBar().showMessage(
                    "Auto filter: no cutoffs under global.constants in flic_config.yaml "
                    "(for a Project's member, design.global.constants in project.yaml) — "
                    "no chambers removed." + kept
                )
            elif found:
                self.statusBar().showMessage(
                    "Auto filter: every chamber the cutoffs remove is already ticked."
                    + kept)
            else:
                self.statusBar().showMessage(
                    "Auto filter: all chambers passed — none excluded." + kept)
        else:
            self.statusBar().showMessage(
                f"Auto filter: {added} chamber(s) marked excluded." + kept
                + "  Click 'Save Exclusions…' to keep them."
            )

    # ------------------------------------------------------------------
    # YAML persistence
    # ------------------------------------------------------------------

    def _active_group(self) -> str:
        """The exclusion group this experiment's removals are written to: a
        Slice's own, or the whole recording's as the design names it
        (``global.exclusion_group``, ``general`` when unset; inside a Project
        the Design's, ADR-0010)."""
        group = getattr(self._exp, "exclusion_group", None)
        if group:
            return str(group)
        return slices_mod.whole_recording_group(getattr(self._exp, "global_config", None))

    def _read_excluded_from_file(self) -> dict[int, list[int]]:
        """Read the experiment's exclusion group from ``remove_chambers.csv``."""
        from .exclusions import read_exclusions

        all_excl = read_exclusions(self._experiment_dir)
        return all_excl.get(self._active_group(), {})

    def _on_save_exclusions(self) -> None:
        """Prompt for a group name then write the current exclusion state to the file."""
        group, ok = QtWidgets.QInputDialog.getText(
            self,
            "Save removed chambers",
            "Save exclusions as group:",
            text=self._active_group(),
        )
        if not ok or not group.strip():
            return
        group = group.strip()
        if not self._confirm_other_analysis_group(group):
            return
        self._save_exclusions_to_file(group=group)

    def _owner_of_group(self, group: str) -> str | None:
        """The analysis other than the loaded one whose own group *group*
        is — ``"the whole recording"`` or ``"Slice early"`` — or ``None``."""
        if group == self._active_group():
            return None
        g = getattr(self._exp, "global_config", None)
        g = g if isinstance(g, dict) else {}
        if group == slices_mod.whole_recording_group(g):
            return "the whole recording"
        for item in slices_mod.usable_slices(g):
            if item.exclusion_group == group:
                return f"Slice {item.name}"
        return None

    def _confirm_other_analysis_group(self, group: str) -> bool:
        """Ask before writing over another analysis's own group: a save
        replaces every row of the group it names, and these ticks were read
        from the loaded analysis's group, not that one's."""
        owner = self._owner_of_group(group)
        if owner is None:
            return True
        from .exclusions import read_exclusions

        rows = sum(len(chambers) for chambers in
                   (read_exclusions(self._experiment_dir).get(group) or {}).values())
        chambers = sum(len(v) for v in self._excluded_chambers_by_dfm().values())
        answer = QtWidgets.QMessageBox.question(
            self, "Save removed chambers",
            f"'{group}' is the own group of {owner}, not of what is loaded "
            f"(its group is '{self._active_group()}').\n\n"
            f"Saving replaces the {rows} row(s) of '{group}' in remove_chambers.csv "
            f"with the {chambers} chamber(s) excluded here, and {owner} is then "
            f"analysed with exactly those removed.\n\nSave to '{group}' anyway?",
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Cancel)
        return answer == QtWidgets.QMessageBox.StandardButton.Save

    def _excluded_chambers_by_dfm(self) -> dict[int, list[int]]:
        """The chambers the tabs exclude now, by DFM."""
        excl_by_dfm: dict[int, list[int]] = {}
        for dfm_id, tab in self._dfm_tab_widgets.items():
            excl_wells = tab.get_excluded_wells()
            cs = self._dfm_chamber_sizes.get(dfm_id, 1)
            excl_chambers = sorted({(w - 1) // cs + 1 for w in excl_wells})
            if excl_chambers:
                excl_by_dfm[dfm_id] = excl_chambers
        return excl_by_dfm

    def _save_exclusions_to_file(self, *, group: str | None = None) -> None:
        """Write the current exclusion state to ``remove_chambers.csv`` under
        *group* (default: :meth:`_active_group`)."""
        from .exclusions import write_exclusions
        group = group or self._active_group()
        excl_by_dfm = self._excluded_chambers_by_dfm()
        try:
            out = write_exclusions(self._experiment_dir, group, excl_by_dfm)
            total = sum(len(v) for v in excl_by_dfm.values())
            self.statusBar().showMessage(
                f"Saved {total} chamber(s) to {out.name}  (group '{group}')"
            )
        except Exception as exc:
            self.statusBar().showMessage(f"Could not write remove_chambers.csv: {exc}")

    def _on_run_qc(self) -> None:
        """Compute QC for the loaded experiment and refresh the DFM tabs.

        The same background pattern as the Load tab's worker; progress
        streams to that tab's log.
        """
        if self._exp is None:
            self.statusBar().showMessage("Load an experiment first.")
            return
        if self._qc_thread is not None and self._qc_thread.isRunning():
            return
        self._btn_run_qc.setEnabled(False)
        self.statusBar().showMessage(
            "Computing QC…  (progress in the Load tab's log)")
        self._qc_thread = QtCore.QThread(self)
        self._qc_worker = _QCWorker(self._exp)
        self._qc_worker.moveToThread(self._qc_thread)
        self._qc_thread.started.connect(self._qc_worker.run)
        self._qc_worker.logged.connect(self._load_tab._append_log)
        self._qc_worker.finished.connect(self._on_qc_written)
        self._qc_worker.errored.connect(self._on_qc_error)
        self._qc_worker.finished.connect(self._qc_thread.quit)
        self._qc_worker.errored.connect(self._qc_thread.quit)
        self._qc_thread.finished.connect(self._qc_worker.deleteLater)
        self._qc_thread.start()

    def _on_qc_written(self, qc_dir) -> None:
        self._btn_run_qc.setEnabled(True)
        qc_dir = Path(qc_dir)
        ## Only the report side of each DFM tab rebuilds; the Exclude Wells
        ## checkboxes (possibly unsaved) stay exactly as they are.
        for tab in self._dfm_tab_widgets.values():
            tab.reload_qc(qc_dir)
        self.statusBar().showMessage(
            f"QC written to {qc_dir} — plot and report tabs refreshed.")

    def _on_qc_error(self, message: str) -> None:
        self._btn_run_qc.setEnabled(True)
        self.statusBar().showMessage(f"QC failed: {message}")

    def _toggle_theme(self) -> None:
        toggle_theme(button=self._btn_theme)

    # ──────────────────────────────────────────────────────────────────
    # Help
    # ──────────────────────────────────────────────────────────────────

    def _install_help_button(self) -> None:
        """Add the top-bar ``?`` and bind F1 to the current tab's topic."""
        self._help_ref = "app-qc-viewer"
        try:
            from labkit.help import install_help_shortcut, open_help
        except Exception:  # noqa: BLE001 - help is optional, the viewer is not
            return
        from labkit.ui.icons import help_color

        btn = QToolButton()
        btn.setIcon(icon("help", color=help_color()))
        btn.setIconSize(QSize(22, 22))
        btn.setToolTip("Open help for the current tab  (F1)")
        btn.setAutoRaise(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda: open_help(self._help_ref))
        self._top_bar.add_right(btn)
        install_help_shortcut(self, lambda: self._help_ref)

    #: Top-level tab label → its help; a DFM tab's follows its sub-tab.
    _TAB_HELP: dict[str, str] = {
        "Load": "app-qc-viewer#the-load-tab",
        "Feeding Summary": "app-qc-viewer#the-feeding-summary-tab",
        "Opto Light QC": "app-qc-viewer#the-opto-light-qc-tab",
        "Params": "app-qc-viewer#the-params-tab",
    }

    def _on_tab_changed_for_help(self, _index: int = -1) -> None:
        """Point the top-bar ``?`` and F1 at the help for the tab showing —
        for a DFM tab, at its sub-tab's."""
        tab = self._tabs.currentWidget()
        if isinstance(tab, DfmTab):
            self._help_ref = tab.help_ref()
            return
        index = self._tabs.currentIndex()
        label = self._tabs.tabText(index) if index >= 0 else ""
        self._help_ref = self._TAB_HELP.get(label, "app-qc-viewer")


# ───────────────────────────────────────────────────────────────────────────
# Entry point
# ───────────────────────────────────────────────────────────────────────────

def main() -> None:
    if len(sys.argv) > 3:
        print("Usage: pyflic-qc [experiment_dir [qc_dir]]", file=sys.stderr)
        sys.exit(1)

    experiment_dir = Path(sys.argv[1] if len(sys.argv) >= 2 else ".").expanduser().resolve()
    if not experiment_dir.is_dir():
        print(f"Error: not a directory: {experiment_dir}", file=sys.stderr)
        sys.exit(1)

    qc_dir: Path | None = None
    if len(sys.argv) >= 3:
        qc_dir = Path(sys.argv[2]).expanduser().resolve()

    sanitize_input_method_environment()
    app = QtWidgets.QApplication(sys.argv)
    apply_app_identity(app)
    app.setApplicationName("FLIC QC Viewer")
    apply_saved_theme(app)
    win = MainWindow(experiment_dir, qc_dir=qc_dir)
    install_excepthook(status_bar_errors(win), owner=win, message=error_line)
    win.show()
    raise SystemExit(run_event_loop(app))


if __name__ == "__main__":
    main()
