from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath
from typing import Iterable, Sequence


_nsre = re.compile(r"(\d+)")

#: The Environmental Monitor's id.  PyMCU writes its records as
#: ``DFM99_<n>.csv`` beside the DFMs' (27 columns, ``W1``-``W6`` relay and
#: output states), so every DFM-id discovery skips it and the loader refuses
#: it (decision 5 of ``docs/v4-data-plan.md``).
ENVIRONMENTAL_MONITOR_ID = 99
ENVIRONMENTAL_MONITOR_MESSAGE = "DFM 99 is the Environmental Monitor, not a DFM"


#: The DFM export spellings the loader reads, in exact case: ``DFM3_1.csv``
#: (version 3), ``DFM_3.csv`` and ``DFM_3_1.csv`` (version 2).  The loader,
#: the config's cross-check, the layout classifier, the linter and
#: scaffolding all find a recording's files by this one rule
#: (:func:`dfm_files_for`, :func:`dfm_file_id`), so a folder the classifier
#: calls loadable is one the loader reads, on every filesystem.
DFM_FILE_RE = re.compile(r"^DFM(?:(?P<v3>\d+)_\d+|_(?P<v2>\d+)(?:_\d+)?)\.csv$")


def dfm_file_id(name: str) -> int | None:
    """The DFM id a recording file *name* holds, or ``None`` when the loader
    would not read it (:data:`DFM_FILE_RE`)."""
    match = DFM_FILE_RE.match(name)
    if match is None:
        return None
    return int(match.group("v3") if match.group("v3") is not None else match.group("v2"))


def dfm_files_for(folder, dfm_id: int) -> tuple[list[Path], int]:
    """``(files, version)``: the files the loader reads for *dfm_id* in
    *folder*, in order.  Every version-3 ``DFM<id>_<n>.csv``; else version 2's
    ``DFM_<id>.csv``; else its ``DFM_<id>_<n>.csv``.  ``([], 0)`` when there
    is none.  A copy such as ``DFM1_0 - Copy.csv`` is no part of it."""
    folder = Path(folder)
    v3: list[Path] = []
    v2_single: list[Path] = []
    v2_linked: list[Path] = []
    try:
        names = os.listdir(folder)
    except OSError:
        return [], 0
    for name in names:
        match = DFM_FILE_RE.match(name)
        if match is None or dfm_file_id(name) != int(dfm_id):
            continue
        path = folder / name
        if not path.is_file():
            continue
        if match.group("v3") is not None:
            v3.append(path)
        elif name.count("_") == 1:
            v2_single.append(path)
        else:
            v2_linked.append(path)
    if v3:
        return natural_sorted(v3), 3
    if v2_single:
        return v2_single[:1], 2
    if v2_linked:
        return natural_sorted(v2_linked), 2
    return [], 0


#: How a table pyFLIC writes for people is encoded: UTF-8 with the
#: byte-order mark, which Excel needs to read a ``µ``, an ``é`` or a ``¹¹¹⁸``
#: as written; without it Excel on Windows reads the file in its own code
#: page (Scott, 2026-12-12).  Read with it too: ``utf-8-sig`` reads a table
#: with the mark and one without alike.
RESULT_CSV_ENCODING = "utf-8-sig"


def write_result_csv(frame, path, **options) -> None:
    """Write *frame* to *path* as a table for people: with the byte-order mark
    (:data:`RESULT_CSV_ENCODING`), and ``\n`` line ends on every system, so
    the file is the same bytes on Windows as on macOS and Linux.  *options*
    are ``DataFrame.to_csv``'s.  Not for what pyFLIC reads as its input, nor
    for the exclusion files, which other programs read as plain UTF-8."""
    frame.to_csv(path, encoding=RESULT_CSV_ENCODING, lineterminator="\n", **options)


#: What ``pd.read_csv`` reads as missing by default, for the columns that
#: hold numbers (pandas' own list).
_DEFAULT_NA = ("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
               "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
               "n/a", "nan", "null")


def read_result_csv(path, label_columns=()):
    """A results table pyflic wrote, read back with its *label_columns* as
    the text they were written as.

    By default ``pd.read_csv`` takes ``None``, ``NA``, ``null`` or ``nan`` for
    a missing value and ``01`` for the number 1, so a treatment or factor
    level so named left every pooled statistic (``groupby`` drops NaN), or
    came back as another level.  A label column of *path* is read as text,
    and only an empty cell is missing there; every other column is read as
    before.  The names in *label_columns* the file does not have are
    ignored."""
    import pandas as pd

    wanted = set(label_columns)
    encoding = RESULT_CSV_ENCODING
    if not wanted:
        return pd.read_csv(path, encoding=encoding)
    header = list(pd.read_csv(path, nrows=0, encoding=encoding).columns)
    labels = [c for c in header if c in wanted]
    if not labels:
        return pd.read_csv(path, encoding=encoding)
    na_values = {c: ([""] if c in wanted else list(_DEFAULT_NA)) for c in header}
    return pd.read_csv(path, keep_default_na=False, na_values=na_values,
                       dtype={c: str for c in labels}, encoding=encoding)


def is_environmental_monitor(dfm_id) -> bool:
    """Whether *dfm_id* names the Environmental Monitor, not a DFM."""
    try:
        return int(dfm_id) == ENVIRONMENTAL_MONITOR_ID
    except (TypeError, ValueError):
        return False


def natural_key(s: str) -> list[object]:
    return [int(text) if text.isdigit() else text.lower() for text in _nsre.split(s)]


def natural_sorted(paths: Iterable[Path]) -> list[Path]:
    return sorted(list(paths), key=lambda p: natural_key(p.name))


def range_is_specified(rng: Sequence[float]) -> bool:
    """Whether *rng* names a window rather than the whole-recording sentinel
    ``(0, 0)``.  Compares the pair, not its sum, as
    :func:`pyflic.base.windowing.is_full_range` does, so ``(-5, 5)`` is a
    window."""
    return len(rng) == 2 and not (float(rng[0]) == 0.0 and float(rng[1]) == 0.0)


#: The power of pyflic's lick transform (``transform_licks``): Licks^0.25.
LICK_TRANSFORM_POWER = 0.25


def lick_total(a, b, *, transformed: bool):
    """Two wells' Licks together.  On the fourth-root scale the total is the
    root of the summed counts, (A + B)^¼, never A^¼ + B^¼: the counts are
    recovered (``value ** 4``), summed and transformed again.  Works on
    numbers, arrays and Series alike; NaN propagates."""
    if not transformed:
        return a + b
    return (a ** 4 + b ** 4) ** LICK_TRANSFORM_POWER


def range_bounds(rng: Sequence[float]) -> tuple[float, float]:
    """``(start, end)`` for a specified range, with the open end resolved.

    ``0`` (and any non-positive end) is pyflic's "through the end of the
    recording" sentinel — ``windowing.as_range_minutes`` hands the tail Facet
    to the loaders as ``(start, 0)`` — so it becomes ``inf`` here instead of
    being read as a literal minute, which used to leave the last facet of
    every faceted experiment empty.
    """
    a, b = float(rng[0]), float(rng[1])
    if b <= 0.0:
        b = float("inf")
    return a, b


#: Whether a refused write is most likely a file another program holds open:
#: Windows will not let a table open in Excel, or a PDF open in a reader, be
#: written over, renamed or replaced.  A test sets it to try Windows' words.
OPEN_FILES_ARE_LOCKED = os.name == "nt"


def error_text(err: BaseException) -> str:
    """*err* in words a person can act on (Scott, 2026-12-12).  On Windows a
    ``PermissionError`` is most often a file open in another program, so the
    file is named with what to do; otherwise it is the exception's own words,
    as they were."""
    if isinstance(err, PermissionError) and OPEN_FILES_ARE_LOCKED:
        name = PureWindowsPath(str(err.filename)).name if err.filename else "A file"
        return (f"{name} could not be written: it may be open in another program, "
                "such as Excel.  Close it and run again.")
    return str(err)
