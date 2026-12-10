"""
Chamber exclusion groups for pyflic experiments.

Exclusions are stored in ``remove_chambers.csv`` in the project directory.
Each row names a *group*, a DFM id, a chamber index, and an optional note.
Different groups let different scripts (or manual hub runs) apply different
exclusion sets from the same ``flic_config.yaml``.

CSV format::

    group,dfm_id,chamber,note
    general,1,3,low lick count
    general,2,5,

The reading and writing are pyLabKit's Exclusion Groups
(``labkit.description.exclusions``, in ``../pyLabKit``); the format is pyFLIC's
own, to the byte, and is said once in :data:`FORMAT`: its file name, its columns,
its CRLF line ending, other groups' rows kept as they were and the group's rows
after them, and a DFM or chamber read as a whole number.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from labkit.description.exclusions import (
    ExclusionFormat,
    ExclusionsUnreadable,
    read_file,
    write_group,
)


def _whole_number(text: str) -> int | None:
    """A DFM or chamber cell: ``int(text)``, or nothing (the row is ignored)."""
    try:
        return int(text)
    except (TypeError, ValueError):
        return None


#: pyFLIC's ``remove_chambers.csv``.
FORMAT = ExclusionFormat(
    filename="remove_chambers.csv",
    key=("dfm_id", "chamber"),
    normalize={"dfm_id": _whole_number, "chamber": _whole_number},
    unreadable="{path} cannot be read ({error}).",
)


def read_csv_text(path: str | Path) -> str:
    """The text of a CSV a person may have saved from Excel.

    Excel's "CSV UTF-8" starts the file with a byte-order mark, which as
    plain UTF-8 makes the first header ``﻿group``, so no row had a group;
    its "CSV (Comma delimited)" writes Windows-1252, where one ``°`` or ``é``
    is not UTF-8 and the whole file failed to decode.  Either way every
    declaration in it vanished without a word.  UTF-8 (with or without the
    mark) is tried first, then Windows-1252, then Latin-1, which reads any
    bytes.  ``OSError`` is the caller's.
    """
    data = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _rows(experiment_dir: str | Path):
    """The file's usable rows, or none when it cannot be read."""
    try:
        return read_file(experiment_dir, FORMAT).rows
    except ExclusionsUnreadable:
        return ()


def read_exclusions(experiment_dir: str | Path) -> dict[str, dict[int, list[int]]]:
    """Read ``remove_chambers.csv`` and return ``{group: {dfm_id: [chamber, ...]}}``.

    Returns an empty dict if the file does not exist or cannot be parsed.
    Chamber lists within each group/DFM are sorted ascending.
    """
    result: dict[str, dict[int, list[int]]] = {}
    for row in _rows(experiment_dir):
        dfm_id, chamber = row.key
        chambers = result.setdefault(row.group, {}).setdefault(dfm_id, [])
        if chamber not in chambers:
            chambers.append(chamber)
    for group_dict in result.values():
        for dfm_id in group_dict:
            group_dict[dfm_id] = sorted(group_dict[dfm_id])
    return result


def read_exclusion_notes(
    experiment_dir: str | Path,
) -> dict[str, dict[tuple[int, int], str]]:
    """Read ``remove_chambers.csv`` as ``{group: {(dfm, chamber): note}}``.

    :func:`read_exclusions` answers "which chambers" and drops the note.  The
    Exclusion Sheet needs the note as well: without it a standing declaration
    reads back as a blank reason, and re-applying the very sheet that wrote it
    reports a conflict — on every Batch Run, forever.
    """
    result: dict[str, dict[tuple[int, int], str]] = {}
    for row in _rows(experiment_dir):
        result.setdefault(row.group, {})[row.key] = row.note
    return result


def read_applied(
    experiment_dir: str | Path, groups: Sequence[str],
) -> tuple[dict[int, list[int]], dict[tuple[int, int], str]]:
    """What a load applies: the chambers *groups* exclude together, and each
    one's note.

    Returns ``({dfm_id: [chamber, ...]}, {(dfm_id, chamber): note})``.  Only
    chambers with a note are in the second mapping; a chamber two groups name
    takes the note of the first group that gives one.
    """
    by_group = read_exclusion_notes(experiment_dir)
    chambers: dict[int, set[int]] = {}
    notes: dict[tuple[int, int], str] = {}
    for group in groups:
        for (dfm_id, chamber), note in (by_group.get(group) or {}).items():
            chambers.setdefault(dfm_id, set()).add(chamber)
            if note and not notes.get((dfm_id, chamber)):
                notes[(dfm_id, chamber)] = note
    return {d: sorted(c) for d, c in sorted(chambers.items())}, notes


def write_exclusions(
    experiment_dir: str | Path,
    group: str,
    exclusions_by_dfm: dict[int, list[int]],
    notes: dict[tuple[int, int], str] | None = None,
) -> Path:
    """Write/update one named group in ``remove_chambers.csv``.

    All rows for *group* are replaced with the entries in *exclusions_by_dfm*.
    Rows for all other groups are preserved unchanged.  If *exclusions_by_dfm*
    is empty, all rows for *group* are removed.

    A chamber the group already excluded keeps the note the file gave it
    unless *notes* names that chamber.  The QC Viewer's ticks carry no
    notes, and a save from it used to erase every reason in the group
    ("fly died", "drifting baseline").

    Parameters
    ----------
    experiment_dir:
        Project root directory (``remove_chambers.csv`` lives here).
    group:
        Name of the exclusion group to update (e.g. ``"general"``).
    exclusions_by_dfm:
        ``{dfm_id: [chamber, ...]}`` — the complete desired exclusion set for
        this group.  Pass an empty dict to clear the group entirely.
    notes:
        Optional ``{(dfm_id, chamber): note_text}`` for per-entry notes.  A
        chamber named here takes this note, even a blank one; any other
        keeps the note it has.

    Returns
    -------
    Path
        Path to the written ``remove_chambers.csv``.

    Raises ``OSError`` when the file is there but cannot be read: the rows it
    holds are other analyses' declarations, and the audit trail besides, so it
    is never replaced by this one group.
    """
    notes = notes or {}
    rows = []
    for dfm_id in sorted(exclusions_by_dfm):
        for chamber in sorted(exclusions_by_dfm[dfm_id]):
            key = (int(dfm_id), int(chamber))
            rows.append((dfm_id, chamber, notes[key]) if key in notes else (dfm_id, chamber))
    try:
        return write_group(experiment_dir, FORMAT, group, rows, keep_notes=True)
    except ExclusionsUnreadable as err:
        raise OSError(str(err)) from None
