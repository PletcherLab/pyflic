"""Filing one recording folder: its files into ``data/``, here or in a new
folder beside it.

PyMCU, the FLIC's acquisition software, writes each recording into a folder
of its own with its files loose at the top: ``DFM1_0.csv``, ``DFM2_0.csv``,
…, ``Program.txt``, ``Messages.csv``, ``Baselines.csv``.  The Experiment
Editor describes such a folder as it is, but the loader reads a recording only
from the folder's ``data/`` (:func:`pyflic.base.layout.data_dir`).  A
Project's members are filed by :func:`pyflic.base.layout.plan_filing`; this
module is the same repair for one recording folder on its own, which the
Experiment Editor offers in a notice bar and the Analysis Hub asks about when
it is asked to load such a folder.  It has two forms:

* :func:`file_here`: into ``data/`` in this folder;
* :func:`file_into_new_folder`: into ``data/`` in a new folder, made beside
  this one in the same parent folder.  The old folder is removed only if
  nothing is left in it.

**What goes into data/** is every file LabData counts as the recording when it
files the folder (:func:`is_recording_file`), so that a moved folder files
with every file it would have filed unmoved: unmoved, LabData takes the
instrument's own files at the folder's top (``labdata/adapters/flic.py``,
``instrument_files``: the ``DFM<id>_<part>.csv`` files, any case, and
``Program.txt``, ``Messages.csv`` and ``Baselines.csv``); moved, it takes
every file under ``data/`` (``labdata/adapters/pyflic.py``, ``_raw_files``),
and copies each into the run's ``data/`` either way
(``labdata/newrun/fromfolder.py``).  The loader's own older spellings
(``DFM_3.csv``) go there too, since the loader reads them only from there.
So ``data/`` ends up holding the recording and nothing else.

**What stays at the top:** ``flic_config.yaml``, ``experiment_type.yaml`` and
every other ``.yaml``/``.yml``, and an Exclusion Sheet, as filing a member
leaves them (in a new folder, they go to its top).  **Every other loose file**
goes into ``extra_files/``, as filing a member puts it.  Hidden files, Excel's
lock files, the files a file manager keeps for the folder (``Thumbs.db``,
``desktop.ini``), shortcuts (symlinks) and subfolders are left where they are.

**Safety.**  Every move is one ``os.rename`` within one parent folder, so it is
a rename on one drive: nothing is copied, and a file keeps its name and its
timestamps.  Nothing is overwritten.  A shortcut is never followed, and a
recording file that is one refuses the whole move: moving the rest would leave
a recording short of a file.  If a move fails, the rest stop where they are
and :meth:`Outcome.describe` says what moved and what did not.  Nothing is
deleted, except an old folder left empty.  Nothing here runs by itself: a
window offers it, and a person chooses.
"""

from __future__ import annotations

import errno
import os
import re
from dataclasses import dataclass, field

from . import layout
from .exclusion_sheet import SHEET_STEM
from .utils import DFM_FILE_RE

DATA_DIRNAME = layout.DATA_DIRNAME
EXTRA_DIRNAME = layout.EXTRA_DIRNAME

#: LabData's rule for a DFM file (``labdata/adapters/flic.py``: ``_DFM_FILE``,
#: matched whole and in any case).
_LABDATA_DFM = re.compile(r"DFM([0-9]+)_([0-9]+)\.csv", re.IGNORECASE)

#: What PyMCU writes beside the DFM files: LabData counts each with the
#: recording (``instrument_files``), and the loader reads each from ``data/``
#: only.  Matched in any case, as the loader finds them and as the lab's
#: shared drive treats names.
COMPANIONS = ("Program.txt", "Messages.csv", "Baselines.csv")
_COMPANIONS = {name.casefold() for name in COMPANIONS}

#: Left where they are: Excel's lock file beside an open workbook, and hidden
#: files, which are the computer's business (as filing a member leaves them).
_IGNORED_PREFIXES = ("~$", ".")

#: The kinds of move, in the order they are made: an empty ``data/`` carried
#: into a new folder first, then the recording, then what stays at the top,
#: then everything else.
INTO_FOLDER = "folder"
INTO_DATA = "data"
AT_TOP = "top"
INTO_EXTRA = "extra"
_ORDER = (INTO_FOLDER, INTO_DATA, AT_TOP, INTO_EXTRA)

#: What a folder name cannot hold on the lab's Windows computers.
_BAD_CHARACTERS = '<>:"/\\|?*'
#: Names Windows keeps for devices, whatever follows a full stop: a folder
#: cannot be called ``CON`` or ``nul.data`` there.
_RESERVED_NAMES = frozenset({"con", "prn", "aux", "nul",
                             *(f"com{i}" for i in range(1, 10)),
                             *(f"lpt{i}" for i in range(1, 10))})

#: How many names a success lists before "and N more".
_LISTED = 8


def is_recording_file(name: str) -> bool:
    """Whether a file named *name* is part of the recording, and so goes
    into ``data/``: LabData's DFM files and companions, and the loader's own
    DFM spellings."""
    return bool(_LABDATA_DFM.fullmatch(name) or DFM_FILE_RE.match(name)
                or name.casefold() in _COMPANIONS)


def stays_at_top(name: str) -> bool:
    """A config or declaration: ``flic_config.yaml``, ``experiment_type.yaml``
    and every other ``.yaml``/``.yml``, and an Exclusion Sheet."""
    lower = name.lower()
    return (lower.endswith(layout.KEEP_SUFFIXES)
            or lower.partition(".")[0] == SHEET_STEM.lower())


@dataclass(frozen=True)
class Move:
    """One rename: *source* to *destination*, of the kind :data:`INTO_DATA`,
    :data:`AT_TOP`, :data:`INTO_EXTRA` or :data:`INTO_FOLDER`."""

    source: str
    destination: str
    kind: str

    @property
    def name(self) -> str:
        return os.path.basename(self.source)


@dataclass
class Plan:
    """What filing would do, worked out before anything moves.

    *folder* is the recording's folder now; *target* the folder it ends up in
    (*folder* itself, or the new one).  *left* names what stays where it is,
    and why.  *refused* says why nothing can be done; it is empty when the
    plan can be carried out.
    """

    folder: str
    target: str
    moves: list[Move] = field(default_factory=list)
    left: list[tuple[str, str]] = field(default_factory=list)
    refused: str = ""

    @property
    def new_folder(self) -> bool:
        return os.path.normpath(self.target) != os.path.normpath(self.folder)

    @property
    def possible(self) -> bool:
        return not self.refused and any(m.kind == INTO_DATA for m in self.moves)

    def of_kind(self, kind: str) -> list[Move]:
        return [move for move in self.moves if move.kind == kind]


@dataclass
class Outcome:
    """What filing did: the plan, the moves made, and the one that failed."""

    plan: Plan
    moved: list[Move] = field(default_factory=list)
    #: ``(what, why)`` for the move that failed, the new folder included.
    failed: tuple[str, str] | None = None
    #: The old folder, left empty by a move into a new folder, was removed.
    removed_old: bool = False
    #: What the old folder still holds when it was kept.
    still_in_old: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.plan.refused and self.failed is None and bool(self.moved)

    @property
    def folder(self) -> str:
        """Where the recording's folder is now: the new one only when every
        move into it was made."""
        return self.plan.target if self.ok else self.plan.folder

    @property
    def not_moved(self) -> list[Move]:
        done = set(self.moved)
        return [move for move in self.plan.moves if move not in done]

    def describe(self) -> str:
        """What happened, in plain words, for the person who chose it."""
        plan = self.plan
        if plan.refused:
            return f"Nothing was moved: {plan.refused}"
        if self.failed is not None:
            return self._describe_failure()
        data = [m.name for m in self.moved if m.kind == INTO_DATA]
        extra = [m.name for m in self.moved if m.kind == INTO_EXTRA]
        top = [m.name for m in self.moved if m.kind == AT_TOP]
        parts = []
        if plan.new_folder:
            parts.append(f"The recording is now in {plan.target}.")
            parts.append(f"Moved {_count(data)} into its {DATA_DIRNAME} folder: "
                         f"{_names(data)}.")
            if top:
                parts.append(f"{_names(top, every=True)} {_is_are(top)} at its top.")
        else:
            parts.append(f"Moved {_count(data)} into {DATA_DIRNAME}, in {plan.target}: "
                         f"{_names(data)}.")
        if extra:
            parts.append(f"{_count(extra, 'other file')} went into {EXTRA_DIRNAME}: "
                         f"{_names(extra)}.")
        left = [name for name, _why in plan.left]
        if plan.new_folder:
            if self.removed_old:
                parts.append(f"The old folder, {plan.folder}, was left empty and was removed.")
            else:
                still = self.still_in_old or left
                parts.append(f"The old folder, {plan.folder}, still holds "
                             f"{_names(still)}, so it was kept.")
        elif left:
            parts.append(f"Left where {_was_were(left)}: "
                         f"{'; '.join(f'{name} ({why})' for name, why in plan.left)}.")
        return "  ".join(parts)

    def _describe_failure(self) -> str:
        plan = self.plan
        what, why = self.failed
        lines = [f"The move stopped at {what}: {why}"]
        if self.moved:
            lines.append("Moved: " + ", ".join(
                _where_to(move, plan) for move in self.moved) + ".")
        else:
            lines.append("Nothing was moved.")
        rest = [move.name for move in self.not_moved]
        if rest:
            lines.append(f"Not moved, still where {_was_were(rest)} in "
                         f"{plan.folder}: {', '.join(rest)}.")
        lines.append("Nothing was deleted.")
        if self.moved:
            lines.append("Move the files that were not moved yourself, or put the moved "
                         "ones back, before pyFLIC reads this recording.")
        return "\n\n".join(lines)


def _where_to(move: Move, plan: Plan) -> str:
    relative = os.path.relpath(move.destination, os.path.dirname(plan.folder))
    return f"{move.name} → {relative}"


def _count(names, noun: str = "file") -> str:
    return f"{len(names)} {noun}{'' if len(names) == 1 else 's'}"


def _names(names, *, every: bool = False) -> str:
    names = list(names)
    if every or len(names) <= _LISTED:
        return ", ".join(names)
    return ", ".join(names[:_LISTED]) + f" and {len(names) - _LISTED} more"


def _is_are(names) -> str:
    return "is" if len(names) == 1 else "are"


def _was_were(names) -> str:
    return "it was" if len(names) == 1 else "they were"


# ---------------------------------------------------------------------------
# Is it offered?
# ---------------------------------------------------------------------------


def _entries(folder) -> list[os.DirEntry]:
    try:
        with os.scandir(folder) as found:
            return sorted(found, key=lambda entry: entry.name)
    except OSError:
        return []


def _data_problem(folder: str) -> str:
    """Why the folder's ``data`` is in the way, or ``""``: it may be absent,
    or a real folder that is empty, and nothing else."""
    data = os.path.join(folder, DATA_DIRNAME)
    if not os.path.lexists(data):
        return ""
    if os.path.islink(data):
        return f"its {DATA_DIRNAME} is a shortcut (symlink) to somewhere else"
    if not os.path.isdir(data):
        return f"it holds a file named {DATA_DIRNAME}, where the {DATA_DIRNAME} folder belongs"
    try:
        if os.listdir(data):
            return f"it already has a {DATA_DIRNAME} folder with files in it"
    except OSError as err:
        return f"its {DATA_DIRNAME} folder cannot be read ({err.strerror or err})"
    return ""


def why_not(folder) -> str:
    """Why a folder is not offered filing, or ``""`` when it is: it holds a
    DFM file the loader reads loose at its top, its ``data`` folder is absent
    or empty, and its config names no recording elsewhere."""
    folder = os.path.abspath(str(folder))
    if os.path.islink(folder):
        return "the folder is a shortcut (symlink) to somewhere else"
    if not os.path.isdir(folder):
        return "it is not a folder"
    location = layout.data_location(folder)
    if location.referenced:
        return ("its config reads the recording from somewhere else "
                f"({location.describe()})")
    if not layout.dfm_files(folder):
        return "no DFM file sits loose at its top"
    return _data_problem(folder)


def offered(folder) -> bool:
    """Whether a window offers to file *folder*: it holds a recording loose
    at its top, with no ``data`` folder yet (or an empty one), and filing it
    here would work."""
    return plan(folder).possible


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------


def name_problem(folder, name: str) -> str:
    """Why *name* cannot be the new folder beside *folder*, or ``""``."""
    folder = os.path.abspath(str(folder))
    parent = os.path.dirname(folder)
    if name == os.path.basename(folder):
        return (f"“{name}” is this folder's own name.  Change it, for example by "
                "adding to it.")
    if not name.strip():
        return "Type a name for the new folder."
    if name != name.strip():
        return "A folder name cannot start or end with a space."
    if name in (".", ".."):
        return f"“{name}” is not a folder name."
    if any(ch in _BAD_CHARACTERS or ord(ch) < 32 for ch in name):
        return "A folder name cannot hold any of these: " + " ".join(_BAD_CHARACTERS)
    if name.endswith("."):
        return "A folder name cannot end with a full stop."
    if name.partition(".")[0].strip().lower() in _RESERVED_NAMES:
        return f"“{name}” is a name Windows keeps for a device.  Choose another name."
    if os.path.lexists(os.path.join(parent, name)):
        return f"There is already a folder or file named “{name}” in {parent}.  Choose another name."
    return ""


def plan(folder, new_name: str | None = None, *, check_access: bool = True) -> Plan:
    """What filing *folder* would do: into its own ``data/``, or with
    *new_name* into the ``data/`` of a new folder of that name beside it.

    Without *check_access* the plan is what filing would do were pyFLIC
    allowed to change the folders, so that a dry run on a folder it cannot
    change shows the same moves (``pyflic move-into-data``,
    :func:`access_problem`)."""
    folder = os.path.abspath(str(folder))
    parent = os.path.dirname(folder)
    target = folder if new_name is None else os.path.join(parent, new_name)
    result = Plan(folder, target)

    problem = why_not(folder)
    if not problem and new_name is not None:
        problem = name_problem(folder, new_name)
        if not problem and os.stat(folder).st_dev != os.stat(parent).st_dev:
            problem = (f"{folder} is the top of a drive, so a folder beside it "
                       "would be on another drive")
    if not problem and check_access:
        problem = access_problem(folder, new_name)
    if problem:
        result.refused = problem
        return result

    data = os.path.join(target, DATA_DIRNAME)
    extra = os.path.join(target, EXTRA_DIRNAME)
    extra_problem = "" if result.new_folder else _extra_problem(folder)
    for entry in _entries(folder):
        name = entry.name
        source = entry.path
        if entry.is_symlink():
            if is_recording_file(name):
                result.refused = (f"{name} is a shortcut (symlink) to a file somewhere "
                                  "else.  Move this recording's files yourself")
                result.moves.clear()
                return result
            result.left.append((name, "a shortcut"))
            continue
        if entry.is_dir(follow_symlinks=False):
            if name == DATA_DIRNAME:
                if result.new_folder:     # empty: why_not saw to that
                    result.moves.append(Move(source, data, INTO_FOLDER))
                continue
            result.left.append((name, "a folder"))
            continue
        if not entry.is_file(follow_symlinks=False):
            result.left.append((name, "not an ordinary file"))
            continue
        if name.startswith(_IGNORED_PREFIXES):
            result.left.append((name, "a hidden file" if name.startswith(".")
                                else "a lock file Excel left"))
            continue
        if name.lower() in layout.SYSTEM_FILES:
            result.left.append((name, "a file the computer keeps for the folder"))
            continue
        if is_recording_file(name):
            result.moves.append(Move(source, os.path.join(data, name), INTO_DATA))
        elif stays_at_top(name):
            if result.new_folder:
                result.moves.append(Move(source, os.path.join(target, name), AT_TOP))
        elif extra_problem:
            result.left.append((name, extra_problem))
        elif os.path.lexists(os.path.join(extra, name)):
            result.left.append((name, f"{EXTRA_DIRNAME}/{name} is there already"))
        else:
            result.moves.append(Move(source, os.path.join(extra, name), INTO_EXTRA))
    ## The DFM files first, then what PyMCU writes beside them, as it lists them.
    result.moves.sort(key=lambda move: (_ORDER.index(move.kind), _companion_rank(move.name)))
    if check_access:
        problem = access_problem(folder, new_name, result.moves)
        if problem:
            result.refused = problem
            result.moves.clear()
    return result


def access_problem(folder, new_name: str | None = None, moves=()) -> str:
    """Why pyFLIC may not make the moves filing *folder* takes, or ``""``:
    it must be able to change *folder* (and, with *new_name*, to make a
    folder in its parent), and each folder already there that one of
    *moves* goes into, such as an ``extra_files/`` or an empty ``data/``,
    so that it never stops half-way."""
    folder = os.path.abspath(str(folder))
    parent = os.path.dirname(folder)
    if new_name is not None and not os.access(parent, os.W_OK):
        return f"pyFLIC cannot make a folder in {parent}"
    if not os.access(folder, os.W_OK):
        return f"pyFLIC cannot change {folder}"
    for into in dict.fromkeys(os.path.dirname(move.destination) for move in moves):
        if os.path.isdir(into) and not os.access(into, os.W_OK):
            return f"pyFLIC cannot change {into}"
    return ""


def _companion_rank(name: str) -> int:
    folded = [companion.casefold() for companion in COMPANIONS]
    return folded.index(name.casefold()) + 1 if name.casefold() in folded else 0


def _extra_problem(folder: str) -> str:
    extra = os.path.join(folder, EXTRA_DIRNAME)
    if os.path.islink(extra):
        return f"{EXTRA_DIRNAME} is a shortcut (symlink)"
    if os.path.lexists(extra) and not os.path.isdir(extra):
        return f"{EXTRA_DIRNAME} is a file, not a folder"
    return ""


# ---------------------------------------------------------------------------
# Carrying it out
# ---------------------------------------------------------------------------


def file_here(folder) -> Outcome:
    """Move *folder*'s recording into its own ``data/``."""
    return carry_out(plan(folder))


def file_into_new_folder(folder, name: str) -> Outcome:
    """Make the folder *name* beside *folder* and move the recording into
    its ``data/``, the configs to its top and the other loose files into its
    ``extra_files/``; then remove *folder* if nothing is left in it."""
    return carry_out(plan(folder, name))


def _plain(err: OSError) -> str:
    return err.strerror or str(err)


def carry_out(the_plan: Plan) -> Outcome:
    """Make *the_plan*'s moves one at a time, stopping at the first that
    fails.  Nothing is overwritten and nothing is copied."""
    outcome = Outcome(the_plan)
    if the_plan.refused:
        return outcome
    if not the_plan.possible:
        the_plan.refused = "there is nothing to move"
        return outcome
    if the_plan.new_folder:
        try:
            os.mkdir(the_plan.target)      # refuses a name that is already there
        except OSError as err:
            outcome.failed = (f"making the new folder {the_plan.target}", _plain(err))
            return outcome
    for move in the_plan.moves:
        try:
            if move.kind != INTO_FOLDER:
                holder = os.path.dirname(move.destination)
                if not os.path.isdir(holder):
                    os.mkdir(holder)
            if os.path.lexists(move.destination):
                raise FileExistsError(
                    errno.EEXIST, f"{os.path.relpath(move.destination, the_plan.target)} "
                                  "is there already, and nothing is overwritten")
            os.rename(move.source, move.destination)
        except OSError as err:
            outcome.failed = (move.name, _plain(err))
            break
        outcome.moved.append(move)
    if the_plan.new_folder and outcome.failed is None:
        try:
            os.rmdir(the_plan.folder)       # only ever an empty folder
            outcome.removed_old = True
        except OSError:
            outcome.still_in_old = [entry.name for entry in _entries(the_plan.folder)]
    return outcome
