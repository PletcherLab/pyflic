"""Lookups: questions pyFLIC answers in JSON, writing nothing.

A **Lookup** is a command that prints one JSON answer and changes nothing on
disk (the Pletcher Lab's Lab App Standard, clause 8).  A person's own script,
the Lab Hub, or Claude in a Chat asks one to learn what pyFLIC's windows would
show, without opening a window:

``pyflic inspect <folder>``
    what a folder is, as pyFLIC sees it (:func:`inspect_folder`);
``pyflic lint <dir | flic_config.yaml> --json``
    the linter's findings (:func:`lint_answer`).  Without ``--json``,
    ``pyflic lint`` prints its text exactly as before;
``pyflic experiment-types [folder]``
    the Experiment Types and Chamber Layouts on offer
    (:func:`experiment_types_answer`);
``pyflic describe show <folder>``
    a recording's description as the Experiment Editor shows it, what its
    Save would warn about, and what is still missing
    (:func:`describe_answer`, :func:`pyflic.base.describe.show`);
``pyflic skill``
    pyFLIC's own Skill, the text of ``agent/pyflic-plugin/skills/pyflic/SKILL.md``
    (:func:`skill_answer`).

Every one keeps these rules, and ``tests/test_lookups.py`` holds them:

* **It writes nothing**: no cache, no temporary file, no lock, beside the data
  or anywhere else, so it answers the same on a folder that cannot be
  written.  ``inspect`` says whether the folder can be written, and that one
  field is all a read-only folder changes.
* **It imports no Qt and needs no display.**
* **stdout holds the JSON answer and nothing else**, in ASCII (so any console
  reads it), with every path absolute.  Whatever pyFLIC's own code prints
  while answering goes to stderr.
* **On failure it exits non-zero**, and the last line of stderr is one
  sentence a person can act on.  A wrong command line exits 2; a folder that
  cannot be answered for exits 1.
* **It prints no recording's signal**: names, sizes, dates and findings only.
* It takes the person as pyFLIC's windows do, ``--person HANDLE`` and then
  ``LABHUB_PERSON`` (:func:`labkit.handover.take_person`).  The answer names
  the person and is otherwise the same for anyone.

Each answer starts with ``app`` (``pyFLIC``), ``lookup`` (the command) and
``person``.  Only the functions named above build an answer; :func:`main` is
the command line around them.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import stat
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

#: How many top-level entries ``inspect`` lists before it only counts them.
MAX_LISTED = 1000
#: How many folders ``inspect`` walks looking for Projects beneath a folder
#: that is none of pyFLIC's own kinds.  The Batch walk's own limit is 20000
#: (:data:`pyflic.base.batch.MAX_WALKED_DIRECTORIES`); a Lookup must answer in
#: seconds, so it looks less far and says when it stopped (``truncated``).
WALK_BUDGET = 1000

#: The kinds of folder ``inspect`` tells apart, in the order it decides them.
KIND_PROJECT = "project"
KIND_MEMBER = "member"
KIND_EXPERIMENT = "experiment"
KIND_RECORDING = "recording"
KIND_BATCH = "batch"
KIND_NONE = "none"

#: Where a folder's recording is.
WHERE_LOOSE = "loose"      # DFM files loose at the folder's top
WHERE_DATA = "data"        # in the folder's own data/
WHERE_NAMED = "named"      # where its config names it (data_folder:, flic_member.yaml)
WHERE_NONE = "none"


class LookupFailure(Exception):
    """A Lookup could not answer.  The message is one sentence a person can
    act on, and is the last line the command writes to stderr."""


class UsageError(LookupFailure):
    """The command line was wrong: exit 2, after the usage line."""


# ---------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------


def _abs(path) -> str:
    return os.path.abspath(os.fspath(path))


def _when(seconds: float) -> str:
    """A modification time as ISO 8601, in local time with its offset."""
    return _dt.datetime.fromtimestamp(seconds).astimezone().isoformat(timespec="seconds")


def _one_line(text: str) -> str:
    """*text* as one line, so a name holding a line break cannot split the
    sentence that must come last on stderr."""
    return str(text).replace("\r", "\\r").replace("\n", "\\n")


def _entry(path: str) -> dict:
    """One file or folder as the answer lists it: never followed, never read."""
    name = os.path.basename(path)
    try:
        info = os.lstat(path)
    except OSError as err:
        return {"name": name, "path": path, "type": "unreadable", "size": None,
                "modified": None, "problem": err.strerror or str(err)}
    if stat.S_ISLNK(info.st_mode):
        kind, size = "shortcut", None
    elif stat.S_ISDIR(info.st_mode):
        kind, size = "folder", None
    elif stat.S_ISREG(info.st_mode):
        kind, size = "file", info.st_size
    else:
        kind, size = "other", None
    item = {"name": name, "path": path, "type": kind, "size": size,
            "modified": _when(info.st_mtime)}
    if kind == "shortcut":
        item["points_to"] = os.path.realpath(path)
    return item


def _names(folder: str) -> list[str]:
    """The names in *folder*, sorted.  A folder that cannot be listed is a
    failure: nothing true could be said about it."""
    try:
        return sorted(os.listdir(folder))
    except OSError as err:
        raise LookupFailure(
            f"pyFLIC cannot list the folder {folder} ({err.strerror or err}).  "
            "Check that you may read it, or give another folder.") from None


def _existing_folder(folder) -> str:
    path = _abs(folder)
    if not os.path.lexists(path):
        raise LookupFailure(f"There is no folder at {path}.  Check the path, "
                            "and give the folder itself.")
    if not os.path.isdir(path):
        raise LookupFailure(f"{path} is a file, not a folder.  Give the folder "
                            "that holds it.")
    return path


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def _member_answer(member) -> dict:
    return {
        "name": member.name,
        "folder": _abs(member.directory),
        "status": member.status,
        "detail": member.detail or None,
        "usable": member.usable,
        "configured": member.configured,
        "dfms": list(member.dfm_ids),
    }


def _symlinked_recording_file(folder: str) -> str:
    """The refusal :func:`pyflic.base.recording_folder.plan` gives a recording
    file that is a shortcut, or ``""``.  ``why_not`` does not check this and
    ``plan`` checks it only after the folder proved writable, so it is asked
    here to keep the offer the same on a read-only folder."""
    from .recording_folder import is_recording_file

    for name in _names(folder):
        if is_recording_file(name) and os.path.islink(os.path.join(folder, name)):
            return (f"{name} is a shortcut (symlink) to a file somewhere "
                    "else.  Move this recording's files yourself")
    return ""


def _recording(path: str) -> dict:
    from . import layout
    from .recording_folder import is_recording_file

    location = layout.data_location(path)
    own_data = layout.data_dir(path)
    if location.referenced:
        where, folder = WHERE_NAMED, _abs(location.path)
    elif layout.dfm_files(own_data):
        where, folder = WHERE_DATA, own_data
    elif layout.dfm_files(path):
        where, folder = WHERE_LOOSE, path
    else:
        where, folder = WHERE_NONE, None

    files: list[dict] = []
    dfms: list[int] = []
    problem = location.problem or None
    if folder is not None and os.path.isdir(folder):
        dfms = layout.dfm_ids(folder)
        try:
            names = sorted(os.listdir(folder))
        except OSError as err:
            ## The recording's data, named by a member, may lie where this
            ## computer cannot list it: said here, as the rest is answered.
            names = []
            problem = problem or (f"pyFLIC cannot list the folder {folder} "
                                  f"({err.strerror or err}), so it cannot say which "
                                  "recording files are there.  Check that you may read it.")
        files = [_entry(os.path.join(folder, name)) for name in names
                 if is_recording_file(name)]
    loose = [name for name in _names(path) if is_recording_file(name)
             and not os.path.isdir(os.path.join(path, name))]
    return {
        "where": where,
        "folder": folder,
        "named_by": location.describe() if location.referenced else None,
        "problem": problem,
        "dfms": dfms,
        "files": files,
        "loose_files": loose,
    }


def _says(kind: str, answer: dict) -> str:
    """The folder in one sentence, in pyFLIC's words."""
    recording = answer["recording"]
    status, detail = answer["status"], answer["status_detail"]
    if kind == KIND_PROJECT:
        members = answer["project"]["members"]
        usable = sum(1 for m in members if m["usable"])
        return (f"A Project: it has a project.yaml and {len(members)} member(s), "
                f"{usable} of which pyFLIC can analyse as they stand.")
    if kind == KIND_BATCH:
        found = answer["batch"]["projects"]
        more = " (the search stopped early, so there may be more)" if \
            answer["batch"]["truncated"] else ""
        return f"A folder of Projects: {len(found)} Project(s) beneath it{more}."
    if kind == KIND_NONE:
        return ("None of pyFLIC's kinds of folder: it holds no project.yaml, no "
                "flic_config.yaml or flic_member.yaml, and no DFM file at its top "
                "or in data/.")
    if kind == KIND_RECORDING:
        if recording["where"] == WHERE_LOOSE:
            text = ("A loose recording: its DFM files sit at its top, not in data/, "
                    "and it has no flic_config.yaml.")
        else:
            text = ("A recording with data: its DFM files are in data/, and it has "
                    "no flic_config.yaml.")
    else:
        if kind == KIND_MEMBER:
            text = f"A member of the Project {answer['project']['folder']}"
        else:
            text = "An Experiment Directory"
        if answer["config"]["member_file"]:
            text += ": its flic_member.yaml names its recording's config."
        else:
            text += ": it has its own flic_config.yaml."
    if status == "ok":
        return text + " pyFLIC can analyse it as it stands."
    if status:
        return text + f" pyFLIC cannot analyse it as it stands ({status}: {detail})."
    return text


def inspect_folder(folder) -> dict:
    """What *folder* is, as pyFLIC's windows see it.  Reads names, sizes and
    dates, and a config only where pyFLIC's own layout rules read one; parses
    no recording.

    ``kind`` is decided in this order: ``project`` (a ``project.yaml``),
    ``member`` (one of a Project's members, by the Project's own rule),
    ``experiment`` (an Experiment Directory: ``flic_config.yaml`` or
    ``flic_member.yaml``), ``recording`` (DFM files, loose at the top or in
    ``data/``, and no config), ``batch`` (Projects somewhere beneath), and
    ``none``.

    ``move_into_data`` is whether pyFLIC's windows offer to move the
    recording's loose files into ``data/``, judged by the folder's shape.
    The windows also need the folder to be writable, which ``writable``
    says, so that a read-only folder changes only that field.
    """
    from . import batch as _batch
    from . import layout
    from . import project as _project
    from .recording_folder import why_not

    path = _existing_folder(folder)
    names = _names(path)
    parent = os.path.dirname(path)

    status_of = layout.classify(path)
    member = None
    is_project = _project.is_project_dir(path)
    if not is_project and _project.is_project_dir(parent):
        real = os.path.realpath(path)
        member = next((m for m in layout.members_in(parent)
                       if os.path.realpath(m.directory) == real), None)
        if member is not None:
            status_of = member          # the Project's view: a duplicate is one

    found = layout.config_location(path)
    member_file = os.path.join(path, layout.MEMBER_FILENAME)
    config = {
        "path": _abs(found.path),
        "exists": os.path.isfile(found.path),
        "member_file": member_file if os.path.isfile(member_file) else None,
        "named": found.written,
        "problem": found.problem or None,
    }
    recording = _recording(path)

    reason = why_not(path) or _symlinked_recording_file(path)
    writable = os.access(path, os.W_OK)

    answer: dict = {
        "folder": path,
        "name": os.path.basename(path),
        "kind": KIND_NONE,
        "says": "",
        "status": status_of.status or None,
        "status_detail": status_of.detail or None,
        "config": config,
        "recording": recording,
        "move_into_data": {"offered": not reason, "reason": reason or None},
        "writable": writable,
        "writable_reason": None if writable else f"pyFLIC cannot change {path}",
        "project": None,
        "batch": None,
        "files": [_entry(os.path.join(path, name)) for name in names[:MAX_LISTED]],
        "files_not_listed": max(0, len(names) - MAX_LISTED),
    }
    if os.path.islink(path):
        answer["points_to"] = os.path.realpath(path)

    if is_project:
        kind = KIND_PROJECT
        answer["project"] = {
            "folder": path,
            "file": os.path.join(path, _project.PROJECT_FILENAME),
            "members": [_member_answer(m) for m in layout.members_in(path)],
        }
    elif member is not None:
        kind = KIND_MEMBER
        answer["project"] = {
            "folder": parent,
            "file": os.path.join(parent, _project.PROJECT_FILENAME),
            "members": None,
        }
    elif layout.has_config(path):
        kind = KIND_EXPERIMENT
    elif recording["where"] in (WHERE_LOOSE, WHERE_DATA):
        kind = KIND_RECORDING
    else:
        walk = _batch._Walk(path)
        walk._budget = WALK_BUDGET
        found_below = walk.run()
        if found_below["projects"]:
            kind = KIND_BATCH
            answer["batch"] = {
                "projects": [{
                    "key": p.key,
                    "folder": _abs(p.directory),
                    "members": len(p.members),
                    "usable": len(p.usable),
                    "blocked": len(p.blocked),
                } for p in found_below["projects"]],
                "skipped": [{"key": key, "folder": os.path.join(path, key), "why": why}
                            for key, why in found_below["skipped"]],
                "truncated": found_below["truncated"],
            }
        else:
            kind = KIND_NONE
    answer["kind"] = kind
    if kind in (KIND_PROJECT, KIND_BATCH, KIND_NONE):
        answer["status"] = answer["status_detail"] = None
    answer["says"] = _says(kind, answer)
    return answer


# ---------------------------------------------------------------------------
# lint --json
# ---------------------------------------------------------------------------


def lint_answer(target) -> dict:
    """``pyflic lint``'s findings for *target*, a folder or one
    ``flic_config.yaml``: the same checks, the same files and the same counts
    as the text, with absolute paths.

    For a folder that is every ``flic_config.yaml`` beneath it, then the
    migration checks (ADR-0005 to ADR-0008, ADR-0020).  ``errors`` and
    ``warnings`` count both; ``ok`` is no error.  A file pyFLIC cannot read,
    or migration checks that stop on a fault, are an error in the answer
    where the text would stop with a traceback.
    """
    from .migration_lint import MigrationIssue, check_tree
    from .project import is_experiment_dir
    from .yaml_lint import LintIssue, lint_flic_config

    path = Path(_abs(target))
    if not path.exists():
        raise LookupFailure(f"There is nothing at {path} to lint.  Give a folder, "
                            "or a flic_config.yaml.")
    kind = "file" if path.is_file() else "folder"
    files = [path] if kind == "file" else sorted(path.rglob("flic_config.yaml"))

    configs: list[dict] = []
    errors = warnings = 0
    for cfg in files:
        try:
            issues = lint_flic_config(cfg)
        except Exception as err:  # noqa: BLE001 - one bad file hides no other
            issues = [LintIssue("error", f"pyFLIC could not read this file: {err}")]
        n_err = sum(1 for i in issues if i.severity == "error")
        n_warn = sum(1 for i in issues if i.severity == "warning")
        errors += n_err
        warnings += n_warn
        configs.append({
            "file": _abs(cfg),
            "errors": n_err,
            "warnings": n_warn,
            "issues": [{
                "severity": i.severity,
                "message": i.message,
                "line": i.line,
                "column": i.column,
                "key": i.path,
                "text": i.format(Path(_abs(cfg))),
            } for i in issues],
        })

    notes: list[str] = []
    migration: list[dict] = []
    if kind == "folder":
        if not is_experiment_dir(path) and not files:
            notes.append(f"no flic_config.yaml found under {path}")
        try:
            found = check_tree(path)
        except OSError:
            raise
        except Exception as err:  # noqa: BLE001 - the findings above still stand
            ## Should a check stop on a fault, the text stops here with a
            ## traceback.  The answer keeps what was found and says the
            ## migration checks did not finish.
            found = [MigrationIssue(
                "error",
                f"the migration checks stopped on a fault in pyFLIC "
                f"({type(err).__name__}: {err})",
                "correct the errors found in the configs, then lint again; if "
                "it still stops, report it to whoever keeps pyFLIC", str(path))]
        for issue in found:
            if issue.severity == "error":
                errors += 1
            elif issue.severity == "warning":
                warnings += 1
            migration.append({
                "severity": issue.severity,
                "message": issue.message,
                "fix": issue.fix,
                "path": _abs(issue.path) if issue.path else None,
                "text": issue.format(),
            })
    return {
        "target": str(path),
        "kind": kind,
        "ok": errors == 0,
        "errors": errors,
        "warnings": warnings,
        "configs": configs,
        "migration": migration,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# experiment-types
# ---------------------------------------------------------------------------


def _type_answer(definition, where: str) -> dict:
    from .experiment_types import ExperimentType

    etype = ExperimentType(definition)
    light = definition.light
    return {
        "name": definition.name,
        "label": definition.label,
        "from": where,
        "custom": definition.name == "Custom",
        "description": definition.description,
        "chamber_layout": definition.chamber_layout,
        "layout_free": definition.chamber_layout is None,
        "light": list(light) if isinstance(light, tuple) else light,
        "light_text": definition.light_text(),
        "required_wells": list(etype.required_wells or ()),
        "factors": list(definition.factors),
        "treatment_control": definition.treatment_control,
        "roles": list(definition.roles) if definition.roles else None,
        "modules": [{"id": m.id, "title": m.title, "summary": m.summary}
                    for m in etype.modules],
        "file": _abs(definition.source) if definition.source else None,
    }


def experiment_types_answer(folder=None) -> dict:
    """The Experiment Types and Chamber Layouts a config can name.

    The types are pyFLIC's shipped ones (Custom first), then the lab
    library's, then, for *folder*, the copy beside its data
    (``experiment_type.yaml``, at the Project's root for a member).  Where the
    copy and a library type share a name, the copy is listed in the library
    type's place, because that is the one a config there reads.  ``from``
    says which each is.  A library file that cannot be used is left out and
    named in ``library.problems``.
    """
    from .experiment_types import LAYOUT_CHAMBER_SIZE, library

    path = _existing_folder(folder) if folder is not None else None
    layouts = [{
        "name": name,
        "wells_per_chamber": size,
        "chambers_per_dfm": 12 if size == 1 else 6,
    } for name, size in LAYOUT_CHAMBER_SIZE.items()]

    lab, problems = library.library_definitions()
    copy, copy_problem = None, None
    if path is not None:
        try:
            copy = library.read_copy(path)
        except ValueError as err:
            copy_problem = str(err)
    copy_key = library.name_key(copy.name) if copy is not None else None

    entries = [_type_answer(d, "shipped") for d in library.shipped_definitions()]
    for definition in sorted(lab, key=lambda d: d.name.lower()):
        if library.name_key(definition.name) == copy_key:
            continue
        entries.append(_type_answer(definition, "library"))
    if copy is not None:
        entries.append(_type_answer(copy, "copy"))

    library_dir = _abs(library.library_dir())
    copy_path = _abs(library.copy_path(path)) if path is not None else None
    return {
        "folder": path,
        "chamber_layouts": layouts,
        "experiment_types": entries,
        "library": {
            "folder": library_dir,
            "exists": os.path.isdir(library_dir),
            "problems": problems,
        },
        "copy": {
            "path": copy_path,
            "exists": bool(copy_path) and os.path.isfile(copy_path),
            "problem": copy_problem,
            "drift": library.copy_drift(path) if path is not None else None,
        },
    }


def describe_answer(folder, person: str | None = None) -> dict:
    """``pyflic describe show``: :func:`pyflic.base.describe.show`."""
    from .describe import DescribeFailure, show

    try:
        return show(folder, person)
    except DescribeFailure as err:
        raise LookupFailure(str(err)) from None


#: pyFLIC's clone: the folder that holds the package, ``agent/`` and ``docs/``.
_CLONE = Path(__file__).resolve().parents[2]
#: pyFLIC's own plugin for Claude Code, and its one Skill.
PLUGIN_DIR = _CLONE / "agent" / "pyflic-plugin"
SKILL_FILE = PLUGIN_DIR / "skills" / "pyflic" / "SKILL.md"
#: The guide the Skill points to for reading pyFLIC's results.
INTERPRETATION_GUIDE = _CLONE / "docs" / "ai-agent-interpretation-guide.md"


def _skill_head(text: str) -> dict:
    """The Skill's ``name`` and ``description``, from the YAML between the
    ``---`` lines that open SKILL.md; empty when it has none."""
    import yaml

    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}
    for end, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            try:
                head = yaml.safe_load("\n".join(lines[1:end]))
            except yaml.YAMLError:
                return {}
            return head if isinstance(head, dict) else {}
    return {}


def skill_answer() -> dict:
    """``pyflic skill``: pyFLIC's own Skill, the text of its SKILL.md exactly,
    for a client that loads no Skill."""
    try:
        text = SKILL_FILE.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise LookupFailure(
            f"pyFLIC's Skill is not here ({SKILL_FILE}): this pyFLIC was not "
            "installed from its clone, which keeps it in agent/pyflic-plugin.  "
            "Use a pyFLIC installed from its clone.") from None
    head = _skill_head(text)
    guide = INTERPRETATION_GUIDE if INTERPRETATION_GUIDE.is_file() else None
    return {
        "name": str(head.get("name") or SKILL_FILE.parent.name),
        "description": str(head.get("description") or ""),
        "text": text,
        "path": str(SKILL_FILE),
        "plugin": str(PLUGIN_DIR),
        "interpretation_guide": str(guide) if guide else None,
    }


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------

_RULES = """\
What it keeps to:
  - It writes nothing: no cache, no temporary file, no lock, so it gives the
    same answer on a folder that cannot be written.
  - stdout holds only the JSON answer, in ASCII, with every path absolute.
  - It opens no window, needs no display and prints no recording's signal.
  - On failure it exits with a code other than 0, and the last line it
    writes to stderr is a sentence saying what to do.
  - --person HANDLE (or the environment variable LABHUB_PERSON) names whom
    it runs for.  The answer names the person and is otherwise the same."""

HELP = {
    "inspect": f"""\
usage: pyflic inspect <folder> [--person HANDLE]

Say what a folder is, as pyFLIC's windows see it, in JSON.

What it is for: deciding what to do with a folder before doing it.  It
tells a loose recording (DFM files at the folder's top), a recording with
its files in data/, an Experiment Directory (a flic_config.yaml, or a
flic_member.yaml naming the recording's config), a member of a Project, a
Project (project.yaml), a folder of Projects, and a folder that is none of
these.

What it needs: one folder.  It reads names, sizes and dates, and reads a
config only where pyFLIC's layout rules do.  It parses no recording.

The answer:
  kind            project | member | experiment | recording | batch | none
  says            the same in one sentence
  status          what a run would make of it (ok, unfiled recording,
                  no config, no recording, ambiguous, unreadable,
                  duplicate), with status_detail saying why
  config          the config it reads, and any problem with it
  recording       where its recording is (loose | data | named | none),
                  the DFMs there and their files with sizes and dates,
                  and any problem reading it, such as a data folder a
                  member names that cannot be listed
  move_into_data  whether pyFLIC's windows offer to move the loose files
                  into data/ ("offered"), and why not ("reason")
  writable        whether pyFLIC could change the folder; the windows need
                  that too before they offer the move
  project, batch  the Project and its members, or the Projects found
                  beneath the folder
  files           every entry at the folder's top, with size and date

{_RULES}
""",
    "lint": f"""\
usage: pyflic lint <dir | flic_config.yaml> [--json] [--person HANDLE]

Check flic_config.yaml files and report what the Project overhaul changed.

What it is for: finding the mistakes in a recording's or a Project's
configs that would stop or change an analysis, before running it.

What it needs: a folder, which is checked with every flic_config.yaml
beneath it and the migration checks; or one flic_config.yaml.

Without --json it prints one finding per line and the counts, and exits
with 1 when there is an error, as it always has.

With --json it is a Lookup.  It prints the same findings as JSON: for each
config its file, and each issue's severity, message, line, column, key and
the line the text would print; then the migration findings with their fix;
then the counts ("errors", "warnings") and "ok".  It exits with 0 whenever
it could check, whatever it found.

{_RULES.replace("What it keeps to:", "What it keeps to, with --json:", 1)}
""",
    "experiment-types": f"""\
usage: pyflic experiment-types [folder] [--person HANDLE]

List the Experiment Types and Chamber Layouts a config can name, in JSON.

What it is for: offering a person the real choices when describing a
recording or a Project.  An Experiment Type sets the Chamber Layout, the
wells it needs, the light it expects and the analyses that run; a config
names it in global: experiment_type:.

What it needs: nothing, or a folder.  Without a folder it lists the types
shipped with pyFLIC and those in the lab's library.  With one, it also lists
the copy of a lab type kept beside that folder's data
(experiment_type.yaml, at the Project's top for a member), and says whether
that copy differs from the library's.

The answer:
  chamber_layouts   single_well and two_well, with their chambers per DFM
  experiment_types  each type's name, label, where it comes from
                    (shipped | library | copy), description, Chamber Layout
                    (null when the config chooses), light, required wells,
                    factors, Treatment control, Roles and Analysis Modules
  library           the library's folder, and any file in it that cannot
                    be used
  copy              the copy beside the folder, and any problem or drift

{_RULES}
""",
    "describe show": f"""\
usage: pyflic describe show <folder> [--person HANDLE]

Say what a recording's description is, as the Experiment Editor shows it,
in JSON: its About, its design and its chambers.

What it is for: reading a recording's description, and learning what is
wrong or missing in it, before changing it with `pyflic describe set`.

What it needs: the recording's folder (or its flic_config.yaml).  A folder
with no config yet is described as the Editor would start it: one DFM for
each DFM in its data.  A Project member's design is its Project's.

The answer:
  folder, config        the recording's folder and the config it reads
                        (for a member, the one its flic_member.yaml names)
  exists                whether that config exists yet
  member_file, project  the member's flic_member.yaml and project.yaml
  design_from_project   true when the design is the Project's
  filed_as              about.run: the lab catalogue's name for it, if filed
  experiment_type       its name, label, Chamber Layout, required wells,
                        factors, Treatment control, and whether its DFMs
                        have Chamber Groups
  description           about:, global: (the design) and dfms: (each DFM's
                        id, chambers, Chamber Groups and PI Direction), in
                        flic_config.yaml's keys, as the Editor's Save
                        writes them; `pyflic describe set` takes it back
  defaults              values the Editor fills in that no one stated: the
                        organism's default, and the person as Experimenter
  problems              what the Editor's Save warns about, a DFM described
                        that the data does not hold among them, each with
                        level (error: it would make the analysis wrong;
                        warning), where (a key path), message and fix
  missing               what it does not say yet, each as a question
  dfms_in_data, dfms_described   the DFMs in the data, and those described
  program               what Program.txt says was run, and when
  kept                  key paths the Editor keeps as the file has them
  saved_as_is           whether the Editor's Save would leave the file
                        byte for byte as it is

{_RULES}
""",
    "skill": f"""\
usage: pyflic skill [--person HANDLE]

Print pyFLIC's own Skill in JSON: the instructions Claude follows to
describe, check, analyse and report on a FLIC recording or a Project with
pyFLIC's commands.

What it is for: a client that loads no Skill.  Given this text, Claude
works as the Skill says: it reads before asking, asks the person for what
the files do not say, shows each Job's dry run before writing, repeats
pyFLIC's checks, and leaves to pyFLIC's windows what a person decides
there.  Every command's own --help says what that command does without it.

What it needs: nothing.  It reads agent/pyflic-plugin/skills/pyflic/SKILL.md
in pyFLIC's clone, the Skill the plugin in agent/pyflic-plugin loads.

The answer:
  name, description     the Skill's name, and when to use it
  text                  SKILL.md, exactly as it is on disk
  path                  SKILL.md's path
  plugin                the plugin's folder, which Claude Code loads with
                        claude --plugin-dir
  interpretation_guide  pyFLIC's guide to reading its results, which the
                        Skill points to (null when it is not there)

{_RULES}
""",
}

#: What each command takes: (fewest folders, most folders, its flags).
_SHAPE = {
    "inspect": (1, 1, ()),
    "lint": (1, 1, ("--json",)),
    "experiment-types": (0, 1, ()),
    "describe show": (1, 1, ()),
    "skill": (0, 0, ()),
}

_BUILD = {
    "inspect": lambda args, _person: inspect_folder(args[0]),
    "lint": lambda args, _person: lint_answer(args[0]),
    "experiment-types": lambda args, _person: experiment_types_answer(args[0] if args else None),
    "describe show": lambda args, person: describe_answer(args[0], person),
    "skill": lambda _args, _person: skill_answer(),
}


def _usage(command: str) -> str:
    return HELP[command].splitlines()[0]


def _parse(command: str, argv) -> tuple[str | None, list[str]] | None:
    """The person and the folders, or None when help was asked for and given."""
    from labkit.handover import take_person

    fewest, most, flags = _SHAPE[command]
    person, rest = take_person(list(argv))
    folders: list[str] = []
    options = True
    for arg in rest:
        if options and arg == "--":
            options = False
        elif options and arg in ("-h", "--help"):
            sys.stdout.write(HELP[command])
            return None
        elif options and arg in flags:
            continue
        elif options and arg.startswith("-") and arg != "-":
            raise UsageError(f"pyflic {command} has no option {arg}.  Run "
                             f"`pyflic {command} --help` to see what it takes; "
                             "write -- before a folder whose name starts with -.")
        else:
            folders.append(arg)
    if not fewest <= len(folders) <= most:
        wanted = "one folder" if fewest == most == 1 else "at most one folder"
        if most == 0:
            wanted = "no folder"
        if command == "lint":
            wanted = "one folder or one flic_config.yaml"
        raise UsageError(f"pyflic {command} takes {wanted}, and was given "
                         f"{len(folders)}.  Run `pyflic {command} --help` to see "
                         "what it takes.")
    return person, folders


def _os_sentence(command: str, err: OSError) -> str:
    where = f" {err.filename}" if err.filename else ""
    return (f"pyFLIC could not read{where} ({err.strerror or err}), so `pyflic "
            f"{command}` has no answer.  Check that you may read the folder.")


def main(command: str, argv) -> int:
    """Run the Lookup *command* on *argv* (the arguments after it) and return
    the exit code: 0 with the answer on stdout, 1 when it cannot answer, 2
    for a wrong command line."""
    from pyflic import APP_NAME

    try:
        parsed = _parse(command, argv)
        if parsed is None:
            return 0
        person, folders = parsed
        ## Anything pyFLIC's own code prints while answering goes to stderr,
        ## so that stdout is the answer and nothing else.
        with redirect_stdout(sys.stderr):
            built = _BUILD[command](folders, person)
    except UsageError as err:
        print(_usage(command), file=sys.stderr)
        print(_one_line(err), file=sys.stderr)
        return 2
    except LookupFailure as err:
        print(_one_line(err), file=sys.stderr)
        return 1
    except OSError as err:
        print(_one_line(_os_sentence(command, err)), file=sys.stderr)
        return 1
    except Exception as err:  # noqa: BLE001 - a fault must still end in a sentence
        traceback.print_exc(file=sys.stderr)
        print(_one_line(f"`pyflic {command}` stopped on a fault in pyFLIC "
                        f"({type(err).__name__}: {err}).  Report it to whoever "
                        "keeps pyFLIC, with the lines above."), file=sys.stderr)
        return 1
    answer = {"app": APP_NAME, "lookup": command, "person": person, **built}
    sys.stdout.write(json.dumps(answer, indent=2) + "\n")
    sys.stdout.flush()
    return 0
