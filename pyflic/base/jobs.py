"""Jobs: what pyFLIC's windows do to a recording, without a window.

A **Job** changes something on disk and says what, in one JSON answer (the
Pletcher Lab's Lab App Standard, "A Job's answer").  It is a dry run unless
given ``--commit``: the dry run reads everything, works out the whole
answer, writes nothing, and gives a ``basis``, which ``--commit
--if-unchanged <basis>`` takes back so that nothing is written over a file
that changed since.

``pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]``
    writes the description into ``flic_config.yaml`` as the Experiment
    Editor's *File → Save* would (:func:`pyflic.base.describe.set_description`);
``pyflic move-into-data <folder> [--new-folder NAME]``
    what the Experiment Editor's **Move them into data** and **Into a new
    folder…** do (:func:`move_into_data`).

Every Job keeps these rules, and ``tests/test_jobs.py`` holds them:

* **A dry run writes nothing**, and gives the same answer on a folder pyFLIC
  cannot change, but for ``cannot_write``, which says why the commit could
  not write.
* **It imports no Qt and needs no display.**
* **stdout holds the answer and nothing else**, in ASCII, every path
  absolute.  Whatever pyFLIC prints while working goes to stderr.
* **It exits 0 when ``ok``, 1 when not and 2 for a command typed wrongly**,
  and on failure the last line of stderr is a sentence a person can act on.
* It takes the person as pyFLIC's windows do: ``--person HANDLE``, then
  ``LABHUB_PERSON``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from .describe import DescribeFailure, _empty_answer, _problem, set_description
from .lookups import UsageError, _one_line

#: The environment variable the Lab Release arrives in (the Standard, clause 10).
ENV_RELEASE = "LABHUB_RELEASE"

_JOB_RULES = """\
What it keeps to:
  - Without --commit it is a dry run: it writes nothing, and gives the same
    answer on a folder pyFLIC cannot change, but for cannot_write, which says
    why the commit could not write.
  - With --commit --if-unchanged BASIS (the dry run's basis) it writes
    nothing if a file it read has changed since that dry run.
  - stdout holds only the JSON answer, in ASCII, with every path absolute.
  - It opens no window and needs no display.
  - It exits with 0 when ok, 1 when not and 2 for a command typed wrongly;
    on failure the last line it writes to stderr is a sentence saying what
    to do.
  - --person HANDLE (or the environment variable LABHUB_PERSON) names whom
    it runs for."""

_ANSWER = """\
The answer (the Lab App Standard's "A Job's answer"):
  ok            false when a problem of level error stopped it
  dry_run       true without --commit
  cannot_write  in a dry run, null when the commit could write, else why not
  basis         in a dry run, what to give --if-unchanged on commit
  problems      each with level (error | warning), where (a key path),
                message (the Experiment Editor's words) and fix
  would_write, would_remove, would_move   what the commit would do
  wrote, removed, moved                   what the commit did
  result        what it worked out (below)
  app           pyFLIC's name, version and commit, and the Lab Release"""

HELP = {
    "describe": """\
usage: pyflic describe show <folder> [--person HANDLE]
       pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]

A recording's description, as the Experiment Editor shows and saves it:
about:, the design in global: and the chambers in dfms:.

  describe show   say what the description is, what the Editor's Save would
                  warn about, and what is still missing (a Lookup)
  describe set    write a description into flic_config.yaml, as the
                  Editor's File -> Save would (a Job: a dry run unless
                  --commit)

Run `pyflic describe show --help` or `pyflic describe set --help` for each.
""",
    "describe set": f"""\
usage: pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]

Write a recording's description into its flic_config.yaml, as the
Experiment Editor's File -> Save would.

What it is for: describing a recording without opening the Experiment
Editor, and getting the same file the Editor would have saved.

What it needs: the recording's folder (or its flic_config.yaml), and the
description, in flic_config.yaml's own keys, as YAML or JSON, from a file or
from stdin (--from -).  `pyflic describe show` gives one to start from.
  about:   title, purpose, experimenter, series, organism, sex (female, male
           or mixed), age_at_start, protocol (name, version, link), notes,
           and factors: each factor's kind and each level's meaning
  global:  experiment_type, chamber_layout, well_names,
           experimental_design_factors, control_level
  dfms:    each DFM's id, chambers, paired_chambers or chamber_groups
           (Progressive Ratio), and params: pi_direction (two wells)
What it states replaces what the recording says; what it leaves out stays.
null or "" clears a field.  A DFM it lists is changed, or added as Add DFM
adds one; a DFM it leaves out stays as it is.  A Progressive Ratio DFM the
file does not describe yet, listed without paired_chambers or
chamber_groups, takes Program.txt's groups, as the file would be read.
Without --from it types nothing, and writes what the Editor's Save would
write as the file is.

What it writes: flic_config.yaml, whole or not at all, keeping every key it
does not edit; never about.run, nor a level's term, label or role.  Like
the Editor, it cleans a chamber's text (spaces become _), gives a two-well
DFM that states no side the experiment's, fills an empty Organism with
Drosophila melanogaster and, with --person, an empty Experimenter with the
person.  Beside a recording of a lab Experiment Type it writes that type's
copy (experiment_type.yaml), and removes one for a shipped type.

What it refuses, with the Editor's message: a chamber whose levels are not
the design's, a DFM listed twice, what the Experiment Type requires, a key
the Editor has no field for, and a Project member whose flic_member.yaml
names a config in another folder.  It passes on the Editor's warnings, such
as one sex beside a Sex factor.

  --from FILE | -           the description; - reads it from stdin
  --start-from RECORDING    first do what Start from another recording...
                            does, from that recording's folder or config;
                            the description is typed after it
  --commit                  write; without it nothing is written
  --if-unchanged BASIS      with --commit: write nothing if a file read has
                            changed since the dry run that gave BASIS

{_ANSWER}
result holds: config, created, description (as written), defaults (the
values pyFLIC filled in, which no one stated), changed (key paths), diff,
kept (what the Editor keeps as read), and with --start-from, replaced (what
the Editor would have asked about) and took.

{_JOB_RULES}
""",
    "move-into-data": f"""\
usage: pyflic move-into-data <folder> [--new-folder NAME] [--commit]
                             [--if-unchanged BASIS] [--person HANDLE]

Move a recording's loose files into data/, as the Experiment Editor's
Move them into data and Into a new folder... do.

What it is for: filing a recording that PyMCU left loose at the top of its
folder, so that pyFLIC's loader and LabData read it.

What it needs: the folder.  It is offered for a folder with a DFM file
loose at its top and no data folder yet (or an empty one), whose config
reads no recording from elsewhere.

What it moves: the DFM files, Program.txt, Messages.csv and Baselines.csv
into data/; every other loose file into extra_files/.  Configs (.yaml) and
an Exclusion Sheet stay at the top.  Hidden files, shortcuts and folders
stay where they are.  With --new-folder NAME it makes the folder NAME beside
this one and moves everything into it, the configs to its top, then removes
the old folder if nothing is left in it.  Every move is a rename on one
drive; nothing is copied, overwritten or deleted.

  --new-folder NAME     into a new folder NAME beside this one
  --commit              move; without it nothing moves
  --if-unchanged BASIS  with --commit: move nothing if the folder has
                        changed since the dry run that gave BASIS

{_ANSWER}
result holds: folder, target (where the recording ends up), new_folder,
into_data, into_extra, at_top and left (what stays, and why), and after a
commit, says: what the Editor would say.

{_JOB_RULES}
""",
}

#: Each Job's options that take a value, and its flags.
_OPTIONS = {
    "describe set": (("--from", "--start-from", "--if-unchanged"), ("--commit",)),
    "move-into-data": (("--new-folder", "--if-unchanged"), ("--commit",)),
}


def app_answer() -> dict:
    """``app`` in a Job's answer: pyFLIC's version Lookup, with the Lab
    Release it was handed."""
    from pyflic import APP_NAME, __version__
    from pyflic.handover import version_answer

    return {**version_answer(APP_NAME, __version__, Path(__file__).resolve().parents[1]),
            "release": os.environ.get(ENV_RELEASE) or None}


def _parse(command: str, argv) -> tuple[str | None, list[str], dict] | None:
    """The person, the folders and the options; ``None`` when help was given."""
    from pyflic.handover import take_person

    takes, flags = _OPTIONS[command]
    person, rest = take_person(list(argv))
    folders: list[str] = []
    options: dict = {}
    args = iter(rest)
    reading = True
    for arg in args:
        name, has_value, value = arg.partition("=")
        if reading and arg == "--":
            reading = False
        elif reading and arg in ("-h", "--help"):
            sys.stdout.write(HELP[command])
            return None
        elif reading and name in takes:
            if not has_value:
                value = next(args, None)
                if value is None:
                    raise UsageError(f"{name} needs a value.  Run `pyflic {command} --help` "
                                     "to see what it takes.")
            options[name] = value
        elif reading and arg in flags:
            options[arg] = True
        elif reading and arg.startswith("-") and arg != "-":
            raise UsageError(f"pyflic {command} has no option {arg}.  Run `pyflic {command} "
                             "--help` to see what it takes; write -- before a folder whose "
                             "name starts with -.")
        else:
            folders.append(arg)
    if len(folders) != 1:
        raise UsageError(f"pyflic {command} takes one folder, and was given {len(folders)}.  "
                         f"Run `pyflic {command} --help` to see what it takes.")
    return person, folders, options


def _read_from(source: str) -> str:
    if source == "-":
        data = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else \
            sys.stdin.read().encode("utf-8")
        where = "stdin"
    else:
        try:
            data = Path(source).expanduser().read_bytes()
        except OSError as err:
            raise DescribeFailure(f"pyFLIC could not read the description from {source} "
                                  f"({err.strerror or err}).") from None
        where = source
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DescribeFailure(f"The description from {where} is not UTF-8 text.") from None


# ---------------------------------------------------------------------------
# move-into-data
# ---------------------------------------------------------------------------


def _listing(folder: str) -> list[tuple]:
    out = []
    try:
        with os.scandir(folder) as found:
            for entry in found:
                try:
                    info = entry.stat(follow_symlinks=False)
                    out.append((entry.name, stat.S_IFMT(info.st_mode), info.st_size,
                                info.st_mtime_ns))
                except OSError:
                    out.append((entry.name, None, None, None))
    except OSError as err:
        out.append(("", err.errno))
    return sorted(out, key=repr)


def _move_basis(folder: str, target: str) -> str:
    from .recording_folder import DATA_DIRNAME, EXTRA_DIRNAME

    digest = hashlib.sha256()
    for where in (folder, os.path.join(folder, DATA_DIRNAME),
                  os.path.join(folder, EXTRA_DIRNAME)):
        digest.update(os.fsencode(where) + repr(_listing(where)).encode())
    digest.update(os.fsencode(target) + repr(os.path.lexists(target)).encode())
    return f"v1:{digest.hexdigest()[:32]}"


def move_into_data(folder, new_name: str | None = None, *, commit: bool = False,
                   if_unchanged: str | None = None) -> dict:
    """``pyflic move-into-data``: the Experiment Editor's **Move them into
    data** (or, with *new_name*, **Into a new folder…**).  A dry run unless
    *commit*.  Returns the Job's answer, without ``app``."""
    from . import recording_folder as rf

    answer = _empty_answer(not commit)
    problems = answer["problems"]
    folder = os.path.abspath(os.path.expanduser(str(folder)))
    if not os.path.isdir(folder):
        problems.append(_problem("error", None, f"There is no folder at {folder}."))
        return answer
    plan = rf.plan(folder, new_name, check_access=False)
    if plan.refused or not plan.possible:
        why = plan.refused or "there is nothing to move"
        problems.append(_problem("error", None, f"Nothing can be moved: {why}."))
        return answer
    moves = [{"from": m.source, "to": m.destination} for m in plan.moves]
    removes = [plan.folder] if plan.new_folder and not plan.left else []
    answer["result"] = {
        "folder": plan.folder,
        "target": plan.target,
        "new_folder": plan.new_folder,
        "into_data": [m.name for m in plan.of_kind(rf.INTO_DATA)],
        "into_extra": [m.name for m in plan.of_kind(rf.INTO_EXTRA)],
        "at_top": [m.name for m in plan.of_kind(rf.AT_TOP)],
        "left": [{"name": name, "why": why} for name, why in plan.left],
    }
    cannot = rf.access_problem(folder, new_name)
    if not cannot and new_name is not None and not os.access(folder, os.W_OK):
        cannot = f"pyFLIC cannot change {folder}"
    cannot = f"{cannot}, so nothing can be moved." if cannot else None
    basis = _move_basis(plan.folder, plan.target)
    answer["ok"] = True
    if not commit:
        answer.update({"would_move": moves, "would_remove": removes,
                       "cannot_write": cannot, "basis": basis})
        return answer
    if if_unchanged is not None and if_unchanged != basis:
        answer["ok"] = False
        problems.append(_problem(
            "error", None, f"{folder} has changed since the dry run that gave this basis.  "
            "Nothing was moved.", "Run the dry run again, read what it would move, and "
            "commit with its basis."))
        return answer
    if cannot:
        answer["ok"] = False
        answer["cannot_write"] = cannot
        problems.append(_problem("error", None, cannot))
        return answer
    outcome = rf.carry_out(rf.plan(folder, new_name))
    answer["moved"] = [{"from": m.source, "to": m.destination} for m in outcome.moved]
    answer["removed"] = [plan.folder] if outcome.removed_old else []
    answer["result"]["says"] = outcome.describe()
    if not outcome.ok:
        answer["ok"] = False
        problems.append(_problem("error", None, " ".join(outcome.describe().split())))
    return answer


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def _run(command: str, person: str | None, folder: str, options: dict) -> dict:
    commit = bool(options.get("--commit"))
    if_unchanged = options.get("--if-unchanged")
    if if_unchanged is not None and not commit:
        raise UsageError("--if-unchanged goes with --commit: it is the basis of the dry run "
                         "the commit follows.")
    if command == "describe set":
        text = _read_from(options["--from"]) if "--from" in options else ""
        answer = set_description(folder, text, start_from=options.get("--start-from"),
                                 person=person, commit=commit, if_unchanged=if_unchanged)
    else:
        answer = move_into_data(folder, options.get("--new-folder"), commit=commit,
                                if_unchanged=if_unchanged)
    answer["result"].setdefault("person", person)
    return answer


_ORDER = ("ok", "dry_run", "cannot_write", "basis", "problems", "would_write",
          "would_remove", "would_move", "wrote", "removed", "moved", "result", "app")


def main(command: str, argv) -> int:
    """Run the Job *command* (``describe set`` or ``move-into-data``) on
    *argv* and return the exit code."""
    try:
        parsed = _parse(command, argv)
        if parsed is None:
            return 0
        person, folders, options = parsed
        with redirect_stdout(sys.stderr):
            try:
                answer = _run(command, person, folders[0], options)
            except DescribeFailure as err:
                answer = _empty_answer("--commit" not in options)
                answer["problems"].append(_problem("error", None, str(err)))
            except OSError as err:
                answer = _empty_answer("--commit" not in options)
                answer["problems"].append(_problem(
                    "error", err.filename, f"pyFLIC could not read or write "
                    f"{err.filename or folders[0]} ({err.strerror or err}).  Check that you "
                    "may change the folder."))
            except UsageError:
                raise
            except Exception as err:  # noqa: BLE001 - a fault must still end in a sentence
                traceback.print_exc(file=sys.stderr)
                answer = _empty_answer("--commit" not in options)
                answer["problems"].append(_problem(
                    "error", None, f"`pyflic {command}` stopped on a fault in pyFLIC "
                    f"({type(err).__name__}: {err}).  Report it to whoever keeps pyFLIC, "
                    "with the lines above."))
            answer["app"] = app_answer()
    except UsageError as err:
        print(HELP[command].splitlines()[0], file=sys.stderr)
        print(_one_line(err), file=sys.stderr)
        return 2
    answer = {key: answer[key] for key in _ORDER if key in answer}
    sys.stdout.write(json.dumps(answer, indent=2) + "\n")
    sys.stdout.flush()
    if answer["ok"]:
        return 0
    errors = [p["message"] for p in answer["problems"] if p["level"] == "error"]
    print(_one_line(errors[0] if errors else f"`pyflic {command}` did not finish."),
          file=sys.stderr)
    return 1
