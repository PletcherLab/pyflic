"""``pyflic run-qc``, ``pyflic run-analysis`` and ``pyflic report --json``:
the Analysis Hub's runs without a window.

Each is a Job (the Lab App Standard's "A Job's answer") with no dry run: it
writes its results each time it runs, only inside the folder it was given,
and says what it wrote.  None changes a config, a description or an
Exclusion Sheet; none writes beside a recording a Member names in another
folder (ADR-0031), since everything pyFLIC writes for a Member goes into the
Member's folder.

``run-qc <folder>``
    **Run QC**: on a recording, what the Hub's button runs on it loaded
    whole (the QC Set minus the Selection, the whole recording and then each
    Slice the Selection keeps); on a Project, the same in every Member, as a
    Project Script's ``run_in_experiments`` runs it.  It never writes
    exclusions: **Save Exclusions…** stays a person's act.
``run-analysis <folder> [--binsize MIN]``
    **Run analysis** on a recording, with the Bin size box's value; on a
    Project, **Analyze all members** and then **Build combined analysis**.
``report <folder> --json``
    ``pyflic report``, with an answer naming the PDF, the Markdown and the
    figures.

What each wrote is read off the folder: every file whose size, time or
identity changed while the Job ran, so the answer cannot leave one out, each
named where it really is.  Nothing is run through a shortcut (symlink) that
leads out of the folder: a member linked from elsewhere, or a results folder
that is a shortcut (:func:`links_out`); a file written outside all the same
is an error in the answer.  The
Job's progress (the Hub's log lines) goes to stderr.  No answer holds the
recording's signal: only what a run found, in counts.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Any

from .describe import _abs, _empty_answer, _problem

#: The Bin size box's range and its starting value (the Hub's Analyze card).
BINSIZE_RANGE = (0.5, 600.0)
BINSIZE_DEFAULT = 30.0
#: How the written files are sorted in ``result``.
TABLE_SUFFIXES = (".csv", ".tsv", ".xlsx")
FIGURE_SUFFIXES = (".png", ".svg", ".jpg", ".jpeg")
REPORT_SUFFIXES = (".pdf", ".md")
#: The per-DFM QC summary: what Run QC's integrity report found, in counts.
DFM_QC_KEYS = ("n_rawdata", "generation", "elapsed_minutes", "index_increments_by_one",
               "lost_records", "repeated_records", "data_breaks_count",
               "unknown_instruction_rows", "late_records", "ceiling_wells",
               "ceiling_board_minutes")


class RunFailure(Exception):
    """What stops a run before it starts, in words a person can act on."""


def binsize_value(text: str | None) -> float:
    """``--binsize`` as the Bin size box takes it: a number of minutes from
    0.5 to 600, kept to two decimals.  Raises ``ValueError`` with the words."""
    if text is None:
        return BINSIZE_DEFAULT
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ValueError(f"--binsize is {text!r}; give the bin in minutes, such as 30.") \
            from None
    low, high = BINSIZE_RANGE
    if not low <= value <= high:
        raise ValueError(f"--binsize is {text}; the Bin size box takes {low:g} to "
                         f"{high:g} minutes.")
    return round(value, 2)


# ---------------------------------------------------------------------------
# What a run wrote, and what it warned of
# ---------------------------------------------------------------------------


def real(path) -> str:
    """*path* made absolute and followed through every shortcut (symlink):
    where a file written there lands."""
    return os.path.realpath(os.path.abspath(os.path.expanduser(str(path))))


def inside(path, folder) -> bool:
    """Whether *path* is *folder* or lies in it, each where it really is."""
    path, folder = real(path), real(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def snapshot(folder) -> dict[str, tuple]:
    """Every file under *folder*, by the path where it really is, with what
    changes when it is written.  A shortcut (symlink) to a folder is
    followed, each real folder once, so that a file written through one is
    seen, and named where it landed."""
    out: dict[str, tuple] = {}
    seen: set[str] = set()
    waiting = [real(folder)]
    while waiting:
        here = waiting.pop()
        if here in seen:
            continue
        seen.add(here)
        try:
            with os.scandir(here) as found:
                entries = list(found)
        except OSError:
            continue
        for entry in entries:
            try:
                path = os.path.realpath(entry.path) if entry.is_symlink() else entry.path
                if entry.is_dir():
                    waiting.append(path)
                elif entry.is_file():
                    info = entry.stat()
                    out[path] = (info.st_ino, info.st_size, info.st_mtime_ns,
                                 info.st_ctime_ns)
            except OSError:
                continue
    return out


def changes(before: dict[str, tuple], after: dict[str, tuple]) -> tuple[list[str], list[str]]:
    """The files written (new or changed) and removed between two snapshots."""
    wrote = sorted(_abs(p) for p, seen in after.items() if before.get(p) != seen)
    removed = sorted(_abs(p) for p in before if p not in after)
    return wrote, removed


def sorted_files(paths: list[str]) -> dict[str, list[str]]:
    """*paths* as ``tables``, ``figures``, ``reports`` and ``other``; the
    cache pyFLIC keeps beside the analysis is none of them."""
    out: dict[str, list[str]] = {"tables": [], "figures": [], "reports": [], "other": []}
    for path in paths:
        if f"{os.sep}.pyflic_cache{os.sep}" in path:
            continue
        suffix = Path(path).suffix.lower()
        kind = ("tables" if suffix in TABLE_SUFFIXES else "figures" if suffix in FIGURE_SUFFIXES
                else "reports" if suffix in REPORT_SUFFIXES else "other")
        out[kind].append(path)
    return out


_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_NOT_FOR_PEOPLE = (DeprecationWarning, PendingDeprecationWarning, FutureWarning)


def passed_on(caught: list[warnings.WarningMessage]) -> list[str]:
    """The warnings pyFLIC gave while it ran, each once, in order.  Others'
    (a library's) are written to stderr as Python would have."""
    said: list[str] = []
    for item in caught:
        ours = os.path.abspath(item.filename or "").startswith(_PACKAGE + os.sep)
        if ours and not issubclass(item.category, _NOT_FOR_PEOPLE):
            text = " ".join(str(item.message).split())
            if text not in said:
                said.append(text)
        else:
            sys.stderr.write(warnings.formatwarning(item.message, item.category,
                                                    item.filename, item.lineno, item.line))
    return said


# ---------------------------------------------------------------------------
# Which folder, loaded how
# ---------------------------------------------------------------------------


def _kind(folder: Path) -> str:
    """``project``, ``member`` or ``experiment``; raises :class:`RunFailure`."""
    from . import project as project_mod
    from . import recording_folder

    if not folder.is_dir():
        raise RunFailure(f"There is no folder at {folder}.")
    if project_mod.is_project_dir(folder):
        return "project"
    if project_mod.is_experiment_dir(folder):
        return "member" if project_mod.is_project_dir(folder.parent) else "experiment"
    if recording_folder.offered(folder):
        raise RunFailure(
            f"{folder} holds a recording whose files sit loose at its top, and pyFLIC reads "
            "a recording only from a folder named data inside it.  Run `pyflic "
            f"move-into-data {folder}` first, as the Hub's offer to file it would.")
    raise RunFailure(
        f"{folder} is neither a Project (project.yaml) nor an Experiment Directory "
        "(flic_config.yaml).  Describe the recording first: `pyflic describe set "
        f"{folder}`.")


#: The folders a run writes into, in a recording's, a member's or a Project's
#: folder: the results, QC, each Slice's, the Project's figures and the cache.
OUTPUT_DIRS = ("analysis", "qc", "slices", "figures", ".pyflic_cache")
_REMAKE = ("Make the Project with `pyflic project create`, whose members read recordings "
           "where they are and keep their results in the Project.")


def links_out(folder: Path, kind: str) -> list[dict]:
    """A problem for each shortcut (symlink) through which a run on *folder*
    would write outside it: a member that is a shortcut to a folder outside
    its Project, and a folder results go into that leads elsewhere.  The
    Lab Hub checks only the folder it hands over, so nothing is written
    through one."""
    from . import project as project_mod

    out: list[dict] = []
    roots = [folder]
    if kind == "project":
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            names = []
        for name in names:
            sub = folder / name
            if not (sub.is_dir() and project_mod.is_experiment_dir(sub)):
                continue
            if inside(sub, folder):
                roots.append(sub)
                continue
            out.append(_problem(
                "error", name,
                f"The member {name} is a shortcut (symlink) to {real(sub)}, outside the "
                f"Project {real(folder)}: its results would be written beside that "
                "recording, so pyFLIC runs nothing.", _REMAKE))
    elif kind == "member" and not inside(folder, folder.parent):
        out.append(_problem(
            "error", folder.name,
            f"The member {folder.name} is a shortcut (symlink) to {real(folder)}, outside "
            f"the Project {real(folder.parent)}: its results would be written beside that "
            "recording, so pyFLIC runs nothing.", _REMAKE))
        return out
    for root in roots:
        for name in OUTPUT_DIRS:
            path = root / name
            if os.path.islink(path) and not inside(path, folder):
                out.append(_problem(
                    "error", str(path.relative_to(folder)),
                    f"{path.relative_to(folder)} is a shortcut (symlink) to {real(path)}, "
                    f"outside {real(folder)}: pyFLIC writes its results there, so it runs "
                    "nothing.", "Replace the shortcut with a folder of its own."))
    return out


def _project(folder: Path, problems: list[dict]):
    from . import project as project_mod

    try:
        project = project_mod.Project(folder)
    except Exception as err:  # noqa: BLE001 - said, as the Hub says it
        raise RunFailure(f"The Project {folder} does not load: {err}") from None
    for warning in project.warnings:
        problems.append(_problem("warning", None, str(warning)))
    return project


def _load(folder: Path, kind: str, problems: list[dict]):
    """The experiment the Hub would run on, loaded whole as its Load does:
    standalone with the Hub's loading options, or as a Member through its
    Project."""
    from .yaml_config import load_experiment_yaml

    print(f"Loading {folder} ...", flush=True)
    try:
        if kind == "member":
            project = _project(folder.parent, problems)
            if folder.name not in project.member_names:
                raise RunFailure(f"{folder.name} is not a member of the Project "
                                 f"{folder.parent}: the Project leaves it out.")
            return project.load_member(folder.name, parallel=True, max_workers=None)
        return load_experiment_yaml(str(folder), parallel=True, max_workers=None)
    except RunFailure:
        raise
    except Exception as err:  # noqa: BLE001 - the loader's words are the answer
        raise RunFailure(f"{folder} does not load: {err}") from None


def _item(item, why: str | None = None) -> dict:
    out = {"id": item.id, "label": item.label}
    if why is not None:
        out["why"] = why
    return out


def _run_entry(target, run, out_dir) -> dict:
    """One run of the set, on the whole recording or one Slice."""
    return {"slice": getattr(target, "slice_name", None),
            "output_folder": None if out_dir is None else _abs(out_dir),
            "ran": [_item(i) for i in run.ran],
            "left_out": [_item(i, run.reasons.get(i.id, "left out")) for i in run.left_out],
            "not_applicable": [_item(i, why) for i, why in run.not_applicable]}


def _plain(value: Any) -> Any:
    """A QC value as JSON holds it."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return None if value != value else round(value, 6)
    if isinstance(value, int):
        return value
    return str(value)


def dfm_qc(exp) -> list[dict]:
    """Run QC's findings for each DFM of the whole recording, in counts."""
    results = getattr(exp, "qc_results", None)
    if not results:
        results = exp.compute_qc_results()
    out = []
    for dfm_id in sorted(results):
        integrity = results[dfm_id].get("integrity") or {}
        row: dict[str, Any] = {"dfm_id": int(dfm_id)}
        for key in DFM_QC_KEYS:
            value = results[dfm_id].get(key) if key == "data_breaks_count" \
                else integrity.get(key)
            row[key] = _plain(value)
        restarts = integrity.get("restarts")
        row["restarts"] = None if restarts is None else len(restarts)
        out.append(row)
    return out


def _each_slice(exp, action: str, binsize: float) -> list[dict]:
    """The script runner's ``run_qc`` or ``run_analysis`` step without a
    Slice, which the Hub's button runs: the whole recording, then every
    Slice the Selection keeps (ADR-0020).  The runner keeps no record of what
    each run did; this does."""
    from .run_selection import SELECTED, each_slice, run_analysis, run_qc

    print(f"\n[Script step 1/1] {action}", flush=True)
    runs = []
    for target in each_slice(exp, only=SELECTED, log=print):
        if action == "run_qc":
            run = run_qc(target, log=print)
            print(f"QC reports → {target.qc_report_dir}", flush=True)
            runs.append(_run_entry(target, run, target.qc_report_dir))
        else:
            run = run_analysis(target, binsize_min=binsize, log=print)
            runs.append(_run_entry(target, run, target.analysis_dir))
    return runs


# ---------------------------------------------------------------------------
# The Jobs
# ---------------------------------------------------------------------------


def _finish(answer: dict, folder: Path, before: dict, caught: list) -> dict:
    after = snapshot(folder)
    answer["wrote"], answer["removed"] = changes(before, after)
    for text in passed_on(caught):
        answer["problems"].append(_problem("warning", None, text))
    outside = [p for p in answer["wrote"] + answer["removed"] if not inside(p, folder)]
    if outside:
        answer["problems"].append(_problem(
            "error", None,
            f"pyFLIC wrote {len(outside)} file(s) outside {real(folder)}, through a shortcut "
            f"(symlink) in it: {', '.join(outside[:3])}{' ...' if len(outside) > 3 else ''}.",
            "Replace each shortcut the run writes through with a folder of its own, then run "
            "it again."))
    answer["result"].update(sorted_files(answer["wrote"]))
    answer["ok"] = not any(p["level"] == "error" for p in answer["problems"])
    return answer


def _cannot_write(folder: Path) -> str | None:
    if not os.access(folder, os.W_OK):
        return f"pyFLIC cannot change {folder}, so it cannot write its results there."
    return None


#: Whether this is Windows, where a file open in another program, such as a
#: table in Excel or a report in a PDF viewer, cannot be written over; tests
#: set it to say what Windows says.
_WINDOWS = os.name == "nt"


def _stopped_on(err: OSError, folder: Path) -> dict:
    """What a run that stopped on a file it could not read or write says: the
    file, and what to do.  ``wrote`` is read off the folder all the same, so
    it lists the files written before it stopped."""
    where = str(err.filename or folder)
    denied = isinstance(err, PermissionError)
    message = (f"pyFLIC could not {'write' if denied else 'read or write'} {where} "
               f"({err.strerror or err}), so the run stopped there: wrote lists what it "
               "wrote before.")
    if _WINDOWS and denied:
        name = os.path.basename(where)
        message += (f"  {name} may be open in another program, such as Excel or a PDF "
                    "viewer, and Windows lets nothing write over a file that is open.")
        fix = (f"Close {name} in the program that has it open, then run this again.  If no "
               "program has it open, check that you may change it.")
    else:
        fix = f"Check that you may change {where}, then run this again."
    return _problem("error", err.filename, message, fix)


def run_qc_job(target) -> dict:
    """``pyflic run-qc``: the Job's answer, without ``app``."""
    return _run_job(target, "run_qc", BINSIZE_DEFAULT, binsize_given=False)


def run_analysis_job(target, binsize: float = BINSIZE_DEFAULT, *,
                     binsize_given: bool = False) -> dict:
    """``pyflic run-analysis``: the Job's answer, without ``app``."""
    return _run_job(target, "run_analysis", binsize, binsize_given=binsize_given)


def _run_job(target, action: str, binsize: float, *, binsize_given: bool) -> dict:
    answer = _empty_answer(False)
    problems = answer["problems"]
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    try:
        kind = _kind(folder)
    except RunFailure as err:
        problems.append(_problem("error", None, str(err)))
        return answer
    result: dict[str, Any] = {"folder": _abs(folder), "kind": kind}
    answer["result"] = result
    cannot = _cannot_write(folder)
    if cannot:
        problems.append(_problem("error", None, cannot,
                                 "Run it on a copy you can change, or ask whoever keeps the "
                                 "folder."))
        return answer
    refused = links_out(folder, kind)
    if refused:
        problems += refused
        return answer
    before = snapshot(folder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if kind == "project":
                _on_project(folder, action, binsize, binsize_given, result, problems)
            else:
                exp = _load(folder, kind, problems)
                runs = _each_slice(exp, action, binsize)
                result["runs"] = runs
                if action == "run_qc":
                    result["dfms"] = dfm_qc(exp)
                else:
                    result["binsize"] = binsize
        except RunFailure as err:
            problems.append(_problem("error", None, str(err)))
        except OSError as err:
            ## Such as a table open in Excel, or the report in a PDF viewer:
            ## said here, so that wrote still lists what was written.
            problems.append(_stopped_on(err, folder))
    return _finish(answer, folder, before, list(caught))


def _on_project(folder: Path, action: str, binsize: float, binsize_given: bool,
                result: dict, problems: list[dict]) -> None:
    project = _project(folder, problems)
    result["members"] = []
    if action == "run_qc":
        ## What a Project Script's run_in_experiments with a run_qc step does:
        ## each Member through its Project, its QC and its Slices'.
        for name in project.member_names:
            print(f"    [{name}] Run QC", flush=True)
            entry: dict[str, Any] = {"name": name, "folder": _abs(project.member_dir(name)),
                                     "failed": []}
            try:
                exp = project.load_member(name)
                entry["runs"] = _each_slice(exp, "run_qc", binsize)
                entry["dfms"] = dfm_qc(exp)
            except Exception as err:  # noqa: BLE001 - one Member's failure, as the runner says
                print(f"    [{name}] FAILED: {type(err).__name__}: {err}", flush=True)
                entry["failed"].append(f"{name}: {type(err).__name__}: {err}")
                problems.append(_problem("error", name, f"{name}: {err}"))
            result["members"].append(entry)
        return
    if binsize_given:
        problems.append(_problem(
            "warning", "binsize",
            "--binsize is not used on a Project: Analyze all members runs each member's "
            "Basic analysis and report as the Hub's button does, at their own bins."))
    print("Analyze all members", flush=True)
    failures = project.run_all()
    ## run_all's failures are "<member>: why" or "<member> / <Slice>: why".
    split = [(text.partition(": ")[0], text.partition(": ")[2]) for text in failures]
    for name in project.member_names:
        result["members"].append({
            "name": name, "folder": _abs(project.member_dir(name)),
            "failed": [f"{tag}: {why}" for tag, why in split
                       if tag == name or tag.startswith(name + " / ")]})
    if failures:
        for tag, why in split:
            problems.append(_problem("error", tag.split(" / ")[0], f"{tag}: {why}"))
        problems.append(_problem(
            "error", None,
            f"{len(failures)} run(s) failed, so the Combined Analysis was not built: as in "
            "the Hub, Analyze all members stopped on them.",
            "Correct each member named above, then run this again."))
        return
    print("Build combined analysis", flush=True)
    try:
        combined = project.build_all_combined_analyses(log=print)
    except ValueError as err:
        problems.append(_problem("error", None, f"The Combined Analysis was not built: {err}"))
        return
    result["combined"] = [{"slice": name, "written": [_abs(p) for p in found["written"]],
                           "missing": list(found.get("missing") or []),
                           "not_covered": list(found.get("not_covered") or [])}
                          for name, found in combined.items()]


def report_job(target) -> dict:
    """``pyflic report --json``: ``pyflic report``'s report, and the Job's
    answer, without ``app``."""
    from .report_markdown import markdown_path

    answer = _empty_answer(False)
    problems = answer["problems"]
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    try:
        kind = _kind(folder)
    except RunFailure as err:
        problems.append(_problem("error", None, str(err)))
        return answer
    result: dict[str, Any] = {"folder": _abs(folder), "kind": kind}
    answer["result"] = result
    cannot = _cannot_write(folder)
    if cannot:
        problems.append(_problem("error", None, cannot))
        return answer
    refused = links_out(folder, kind)
    if refused:
        problems += refused
        return answer
    before = snapshot(folder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            pdf = _write_report(folder, kind, problems)
        except RunFailure as err:
            problems.append(_problem("error", None, str(err)))
            pdf = None
        except OSError as err:
            ## Such as the PDF open in a viewer: the file, and what to do.
            problems.append(_stopped_on(err, folder))
            pdf = None
    if pdf is not None:
        md = markdown_path(pdf)
        figures = md.with_name(md.stem + "_figures")
        result.update({"pdf": real(pdf), "markdown": real(md) if md.is_file() else None,
                       "figures_folder": real(figures) if figures.is_dir() else None})
        if not md.is_file():
            problems.append(_problem("warning", None,
                                     f"The Markdown copy {md} was not written; the lines "
                                     "above say why."))
    answer = _finish(answer, folder, before, list(caught))
    if pdf is not None:
        figures_dir = result.get("figures_folder")
        result["figures"] = [p for p in answer["wrote"]
                             if figures_dir and p.startswith(figures_dir + os.sep)]
    return answer


def _write_report(folder: Path, kind: str, problems: list[dict]) -> Path:
    """What ``pyflic report <folder>`` writes; its path.  A member's report
    is written with its Project's design, as run-analysis writes it last."""
    try:
        if kind == "project":
            from .project_report import write_project_report

            project = _project(folder, problems)
            return Path(write_project_report(project))
        from .pdf_report import write_experiment_report

        return Path(write_experiment_report(_load(folder, kind, problems)))
    except (RunFailure, OSError):
        raise
    except Exception as err:  # noqa: BLE001 - the writer's words are the answer
        raise RunFailure(f"The report was not written: {type(err).__name__}: {err}") from None
