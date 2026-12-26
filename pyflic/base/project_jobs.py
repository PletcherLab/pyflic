"""``pyflic project init`` and ``pyflic project create``: a Project without a window.

``project init <folder>`` does what the Project panel's **Initialize existing
directory…** does: the folder keeps its name, the folders inside it that hold
a recording's config become its Members, and the design is read off them
(:func:`pyflic.base.project.design_from_members`).  It writes the
``project.yaml`` the dialog's Save writes for that design, through the
dialog's own rules (:mod:`pyflic.base.design_form`), with the type's copy and
the Plot Specs the dialog writes beside it.  **Write the design into the
members** is the person's choice: ``--write-design-copy``.  A Project made so
can be submitted to LabData, its Members inside it.

``project create <folder> --recording R …`` makes a new folder for an
analysis of recordings that stay where they are, such as runs already filed.
Each recording gets a Member folder holding a ``flic_member.yaml`` that names
the recording's config and data by paths relative to the Member's folder, with
``/``, absolute only on another drive (ADR-0031; the file LabData writes too,
with the same keys).  Nothing is written beside a recording.  The
folder is then initialized as ``project init`` initializes one.

Both are Jobs (the Lab App Standard's "A Job's answer"): a dry run unless
given ``--commit``.  The dry run reads everything and says the design it
would write, and writes nothing, so it answers the same on a folder pyFLIC
cannot change but for ``cannot_write``.  ``--commit --if-unchanged BASIS``
writes nothing if a file the dry run read has changed since, or if the
design or options given are not the dry run's.

A design given with ``--design`` (``project.yaml``'s own keys: ``notes:``,
``experiment_factor:`` and ``design: {global: …}``; ``name:`` for ``project
create``) is put in
the dialog over the one read from the Members, as a person would type it:
what it states replaces, what it leaves out stays, and ``null`` or ``""``
clears a key, so that the dialog's default for it stands.  A stated value
the dialog would write otherwise, or drop, is refused (:func:`_said_otherwise`),
but for a two-well param stated for a single-well layout, which is left out
with a warning.
"""

from __future__ import annotations

import copy
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from . import experiment_factor as experiment_factor_mod
from . import layout
from . import project as project_mod
from .describe import _abs, _empty_answer, _problem, write_atomically
from .design_form import TWO_WELL_PARAMS, DesignError, design_form
from .run_jobs import inside, real

#: The comment at the head of a ``flic_member.yaml`` pyFLIC writes.
MEMBER_FILE_HEAD = (
    "# A pyFLIC member that reads its recording's own flic_config.yaml where the\n"
    "# recording is (ADR-0031): this analysis's settings are in project.yaml.\n"
    "# Written by `pyflic project create`; do not copy the config here.\n")
#: What a ``--design`` may state: ``project.yaml``'s own keys.
INPUT_KEYS = ("name", "notes", experiment_factor_mod.OPTION, "design")


class ProjectFailure(Exception):
    """What stops a project Job before it can say anything else."""


def read_input(text: str, *, create: bool) -> dict:
    """The ``--design`` text as a mapping of ``project.yaml``'s keys."""
    try:
        value = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError as err:
        raise ProjectFailure(f"The design is not YAML or JSON that pyFLIC can read: {err}") \
            from None
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ProjectFailure("The design is a mapping in project.yaml's own keys: notes:, "
                             "and design: with global: under it.")
    keys = INPUT_KEYS if create else tuple(k for k in INPUT_KEYS if k != "name")
    unknown = [str(k) for k in value if k not in keys]
    if unknown:
        raise ProjectFailure(
            f"The design states {', '.join(unknown)}, which "
            + ("`project init` does not take: the folder names the Project, and "
               "initializing in place does not rename it." if "name" in unknown and not create
               else f"project.yaml has no place for: it takes {', '.join(keys)}."))
    design = value.get("design")
    if design is not None:
        if not isinstance(design, Mapping):
            raise ProjectFailure("design: is a mapping with global: under it, as in "
                                 "project.yaml.")
        others = [str(k) for k in design if k != "global"]
        if others:
            raise ProjectFailure(f"design: holds {', '.join(others)}; the Project design "
                                 "dialog writes only global: under it.")
        if design.get("global") is not None and not isinstance(design.get("global"), Mapping):
            raise ProjectFailure("design.global is a mapping of the design's keys, as a "
                                 "config's global: is.")
    for key in ("name", "notes"):
        if value.get(key) is not None and not isinstance(value.get(key), str):
            raise ProjectFailure(f"{key}: is text.")
    value = dict(value)
    option = experiment_factor_mod.OPTION
    if value.get(option) is not None:
        try:
            value[option] = experiment_factor_mod.shared.parse_option(value[option])
        except ValueError as err:
            raise ProjectFailure(f"{err}.") from None
    return value


def _stated_global(stated: Mapping) -> dict:
    design = stated.get("design") or {}
    return dict(design.get("global") or {})


def _merged(found: Mapping, said: Mapping) -> dict:
    out = copy.deepcopy(dict(found))
    for key, value in said.items():
        if value is None or value == "":
            out.pop(key, None)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _digest(parts: list[bytes]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part + b"\0")
    return "v1:" + digest.hexdigest()


def _file_bytes(path) -> bytes:
    try:
        return Path(path).read_bytes()
    except FileNotFoundError:
        return b"<absent>"
    except OSError as err:
        return f"<unreadable {err.errno}>".encode()


def _listing(folder) -> list[str]:
    try:
        return sorted(os.listdir(folder))
    except FileNotFoundError:
        return ["<absent>"]
    except OSError as err:
        return [f"<unreadable {err.errno}>"]


def _member_rows(folder: Path, design_global: dict, names: list[str],
                 where: str | None = None) -> list[dict]:
    states = {s.name: s for s in project_mod.member_design_states(folder, design_global,
                                                                   where=where)}
    rows = []
    for name in names:
        found = layout.config_location(folder / name)
        state = states.get(name)
        rows.append({"name": name, "folder": _abs(folder / name), "config": _abs(found.path),
                     "reads_recordings_config": bool(found.referenced),
                     "state": state.state if state is not None else "unreadable",
                     "reasons": list(state.reasons) if state is not None else
                     [found.problem or "its config cannot be read"]})
    return rows


#: A value the built design does not hold.
_ABSENT = object()


def _same(stated: Any, written: Any) -> bool:
    """Whether *written* holds what *stated* says, as the dialog keeps it: a
    number as any number of that value, text without the spaces around it,
    and a level stated as a number written as its text."""
    if isinstance(stated, bool) or isinstance(written, bool):
        return stated == written
    if isinstance(stated, (int, float)) and isinstance(written, (int, float)):
        return float(stated) == float(written)
    if isinstance(stated, (int, float)) and isinstance(written, str):
        return str(stated) == written.strip()
    if isinstance(stated, str) and isinstance(written, str):
        return stated.strip() == written.strip()
    if isinstance(stated, (list, tuple)) and isinstance(written, (list, tuple)):
        return len(stated) == len(written) and all(map(_same, stated, written))
    if isinstance(stated, Mapping) and isinstance(written, Mapping):
        return not _differences("", stated, written, {})
    return stated == written


def _differences(where: str, stated: Any, written: Any, defaults: Mapping
                 ) -> list[tuple[str, Any, Any]]:
    """``(key path, stated, written)`` for each value under *stated* that
    *written* holds otherwise, or not at all (``_ABSENT``).  An empty value,
    or one the same as its default in *defaults*, is no difference when it
    is not written: the dialog writes neither."""
    if isinstance(stated, Mapping) and isinstance(written, Mapping):
        out = []
        for key, value in stated.items():
            got = written.get(key, written.get(str(key), _ABSENT))
            if got is _ABSENT and (value in (None, "", [], {})
                                   or _same(value, defaults.get(key, _ABSENT))):
                continue
            out += _differences(f"{where}.{key}", value, got, {})
        return out
    if written is _ABSENT and stated in (None, "", [], {}):
        return []
    if written is not _ABSENT and _same(stated, written):
        return []
    return [(where, stated, written)]


def _two_well_params_left_out(where: str, stated: Mapping) -> list[dict]:
    """A warning for each two-well param *stated* for a single-well design,
    which the dialog does not write: they mean nothing for one well, and a
    design copied from an older single-well Project states them."""
    return [_problem(
        "warning", f"{where}.{name}",
        f"{where}.{name} is stated as {stated[name]!r}, but the design's chambers are "
        f"single-well: {name} is for two wells, so it is not written.",
        "Leave it out of a single-well design.")
        for name in TWO_WELL_PARAMS if stated.get(name) not in (None, "")]


def _said_otherwise(said: Mapping, design_global: Mapping, form) -> list[dict]:
    """An error for each value ``--design`` states that the Project design
    dialog would write otherwise, or not at all: a box clamps a number, a
    list falls back to its first entry, a key it has no field for is
    dropped.  The person stated it, so pyFLIC writes nothing rather than
    something else.  Another spelling the loader reads (``link_gap``, a side
    in capitals) and a number written as the dialog keeps it are the same
    value, as is a key the Experiment Type decides as stated.  A two-well
    param stated for a single-well design is left out, with a warning
    (:func:`_two_well_params_left_out`)."""
    from .description import _form_params
    from .experiment_types import library
    from .opto_qc import DEFAULT_CONSTANTS as OPTO_DEFAULTS
    from .program_facets import FACET_SOURCE_KEY, SOURCE_CUTOFFS

    item = form.experiment_type()
    ## What a key the built design leaves out means.
    unwritten = {
        "experiment_type": item.name, "chamber_layout": form.chamber_layout(),
        "optogenetics": "auto", FACET_SOURCE_KEY: SOURCE_CUTOFFS,
        "facet_cutoffs": list(item.facet_cutoffs or []) if item.facets_fixed else _ABSENT,
        "facet_labels": list(item.phase_labels or [])
        if getattr(item, "data_derived_facets", False) else _ABSENT,
    }
    out = []
    for key, value in said.items():
        if value is None or value == "":
            continue                      # cleared: the dialog's default stands
        where = f"design.global.{key}"
        written = design_global.get(key, unwritten.get(key, _ABSENT))
        if key == "experiment_type":
            found = [] if library.name_key(value) == library.name_key(item.name) \
                else [(where, value, item.name)]
        elif key == "params" and isinstance(value, Mapping):
            stated = _form_params(value)
            if form.chamber_layout() != "two_well":
                out += _two_well_params_left_out(where, stated)
                stated = {k: v for k, v in stated.items() if k not in TWO_WELL_PARAMS}
            found = _differences(where, stated, written, {})
        elif key == "constants":
            defaults = {**OPTO_DEFAULTS, **(item.default_constants or {})}
            found = _differences(where, value, written, defaults)
        else:
            found = _differences(where, value, written, {})
        for path, stated, got in found:
            if got is _ABSENT:
                message = (f"{path} is stated as {stated!r}, which the Project design dialog "
                           f"has no place for, or the Experiment Type {item.name} decides, so "
                           "nothing is written.")
                fix = "Correct its name, or leave it out."
            elif isinstance(got, Mapping) and not isinstance(stated, Mapping):
                message = (f"{path} is stated as {stated!r}; the Project design dialog takes "
                           "a mapping of each key to its value there, so nothing is written.")
                fix = "State it as a mapping, or leave it out."
            else:
                message = (f"{path} is stated as {stated!r}, which the Project design dialog "
                           f"would write as {got!r}, so nothing is written.")
                fix = "State a value the Project design dialog takes, or leave it out."
            out.append(_problem("error", path, message, fix))
    return out


def _plan(folder: Path, stated: dict, found_design: dict, where: str | None, *,
          name: str | None, problems: list[dict], places: list = ()) -> dict | None:
    """The design, ``project.yaml``'s text, and what the dialog's Save writes
    beside it, for *folder*; ``None`` when the dialog's Save would refuse.

    A lab Experiment Type is read where it is known: at *where* (shipped,
    the copy beside it, the lab library), or else from the copy kept beside
    one of *places*, which the Project then carries as its own."""
    from . import experiment_types
    from .experiment_types import library

    said = _stated_global(stated)
    merged = _merged(found_design, said)
    wanted = merged.get("experiment_type")
    where, why = experiment_types.type_home(wanted, where, list(places))
    if why:
        problems.append(_problem(
            "error", "design.global.experiment_type",
            f"design.global.experiment_type: {wanted!r} is not an Experiment Type pyFLIC can "
            f"find: {why}",
            "Add the type to the lab library with the Experiment Type Editor (pyflic-types), "
            "keep its experiment_type.yaml beside a recording, or state another "
            "experiment_type with --design."))
        return None
    try:
        form = design_form(merged, where)
        design, refused = form.build_design()
    except DesignError as err:
        problems.append(_problem("error", "design.global", str(err)))
        return None
    if design is None:
        problems += [_problem("error", "design.global", message) for message in refused]
        return None
    said_otherwise = _said_otherwise(said, design["global"], form)
    problems += said_otherwise
    if any(p["level"] == "error" for p in said_otherwise):
        return None
    notes = str(stated.get("notes") or "").strip()
    ## The dialog's tick box, ticked unless the design turns it off.
    option = stated.get(experiment_factor_mod.OPTION)
    payload = project_mod.project_file_payload(
        folder, name, notes, design, experiment_factor=True if option is None else option)
    text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    plan: dict[str, Any] = {"design": design, "payload": payload, "text": text,
                            "type": form.type_name(), "copy": None, "specs": None,
                            "where": where}
    try:
        item = experiment_types.get_experiment_type(form.type_name(), where)
    except ValueError as err:
        problems.append(_problem("warning", "design.global.experiment_type",
                                 f"Could not write the experiment type's copy: {err}"))
        return plan
    copy_path = folder / library.COPY_NAME
    plan["copy"] = ("remove" if copy_path.is_file() else None) if item.is_shipped \
        else "write"
    plan["copy_path"] = copy_path
    plan["item"] = item
    specs = item.plot_specs()
    if specs:
        from . import pubfigures

        if not os.path.isfile(pubfigures.specs_path(folder)) and any(
                plot_id in pubfigures.PLOT_TYPES for plot_id in specs):
            plan["specs"] = Path(pubfigures.specs_path(folder))
    return plan


def _write_beside(folder: Path, plan: dict, problems: list[dict], wrote: list, removed: list
                  ) -> None:
    """The dialog's ``_write_type_copy``: the lab type's copy, or none for a
    shipped type, and a new Project's Plot Specs."""
    from .experiment_types import library

    if "item" not in plan:
        return  # the dry run's warning already says why
    ## The type as the plan found it: a lab type may be known only from the
    ## copy beside a member or a recording, which this Project now carries.
    item = plan["item"]
    try:
        if item.is_shipped:
            if library.remove_copy(folder):
                removed.append(real(library.copy_path(folder)))
        else:
            wrote.append(real(library.write_copy(item.definition, folder)))
    except (OSError, ValueError) as err:
        problems.append(_problem("warning", "design.global.experiment_type",
                                 f"Could not write the experiment type's copy: {err}"))
        return
    specs = item.plot_specs()
    if not specs:
        return
    from . import pubfigures

    if os.path.isfile(pubfigures.specs_path(folder)):
        return
    seeded = pubfigures.ProjectSpecs()
    seeded.plots = {plot_id: pubfigures.PlotSpec.from_dict(spec)
                    for plot_id, spec in specs.items() if plot_id in pubfigures.PLOT_TYPES}
    if seeded.plots:
        wrote.append(real(pubfigures.save_project_specs(str(folder), seeded)))


def _written_outside(folder: Path, paths: list) -> list[dict]:
    """An error for each file a commit would write or remove outside
    *folder*, through a shortcut (symlink) in it: the Lab Hub checks only the
    folder it hands over."""
    out = []
    for path in paths:
        if inside(path, folder):
            continue
        path = Path(_abs(path))
        link = next((p for p in reversed([path, *path.parents])
                     if p.is_relative_to(folder) and p != folder and p.is_symlink()), path)
        where = str(link.relative_to(folder)) if link.is_relative_to(folder) else str(link)
        out.append(_problem(
            "error", where,
            f"{where} is a shortcut (symlink) to {real(link)}, outside {real(folder)}: "
            f"pyFLIC would write {real(path)} through it, so it writes nothing.",
            "Put the recording's own folder or file there in place of the shortcut, or "
            "leave it out."))
    return out


def _stopped(err: OSError, folder: Path) -> dict:
    """What a commit that stopped part-way says: wrote still lists what it
    wrote before."""
    where = err.filename or folder
    return _problem("error", None,
                    f"pyFLIC could not write {where} ({err.strerror or err}), so it stopped "
                    "there: wrote lists what it had written before.",
                    "Check that you may change the folder, then correct or remove what it "
                    "wrote and run the dry run again.")


def _loads(folder: Path, problems: list[dict]) -> None:
    """What the Hub says when the saved Project does not load."""
    try:
        project_mod.Project(folder)
    except Exception as err:  # noqa: BLE001 - said, as the Hub says it
        problems.append(_problem("warning", None, f"Project does not load: {err}",
                                 "Correct the design or the member it names, then open the "
                                 "Project again."))


def _finish(answer: dict) -> dict:
    answer["ok"] = not any(p["level"] == "error" for p in answer["problems"])
    return answer


def _designs_members(folder: Path, rows: list[dict], write_copy: bool,
                     problems: list[dict], result: dict) -> list[str]:
    """What **Write the design into the members** would do, and what it
    names: the Members it would write (only with *write_copy*), and those
    left as they are."""
    to_write = [r["name"] for r in rows if r["state"] == "write"]
    conflicts = [r for r in rows if r["state"] == "conflict"]
    result["design_copy"] = {"offered": to_write, "written": bool(write_copy and to_write)}
    if to_write and not write_copy:
        rows_by_name = {r["name"]: r for r in rows}
        problems.append(_problem(
            "warning", None,
            f"{len(to_write)} member(s) do not carry this design's description of the "
            "recording: " + "; ".join(f"{name} — {'; '.join(rows_by_name[name]['reasons'])}"
                                      for name in to_write)
            + ".  Left as they are, a member that states a setting the design owns keeps "
            "the Project from loading.",
            "Give --write-design-copy to write it into their flic_config.yaml, as the "
            "dialog's Write the design into the members does: only global: changes."))
    if conflicts:
        problems.append(_problem(
            "warning", None,
            f"{len(conflicts)} member(s) describe their recording differently from this "
            "design, so they are left as they are and will not load until the design or "
            "the member is corrected: "
            + "; ".join(f"{r['name']} — {'; '.join(r['reasons'])}" for r in conflicts) + ".",
            "Correct the design (--design) or the member's config."))
    return to_write if write_copy else []


# ---------------------------------------------------------------------------
# project init
# ---------------------------------------------------------------------------


def project_init(target, text: str = "", *, write_design_copy: bool = False,
                 commit: bool = False, if_unchanged: str | None = None) -> dict:
    """``pyflic project init``: the Job's answer, without ``app``."""
    answer = _empty_answer(not commit)
    problems = answer["problems"]
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    try:
        stated = read_input(text, create=False)
        _refuse_init(folder)
    except ProjectFailure as err:
        problems.append(_problem("error", None, str(err)))
        return answer
    members, others = project_mod.member_folders(folder)
    result: dict[str, Any] = {"folder": _abs(folder),
                              "project_file": _abs(folder / project_mod.PROJECT_FILENAME),
                              "name": folder.name, "design_read_from": members[0] if members
                              else None}
    answer["result"] = result
    try:
        found = project_mod.design_from_members(folder)
    except Exception:  # noqa: BLE001 - as the dialog: inference is a convenience
        found = {}
    plan = _plan(folder, stated, found, str(folder), name=None, problems=problems,
                 places=[folder / name for name in members])
    if plan is None:
        return _finish(answer)
    design_global = plan["design"]["global"]
    rows = _member_rows(folder, design_global, members, plan["where"])
    result.update({"design": plan["design"], "experiment_type": plan["type"],
                   "notes": plan["payload"].get("notes", ""),
                   "experiment_factor": plan["payload"][experiment_factor_mod.OPTION],
                   "members": rows, "not_members": others})
    if not members:
        problems.append(_problem("warning", None,
                                 f"{folder} holds no member yet: no folder in it holds a "
                                 "flic_config.yaml or a flic_member.yaml, so the Project has "
                                 "nothing to analyse.",
                                 "Put each recording's folder in it, described "
                                 "(`pyflic describe set`), then run this again."))
    for name in others:
        problems.append(_problem("warning", name,
                                 f"{name} is not a member: it holds no flic_config.yaml.",
                                 f"Describe it with `pyflic describe set {folder / name}`, or "
                                 "move it out of the Project."))
    adopt = _designs_members(folder, rows, write_design_copy, problems, result)
    for name in members:
        if not inside(folder / name, folder) and name not in adopt:
            problems.append(_problem(
                "warning", name,
                f"{name} is a shortcut (symlink) to {real(folder / name)}, outside "
                f"{real(folder)}.  pyFLIC's run-qc, run-analysis and report refuse such a "
                "member: they would write its results beside that recording.",
                "Put the recording's folder itself in the Project, or make the Project with "
                "`pyflic project create`, whose members read recordings where they are."))
    would = [folder / project_mod.PROJECT_FILENAME]
    would_remove = []
    if plan["copy"] == "write":
        would.append(plan["copy_path"])
    elif plan["copy"] == "remove":
        would_remove.append(plan["copy_path"])
    if plan["specs"] is not None:
        would.append(plan["specs"])
    would += [folder / name / project_mod.CONFIG_FILENAME for name in adopt]
    problems += _written_outside(folder, would + would_remove)
    basis = _init_basis(folder, members, plan) + _stated_digest(stated, plan, would,
                                                                 would_remove)
    if (folder / project_mod.PROJECT_FILENAME).exists():
        problems.append(_problem("error", None, f"{folder} became a Project while pyFLIC "
                                                "was reading it."))
    if any(p["level"] == "error" for p in problems):
        return _finish(answer)
    cannot = _cannot_init(folder, adopt)
    if not commit:
        answer.update({"cannot_write": cannot, "basis": basis,
                       "would_write": [real(p) for p in would],
                       "would_remove": [real(p) for p in would_remove]})
        return _finish(answer)
    if if_unchanged is not None and if_unchanged != basis:
        problems.append(_problem("error", None,
                                 f"{folder}, or the design or options given, has changed since "
                                 "the dry run that gave that basis, so nothing was written.",
                                 "Run the dry run again with what this commit gives, and read "
                                 "what it would write now."))
        return _finish(answer)
    if cannot:
        problems.append(_problem("error", None, cannot))
        return _finish(answer)
    try:
        write_atomically(folder / project_mod.PROJECT_FILENAME, plan["text"])
        answer["wrote"].append(real(folder / project_mod.PROJECT_FILENAME))
        _write_beside(folder, plan, problems, answer["wrote"], answer["removed"])
        if adopt:
            ## One member at a time, so that wrote holds each as it is written.
            changed: list[str] = []
            result["design_copy"]["written_into"] = changed
            for name in adopt:
                if project_mod.adopt_design(folder, [name]):
                    changed.append(name)
                    answer["wrote"].append(real(folder / name / project_mod.CONFIG_FILENAME))
    except OSError as err:
        problems.append(_stopped(err, folder))
        return _finish(answer)
    _loads(folder, problems)
    return _finish(answer)


def _refuse_init(folder: Path) -> None:
    if not folder.is_dir():
        raise ProjectFailure(
            f"'{folder}' is not a folder on disk.  Initializing works on a folder you "
            "already have; `pyflic project create` makes a new one.")
    if project_mod.is_project_dir(folder):
        raise ProjectFailure(
            f"'{folder.name}' already has a {project_mod.PROJECT_FILENAME} — it is a Project "
            "already.  Open it in pyFLIC's Analysis Hub, or change its design with "
            "Project design….")
    if project_mod.is_experiment_dir(folder):
        raise ProjectFailure(
            f"'{folder.name}' is an Experiment Directory, not a Project.  Initialize the "
            f"folder that holds it, '{folder.parent}', so that '{folder.name}' becomes one "
            "of its members.")


def _canonical(value: Any) -> Any:
    """*value* in one form whatever its order or notation: YAML and JSON of
    the same values give the same."""
    if isinstance(value, Mapping):
        return ("{}", sorted((repr(k), _canonical(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return repr(value)


def _stated_digest(stated: Mapping, plan: dict, would: list, would_remove: list) -> str:
    """What the command states and what the dry run would do with it, for the
    basis: a commit given another design, or another option such as
    ``--write-design-copy``, is not the dry run it names.  Joined to the
    files' basis with ``+``."""
    parts = [repr(_canonical(stated)).encode("utf-8"), plan["text"].encode("utf-8"),
             *(os.fsencode(real(p)) for p in would), b"remove",
             *(os.fsencode(real(p)) for p in would_remove)]
    return "+" + _digest(parts)[len("v1:"):][:32]


def _init_basis(folder: Path, members: list[str], plan: dict) -> str:
    from . import pubfigures
    from .experiment_types import library

    parts = [os.fsencode(_abs(folder)), "\n".join(_listing(folder)).encode("utf-8")]
    for name in members:
        member = folder / name
        found = layout.config_location(member)
        for path in (member / layout.MEMBER_FILENAME, member / project_mod.CONFIG_FILENAME,
                     Path(found.path)):
            parts += [os.fsencode(_abs(path)), _file_bytes(path)]
    for path in (folder / library.COPY_NAME, Path(pubfigures.specs_path(folder)),
                 folder / project_mod.PROJECT_FILENAME):
        parts += [os.fsencode(_abs(path)), _file_bytes(path)]
    return _digest(parts)


def _cannot_init(folder: Path, adopt: list[str]) -> str | None:
    if not os.access(folder, os.W_OK):
        return f"pyFLIC cannot change {folder}, so it cannot write project.yaml there."
    for name in adopt:
        path = folder / name / project_mod.CONFIG_FILENAME
        if not os.access(path, os.W_OK):
            return (f"{path} is read-only, so pyFLIC cannot write the design into that "
                    "member.")
    return None


# ---------------------------------------------------------------------------
# project create
# ---------------------------------------------------------------------------


def _recording(path: str) -> dict:
    """A recording named by ``--recording``: its folder, the config it reads
    and its data, each absolute; raises :class:`ProjectFailure`."""
    given = Path(os.path.abspath(os.path.expanduser(str(path))))
    folder = given.parent if given.is_file() else given
    if not folder.is_dir():
        raise ProjectFailure(f"The recording {given} is not a folder on disk.")
    if given.is_file() and given.name not in (project_mod.CONFIG_FILENAME,
                                              layout.MEMBER_FILENAME):
        raise ProjectFailure(f"The recording {given} is a file; give the recording's folder "
                             f"or its {project_mod.CONFIG_FILENAME}.")
    if project_mod.is_project_dir(folder):
        raise ProjectFailure(f"{folder} is a Project, not a recording: give its members' "
                             "folders.")
    if not project_mod.is_experiment_dir(folder):
        raise ProjectFailure(
            f"{folder} holds no {project_mod.CONFIG_FILENAME}, so a member cannot read "
            "its recording's config there.  Describe it first (`pyflic describe set`).")
    found = layout.config_location(folder)
    if found.problem:
        raise ProjectFailure(f"The recording {folder} cannot be read: {found.problem}.")
    data = layout.data_location(folder)
    if data.problem:
        raise ProjectFailure(f"The recording {folder} cannot be read: {data.problem}.")
    if not os.path.isdir(data.path) or not project_mod.dfm_ids_in_folder(data.path):
        raise ProjectFailure(
            f"The recording {folder} has no DFM data in {data.path}.  Its files may sit "
            "loose at its top: `pyflic move-into-data` puts them in data/.")
    try:
        config = project_mod._read_config(found.path)
    except Exception as err:  # noqa: BLE001
        raise ProjectFailure(f"{found.path} cannot be read: {err}") from None
    return {"given": str(given), "folder": folder, "config": Path(os.path.abspath(found.path)),
            "data": Path(os.path.abspath(data.path)),
            "read": config if isinstance(config, dict) else None}


def member_path(path: Path, member: Path) -> str:
    """*path* as the Member in *member* names it: relative to the Member's
    folder, with ``/``, so that a Project made on one computer opens on
    another, Windows, macOS or Linux alike, wherever the shared folder is
    mounted (Scott, 2026-12-12).  Absolute only when no relative path reaches
    it: on Windows, another drive.

    Both ends are taken through ``realpath``, as the reader resolves the value
    (:func:`layout.resolve_data_folder`), so a folder reached through a link
    is counted from where it really is."""
    try:
        relative = os.path.relpath(os.path.realpath(path), os.path.realpath(member))
    except ValueError:
        return str(path)
    return relative.replace(os.sep, "/")


def member_text(config: Path, data: Path, member: Path) -> str:
    """A ``flic_member.yaml`` for the Member in *member*, naming *config* and
    *data* where they are (:func:`member_path`)."""
    body = yaml.safe_dump({layout.CONFIG_KEY: member_path(config, member),
                           layout.DATA_FOLDER_KEY: member_path(data, member)},
                          sort_keys=False, allow_unicode=True)
    return MEMBER_FILE_HEAD + body


def project_create(target, recordings: list[str], text: str = "", *, commit: bool = False,
                   if_unchanged: str | None = None) -> dict:
    """``pyflic project create``: the Job's answer, without ``app``."""
    answer = _empty_answer(not commit)
    problems = answer["problems"]
    folder = Path(os.path.abspath(os.path.expanduser(str(target))))
    try:
        stated = read_input(text, create=True)
        why = project_mod.folder_name_problem(target)
        if why:
            raise ProjectFailure(why)
        _refuse_create(folder, recordings)
        ## A new name: the one stated, or the folder's when this makes it.  A
        ## folder already there is taken as it is.
        new_name = (str(stated.get("name") or "").strip()
                    or (None if folder.exists() else folder.name))
        if new_name and project_mod.project_name_problem(new_name):
            raise ProjectFailure(project_mod.project_name_problem(new_name))
        found = [_recording(path) for path in recordings]
    except ProjectFailure as err:
        problems.append(_problem("error", None, str(err)))
        return answer
    names: dict[str, dict] = {}
    kept = _projects_own(str(stated.get("name") or "").strip() or folder.name)
    for item in found:
        name = item["folder"].name
        if name in names:
            problems.append(_problem(
                "error", "recording",
                f"Two recordings are both named {name}: {names[name]['folder']} and "
                f"{item['folder']}.  Each becomes a member folder of that name.",
                "Give one recording only once, or make the Project from each in turn."))
            continue
        same = next((other for other in names if other.casefold() == name.casefold()), None)
        if same is not None:
            problems.append(_problem(
                "error", "recording",
                f"Two recordings are named {same} and {name}, which differ only in case: "
                f"{names[same]['folder']} and {item['folder']}.  Each becomes a member folder "
                "of that name, and on Windows and a Mac they would be one folder.",
                "Make the Project from each in turn, or rename one recording's folder."))
            continue
        if name.casefold() in kept or name.startswith("."):
            problems.append(_problem(
                "error", "recording",
                f"The recording {item['folder']} is named {name}, which the Project keeps for "
                "its own files and results, so it cannot be a member folder of that name.",
                "Rename the recording's folder, or make the Project from the others."))
            continue
        if inside(folder, item["folder"]) or inside(item["folder"], folder):
            problems.append(_problem(
                "error", "recording",
                f"The Project {folder} and the recording {item['folder']} hold one another; "
                "the analysis is written in the Project, and nothing is ever written beside "
                "a recording.", "Make the Project in a folder of its own."))
            continue
        names[name] = item
    if any(p["level"] == "error" for p in problems):
        return answer
    order = sorted(names)
    configs = [names[name]["read"] for name in order if names[name]["read"] is not None]
    design_found = project_mod.design_from_configs(configs)
    name = str(stated.get("name") or "").strip() or None
    result: dict[str, Any] = {"folder": _abs(folder),
                              "project_file": _abs(folder / project_mod.PROJECT_FILENAME),
                              "design_read_from": order[0] if order else None}
    answer["result"] = result
    plan = _plan(folder, stated, design_found, None, name=name, problems=problems,
                 places=[names[member]["folder"] for member in order])
    if plan is None:
        return _finish(answer)
    members = []
    for member in order:
        item = names[member]
        members.append({"name": member, "folder": _abs(folder / member),
                        "member_file": _abs(folder / member / layout.MEMBER_FILENAME),
                        "recording": _abs(item["folder"]), "config": _abs(item["config"]),
                        "data": _abs(item["data"])})
    design_global = plan["design"]["global"]
    conflicts = []
    for member in order:
        cfg = names[member]["read"] or {}
        why = project_mod.description_conflicts(project_mod.named_config_reads(cfg),
                                                design_global, plan["where"] or str(folder))
        if why:
            conflicts.append(f"{member} — {'; '.join(why)}")
    if conflicts:
        problems.append(_problem(
            "warning", None,
            f"{len(conflicts)} member(s) describe their recording differently from this "
            "design, so they will not load until the design or the recording's config is "
            "corrected: " + "; ".join(conflicts) + ".",
            "Correct the design (--design), or the recording's own config."))
    result.update({"name": plan["payload"]["name"], "design": plan["design"],
                   "experiment_type": plan["type"],
                   "notes": plan["payload"].get("notes", ""),
                   "experiment_factor": plan["payload"][experiment_factor_mod.OPTION],
                   "members": members})
    would = [folder / m / layout.MEMBER_FILENAME for m in order]
    would.append(folder / project_mod.PROJECT_FILENAME)
    if plan["copy"] == "write":
        would.append(plan["copy_path"])
    if plan["specs"] is not None:
        would.append(plan["specs"])
    basis = _create_basis(folder, [names[m] for m in order]) + _stated_digest(
        stated, plan, would, [])
    cannot = _cannot_create(folder)
    if not commit:
        answer.update({"cannot_write": cannot, "basis": basis,
                       "would_write": [real(p) for p in would]})
        return _finish(answer)
    if if_unchanged is not None and if_unchanged != basis:
        problems.append(_problem("error", None,
                                 "A recording or the folder, or the design given, has changed "
                                 "since the dry run that gave that basis, so nothing was written.",
                                 "Run the dry run again with what this commit gives, and read "
                                 "what it would write now."))
        return _finish(answer)
    if cannot:
        problems.append(_problem("error", None, cannot))
        return _finish(answer)
    try:
        folder.mkdir(parents=False, exist_ok=True)
        for member in order:
            item = names[member]
            (folder / member).mkdir(exist_ok=False)
            path = folder / member / layout.MEMBER_FILENAME
            write_atomically(path, member_text(item["config"], item["data"], folder / member))
            answer["wrote"].append(real(path))
        write_atomically(folder / project_mod.PROJECT_FILENAME, plan["text"])
        answer["wrote"].append(real(folder / project_mod.PROJECT_FILENAME))
    except OSError as err:
        problems.append(_stopped(err, folder))
        return _finish(answer)
    _write_beside(folder, plan, problems, answer["wrote"], answer["removed"])
    _loads(folder, problems)
    return _finish(answer)


def _projects_own(name: str) -> set[str]:
    """The names, folded for case, a Project keeps at its top for its own
    files and results: no member folder may take one."""
    from . import pubfigures, slices
    from .experiment_types import library

    return {n.casefold() for n in (
        project_mod.PROJECT_FILENAME, library.COPY_NAME, pubfigures.SPECS_FILENAME,
        "analysis", "figures", slices.DIRNAME, f"{name}_report.pdf", f"{name}_report.md",
        f"{name}_report_figures")}


def _refuse_create(folder: Path, recordings: list[str]) -> None:
    if not recordings:
        raise ProjectFailure("Name at least one recording with --recording: each becomes a "
                             "member that reads it where it is.")
    if folder.exists():
        if not folder.is_dir():
            raise ProjectFailure(f"{folder} is a file; `pyflic project create` makes a new "
                                 "folder.")
        if any(not entry.startswith(".") for entry in _listing(folder)):
            raise ProjectFailure(
                f"{folder} already holds files.  `pyflic project create` makes a new folder; "
                "`pyflic project init` makes a Project of a folder you already have.")
    if not folder.parent.is_dir():
        raise ProjectFailure(f"{folder.parent} is not a folder on disk, so the Project "
                             f"cannot be made in it.")


def _create_basis(folder: Path, recordings: list[dict]) -> str:
    parts = [os.fsencode(_abs(folder)), "\n".join(_listing(folder)).encode("utf-8")]
    for item in recordings:
        parts += [os.fsencode(_abs(item["config"])), _file_bytes(item["config"]),
                  os.fsencode(_abs(item["data"])),
                  "\n".join(_listing(item["data"])).encode("utf-8")]
    return _digest(parts)


def _cannot_create(folder: Path) -> str | None:
    where = folder if folder.exists() else folder.parent
    if not os.access(where, os.W_OK):
        return (f"pyFLIC cannot change {where}, so it cannot make the Project "
                + ("there." if where == folder else f"{folder.name} in it."))
    return None
