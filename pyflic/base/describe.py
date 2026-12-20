"""A recording's description without a window: ``pyflic describe show`` and
``pyflic describe set``.

The **description** is what the Experiment Editor shows and edits, in
``flic_config.yaml``'s own keys and no others:

* ``about:`` -- title, purpose, experimenter, series, organism, sex, genotype,
  age at start, protocol (name, version, link), notes, and each design factor's kind
  and each level's meaning (``about.factors``);
* the design, in ``global:`` -- ``experiment_type``, ``chamber_layout``,
  ``well_names``, ``experimental_design_factors`` and ``control_level``;
* ``dfms:`` -- each DFM's ``id``, its ``chambers``, its Chamber Groups for
  Progressive Ratio (``paired_chambers``, ``chamber_groups``) and, on two
  wells, its PI Direction (``params: {pi_direction: left|right}``).

:func:`show` is the Lookup: the description as the Editor would show it, what
its Save would warn about, and what is still missing, each as a question.

:func:`set_description` is the Job.  It opens the recording as the Editor
does, types the description into the form (:class:`pyflic.base.description.Form`)
field by field, and writes what *File → Save* would write.  So it keeps every
key it does not edit, never writes ``about.run`` or a level's ``term``,
``label`` or ``role`` (ADR-0026), cleans a chamber's text as the chamber table
does, and gives a two-well DFM that states no side the experiment's
(ADR-0029).  It refuses what makes the analysis wrong -- a chamber problem, a
DFM twice, what the Experiment Type requires -- with the Editor's message,
and passes on what the Editor calls warnings (Scott, 2026-12-02).

What a description states replaces what the recording says; what it leaves
out stays.  ``null`` or ``""`` clears a field.  A DFM it lists is changed, or
added as *Add DFM* adds one; a DFM it does not list stays as it is.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import yaml

from labkit import about as about_mod
from .description import (
    _DESIGN_KEYS,
    _LAYOUT_LABELS,
    CONFIG_NAME,
    DEFAULT_ORGANISM,
    ENVIRONMENTAL_MONITOR_PROBLEM,
    MIXED_SEX,
    PR_GROUPS_PAIRED,
    PR_GROUPS_PROGRAM,
    PR_GROUPS_SINGLE,
    SEX_OPTIONS,
    ChamberMap,
    read_genotype,
    DescriptionError,
    Form,
    _declared,
    _folder_config,
    _form_params,
    _chamber_text,
    _normalise_layout,
    config_text,
    dfm_nodes,
    read_sex,
)
from .utils import ENVIRONMENTAL_MONITOR_ID

#: The keys of a description, at its top.
DESCRIPTION_KEYS = (about_mod.ABOUT_KEY, "global", "dfms")
#: What the basis of a dry run starts with: the form of the fingerprint.
BASIS_VERSION = "v1"


class DescribeFailure(Exception):
    """The folder cannot be described at all.  The message is a sentence."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def as_written(text: str) -> bytes:
    """The bytes the Experiment Editor's ``Path.write_text`` writes for *text*:
    UTF-8, with ``\n`` line ends on every system, so a config is the same bytes
    on Windows as on macOS and Linux, and one shared between them is not
    rewritten for its line ends alone (Scott, 2026-12-12)."""
    return text.encode("utf-8")


def _problem(level: str, where: str | None, message: str, fix: str | None = None) -> dict:
    return {"level": level, "where": where, "message": message, "fix": fix}


def _abs(path) -> str:
    return str(Path(os.path.abspath(str(path))))


def _real(path) -> str:
    """*path* made absolute and followed through every shortcut (symlink):
    where a file written there lands."""
    return os.path.realpath(_abs(path))


def _flat(value: Any, prefix: str = "") -> dict[str, Any]:
    """*value* as ``{key path: leaf}``: ``about.title``, ``dfms[0].chambers.1``."""
    if isinstance(value, Mapping) and value:
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flat(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(value, list) and value and any(isinstance(v, (Mapping, list)) for v in value):
        out = {}
        for index, item in enumerate(value):
            out.update(_flat(item, f"{prefix}[{index}]"))
        return out
    return {prefix: value} if prefix else {}


def _changed(before: Any, after: Any) -> list[str]:
    """The key paths whose value differs between two configs."""
    a, b = _flat(before or {}), _flat(after or {})
    return sorted(path for path in set(a) | set(b) if a.get(path, KeyError) != b.get(path, KeyError))


def _member_file(folder: Path) -> Path | None:
    from .layout import MEMBER_FILENAME

    path = folder / MEMBER_FILENAME
    return path if path.is_file() else None


def _folder_of(target: Path) -> Path:
    return target if target.is_dir() else target.parent


def _open(target, person: str | None) -> Form:
    """The form for *target*, as the Experiment Editor opens it."""
    path = Path(target).expanduser()
    try:
        exists = path.exists()
    except OSError as err:
        raise DescribeFailure(f"pyFLIC could not read {path} ({err.strerror or err}).") from None
    if not exists:
        raise DescribeFailure(f"There is no folder or file at {_abs(path)}.")
    if path.is_dir() and (path / "project.yaml").is_file():
        raise DescribeFailure(
            f"{_abs(path)} is a Project (it holds project.yaml), not a recording.  Describe "
            "one of its members: give the member's folder.")
    try:
        return Form(person=person).open(path)
    except DescriptionError as err:
        raise DescribeFailure(str(err)) from None
    except OSError as err:
        raise DescribeFailure(
            f"pyFLIC could not read {err.filename or path} ({err.strerror or err}), so "
            "nothing could be described.  Check that you may read the folder.") from None


# ---------------------------------------------------------------------------
# The description as the form holds it
# ---------------------------------------------------------------------------


def description_of(form: Form, config: dict | None = None) -> dict:
    """The description *form* holds, in ``flic_config.yaml``'s keys: what
    *File → Save* writes of ``about:``, the design and ``dfms:``, without
    what the Editor only keeps (``kept_paths``)."""
    config = form.collect() if config is None else config
    about = config.get(about_mod.ABOUT_KEY)
    about = about if isinstance(about, dict) else {}
    declared = form.factors()
    out_about: dict[str, Any] = {}
    for key in about_mod.KEY_ORDER:
        if key == about_mod.RUN_KEY or key not in about:
            continue
        value = about[key]
        if key == about_mod.PROTOCOL_KEY and isinstance(value, dict):
            value = {f: value[f] for f in about_mod.PROTOCOL_FIELDS if f in value}
        elif key == about_mod.FACTORS_KEY:
            factors: dict[str, Any] = {}
            for name, body in (value.items() if isinstance(value, dict) else ()):
                if name not in declared or not isinstance(body, dict):
                    continue
                entry: dict[str, Any] = {}
                if about_mod._text(body.get("kind")):
                    entry["kind"] = body["kind"]
                levels = body.get("levels") if isinstance(body.get("levels"), dict) else {}
                meanings = {level: about_mod.level_meaning(item)
                            for level, item in levels.items()
                            if level in declared[name] and about_mod.level_meaning(item)}
                if meanings:
                    entry["levels"] = meanings
                if entry:
                    factors[name] = entry
            value = factors
        if value in ({}, [], None, ""):
            continue
        out_about[key] = copy.deepcopy(value)
    dfms = []
    for node in config.get("dfms") or []:
        entry = {"id": node["id"]}
        params = node.get("params") if isinstance(node.get("params"), dict) else {}
        if params.get("pi_direction") is not None:
            entry["params"] = {"pi_direction": params["pi_direction"]}
        for key in ("paired_chambers", "chamber_groups", "chambers"):
            if key in node:
                entry[key] = copy.deepcopy(node[key])
        dfms.append(entry)
    return {about_mod.ABOUT_KEY: out_about, "global": form.design_section(), "dfms": dfms}


def kept_paths(form: Form, config: dict) -> list[str]:
    """What *config* holds that is not the description: the keys the
    Experiment Editor writes back as read."""
    out: list[str] = []
    declared = form.factors()
    for key, value in config.items():
        if key == about_mod.ABOUT_KEY and isinstance(value, dict):
            for name, item in value.items():
                where = f"about.{name}"
                if name == about_mod.PROTOCOL_KEY and isinstance(item, dict):
                    out += [f"{where}.{k}" for k in item if k not in about_mod.PROTOCOL_FIELDS]
                elif name == about_mod.FACTORS_KEY and isinstance(item, dict):
                    for factor, body in item.items():
                        if factor not in declared or not isinstance(body, dict):
                            out.append(f"{where}.{factor}")
                            continue
                        out += [f"{where}.{factor}.{k}" for k in body if k not in ("kind", "levels")]
                        levels = body.get("levels") if isinstance(body.get("levels"), dict) else {}
                        for level, entry in levels.items():
                            if level not in declared[factor]:
                                out.append(f"{where}.{factor}.levels.{level}")
                            elif isinstance(entry, dict):
                                out += [f"{where}.{factor}.levels.{level}.{k}" for k in entry
                                        if k != about_mod.DEFINITION_KEY]
                elif name not in about_mod.KEY_ORDER or name == about_mod.RUN_KEY:
                    out.append(where)
        elif key == about_mod.ABOUT_KEY:
            out.append(key)
        elif key == "global" and isinstance(value, dict):
            out += [f"global.{k}" for k in value if k not in _DESIGN_KEYS]
        elif key == "dfms" and isinstance(value, list):
            for index, node in enumerate(value):
                for k, item in node.items():
                    if k in ("id", "chambers", "paired_chambers", "chamber_groups"):
                        continue
                    if k == "params" and isinstance(item, dict):
                        out += [f"dfms[{index}].params.{p}" for p in item if p != "pi_direction"]
                    else:
                        out.append(f"dfms[{index}].{k}")
        else:
            out.append(str(key))
    return out


def _fix_for(where: str | None, message: str) -> str | None:
    """What to do about one of the Editor's problems."""
    if "is not a level of" in message:
        return "Give the chamber one of the levels the design declares, or declare the level."
    if "no level for" in message:
        return "Give the chamber a level of every factor, or clear the whole chamber."
    if "must share a treatment" in message:
        return "Give both chambers of the group the same levels."
    if "same id" in message:
        return "Give each DFM its own id."
    if "requires" in message and "well_names" in message:
        return "Say what each well held in global.well_names."
    if where == "about.sex":
        return "Set about.sex to mixed, or remove the Sex factor."
    return None


def findings(form: Form) -> list[dict]:
    """The Editor's problems, as the Standard's problems."""
    fixes = {message: fix for _index, message, fix
             in [*form.id_problems(), *form.group_problems(), *form.without_data()]}
    return [_problem(level, where, message, fixes.get(message) or _fix_for(where, message))
            for level, where, message in form.findings()]


def defaults_of(form: Form, config: dict, stated: Mapping[str, Any] | None = None,
                files: list[Mapping[str, Any]] | None = None,
                grouped: set[int] | frozenset[int] = frozenset()) -> list[dict]:
    """The values the Experiment Editor fills in, which no one stated: the
    organism's default, the person's handle as the experimenter, ``mixed``
    for a design with a Sex factor, and the paired chambers a Progressive
    Ratio DFM's new tab starts with.

    *files* are the configs the description was read from: the recording's
    own as read and, with ``--start-from``, the other recording's.  Without
    them, the form's own file.  A value one of them states came from a file,
    not from pyFLIC.  *stated* is the description's ``about:``; *grouped* the
    DFMs whose Chamber Groups it states."""
    if files is None:
        files = [form.raw]
    abouts = [about_mod.read_about(raw) if isinstance(raw.get(about_mod.ABOUT_KEY), dict)
              else {} for raw in files]
    stated = stated or {}
    written = config.get(about_mod.ABOUT_KEY)
    written = written if isinstance(written, dict) else {}
    out = []
    for key, value, source in (
            ("organism", DEFAULT_ORGANISM,
             "pyFLIC's default, since the recording names no organism"),
            ("experimenter", form.person,
             "the person pyFLIC was run for, since the recording names no experimenter")):
        in_a_file = any(about_mod._text(about.get(key)) for about in abouts)
        if value and written.get(key) == value and not in_a_file and key not in stated:
            out.append({"where": f"about.{key}", "value": value, "from": source})
    sex = about_mod.SEX_KEY
    if read_sex(about_mod.sex_values(written.get(sex)))[0] == MIXED_SEX \
            and form.has_sex_factor() and sex not in stated \
            and not any(about_mod.sex_values(about.get(sex)) for about in abouts):
        out.append({"where": f"about.{sex}", "value": copy.deepcopy(written[sex]),
                    "from": "pyFLIC's, since the design has a Sex factor and the recording "
                            "names no sex: a recording that holds more than one sex is "
                            "mixed"})
    genotype = about_mod.GENOTYPE_KEY
    if read_genotype(written) == about_mod.MIXED_GENOTYPE and form.has_genotype_factor() \
            and genotype not in stated \
            and not any(read_genotype(about) for about in abouts):
        out.append({"where": f"about.{genotype}", "value": written[genotype],
                    "from": "pyFLIC's, since the design has a Genotype factor and the "
                            "recording names no genotype: a recording that holds more than "
                            "one genotype is mixed"})
    ## A DFM's paired chambers are the tab's default unless a file or the
    ## description says which chamber of each group is paired.
    said = {node["id"] for raw in files for node in dfm_nodes(raw)
            if "paired_chambers" in node or "chamber_groups" in node}
    for index, node in enumerate(config.get("dfms") or []):
        if node.get("paired_chambers") is not None and node["id"] not in said \
                and node["id"] not in grouped:
            out.append({"where": f"dfms[{index}].paired_chambers",
                        "value": list(node["paired_chambers"]),
                        "from": "the Experiment Editor's default for a DFM the recording "
                                "did not describe, since neither the recording nor the "
                                "description says which chamber of each group is paired"})
    return out


def missing(form: Form, config: dict, program: dict | None) -> list[dict]:
    """What the description does not say yet, each as a question a person can
    answer.  Every field is optional in the Editor; these are the ones a
    reader of the recording, or the lab's catalogue, looks for."""
    about = config.get(about_mod.ABOUT_KEY)
    about = about if isinstance(about, dict) else {}
    out: list[dict] = []

    def ask(where: str, question: str) -> None:
        out.append({"where": where, "question": question})

    text = about_mod._text
    if not text(about.get("title")):
        ask("about.title", "What is this recording, in a title of a few words "
                           f"(at most {about_mod.TITLE_LIMIT} characters)?")
    if not text(about.get("purpose")):
        ask("about.purpose", "What question was this recording run to answer?")
    if not text(about.get("experimenter")):
        ask("about.experimenter", "Who ran this recording?  Give their lab handle.")
    if not text(about.get("organism")):
        ask("about.organism", f"Which organism were the flies?  ({DEFAULT_ORGANISM} "
                              "is pyFLIC's default.)")
    if not read_sex(about_mod.sex_values(about.get(about_mod.SEX_KEY)))[0]:
        ask("about.sex", "Were the animals female, male, hermaphrodite, or mixed (more than one sex)?")
    if not read_genotype(about):
        ask("about.genotype", "Which genotype were the flies?  Give one from the lab's "
                              "list of genotypes, by its ID (such as GEN-0012) or its "
                              "name, or mixed when the recording holds more than one: "
                              "then a Genotype factor in the design says which chambers "
                              "are which.")
    if not text(about.get("age_at_start")):
        ask("about.age_at_start", "How old were the flies when the recording started, "
                                  "for example 5-7 days?")
    protocol = about.get(about_mod.PROTOCOL_KEY)
    protocol = protocol if isinstance(protocol, dict) else {"name": protocol}
    if not text(protocol.get("name")):
        said = f"  Program.txt says it ran {program['summary']!r}." \
            if program and program.get("summary") else ""
        ask("about.protocol.name", f"Which protocol was run?{said}")
    factors = form.factors()
    kinds = form.kinds()
    meanings = form.meanings()
    governed = bool(form.design)
    if not factors and not governed and not any(m.assignments_beyond(0) for m in form.dfms):
        ask("global.experimental_design_factors",
            "What were the design factors and their levels, for example Genotype: Ctrl, "
            "Exp?  Leave them out to name each chamber's treatment directly.")
    for name, levels in factors.items():
        if not kinds.get(name):
            ask(f"about.factors.{name}.kind",
                f"What kind of factor is {name}: {', '.join(about_mod.FACTOR_KINDS)}?")
        for level in levels:
            if not meanings.get(name, {}).get(level):
                ask(f"about.factors.{name}.levels.{level}",
                    f"What does {level}, a level of {name}, mean: the cross, the dose, "
                    "the diet?")
    if not governed:
        item = form.current_type()
        if form.chamber_layout() == "two_well":
            for well, value, example in (("A", form.well_a, "sucrose"),
                                         ("B", form.well_b, "yeast")):
                if not value.strip():
                    ask(f"global.well_names.{well}", f"What did well {well} hold, for "
                                                     f"example {example}?")
        control = item.definition.treatment_control if item.definition is not None else None
        if control and not form.control.strip():
            ask("global.control_level", f"Which level of {control} are the others "
                                        "compared with?")
    described = {m.id for m in form.dfms}
    for dfm_id in form.found_dfms():
        if dfm_id not in described:
            ask("dfms", f"DFM {dfm_id} is in the data but not described: what did each "
                        "of its chambers hold?")
    names = list(factors)
    for index, chamber_map in enumerate(form.dfms):
        if not chamber_map.assignments_beyond(0):
            which = f" (one level of each of {', '.join(names)})" if len(names) > 1 else ""
            ask(f"dfms[{index}].chambers",
                f"What did each chamber of DFM {chamber_map.id} hold{which}?")
    return out


# ---------------------------------------------------------------------------
# describe show (a Lookup)
# ---------------------------------------------------------------------------


def show(target, person: str | None = None) -> dict:
    """``pyflic describe show``: the description of the recording at
    *target* (a folder or its config), as the Experiment Editor shows it."""
    form = _open(target, person)
    config = form.collect()
    text = config_text(config)
    folder = form.where()
    item = form.current_type()
    definition = item.definition
    found = form.found_dfms()
    described = [m.id for m in form.dfms]
    program = form.program()
    run = about_mod.read_about(form.raw).get(about_mod.RUN_KEY) \
        if isinstance(form.raw.get("about"), dict) else None
    member = _member_file(folder) if folder is not None and folder.is_dir() else None
    return {
        "folder": _abs(folder),
        "config": _abs(form.path),
        "exists": form.read_bytes is not None,
        "member_file": _abs(member) if member else None,
        "project": _abs(form.design_source) if form.design_source else None,
        "design_from_project": bool(form.design),
        "filed_as": about_mod._text(run) or None,
        "experiment_type": {
            "name": item.name,
            "label": item.display_name,
            "chamber_layout": form.chamber_layout(),
            "chamber_layout_from_type": not item.layout_free,
            "required_wells": list(definition.required_wells) if definition is not None else [],
            "factors": list(definition.factors) if definition is not None else [],
            "treatment_control": definition.treatment_control if definition is not None
            else None,
            "chamber_groups": item.has_module("ratio"),
        },
        "description": description_of(form, config),
        "defaults": defaults_of(form, config),
        "problems": findings(form),
        "missing": missing(form, config, program),
        "dfms_in_data": found,
        "dfms_described": described,
        "program": program,
        "kept": kept_paths(form, config),
        "saved_as_is": (as_written(text) == form.read_bytes)
        if form.read_bytes is not None else False,
    }


# ---------------------------------------------------------------------------
# describe set (a Job): typing a description into the form
# ---------------------------------------------------------------------------


class _Typing:
    """Types one description into a form, field by field, as a person would
    in the Experiment Editor, and notes what it could not type."""

    def __init__(self, form: Form) -> None:
        self.form = form
        self.problems: list[dict] = []
        #: (where, what was stated, kind of value) to check against what is
        #: written.  *where* is a tuple of keys, a DFM by its tab, so that a key
        #: holding a dot, or a DFM added in front of one, is found where it is
        #: written (:func:`_where`).
        self.stated: list[tuple[tuple, Any, str]] = []
        #: DFM ids whose chambers the description states.
        self.mapped: set[int] = set()
        #: DFM ids whose Chamber Groups the description states.
        self.grouped: set[int] = set()
        #: Whether the description changed the design's factors.
        self.refactored = False
        self.losing: list[str] = []
        self.added: list[int] = []
        self.file_about = about_mod.read_about(form.raw) \
            if isinstance(form.raw.get(about_mod.ABOUT_KEY), dict) else {}
        #: The DFMs the file describes; any other tab is the Editor's new one.
        self.in_file = {node["id"] for node in dfm_nodes(form.raw)}

    def error(self, where: str | None, message: str, fix: str | None = None) -> None:
        self.problems.append(_problem("error", where, message, fix))

    def warn(self, where: str | None, message: str, fix: str | None = None) -> None:
        self.problems.append(_problem("warning", where, message, fix))

    def not_ours(self, where: str, owner: str = "the Config Editor's") -> None:
        self.error(where, f"{where} is not part of the description: it is {owner}, and "
                          "pyFLIC keeps it as the file has it.",
                   "Leave it out of the description, or state it as the file has it.")

    # ---- the whole description ---------------------------------------------

    def type(self, description: Mapping[str, Any]) -> None:
        form = self.form
        for key, value in description.items():
            if key in DESCRIPTION_KEYS or key == "DFMs":
                continue
            if value != form.raw.get(key):
                self.not_ours(str(key))
        if "global" in description:
            self.design(description["global"])
        about = description.get(about_mod.ABOUT_KEY)
        if about_mod.ABOUT_KEY in description and about is not None:
            self.about(about)
        dfms = description.get("dfms", description.get("DFMs"))
        if dfms is not None:
            self.dfms(dfms)

    # ---- about: ----------------------------------------------------------------

    def about(self, about: Any) -> None:
        if not isinstance(about, Mapping):
            self.error("about", "about: must be a mapping of fields, such as title: and "
                                "purpose:")
            return
        form = self.form
        fields = {"title": "title", "purpose": "purpose", "experimenter": "experimenter",
                  "series": "series", "organism": "organism", "age_at_start": "age",
                  "notes": "notes"}
        for key, value in about.items():
            where = f"about.{key}"
            if key == about_mod.RUN_KEY:
                if value != self.file_about.get(about_mod.RUN_KEY):
                    self.error(where, "about.run is the lab catalogue's name for this "
                                      "recording, which pyFLIC never writes (ADR-0026).",
                               "Leave about.run out of the description.")
            elif key in fields:
                if isinstance(value, (Mapping, list, tuple)):
                    self.error(where, f"about.{key} should be text")
                    continue
                setattr(form, fields[key], about_mod._text(value))
                self.stated.append((("about", key), value, "text"))
            elif key == about_mod.SEX_KEY:
                self.sex(value)
            elif key == about_mod.GENOTYPE_KEY:
                self.genotype(value)
            elif key == about_mod.PROTOCOL_KEY:
                self.protocol(value)
            elif key == about_mod.FACTORS_KEY:
                self.factors(value)
            elif value != self.file_about.get(key):
                self.not_ours(where, "a field the Experiment Editor has none for")

    def sex(self, value: Any) -> None:
        where = "about.sex"
        if value is not None and not isinstance(value, (str, list, tuple)):
            self.error(where, "about.sex should be a list such as [female, male]")
            return
        words = about_mod.sex_values(value)
        unknown = [w for w in words if w.lower() not in SEX_OPTIONS]
        if unknown and words == about_mod.sex_values(
                self.form.about_section().get(about_mod.SEX_KEY)):
            return                              # as the form holds it: nothing to type
        if unknown:
            self.error(where, f"about.sex is {', '.join(map(repr, unknown))}: a recording's "
                              f"sex is one word, {', '.join(SEX_OPTIONS)}.",
                       f"Use {MIXED_SEX} for a recording that holds more than one sex.")
            return
        self.form.sex = read_sex(words)[0]
        self.stated.append((("about", about_mod.SEX_KEY), value, "sex"))

    def genotype(self, value: Any) -> None:
        """One genotype: a lab term's ID, its name, a name not on the list yet,
        or ``mixed``.  LabData matches a name to a term when it files the
        recording; the rule for mixed is a warning, as in the Editor."""
        if isinstance(value, (Mapping, list, tuple, set)):
            self.error("about.genotype", "about.genotype should be one genotype: a lab "
                                         "term such as GEN-0012, its name, or mixed")
            return
        self.form.genotype = read_genotype({about_mod.GENOTYPE_KEY: value})
        self.stated.append((("about", about_mod.GENOTYPE_KEY), value, "genotype"))

    def protocol(self, value: Any) -> None:
        where = "about.protocol"
        if value is None:
            value = {field: "" for field in about_mod.PROTOCOL_FIELDS}
        elif isinstance(value, str):
            value = {"name": value}
        if not isinstance(value, Mapping):
            self.error(where, "about.protocol should be a mapping of name, version and link")
            return
        file_protocol = self.file_about.get(about_mod.PROTOCOL_KEY)
        file_protocol = file_protocol if isinstance(file_protocol, dict) else {}
        for key, item in value.items():
            if key in about_mod.PROTOCOL_FIELDS:
                if isinstance(item, (Mapping, list, tuple)):
                    self.error(f"{where}.{key}", f"about.protocol.{key} should be text")
                    continue
                self.form.protocol[key] = about_mod._text(item)
                self.stated.append((("about", about_mod.PROTOCOL_KEY, key), item, "text"))
            elif item != file_protocol.get(key):
                self.not_ours(f"{where}.{key}", "a field the Experiment Editor has none for")

    def factors(self, value: Any) -> None:
        where = "about.factors"
        form = self.form
        declared = form.factors()
        if value is None:
            for row in form._factor_rows:
                row[1] = ""
            for row in form._meaning_rows:
                row[2] = ""
            return
        if not isinstance(value, Mapping):
            self.error(where, "about.factors should map each factor to its kind and levels")
            return
        file_factors = self.file_about.get(about_mod.FACTORS_KEY)
        file_factors = file_factors if isinstance(file_factors, dict) else {}
        for name, body in value.items():
            name = str(name).strip()
            here = f"{where}.{name}"
            if name not in declared:
                self.error(here, f"about.factors names {name!r}, which "
                                 "experimental_design_factors does not declare")
                continue
            if body is None:
                body = {"kind": None, "levels": None}
            if not isinstance(body, Mapping):
                self.error(here, f"about.factors.{name} should be a mapping with kind: and "
                                 "levels:")
                continue
            file_body = file_factors.get(name) if isinstance(file_factors.get(name), dict) \
                else {}
            for key, item in body.items():
                if key == "kind":
                    self.kind(name, item)
                elif key == "levels":
                    self.meanings(name, declared[name], item, file_body.get("levels"))
                elif item != file_body.get(key):
                    self.not_ours(f"{here}.{key}", "a field the Experiment Editor has none for")

    def kind(self, name: str, value: Any) -> None:
        where = f"about.factors.{name}.kind"
        kind = about_mod._text(value).lower()
        held = next((row[1] for row in self.form._factor_rows if row[0].strip() == name), "")
        if kind and kind not in about_mod.FACTOR_KINDS and kind == str(held or "").lower():
            return                              # as the form holds it: nothing to type
        if kind and kind not in about_mod.FACTOR_KINDS:
            self.error(where, f"about.factors.{name}.kind is {kind!r}; expected one of "
                              f"{', '.join(about_mod.FACTOR_KINDS)}")
            return
        for row in self.form._factor_rows:
            if row[0].strip() == name:
                row[1] = kind
        self.stated.append((("about", about_mod.FACTORS_KEY, name, "kind"), kind, "text"))

    def meanings(self, name: str, declared: list[str], value: Any, file_levels: Any) -> None:
        where = f"about.factors.{name}.levels"
        rows = {(f, level): row for row in self.form._meaning_rows for f, level in [row[:2]]}
        if value is None:
            for level in declared:
                rows[(name, level)][2] = ""
            return
        if not isinstance(value, Mapping):
            self.error(where, f"about.factors.{name}.levels should map each level to what "
                              "it means")
            return
        file_levels = file_levels if isinstance(file_levels, dict) else {}
        for level, entry in value.items():
            level = str(level).strip()
            here = f"{where}.{level}"
            if level not in declared:
                self.error(here, f"about.factors.{name} describes level {level!r}, which "
                                 f"{name} does not declare")
                continue
            if isinstance(entry, Mapping):
                was = file_levels.get(level) if isinstance(file_levels.get(level), dict) else {}
                for key, item in entry.items():
                    if key == about_mod.DEFINITION_KEY:
                        continue
                    if item != was.get(key):
                        if key in (about_mod.TERM_KEY, "label", "role"):
                            self.error(f"{here}.{key}",
                                       f"{here}.{key} is the lab catalogue's, which pyFLIC "
                                       "never writes (ADR-0026).",
                                       f"Leave {key} out of the description.")
                        else:
                            self.not_ours(f"{here}.{key}",
                                          "a field the Experiment Editor has none for")
                meaning = entry.get(about_mod.DEFINITION_KEY)
                if about_mod.DEFINITION_KEY not in entry:
                    continue
            else:
                meaning = entry
            if isinstance(meaning, (Mapping, list, tuple)):
                self.error(here, f"{here} should be text: what the level means")
                continue
            rows[(name, level)][2] = about_mod._text(meaning)
            self.stated.append((("about", about_mod.FACTORS_KEY, name, "levels", level),
                                meaning, "text"))

    # ---- the design ------------------------------------------------------------

    def design(self, value: Any) -> None:
        form = self.form
        if value is None:
            return
        if not isinstance(value, Mapping):
            self.error("global", "global: must be a mapping")
            return
        own = form.raw.get("global") if isinstance(form.raw.get("global"), dict) else {}
        for key, item in value.items():
            if key not in _DESIGN_KEYS and item != own.get(key):
                self.not_ours(f"global.{key}")
        stated = {k: v for k, v in value.items() if k in _DESIGN_KEYS}
        if form.design:
            shown = form.design_section()
            for key, item in stated.items():
                if _design_value(key, item) != _design_value(key, shown.get(key)):
                    self.error(f"global.{key}",
                               f"This recording is a member of the Project at "
                               f"{form.design_source}.  Its design is the Project's, "
                               "shown here and edited there.",
                               "Leave the design out of the description, or change the "
                               "Project's design.")
            return
        if "experiment_type" in stated:
            self.experiment_type(stated["experiment_type"])
        if "chamber_layout" in stated:
            self.layout(stated["chamber_layout"])
        if "well_names" in stated:
            self.wells(stated["well_names"])
        if "experimental_design_factors" in stated:
            self.design_factors(stated["experimental_design_factors"])
        if "control_level" in stated:
            item = stated["control_level"]
            if isinstance(item, (Mapping, list, tuple)):
                self.error("global.control_level", "global.control_level is one level")
            else:
                form.control = about_mod._text(item)
                self.stated.append((("global", "control_level"), item, "text"))

    def experiment_type(self, value: Any) -> None:
        from . import experiment_types

        form = self.form
        where = "global.experiment_type"
        name = about_mod._text(value)
        available = {t.name for t in experiment_types.available_experiment_types(form.where())}
        try:
            item = experiment_types.get_experiment_type(name or None, form.where())
        except ValueError:
            item = None
        if item is None or item.name not in available:
            self.error(where, f"global.experiment_type names {name!r}, which this recording "
                              "cannot use: it is neither shipped with pyFLIC, in the lab's "
                              "library, nor beside this config.",
                       "Choose one that `pyflic experiment-types` lists.")
            return
        form.type_name = item.name
        self.losing += form._on_type_changed()
        self.stated.append((("global", "experiment_type"), item.name, "type"))

    def layout(self, value: Any) -> None:
        form = self.form
        where = "global.chamber_layout"
        layout = _normalise_layout(value)
        if layout is None:
            self.error(where, f"global.chamber_layout is {value!r}: a Chamber Layout is "
                              f"{' or '.join(_LAYOUT_LABELS)}.")
            return
        item = form.current_type()
        if not item.layout_free:
            if layout != item.chamber_layout:
                self.error(where, f"{item.display_name} sets the Chamber Layout to "
                                  f"{item.chamber_layout}.",
                           "Leave chamber_layout out, or choose another Experiment Type.")
            return
        self.losing += form._set_layout(layout)
        self.stated.append((("global", "chamber_layout"), layout, "layout"))

    def wells(self, value: Any) -> None:
        form = self.form
        where = "global.well_names"
        if value is None:
            value = {"A": "", "B": ""}
        if not isinstance(value, Mapping):
            self.error(where, "global.well_names maps well A and well B to what each held")
            return
        for well, item in value.items():
            if str(well) not in ("A", "B"):
                self.error(f"{where}.{well}", "A FLIC chamber has two wells, A and B.")
                continue
            if isinstance(item, (Mapping, list, tuple)):
                self.error(f"{where}.{well}", f"{where}.{well} should be text")
                continue
            setattr(form, "well_a" if str(well) == "A" else "well_b", about_mod._text(item))
            self.stated.append((("global", "well_names", str(well)), item, "text"))

    def design_factors(self, value: Any) -> None:
        form = self.form
        where = "global.experimental_design_factors"
        if value is None:
            value = {}
        if not isinstance(value, Mapping):
            self.error(where, "experimental_design_factors maps each factor to its levels")
            return
        kinds = {row[0].strip(): row[1] for row in form._factor_rows}
        declared = form.factors()
        rows = []
        for name, levels in value.items():
            if isinstance(levels, Mapping):
                self.error(f"{where}.{name}", f"The levels of {name} are a list, such as "
                                              "[Ctrl, Exp].")
                return
            values = [str(v) for v in levels] if isinstance(levels, list) else \
                [part.strip() for part in str(levels or "").split(",") if part.strip()]
            kind = kinds.get(str(name).strip()) or form._loaded_kinds.get(str(name).strip(), "")
            rows.append([str(name), kind, ", ".join(values)])
        form._factor_rows = rows
        ## Each chamber keeps its levels by factor name, as the Editor's
        ## factor table keeps them (ChamberMap.update_factors).
        form._on_factors_changed()
        self.refactored = form.factors() != declared
        self.stated.append((("global", "experimental_design_factors"), value, "factors"))

    # ---- dfms: -----------------------------------------------------------------

    def dfms(self, value: Any) -> None:
        if isinstance(value, Mapping):
            entries = [(f"dfms.{key}", {"id": key, **(node if isinstance(node, Mapping)
                                                       else {"": node})})
                       for key, node in value.items()]
        elif isinstance(value, list):
            entries = [(f"dfms[{i}]", node) for i, node in enumerate(value)]
        else:
            self.error("dfms", "dfms: lists the DFMs, each with its id")
            return
        seen: set[int] = set()
        listed: list[tuple[int, Mapping[str, Any]]] = []
        for where, node in entries:
            if not isinstance(node, Mapping) or "" in node:
                self.error(where, "Each DFM is a mapping with its id, such as {id: 1, "
                                  "chambers: {1: Ctrl}}.")
                continue
            raw_id = node.get("id", node.get("ID"))
            try:
                dfm_id = int(raw_id)
                if dfm_id != raw_id and str(dfm_id) != str(raw_id).strip():
                    raise ValueError
            except (TypeError, ValueError):
                self.error(where, f"A DFM's id is a number from 1 to 98, not {raw_id!r}.")
                continue
            if dfm_id == ENVIRONMENTAL_MONITOR_ID:
                self.error(where, ENVIRONMENTAL_MONITOR_PROBLEM,
                           "Leave DFM 99 out of the description: its files are the "
                           "Environmental Monitor's records, which pyFLIC never reads as a "
                           "DFM's.")
                continue
            if not 1 <= dfm_id < ENVIRONMENTAL_MONITOR_ID:
                self.error(where, f"A DFM's id is a number from 1 to 98, not {dfm_id}.")
                continue
            if dfm_id in seen:
                self.error(where, f"The description lists DFM {dfm_id} twice.")
                continue
            seen.add(dfm_id)
            listed.append((dfm_id, node))
        ## Each DFM the description adds is added first, as Add DFM adds it, in
        ## number order: then a DFM's place in the list, which its problems
        ## name, no longer moves while the description is typed.
        for dfm_id, _node in listed:
            if not any(m.id == dfm_id for m in self.form.dfms):
                self.form.add_dfm(dfm_id)
                self.added.append(dfm_id)
        for dfm_id, node in listed:
            self.dfm(dfm_id, node)

    def dfm(self, dfm_id: int, node: Mapping[str, Any]) -> None:
        form = self.form
        tab = next(m for m in form.dfms if m.id == dfm_id)
        before = {"id": dfm_id} if dfm_id in self.added else tab.get_dict()
        name = f"DFM {dfm_id}"
        index = form.dfms.index(tab)
        where = f"dfms[{index}]"
        for key, item in node.items():
            if key in ("id", "ID", "chambers", "Chambers", "paired_chambers",
                       "chamber_groups", "params", "parameters"):
                continue
            if item != before.get(key):
                self.not_ours(f"{where}.{key}")
        params = node.get("params", node.get("parameters"))
        if params is not None:
            if not isinstance(params, Mapping):
                self.error(f"{where}.params", f"{name}'s params is a mapping, such as "
                                              "{pi_direction: left}.")
            else:
                was = _form_params(before.get("params") or {})
                for key, item in _form_params(params).items():
                    if key == "pi_direction":
                        self.side(tab, where, item)
                    elif item != was.get(key):
                        self.not_ours(f"{where}.params.{key}")
        if "paired_chambers" in node or "chamber_groups" in node:
            self.grouped.add(dfm_id)
            self.groups(tab, where, node.get("paired_chambers"), node.get("chamber_groups"),
                        "paired_chambers" in node)
        elif dfm_id not in self.in_file and tab._pr_enabled:
            ## A DFM the file does not describe yet is typed as the file reads:
            ## with neither key its Chamber Groups are Program.txt's.
            tab.set_groups(PR_GROUPS_PROGRAM)
        chambers = node.get("chambers", node.get("Chambers")) \
            if "chambers" in node or "Chambers" in node else ...
        if chambers is not ...:
            self.chambers(tab, where, chambers)

    def side(self, tab, where: str, value: Any) -> None:
        here = f"{where}.params.pi_direction"
        side = str(value).strip().lower() if isinstance(value, str) else value
        if tab._chamber_size != 2 and tab.pi_direction() is not None \
                and _form_params({"pi_direction": value}).get("pi_direction") \
                == tab.pi_direction():
            return                              # as the form holds it: nothing to type
        if tab._chamber_size != 2:
            ## It means nothing for one well: left out, as project init and
            ## create leave it out of a single-well design.
            if value not in (None, ""):
                self.warn(here, f"DFM {tab.id} is on a single-well layout, whose chambers "
                                f"have no side: pi_direction is for two wells, so the "
                                f"{value!r} stated is not written.",
                          "Leave pi_direction out.")
            return
        if side not in ("left", "right"):
            self.error(here, f"DFM {tab.id}'s PI Direction is left or right: the side well A "
                             f"is on.  Every two-well DFM states its own (ADR-0029), so it "
                             f"cannot be {value!r}.")
            return
        tab.set_pi_direction(side)
        self.stated.append((("dfms", tab, "params", "pi_direction"), side, "text"))

    def groups(self, tab, where: str, paired: Any, groups: Any, paired_stated: bool) -> None:
        from .experiment_types.progressive_ratio import CHAMBER_GROUPS

        item = self.form.current_type()
        if not item.has_module("ratio"):
            if paired is not None or groups is not None:
                self.error(f"{where}.paired_chambers" if paired is not None
                           else f"{where}.chamber_groups",
                           f"Chamber Groups are for Progressive Ratio; {item.display_name} "
                           "has none.", "Leave paired_chambers and chamber_groups out.")
            return
        if paired is not None:
            pairs = [set(pair) for _g, pair in sorted(CHAMBER_GROUPS.items())]
            try:
                chambers = [int(c) for c in paired]
            except (TypeError, ValueError):
                chambers = None
            if chambers is None or sorted(len(pair & set(chambers)) for pair in pairs) \
                    != [1] * len(pairs) or len(chambers) != len(pairs):
                self.error(f"{where}.paired_chambers",
                           f"DFM {tab.id}'s paired_chambers names one chamber of each group: "
                           + ", ".join(f"{a} or {b}" for _g, (a, b)
                                       in sorted(CHAMBER_GROUPS.items())) + ".")
                return
            tab.set_groups(PR_GROUPS_PAIRED, chambers)
            self.stated.append((("dfms", tab, "paired_chambers"), sorted(chambers), "list"))
        elif groups is not None:
            if str(groups).strip().lower() != PR_GROUPS_SINGLE:
                self.error(f"{where}.chamber_groups",
                           f"DFM {tab.id}'s chamber_groups is {PR_GROUPS_SINGLE}, or left out "
                           "for pairs or Program.txt's groups.")
                return
            tab.set_groups(PR_GROUPS_SINGLE)
            self.stated.append((("dfms", tab, "chamber_groups"), PR_GROUPS_SINGLE, "text"))
        else:
            tab.set_groups(PR_GROUPS_PROGRAM)

    def chambers(self, tab, where: str, value: Any) -> None:
        here = f"{where}.chambers"
        if value is None:
            value = {}
        if isinstance(value, list):
            try:
                value = {item["index"]: item.get("treatment", item.get("levels", ""))
                         for item in value}
            except (TypeError, KeyError, AttributeError):
                self.error(here, f"DFM {tab.id}'s chambers map each chamber to its levels, "
                                 "such as {1: Ctrl, 2: Exp}.")
                return
        if not isinstance(value, Mapping):
            self.error(here, f"DFM {tab.id}'s chambers map each chamber to its levels, such "
                             "as {1: Ctrl, 2: Exp}.")
            return
        assignments: dict[int, str] = {}
        n_cols = len(tab._cells[0]) if tab._cells else 1
        for key, item in value.items():
            try:
                chamber = int(key)
                if str(chamber) != str(key).strip():
                    raise ValueError
            except (TypeError, ValueError):
                self.error(here, f"DFM {tab.id}'s chambers are numbered, not {key!r}.")
                return
            if not 1 <= chamber <= tab.rows:
                self.error(f"{here}.{chamber}",
                           f"DFM {tab.id} has chambers 1 to {tab.rows} on a "
                           f"{self.form.chamber_layout()} layout, so it has no chamber "
                           f"{chamber}.")
                continue
            if isinstance(item, Mapping):
                self.error(f"{here}.{chamber}", f"DFM {tab.id} chamber {chamber} is given its "
                                                "levels as text or a list.")
                continue
            text = ", ".join(str(v) for v in item) if isinstance(item, (list, tuple)) \
                else "" if item is None else str(item)
            parts = [p for p in (part.strip() for part in text.split(",")) if p]
            if n_cols > 1 and len(parts) > n_cols:
                self.error(f"{here}.{chamber}",
                           f"DFM {tab.id} chamber {chamber} names {len(parts)} levels, and "
                           f"the design has {n_cols} factors: one level of each.")
                continue
            assignments[chamber] = text
            self.stated.append((("dfms", tab, "chambers", chamber), text, "chamber"))
        for chamber in range(1, tab.rows + 1):
            tab.set_chamber(chamber, assignments.get(chamber, ""))
        self.mapped.add(tab.id)


def _by_factor(text: str, names: list[str]) -> dict:
    """A chamber's text as ``{factor: level}``, or ``{None: text}`` when it
    does not name one level of each of *names*."""
    parts = [part.strip() for part in text.split(",")]
    return dict(zip(names, parts)) if names and len(parts) == len(names) else {None: text}


def _chambers_unsaid(form: Form, typing: _Typing, before: dict, config: dict,
                     factors_read: list[str], taken: set[int]) -> list[dict]:
    """A warning for each chamber the file maps, and the description does not
    state, that is written otherwise: what the description leaves out stays,
    unless the design it states, or the chamber table, cannot keep it.

    Not said: a DFM whose chambers the description states, or whose map
    Start from another recording took or cleared (``replaced`` and ``took``
    say so), a chamber a layout of fewer chambers leaves out (warned of on
    its own), and the same levels written in another order of factors."""
    was = {node["id"]: _chamber_text(node.get("chambers", node.get("Chambers")))
           for node in dfm_nodes(before)}
    factors_now = list(form.factors())
    out: list[dict] = []
    for index, node in enumerate(config.get("dfms") or []):
        dfm_id = node["id"]
        if dfm_id in typing.mapped or dfm_id in taken or dfm_id not in was:
            continue
        now = _chamber_text(node.get("chambers"))
        rows = form.dfms[index].rows
        for chamber, old in sorted(was[dfm_id].items()):
            new = now.get(chamber, "")
            if chamber > rows or _by_factor(old, factors_read) == _by_factor(new, factors_now):
                continue
            ## Short of a layout with fewer chambers (left out above), only a
            ## change of factors, or the table's cleaning, rewrites a chamber.
            why = ("the design's factors changed" if typing.refactored else
                   "the chamber table writes a treatment that is not a declared level in "
                   "letters, digits and _ only")
            said = f"is written {new!r}" if new else "is cleared"
            out.append(_problem(
                "warning", f"dfms[{index}].chambers.{chamber}",
                f"DFM {dfm_id} chamber {chamber}: {old!r} {said}, though the description "
                f"does not state this chamber: {why}.",
                f"State DFM {dfm_id}'s chambers in the description, as they should be "
                "written."))
    return out


def _design_value(key: str, value: Any) -> Any:
    """A design key's value, compared however it was written."""
    if key == "experimental_design_factors":
        ## As the factor table reads them: "Ctrl, Exp" is two levels.
        return _declared({key: dict(value)}) if isinstance(value, Mapping) else {}
    if key == "well_names":
        value = value if isinstance(value, Mapping) else {}
        return {str(k): about_mod._text(v) for k, v in value.items() if about_mod._text(v)}
    if key == "chamber_layout":
        return _normalise_layout(value)
    return about_mod._text(value) or None


def _canonical(kind: str, value: Any) -> Any:
    if kind == "sex":
        return read_sex(about_mod.sex_values(value))[0]
    if kind == "genotype":
        return read_genotype({about_mod.GENOTYPE_KEY: value})
    if kind == "factors":
        return _design_value("experimental_design_factors", value)
    if kind == "chamber":
        parts = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
        return ", ".join(p for p in (str(part).strip() for part in parts) if p)
    if kind == "list":
        return sorted(int(v) for v in value) if isinstance(value, list) else value
    if kind in ("type", "layout"):
        return value
    return about_mod._text(value)


def _where(keys: tuple, form: Form) -> str:
    """*keys*, a stated value's place, as a key path: ``dfms[2].chambers.4``,
    a DFM's index its place in the list as written."""
    out = ""
    for key in keys:
        if isinstance(key, ChamberMap):
            out += f"[{form.dfms.index(key)}]"
        else:
            out += f".{key}" if out else str(key)
    return out


def _written_value(keys: tuple, kind: str, form: Form, config: dict) -> Any:
    """What *config* (the form's save) says at *keys*, for comparing with
    what the description stated there."""
    about = config.get(about_mod.ABOUT_KEY)
    about = about if isinstance(about, dict) else {}
    if keys[0] == "about":
        node: Any = about
        for part in keys[1:]:
            if isinstance(node, dict) and part == about_mod.PROTOCOL_KEY \
                    and isinstance(node.get(part), str):
                node = {"name": node[part]}
                continue
            node = node.get(part) if isinstance(node, dict) else None
        if len(keys) == 5 and keys[1] == about_mod.FACTORS_KEY:
            node = about_mod.level_meaning(node) if node is not None else ""
        return node
    if keys[0] == "global":
        design = form.design_section()
        if keys[1] == "experiment_type":
            return form.current_type().name
        if keys[1] == "chamber_layout":
            return form.chamber_layout()
        value = design.get(keys[1])
        if keys[1] == "well_names" and len(keys) > 2:
            return (value or {}).get(keys[2])
        return value
    index = form.dfms.index(keys[1])
    node = config["dfms"][index] if index < len(config.get("dfms") or []) else {}
    rest = keys[2:]
    if rest[0] == "chambers":
        return (node.get("chambers") or {}).get(rest[1], "")
    if rest == ("params", "pi_direction"):
        return (node.get("params") or {}).get("pi_direction")
    return node.get(rest[0])


def _said_differently(typing: _Typing, form: Form, config: dict) -> list[dict]:
    """A warning for each value the description stated that is written
    otherwise, as the Experiment Editor writes it."""
    out = []
    for keys, stated, kind in typing.stated:
        where = _where(keys, form)
        written = _written_value(keys, kind, form, config)
        if _canonical(kind, stated) == _canonical(kind, written):
            continue
        if written in (None, "", [], {}):
            message = (f"{where}: {stated!r} is not written: the Experiment Editor has no "
                       "place for it here.")
        else:
            message = (f"{where}: {stated!r} is written {written!r}, as the Experiment "
                       "Editor writes it.")
        out.append(_problem("warning", where, message))
    return out


# ---------------------------------------------------------------------------
# What a save writes besides the config
# ---------------------------------------------------------------------------


def _type_copy(form: Form) -> tuple[str, Path | None, str | None]:
    """What *File → Save* does with ``experiment_type.yaml``: ``("write",
    path, text)``, ``("remove", path, None)`` or ``("", None, None)``
    (``ExperimentEditor._write_type_copy``)."""
    from .experiment_types import library
    from .experiment_types.definition import dump_definition

    directory = form.where()
    if directory is None or form.design or library.copy_dir(directory) != directory:
        return "", None, None
    path = library.copy_path(directory)
    item = form.current_type()
    if item.is_shipped:
        return ("remove", path, None) if path.is_file() else ("", None, None)
    text = yaml.safe_dump(dump_definition(item.definition), sort_keys=False,
                          allow_unicode=True, default_flow_style=False)
    try:
        if path.is_file() and path.read_bytes() == as_written(text):
            return "", None, None
    except OSError:
        pass
    return "write", path, text


def basis_of(form: Form, extra: list[Path] = ()) -> str:
    """A fingerprint of every file the answer was worked out from: the
    config, the type copy, the lab library's definition of the type, the
    Project and Member files, the other recording's config with its own, and
    the DFMs found in the data."""
    from .experiment_types import library

    folder = form.where()
    paths = [form.path]
    if folder is not None:
        paths += [library.copy_path(folder), folder / "project.yaml",
                  folder.parent / "project.yaml", folder / "flic_member.yaml"]
    definition = form.current_type().definition
    if definition is not None and definition.source is not None:
        paths.append(Path(definition.source))
    paths += list(extra)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.fsencode(_abs(path)) + b"\0")
        try:
            digest.update(b"1" + hashlib.sha256(Path(path).read_bytes()).digest())
        except FileNotFoundError:
            digest.update(b"0")
        except OSError as err:
            digest.update(b"2" + str(err.errno).encode())
    digest.update(repr(form.found_dfms()).encode())
    return f"{BASIS_VERSION}:{digest.hexdigest()[:32]}"


def _one_form(value: Any) -> Any:
    """*value* in one form whatever its order or notation: YAML and JSON of
    the same values give the same."""
    if isinstance(value, Mapping):
        return ("{}", sorted((repr(k), _one_form(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return [_one_form(v) for v in value]
    return repr(value)


def stated_digest(description: Mapping, person: str | None, start_from: Any,
                  writes: tuple = ()) -> str:
    """What the command states, and what the dry run would write with it, for
    the basis: a commit given another description, ``--person`` or
    ``--start-from`` than its dry run's is not that dry run, even where it
    would write the same.  Joined to the files' basis with ``+``, as
    ``project init`` and ``create`` join theirs."""
    digest = hashlib.sha256()
    given = _real(Path(start_from).expanduser()) if start_from is not None else ""
    for part in (repr(_one_form(description)), repr(person or ""), given, *writes):
        data = part if isinstance(part, bytes) else str(part if part is not None else "")
        digest.update(hashlib.sha256(
            data if isinstance(data, bytes) else data.encode("utf-8")).digest())
    return "+" + digest.hexdigest()[:32]


def _cannot_write(config: Path, copy_action: str, copy_path: Path | None) -> str | None:
    folder = Path(os.path.realpath(config)).parent       # through a link, as it is written
    if not os.access(folder, os.W_OK):
        return (f"pyFLIC cannot change {folder}, so it cannot write {config.name} there.")
    if config.exists() and not os.access(config, os.W_OK):
        return f"{config} is read-only, so pyFLIC cannot write it."
    if copy_action == "write" and copy_path is not None and copy_path.exists() \
            and not os.access(copy_path, os.W_OK):
        return f"{copy_path} is read-only, so pyFLIC cannot write the type's copy there."
    if copy_action == "write" and copy_path is not None \
            and not os.access(Path(os.path.realpath(copy_path)).parent, os.W_OK):
        return (f"pyFLIC cannot change {Path(os.path.realpath(copy_path)).parent}, so it "
                "cannot write the type's copy there.")
    return None


def _through_shortcuts(folder: Path, paths: list[Path]) -> list[dict]:
    """An error for each of *paths* that a shortcut (symlink) leads out of
    *folder*, the recording's: like every Job, ``describe set`` writes only
    inside the folder it is given, which is all the Lab Hub checks."""
    out = []
    for path in paths:
        landing, home = _real(path), _real(folder)
        if landing == home or landing.startswith(home.rstrip(os.sep) + os.sep):
            continue
        out.append(_problem(
            "error", path.name,
            f"{path.name} is a shortcut (symlink) to {landing}, outside {home}: pyFLIC "
            f"would write {landing} through it, so it writes nothing.",
            "Put the recording's own file there in place of the shortcut, or describe the "
            "recording the shortcut leads to."))
    return out


def write_atomically(path: Path, text: str) -> None:
    """Write *text* to *path* as the Experiment Editor writes it, but whole or
    not at all: into a new file beside it, then renamed over it.  A link is
    written through, as the Editor's ``write_text`` writes it: the file it
    names changes, and the link stays."""
    path = Path(os.path.realpath(path))
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            shutil.copymode(path, temporary)
        else:
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(temporary, 0o666 & ~mask)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# describe set
# ---------------------------------------------------------------------------


def _empty_answer(dry_run: bool) -> dict:
    return {"ok": False, "dry_run": dry_run, "cannot_write": None, "problems": [],
            "would_write": [], "would_remove": [], "would_move": [],
            "wrote": [], "removed": [], "moved": [], "result": {}}


def _refused_elsewhere(target: Path) -> str:
    """Why *target* is a Member whose config lies in another folder, or ``""``."""
    folder = _folder_of(target)
    if _member_file(folder) is None or not folder.is_dir():
        return ""
    config = _folder_config(folder)
    if Path(os.path.abspath(config)).parent == Path(os.path.abspath(folder)):
        return ""
    return (f"{_abs(folder)} holds a flic_member.yaml that names {_abs(config)}, the config "
            "of a recording in another folder.  The Experiment Editor would save into that "
            "other folder's config, so describe set does not: run it on "
            f"{_abs(config.parent)}, the recording's own folder.")


def read_description(text: str) -> tuple[dict | None, str]:
    """The description in *text* (YAML or JSON), or ``None`` and why not."""
    try:
        value = yaml.safe_load(text) if text.strip() else {}
    except yaml.YAMLError as err:
        return None, f"The description is not YAML or JSON that pyFLIC can read: {err}"
    if value is None:
        value = {}
    if not isinstance(value, dict):
        return None, ("The description is a mapping with about:, global: and dfms:, as in "
                      f"{CONFIG_NAME}.")
    return value, ""


def _config_in(config_path: Path) -> dict:
    """The config at *config_path*, read, or ``{}``."""
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return {}
    return raw if isinstance(raw, dict) else {}


def set_description(target, text: str, *, start_from=None, person: str | None = None,
                    commit: bool = False, if_unchanged: str | None = None) -> dict:
    """``pyflic describe set``: write the description *text* into the
    recording at *target*, as the Experiment Editor's Save would.  A dry run
    unless *commit*.  Returns the Job's answer, without ``app``."""
    answer = _empty_answer(not commit)
    problems = answer["problems"]
    target = Path(target).expanduser()
    elsewhere = _refused_elsewhere(target) if target.exists() else ""
    if elsewhere:
        problems.append(_problem("error", None, elsewhere))
        return answer
    description, why = read_description(text)
    if description is None:
        problems.append(_problem("error", None, why,
                                 "Give the description in flic_config.yaml's own keys."))
        return answer
    try:
        form = _open(target, person)
    except DescribeFailure as err:
        problems.append(_problem("error", None, str(err)))
        return answer
    config_path = form.path
    before_raw = copy.deepcopy(form.raw)
    factors_read = list(form.factors())
    taken: set[int] = set()
    before_bytes = form.read_bytes
    result: dict[str, Any] = {"config": _abs(config_path), "created": before_bytes is None}
    answer["result"] = result

    extra: list[Path] = []
    ## Each file the description is read from, for ``defaults``: Start from
    ## another recording… folds the form's own defaults into what it takes,
    ## so the form can no longer tell them apart.
    files = [before_raw]
    if start_from is not None:
        started = form.start_from(start_from)
        given = Path(start_from).expanduser()
        if given.is_dir():
            extra.append(given / "flic_member.yaml")      # it may name the config
        if started["config"]:
            ## The other config, and the Project and Member files beside it,
            ## which give its design (project.design_for_member).
            other = Path(started["config"])
            extra += [other, other.parent / "flic_member.yaml",
                      other.parent.parent / "project.yaml"]
            result["started_from"] = _abs(started["config"])
            files.append(_config_in(Path(started["config"])))
        if started["refused"]:
            problems.append(_problem("error", None, started["refused"]))
            return answer
        problems += [_problem("warning", "global", message) for message in started["warnings"]]
        taken = set(started["maps"])
        result["replaced"] = started["replaced"]
        result["took"] = started["took"]

    typing = _Typing(form)
    typing.type(description)
    problems += typing.problems
    if typing.losing:
        unsaid = [line for line in typing.losing
                  if int(line.split()[1]) not in typing.mapped]
        if unsaid:
            problems.append(_problem(
                "warning", "dfms", "Six chambers per DFM leaves out these assignments: "
                + "; ".join(unsaid) + "."))
    if typing.added:
        result["added_dfms"] = typing.added
    if any(p["level"] == "error" for p in problems):
        return answer

    config = form.collect()
    new_text = config_text(config)
    new_bytes = as_written(new_text)
    problems += findings(form)
    judged = {p["where"] for p in problems if p["level"] == "error"}
    problems += [p for p in _said_differently(typing, form, config) if p["where"] not in judged]
    problems += [p for p in _chambers_unsaid(form, typing, before_raw, config, factors_read, taken)
                 if p["where"] not in judged]
    again = Form(person=person)
    again.path, again.read_bytes = config_path, new_bytes
    again.load_config(yaml.safe_load(new_text) or {})
    if config_text(again.collect()) != new_text:
        changes = _changed(config, again.collect())
        problems.append(_problem(
            "warning", None,
            "Opened again in the Experiment Editor, this config would not save as written: "
            f"{', '.join(changes)} would change.  The Editor fills an empty Organism with "
            "pyFLIC's default, and an empty Experimenter with the person it is opened for."))

    ## A config saved on Windows before 2026-12-12 has \r\n line ends.
    old_text = before_bytes.decode("utf-8", "replace").replace("\r\n", "\n") \
        if before_bytes is not None else ""
    copy_action, copy_path, copy_text = _type_copy(form)
    writes_config = new_bytes != before_bytes
    result.update({
        "description": description_of(form, config),
        "defaults": defaults_of(form, config, description.get(about_mod.ABOUT_KEY)
                                if isinstance(description.get(about_mod.ABOUT_KEY), dict)
                                else None, files=files, grouped=typing.grouped),
        "changed": _changed(before_raw if before_bytes is not None else {}, config)
        if writes_config else [],
        "diff": "".join(difflib.unified_diff(
            old_text.splitlines(keepends=True), new_text.splitlines(keepends=True),
            fromfile=f"{config_path.name} (now)", tofile=f"{config_path.name} (written)"))
        if writes_config else "",
        "kept": kept_paths(form, config),
    })
    ## Like every Job, it writes only inside the folder it is given: a file
    ## written through a shortcut is named where it really is, and one that
    ## leads out of the recording's folder is refused (_through_shortcuts).
    written = ([config_path] if writes_config else []) + \
        ([copy_path] if copy_action == "write" else [])
    problems += _through_shortcuts(config_path.parent, written)
    ok = not any(p["level"] == "error" for p in problems)
    answer["ok"] = ok
    writes = [_real(path) for path in written]
    removes = [os.path.join(_real(copy_path.parent), copy_path.name)] \
        if copy_action == "remove" else []          # a shortcut removed is the shortcut
    basis = basis_of(form, extra) + stated_digest(
        description, person, start_from,
        (new_bytes, copy_action, _abs(copy_path) if copy_path is not None else "", copy_text))
    try:
        still = config_path.read_bytes() if config_path.exists() else None
    except OSError:
        still = b""
    if still != before_bytes:
        answer["ok"] = False
        problems.append(_problem(
            "error", None, f"{config_path} changed on disk while describe set was reading "
            "it.  Nothing was written.", "Run describe set again."))
        return answer
    cannot = _cannot_write(config_path, copy_action, copy_path) if writes or removes else None

    if not commit:
        answer.update({"would_write": writes, "would_remove": removes,
                       "cannot_write": cannot, "basis": basis})
        return answer
    if not ok:
        return answer
    if if_unchanged is not None and if_unchanged != basis:
        answer["ok"] = False
        problems.append(_problem(
            "error", None, f"{config_path.name} or a file it depends on, or the description, "
            "person or recording to start from given, has changed since the dry run that gave "
            "this basis.  Nothing was written.",
            "Run the dry run again with what this commit gives, read what it would change, "
            "and commit with its basis."))
        return answer
    if cannot:
        answer["ok"] = False
        answer["cannot_write"] = cannot
        problems.append(_problem("error", None, cannot + "  Nothing was written."))
        return answer
    try:
        now = config_path.read_bytes() if config_path.exists() else None
    except OSError:
        now = b""
    if now != before_bytes:
        answer["ok"] = False
        problems.append(_problem(
            "error", None, f"{config_path} changed on disk while describe set was working on "
            "it.  Nothing was written.", "Run describe set again."))
        return answer
    if writes_config:
        write_atomically(config_path, new_text)
        answer["wrote"].append(_real(config_path))
    if copy_action == "write":
        write_atomically(copy_path, copy_text)
        answer["wrote"].append(_real(copy_path))
    elif copy_action == "remove":
        os.unlink(copy_path)
        answer["removed"].append(removes[0])
    return answer
