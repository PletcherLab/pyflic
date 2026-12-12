"""A recording's description without a window: the Experiment Editor's form, as data.

The Experiment Editor (:mod:`pyflic.base.experiment_editor`) edits three
things in ``flic_config.yaml`` -- ``about:``, the design keys of ``global:``
and ``dfms:`` -- and writes everything else back as read.  What it writes is
decided as much by its widgets as by its methods: a chamber's text is
cleaned when a cell is set, a DFM's parameters take the types and ranges of
their boxes, a two-well DFM that states no side is given the experiment's.
This module is that form without Qt, so that a command can describe a
recording exactly as the window would (``pyflic describe show`` and
``describe set``, :mod:`pyflic.base.describe`).

* :class:`Form` is the window's form: :meth:`Form.open` reads a recording as
  *File → Open folder…* does, :meth:`Form.collect` is what *File → Save*
  writes, :meth:`Form.problems` what Save shows first, and
  :meth:`Form.start_from` is *Start from another recording…* (ADR-0027 and
  ADR-0028).
* :class:`ChamberMap` is one DFM's tab (the Config Editor's ``DFMWidget`` in
  its simple form).

Each method is the Editor's method of the same name, in the same order of
steps, and ``tests/test_description_editor.py`` pins the two together: the
same config opened in both gives the same save and the same problems.

The pure helpers the two editors share live here too.  Each keeps its old
name in the module it came from, so nothing that imports it changes.
"""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from labkit import about as about_mod
from .utils import ENVIRONMENTAL_MONITOR_ID, ENVIRONMENTAL_MONITOR_MESSAGE

CONFIG_NAME = "flic_config.yaml"

#: What the Organism box holds when a recording names none: nearly every study in
#: the lab (2026-11-22).  A value, which Save writes, not a hint; a person who
#: empties the box states no organism.
DEFAULT_ORGANISM = "Drosophila melanogaster"

#: A recording's sex is one word: the sex every fly is, or ``mixed`` when it
#: holds more than one (labdata's ``biology.sex``; pySurvAnalysis and pyEggs
#: do the same).  ``mixed`` is added here to the shared module's choices
#: (``about.SEX_CHOICES``), which stays as it is.
MIXED_SEX = "mixed"
SEX_OPTIONS: tuple[str, ...] = (*about_mod.SEX_CHOICES, MIXED_SEX)

#: The ``global:`` keys the Experiment Editor writes; every other one is kept as read.
_DESIGN_KEYS = ("experiment_type", "chamber_layout", "well_names",
                "experimental_design_factors", "control_level")
#: The keys of a ``dfms:`` entry the Experiment Editor has a field for.
_DFM_KEYS = ("id", "chambers", "paired_chambers", "chamber_groups")

#: The About fields of one line or a paragraph, as the replace question names them.
_ABOUT_LABELS = (("title", "Title"), ("purpose", "Purpose"),
                 ("experimenter", "Experimenter"), ("series", "Series"),
                 ("organism", "Organism"), ("age_at_start", "Age at start"),
                 ("notes", "Notes"))

#: Display labels for the two Chamber Layouts.  The layout is the domain term
#: (ADR-0007); ``chamber_size`` is the number it implies, and is derived.
_LAYOUT_LABELS: dict[str, str] = {
    "single_well": "Single-well  (12 chambers)",
    "two_well": "Two-well  (6 chambers)",
}

#: What a Progressive Ratio DFM's Chamber Groups are: pairs (``paired_chambers``),
#: single chambers (``chamber_groups: single``) or Program.txt's (neither key).
PR_GROUPS_PAIRED, PR_GROUPS_SINGLE, PR_GROUPS_PROGRAM = "paired", "single", "program"

#: The ``dfms:`` entry keys a DFM tab writes (or, cleared, leaves out); any
#: other key it loaded is kept as the file says.
_MANAGED_DFM_KEYS = frozenset({"id", "optogenetics", "params", "parameters",
                               "chambers", "Chambers", "paired_chambers",
                               "chamber_groups"})

# ---------------------------------------------------------------------------
# A DFM's detection parameters, as the Config Editor's boxes hold them
# ---------------------------------------------------------------------------

_PARAM_DEFAULTS: dict[int, dict[str, Any]] = {
    1: {  # single_well — mirrors Parameters.single_well()
        "baseline_window_minutes": 3,
        "feeding_threshold": 20,
        "feeding_minimum": 10,
        "tasting_minimum": 5,
        "tasting_maximum": 20,
        "feeding_minevents": 1,
        "tasting_minevents": 1,
        "samples_per_second": 5,
        "feeding_event_link_gap": 5,
        "pi_direction": "left",
        "correct_for_dual_feeding": False,
    },
    2: {  # two_well — mirrors Parameters.two_well()
        "baseline_window_minutes": 3,
        "feeding_threshold": 20,
        "feeding_minimum": 10,
        "tasting_minimum": 5,
        "tasting_maximum": 20,
        "feeding_minevents": 1,
        "tasting_minevents": 1,
        "samples_per_second": 5,
        "feeding_event_link_gap": 5,
        "pi_direction": "left",
        "correct_for_dual_feeding": True,
    },
}

_PARAM_ORDER: list[str] = [
    "baseline_window_minutes",
    "feeding_threshold",
    "feeding_minimum",
    "tasting_minimum",
    "tasting_maximum",
    "feeding_minevents",
    "tasting_minevents",
    "samples_per_second",
    "feeding_event_link_gap",
    "pi_direction",
    "correct_for_dual_feeding",
]

#: The range of each number box (``config_editor._make_param_widget``): a value
#: outside it is held at its end, as the box holds it.
PARAM_RANGES: dict[str, tuple[int, int]] = {
    key: ((1, 1000) if key == "samples_per_second"
          else (1, 60) if key == "baseline_window_minutes"
          else (0, 100000) if key in ("feeding_threshold", "feeding_minimum",
                                      "tasting_minimum", "tasting_maximum")
          else (0, 10000))
    for key in _PARAM_ORDER if key not in ("pi_direction", "correct_for_dual_feeding")
}


class DescriptionError(ValueError):
    """A config the Experiment Editor could not open either.  The message is
    a sentence a person can act on."""


def _form_params(raw: Any) -> dict[str, Any]:
    """A ``params:`` block as the form reads it: each key under the name the
    loader gives it, and the side as the loader reads it.

    The loader takes other spellings (``link_gap``, ``Feeding Threshold``,
    the legacy ``pi_multiplier``) and a side in any case (``Right``); the
    form knows only its own, and showed the default for anything else, which
    a save then wrote over the file's value: ``pi_direction: Right`` came
    back ``left``.  The loader's own spelling wins over another for one key.
    A value the loader would refuse is passed on as written.
    """
    from .yaml_config import _PARAM_ALIASES, _norm_key

    out: dict[str, Any] = {}
    if not isinstance(raw, Mapping):
        return out
    for key, value in raw.items():
        spelt = _norm_key(key)
        name = _PARAM_ALIASES.get(spelt, spelt)
        if name in out and spelt != name:
            continue                      # the loader's own spelling is already here
        out[name] = value
    side = out.get("pi_direction")
    if isinstance(side, (int, float)) and not isinstance(side, bool):
        out["pi_direction"] = "left" if int(side) == 1 else "right"
    elif isinstance(side, str) and side.strip().lower() in ("left", "right"):
        out["pi_direction"] = side.strip().lower()
    return out


def _same_path(a, b) -> bool:
    """Whether two paths name one file or folder, on a share that ignores
    case as on one that does not."""
    return os.path.normcase(os.path.abspath(str(a))) == \
        os.path.normcase(os.path.abspath(str(b)))


def _sanitize_treatment(text: str) -> str:
    """Spaces → underscores; strip everything that isn't alphanumeric or underscore."""
    return re.sub(r"[^A-Za-z0-9_]", "", text.replace(" ", "_"))


def _layout_chamber_size(layout: str) -> int:
    """The ``chamber_size`` a Chamber Layout implies, from the one table."""
    from .experiment_types import LAYOUT_CHAMBER_SIZE

    return LAYOUT_CHAMBER_SIZE.get(layout, 2)


def _normalise_layout(raw: Any) -> str | None:
    key = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    return key if key in _LAYOUT_LABELS else None


def _opto_index(value: Any, *, inherit: bool = False) -> int:
    """The combo index for an ``optogenetics:`` value; with *inherit* the first
    entry is "inherit" and an unset value selects it."""
    from .opto_program import SETTING_AUTO, SETTING_YES, normalize_setting

    offset = 1 if inherit else 0
    if value is None:
        return 0
    try:
        setting = normalize_setting(value)
    except ValueError:
        return 0
    if setting == SETTING_AUTO:
        return offset
    return offset + (1 if setting == SETTING_YES else 2)


#: A DFM's own optogenetics, by its place in the DFM tab's list: inherit, auto,
#: yes, no -- what each writes.
_OPTO_BY_INDEX: tuple[Any, ...] = (None, "auto", True, False)

# ---------------------------------------------------------------------------
# Reading a config (the Experiment Editor's helpers)
# ---------------------------------------------------------------------------


def _parse_config(data: bytes) -> dict | None:
    """*data* as a config, or ``None`` when it does not read as one."""
    try:
        raw = yaml.safe_load(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError):
        return None
    if raw is None:
        return {}
    return raw if isinstance(raw, dict) else None


def _dfms_over(dfms: list[dict], on_disk: dict) -> list[dict]:
    """*dfms*, as the tabs give them, with every key this editor has no field
    for (a DFM's overrides, its optogenetics, a note) taken from *on_disk*'s
    entry for that DFM, when it has one."""
    theirs = {node["id"]: node for node in dfm_nodes(on_disk)}
    out: list[dict] = []
    for node in dfms:
        other = theirs.get(node.get("id"))
        if other is None:
            out.append(node)
            continue
        kept = {k: v for k, v in other.items() if k not in (*_DFM_KEYS, "Chambers")}
        out.append({"id": node["id"], **kept,
                    **{k: v for k, v in node.items() if k in _DFM_KEYS[1:]}})
    return out


def dfm_nodes(config: Any) -> list[dict]:
    """The ``dfms:`` entries of *config*, one mapping per DFM, each with its
    ``id``.  The section is a list of entries or a mapping keyed by DFM id, as
    the loader reads it; an entry with no integer id is left out."""
    section = config.get("dfms", config.get("DFMs")) if isinstance(config, dict) else None
    if isinstance(section, dict):
        ## Keyed by id: the key is the id unless the entry states its own.
        entries = [{"id": key, **(node if isinstance(node, dict) else {})}
                   for key, node in section.items()]
    else:
        entries = [node for node in (section or []) if isinstance(node, dict)]
    out: list[dict] = []
    for node in entries:
        try:
            dfm_id = int(node.get("id", node.get("ID")))
        except (TypeError, ValueError):
            continue
        out.append({**{k: v for k, v in node.items() if k != "ID"}, "id": dfm_id})
    return out


def _states(value: Any) -> bool:
    """Whether *value* says anything: not nothing, a blank or an empty
    list or mapping."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _stated_side(section: Any) -> str | None:
    """The ``pi_direction`` that *section*, a DFM's entry or a ``global:``,
    states in its ``params:`` (legacy ``pi_multiplier`` included), or
    ``None``."""
    from .yaml_config import _normalize_param_overrides

    params = section.get("params", section.get("parameters")) \
        if isinstance(section, dict) else None
    if not isinstance(params, dict):
        return None
    try:
        return _normalize_param_overrides(params).get("pi_direction")
    except (TypeError, ValueError):
        return None                            # not a side the loader takes


def _folder_config(folder: Path) -> Path:
    """The config a folder's experiment reads: its own ``flic_config.yaml``,
    or, for a Project Member holding ``flic_member.yaml``, the recording's own
    config that it names (ADR-0031), so that Save writes the one config the
    recording has and never a second one beside the Member file.

    A ``flic_member.yaml`` that names no config it can read gives the folder's
    own ``flic_config.yaml``: never the Member file itself, which the lab's
    catalogue wrote and which a Save would replace with a whole config
    (:func:`_member_problem` says what is wrong with it)."""
    from .layout import config_location

    found = config_location(folder)
    if found.problem:
        return Path(folder) / CONFIG_NAME
    return Path(found.path)


def _member_problem(folder: Path) -> str:
    """Why the Member *folder*'s ``flic_member.yaml`` names no config this
    editor can open (ADR-0031), or ``""``: always ``""`` for a folder without
    one."""
    from .layout import config_location

    return config_location(folder).problem


def _states_design(design: dict) -> bool:
    """Whether *design* (a ``global:``) states any key of the design, so
    that taking it describes something rather than resetting the form."""
    if any(_states(design.get(key)) for key in _DESIGN_KEYS):
        return True
    params = design.get("params", design.get("parameters"))
    return isinstance(params, dict) and params.get("chamber_size") is not None


def _table_levels(levels: Any) -> list[str]:
    """A factor's levels as the factor table shows them once loaded
    (``FactorTable.load``, then ``factors``): a list's items, or a text split
    at its commas, each stripped, blanks left out.  So ``"Ctrl, Exp"`` is two
    levels, as ``[Ctrl, Exp]`` is."""
    values = [str(v) for v in levels] if isinstance(levels, list) else \
        [part.strip() for part in str(levels or "").split(",") if part.strip()]
    return [v.strip() for v in ", ".join(values).split(",") if v.strip()]


def _declared(design: dict | None) -> dict[str, list[str]]:
    """The factors *design* declares, as the factor table gives them."""
    factors = (design or {}).get("experimental_design_factors")
    if not isinstance(factors, dict):
        return {}
    return {str(name).strip(): _table_levels(levels)
            for name, levels in factors.items() if str(name).strip()}


def _about_taken(mine: dict, earlier: dict, factors: dict | None) -> dict:
    """The About *mine* with every field *earlier* states: its shared About
    (``about.start_from``, limited to *factors* when given), and its title,
    purpose, notes and any key pyflic does not know.  Never its ``run:``:
    *mine*'s is kept exactly as read."""
    merged = about_mod.start_from(mine, earlier, factors)
    rest = {key: copy.deepcopy(value) for key, value in earlier.items()
            if key not in about_mod.SHARED_KEYS and key != about_mod.RUN_KEY
            and _states(value)}
    merged = about_mod.clean_about({**merged, **rest})
    if about_mod.RUN_KEY in mine:
        ## The catalogue's, as read: cleaning the section must not reword it.
        merged = {about_mod.RUN_KEY: mine[about_mod.RUN_KEY],
                  **{k: v for k, v in merged.items() if k != about_mod.RUN_KEY}}
    return merged


def _short(text: str, limit: int = 60) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def _protocol_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, dict):
        return ""
    return ", ".join(about_mod._text(value.get(field)) for field in about_mod.PROTOCOL_FIELDS
                     if about_mod._text(value.get(field)))


def _factors_text(factors: dict[str, list[str]]) -> str:
    return "; ".join(f"{name} ({', '.join(levels)})" for name, levels in factors.items())


def dfms_without_data(ids: list[int], found: list[int]) -> list[tuple[int, str, str]]:
    """Each DFM listed in *ids* that the recording's data does not hold, as
    ``(index, message, fix)``, *index* its place in *ids*.  QC and the
    analysis skip such a DFM, and the loader warns of it then.  *found* is
    the DFMs the data holds; while it is empty, no DFM files found yet,
    nothing is said, as the line above the Experiment Editor's DFM list says
    only that.  DFM 99 is never said here: its files are the Environmental
    Monitor's, which no DFM search finds, and :func:`dfm_id_problems` says
    what is wrong with it.  These are the words of the Editor's Save and of
    ``describe show`` and ``describe set``."""
    if not found:
        return []
    holds = ", ".join(map(str, found))
    return [(index,
             f"DFM {dfm_id} is described, but the data holds no DFM {dfm_id} "
             f"(it holds DFM {holds}): QC and the analysis skip it.",
             f"Put DFM {dfm_id}'s files in the data or, if it was not run, remove it "
             "in the Experiment Editor.")
            for index, dfm_id in enumerate(ids)
            if dfm_id not in found and dfm_id != ENVIRONMENTAL_MONITOR_ID]


#: What is wrong with a DFM numbered 99, in the Editor's Save and ``describe``.
ENVIRONMENTAL_MONITOR_PROBLEM = (f"{ENVIRONMENTAL_MONITOR_MESSAGE}: the analysis refuses a "
                                 "config that describes it")
ENVIRONMENTAL_MONITOR_FIX = ("Remove DFM 99 in the Experiment Editor: its files are the "
                             "Environmental Monitor's records, which pyFLIC never reads as a "
                             "DFM's.")


def dfm_id_problems(tabs: list[tuple[int, int]]) -> list[tuple[int, str, str]]:
    """Each DFM tab whose number cannot be saved as the analysis would read
    it, as ``(index, message, fix)``, *index* its place in *tabs*.

    *tabs* gives each tab's ``(number, number given)``: the number its box
    holds, 1 to 99, and the one its file or data gave it.  A number the box
    could not hold was changed to its nearest, which Save would write: that
    is said, never done quietly.  DFM 99 is the Environmental Monitor, which
    the loader refuses.  These are the words of the Editor's Save and of
    ``describe show`` and ``describe set``."""
    out: list[tuple[int, str, str]] = []
    for index, (dfm_id, given) in enumerate(tabs):
        if given != dfm_id:
            out.append((index,
                        f"DFM {given} cannot be kept: the Experiment Editor numbers DFMs "
                        f"1 to 98, so Save would write it as DFM {dfm_id}",
                        f"Describe DFM {given} in {CONFIG_NAME} by hand: pyFLIC's editors "
                        "number DFMs 1 to 98."))
        elif dfm_id == ENVIRONMENTAL_MONITOR_ID:
            out.append((index, ENVIRONMENTAL_MONITOR_PROBLEM, ENVIRONMENTAL_MONITOR_FIX))
    return out


def program_group_problems(item, entries: list[dict], program, global_section: Any
                           ) -> list[tuple[int, str, str]]:
    """Each Progressive Ratio DFM in *entries* (the ``dfms:`` a save writes)
    whose Chamber Groups are left to Program.txt that gives none, as
    ``(index, message, fix)``: the loader refuses such a DFM (*'paired_chambers'
    is required*), so Save and ``describe`` say so first.

    *item* is the Experiment Type; *program* is called for the recording's
    Program.txt, read, or ``None``.  As the loader, it is not read when
    every DFM is ``optogenetics: no`` (*global_section*'s, unless a DFM says
    otherwise).  These are the words of the Editor's Save and of
    ``describe show`` and ``describe set``."""
    if not item.has_module("ratio"):
        return []
    from .experiment_types import progressive_ratio as pr
    from .opto_program import SETTING_KEY, SETTING_NO
    from .yaml_config import _safe_setting

    left = [(index, entry) for index, entry in enumerate(entries)
            if entry.get(pr.PAIRED_KEY) is None and entry.get(pr.GROUPS_KEY) is None]
    if not left:
        return []
    g = global_section if isinstance(global_section, dict) else {}
    read = _safe_setting(g.get(SETTING_KEY)) != SETTING_NO or any(
        _safe_setting(entry.get(SETTING_KEY)) != SETTING_NO for entry in entries
        if entry.get(SETTING_KEY) is not None)
    found = program() if read else None
    out: list[tuple[int, str, str]] = []
    for index, entry in left:
        dfm_id = entry["id"]
        section = found.section(dfm_id) if found is not None else None
        side = _stated_side(entry) or _stated_side(g) or "left"
        result = pr.resolve_chamber_groups(entry, section, pi_direction=side, dfm_id=dfm_id)
        if result.groups is not None:
            continue
        if found is None:
            why = "the recording has no Program.txt that pyFLIC reads"
        elif section is None:
            why = f"its Program.txt has no section for DFM {dfm_id}"
        else:
            why = "its Program.txt makes none"
        out.append((index,
                    f"DFM {dfm_id}: its chamber groups are left to Program.txt, and {why}; "
                    "the analysis refuses a Progressive Ratio DFM without chamber groups",
                    "Choose Pairs, with the paired chamber of each group, or Single "
                    "chambers, under Groups in the DFM's tab (in a description, "
                    "paired_chambers or chamber_groups: single), or put the recording's "
                    "Program.txt in its data."))
    return out


def _levels_for(rows: dict[int, list[str]], before: list[str],
                after: list[str]) -> dict[int, str]:
    """Each chamber's levels, *rows* (``{chamber: [its level for each factor
    of before]}``, blanks kept), as ``chambers:`` text for the factors
    *after*, each level matched to its factor by name.

    *Start from another recording…* uses it for a DFM the other recording
    does not map, whose chambers must outlast taking that recording's design
    (the same factors, perhaps in another order).  A row that does not match
    *before* one for one is kept as it is."""
    out: dict[int, str] = {}
    for chamber, parts in rows.items():
        if before != after and len(parts) == len(before):
            by_factor = dict(zip(before, parts))
            parts = [by_factor.get(factor, "") for factor in after]
        out[chamber] = ", ".join(parts)
    return out


def _without_side(entry: dict) -> dict:
    """A DFM's entry with no ``params.pi_direction``: what a tab keeps once
    its layout has one well, whose chambers have no side (``_fit_side``)."""
    params = entry.get("params")
    if not isinstance(params, dict) or "pi_direction" not in params:
        return entry
    params = {k: v for k, v in params.items() if k != "pi_direction"}
    return {**{k: v for k, v in entry.items() if k != "params"},
            **({"params": params} if params else {})}


def _chamber_text(chambers: Any) -> dict[int, str]:
    """A ``chambers:`` value as ``{chamber: "level, level"}``, for comparing
    two maps however each was written."""
    if isinstance(chambers, list):
        chambers = {item.get("index"): item.get("treatment", item.get("levels", ""))
                    for item in chambers if isinstance(item, dict)}
    if not isinstance(chambers, dict):
        return {}
    out: dict[int, str] = {}
    for key, value in chambers.items():
        try:
            chamber = int(key)
        except (TypeError, ValueError):
            continue
        parts = value if isinstance(value, (list, tuple)) else str(value).split(",")
        text = ", ".join(str(part).strip() for part in parts if str(part).strip())
        if text:
            out[chamber] = text
    return out


def read_genotype(about: Mapping[str, Any]) -> str:
    """``about.genotype`` as the form holds it: one value, ``mixed`` in lower
    case, ``""`` for none or for a value that is not one (kept as read, see
    :func:`odd_genotype`).  The Lab Hub's docs/GENOTYPE_PLAN.md."""
    value = about_mod.genotype_value(about.get(about_mod.GENOTYPE_KEY))
    return about_mod.MIXED_GENOTYPE if about_mod.is_mixed_genotype(value) else value


def odd_genotype(about: Mapping[str, Any]) -> bool:
    """The file's ``genotype:`` is not one value (a list, a mapping): written
    back as read while the form's genotype is blank."""
    raw = about.get(about_mod.GENOTYPE_KEY)
    return isinstance(raw, (Mapping, list, tuple, set)) and bool(raw)


def has_genotype_factor(factors: Mapping[str, Any], kinds: Mapping[str, str]) -> bool:
    """The design has a Genotype factor of two or more levels (a factor of kind
    genotype, or one named Genotype with no kind): more than one genotype."""
    about = {about_mod.FACTORS_KEY: {name: {"kind": kind} for name, kind in kinds.items()
                                     if kind}}
    found = about_mod.genotype_factors(about, factors)
    return any(len(levels) > 1 for levels in found.values())


def read_sex(words: list[str]) -> tuple[str, list[str]]:
    """``(choice, other words)`` from a file's sex words: one known sex is that
    sex; ``mixed`` among them, or more than one sex, is ``mixed``. Words that
    are not sexes are returned to be kept."""
    known = [w.lower() for w in words if w.lower() in SEX_OPTIONS]
    others = [w for w in words if w.lower() not in SEX_OPTIONS]
    if MIXED_SEX in known or len(set(known)) > 1:
        return MIXED_SEX, others
    return (known[0] if known else ""), others


def config_text(config: dict) -> str:
    """*config* as the Experiment Editor writes it."""
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# One DFM's tab
# ---------------------------------------------------------------------------


def _id_box(value: Any) -> int:
    """A DFM's id as its tab's box holds it: 1 to 99."""
    return min(max(int(value), 1), 99)


def _by_name(row: list[str], before: list[str], after: list[str]) -> list[str]:
    """One chamber's cells, one per factor of *before* (with none, one cell:
    the treatment), under the factors *after*: each level under the factor
    of its name.  A factor of *after* that *before* does not name takes the
    level in its column when the factor that was there is gone, as a factor
    renamed would; else none."""
    out: list[str] = []
    for column, name in enumerate(after or [None]):
        if name in before:
            at = before.index(name)
            out.append(row[at].strip() if at < len(row) else "")
        elif column < len(row) and (column >= len(before) or before[column] not in after):
            out.append(row[column].strip())
        else:
            out.append("")
    return out


class ChamberMap:
    """One DFM as the Experiment Editor's tab holds it (the Config Editor's
    ``DFMWidget`` with ``simple=True``): its chambers' levels, its Chamber
    Groups for Progressive Ratio, its PI Direction, and the rest of its entry
    as read.  Each method is the widget's method of the same name."""

    def __init__(self, dfm_id: int, chamber_size: int = 2) -> None:
        from .experiment_types.progressive_ratio import CHAMBER_GROUPS

        self.id = _id_box(dfm_id)
        #: The number the tab was made for, which its box may not hold
        #: (:func:`dfm_id_problems`).
        self._given_id = int(dfm_id)
        self._chamber_size = chamber_size
        self._factor_levels: dict[str, list[str]] = {}
        self._unmanaged: dict[str, Any] = {}
        self._opto: Any = None
        ## The override form: each parameter's box value, and whether it is ticked.
        defaults = _PARAM_DEFAULTS.get(chamber_size, _PARAM_DEFAULTS[2])
        self._values: dict[str, Any] = {key: defaults[key] for key in _PARAM_ORDER}
        self._checked: dict[str, bool] = {key: False for key in _PARAM_ORDER}
        self._pr_enabled = False
        self._groups_mode = PR_GROUPS_PAIRED
        self._paired = [a for _g, (a, _b) in sorted(CHAMBER_GROUPS.items())]
        n_rows = 12 if chamber_size == 1 else 6
        self._cells: list[list[str]] = [[""] for _ in range(n_rows)]
        self._side_default = "left"
        self._side_stated = False
        self._sync_side_combo()

    # ---- the override form ---------------------------------------------

    def _set_value(self, key: str, value: Any) -> None:
        """``_set_param_value``: what the key's box does with *value*."""
        if key == "pi_direction":
            if str(value) in ("left", "right"):
                self._values[key] = str(value)
        elif key == "correct_for_dual_feeding":
            self._values[key] = bool(value)
        else:
            try:
                number = int(round(float(value)))
            except (TypeError, ValueError, OverflowError):
                raise DescriptionError(
                    f"DFM {self.id}'s params.{key} is {value!r}, which is not a number. "
                    "The Experiment Editor cannot open this config either: correct it "
                    "in the Config Editor.") from None
            low, high = PARAM_RANGES[key]
            self._values[key] = min(max(number, low), high)

    def _set_override(self, key: str, value: Any) -> None:
        if value is not None:
            self._set_value(key, value)
        self._checked[key] = value is not None

    def _load_values(self, values: dict[str, Any], chamber_size: int) -> None:
        defaults = _PARAM_DEFAULTS.get(chamber_size, _PARAM_DEFAULTS[2])
        for key in _PARAM_ORDER:
            if key in values:
                self._set_value(key, values[key])
                self._checked[key] = True
            else:
                self._set_value(key, defaults[key])
                self._checked[key] = False

    def _get_values(self) -> dict[str, Any]:
        return {key: self._values[key] for key in _PARAM_ORDER if self._checked[key]}

    # ---- the side --------------------------------------------------------

    def pi_direction(self) -> str | None:
        return self._get_values().get("pi_direction")

    def side_stated(self) -> bool:
        return self._side_stated

    def set_pi_direction(self, side: str) -> None:
        self._set_override("pi_direction", side)
        self._side_stated = True
        self._sync_side_combo()

    def set_side_default(self, side: str) -> None:
        self._side_default = side
        if not self._side_stated:
            self._set_override("pi_direction", None)
        self._sync_side_combo()

    def _sync_side_combo(self) -> None:
        side = self.pi_direction()
        if side is None and self._chamber_size == 2:
            self._set_override("pi_direction", self._side_default)

    def _fit_side(self, was: int) -> None:
        if was == 2 and self._chamber_size != 2:
            self._set_override("pi_direction", None)
            self._side_stated = False
        self._sync_side_combo()

    # ---- Progressive Ratio -----------------------------------------------

    def set_progressive_ratio(self, enabled: bool) -> None:
        self._pr_enabled = bool(enabled)

    def _set_paired_chambers(self, chambers) -> None:
        from .experiment_types.progressive_ratio import CHAMBER_GROUPS

        self._groups_mode = PR_GROUPS_PAIRED
        wanted = {int(c) for c in (chambers or [])}
        for index, (_g, pair) in enumerate(sorted(CHAMBER_GROUPS.items())):
            for chamber in pair:
                if chamber in wanted:
                    self._paired[index] = chamber
                    break

    # ---- the chambers ----------------------------------------------------

    @property
    def rows(self) -> int:
        """How many chambers the DFM has: 12 on a single-well layout, else 6."""
        return len(self._cells)

    def set_chamber(self, chamber: int, text: str) -> None:
        """Type *text* into *chamber*'s row, as a person types it: one cell
        per factor, the levels in the factors' order, comma-separated."""
        row = chamber - 1
        n_cols = len(self._cells[row])
        if n_cols == 1:
            self._set_cell(row, 1, text)
            return
        parts = [part.strip() for part in text.split(",")]
        for c in range(1, n_cols + 1):
            self._set_cell(row, c, parts[c - 1] if c - 1 < len(parts) else "")

    def set_groups(self, mode: str, paired: list[int] | None = None) -> None:
        """Choose the Chamber Groups: pairs (with *paired*, one chamber of each
        group), single chambers or Program.txt's."""
        if mode == PR_GROUPS_PAIRED:
            self._set_paired_chambers(paired or [])
        else:
            self._groups_mode = mode

    def levels_for_column(self, column: int) -> list[str]:
        names = list(self._factor_levels.keys())
        if not names or column < 1 or column - 1 >= len(names):
            return []
        return list(self._factor_levels.get(names[column - 1]) or [])

    def _set_cell(self, row: int, column: int, text: str) -> None:
        """A cell set as ``load_dict`` sets one: the table cleans a text that is
        not a declared level (``_on_chamber_cell_changed``)."""
        if text not in self.levels_for_column(column):
            text = _sanitize_treatment(text)
        self._cells[row][column - 1] = text

    def _row_levels(self, row: int) -> list[str]:
        return [text.strip() for text in self._cells[row]]

    def chamber_problems(self) -> list[str]:
        return [message for _chamber, message in self.chamber_findings()]

    def chamber_findings(self) -> list[tuple[int | None, str]]:
        """:meth:`chamber_problems`, each with the chamber it is about (the
        first of a chamber group)."""
        from .experiment_types.progressive_ratio import CHAMBER_GROUPS

        dfm_id = self.id
        out: list[tuple[int | None, str]] = []
        if (self._pr_enabled and len(self._cells) >= 6
                and self._groups_mode == PR_GROUPS_PAIRED):
            for g, (a, b) in CHAMBER_GROUPS.items():
                ta = ", ".join(p for p in self._row_levels(a - 1) if p)
                tb = ", ".join(p for p in self._row_levels(b - 1) if p)
                if ta and tb and ta != tb:
                    out.append((a, f"DFM {dfm_id} chambers {a} and {b} form one "
                                   f"chamber group and must share a treatment "
                                   f"('{ta}' vs '{tb}')"))
        names = list(self._factor_levels.keys())
        if not names:
            return out
        for i in range(len(self._cells)):
            parts = self._row_levels(i)
            if any(parts) and not all(parts):
                missing = [names[c] for c in range(len(parts))
                           if c < len(names) and not parts[c]]
                out.append((i + 1, f"DFM {dfm_id} chamber {i + 1}: no level for "
                                   f"{', '.join(missing)}"))
            for c, text in enumerate(parts):
                if not text or c >= len(names):
                    continue
                allowed = self._factor_levels.get(names[c]) or []
                if allowed and text not in allowed:
                    out.append((i + 1, f"DFM {dfm_id} chamber {i + 1}: '{text}' is not "
                                       f"a level of '{names[c]}'"))
        return out

    def assignments_beyond(self, n_keep: int) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for i in range(n_keep, len(self._cells)):
            parts = self._row_levels(i)
            if any(parts):
                out.append((i + 1, ", ".join(p for p in parts if p)))
        return out

    def update_chamber_size(self, chamber_size: int) -> None:
        was = self._chamber_size
        self._chamber_size = chamber_size
        n_new = 12 if chamber_size == 1 else 6
        n_cols = len(self._cells[0]) if self._cells else 1
        old = self._cells
        self._cells = [list(old[i]) if i < len(old) else [""] * n_cols
                       for i in range(n_new)]
        self._fit_side(was)

    def update_factors(self, factor_levels: dict[str, list[str]], *,
                       by_name: bool = False) -> None:
        """``DFMWidget.update_factors``: one cell per factor.  *by_name*
        keeps each chamber's levels under the factor of their name
        (:func:`_by_name`), else by column."""
        before = list(self._factor_levels)
        self._factor_levels = factor_levels
        n_cols = max(1, len(factor_levels))
        rows = [_by_name(row, before, list(factor_levels)) for row in self._cells] \
            if by_name else self._cells
        self._cells = [[(row[c].strip() if c < len(row) else "") for c in range(n_cols)]
                       for row in rows]

    # ---- the entry -------------------------------------------------------

    def get_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"id": self.id}
        if self._opto is not None:
            result["optogenetics"] = self._opto
        overrides = self._get_values()
        if overrides:
            result["params"] = overrides
        chambers: dict[int, str] = {}
        for i, row in enumerate(self._cells):
            if len(row) == 1:
                val = row[0].strip()
            else:
                parts = self._row_levels(i)
                if not any(parts):
                    val = ""
                elif not all(parts):
                    continue
                else:
                    val = ", ".join(parts)
            if val:
                chambers[i + 1] = val
        if self._pr_enabled and self._groups_mode == PR_GROUPS_PAIRED:
            result["paired_chambers"] = list(self._paired)
        elif self._pr_enabled and self._groups_mode == PR_GROUPS_SINGLE:
            result["chamber_groups"] = PR_GROUPS_SINGLE
        if chambers:
            result["chambers"] = chambers
        for key, value in self._unmanaged.items():
            result.setdefault(key, value)
        return result

    def load_dict(self, data: dict[str, Any], chamber_size: int) -> None:
        self._unmanaged = {k: v for k, v in data.items() if k not in _MANAGED_DFM_KEYS}
        try:
            self.id = _id_box(data.get("id", self.id))
        except (TypeError, ValueError):
            raise DescriptionError(
                f"A DFM's id is {data.get('id')!r}, which is not a number.") from None
        self._opto = _OPTO_BY_INDEX[_opto_index(data.get("optogenetics"), inherit=True)]
        try:
            if data.get("paired_chambers") is not None:
                self._set_paired_chambers(data.get("paired_chambers"))
            elif str(data.get("chamber_groups") or "").strip().lower() == PR_GROUPS_SINGLE:
                self._groups_mode = PR_GROUPS_SINGLE
            else:
                self._groups_mode = PR_GROUPS_PROGRAM
        except (TypeError, ValueError):
            raise DescriptionError(
                f"DFM {self.id}'s paired_chambers is {data.get('paired_chambers')!r}, "
                "which is not a list of chambers. The Experiment Editor cannot open this "
                "config either: correct it by hand or in the Config Editor.") from None
        params_raw = _form_params(data.get("params", data.get("parameters", {})))
        self._load_values(params_raw, chamber_size)
        self._side_stated = self.pi_direction() is not None
        self._sync_side_combo()

        chambers_raw = data.get("chambers", data.get("Chambers", {})) or {}
        try:
            if isinstance(chambers_raw, dict):
                assignments = {int(k): str(v) for k, v in chambers_raw.items()}
            elif isinstance(chambers_raw, list):
                assignments = {int(it["index"]): str(it.get("treatment", it.get("levels", "")))
                               for it in chambers_raw}
            else:
                assignments = {}
        except (TypeError, ValueError, KeyError):
            raise DescriptionError(
                f"DFM {self.id}'s chambers cannot be read as chamber numbers and levels. "
                "The Experiment Editor cannot open this config either: correct it by "
                "hand or in the Config Editor.") from None
        n_cols = len(self._cells[0]) + 1 if self._cells else 2
        for i in range(len(self._cells)):
            val = assignments.get(i + 1, "")
            if n_cols == 2:
                self._set_cell(i, 1, val)
            else:
                parts = [p.strip() for p in val.split(",")]
                for c in range(1, n_cols):
                    self._set_cell(i, c, parts[c - 1] if c - 1 < len(parts) else "")


# ---------------------------------------------------------------------------
# The form
# ---------------------------------------------------------------------------


class Form:
    """The Experiment Editor's form for one recording, with no window.

    Open it with :meth:`open` (a folder or a config, as *File → Open
    folder…* does) or :meth:`load_config`; :meth:`collect` is what *File →
    Save* writes and :meth:`problems` what Save shows first.  *person* is the
    handle the window would have been opened for.
    """

    def __init__(self, person: str | None = None) -> None:
        self.person: str | None = person
        self.path: Path | None = None
        self.raw: dict[str, Any] = {}
        self.read_bytes: bytes | None = None
        self.design: dict | None = None
        self.design_source: str | None = None
        self.dfms: list[ChamberMap] = []
        self._last_layout = "two_well"
        self._last_type: str | None = None
        self._other_sex: list[str] = []
        self._declared_at_load: dict[str, set[str]] = {}
        ## The About tab.
        self.title = ""
        self.purpose = ""
        self.experimenter = person or ""
        self.series = ""
        self.organism = DEFAULT_ORGANISM
        self.age = ""
        self.notes = ""
        self.sex = ""
        #: A lab genotype's ID, ``mixed``, a name typed, or "".
        self.genotype = ""
        self.protocol = {field: "" for field in about_mod.PROTOCOL_FIELDS}
        ## The Design tab.
        self.type_name: str = "Custom"
        self.layout: str | None = "two_well"
        self.well_a = ""
        self.well_b = ""
        self.control = ""
        self._factor_rows: list[list[str]] = []   # [name, kind, levels text]
        self._loaded_kinds: dict[str, str] = {}
        self._meaning_rows: list[list[str]] = []  # [factor, level, text]
        self._loaded_meanings: dict[str, dict[str, str]] = {}
        self._fill_type_combo()
        self._on_type_changed()

    # ---- where -------------------------------------------------------------

    def where(self) -> Path | None:
        return self.path.parent if self.path is not None else None

    # ---- the factor and meaning tables ----------------------------------

    def factors(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name, _kind, levels in self._factor_rows:
            name = name.strip()
            if name:
                out[name] = [v.strip() for v in levels.split(",") if v.strip()]
        return out

    def kinds(self) -> dict[str, str]:
        return {name.strip(): kind for name, kind, _levels in self._factor_rows
                if name.strip() and kind}

    def meanings(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for factor, level, text in self._meaning_rows:
            if text.strip():
                out.setdefault(factor, {})[level] = text.strip()
        return out

    def _refresh_meanings(self, factors: dict[str, list[str]],
                          meanings: dict[str, dict[str, str]] | None = None) -> None:
        here: dict[tuple[str, str], str] = {}
        if meanings is None:
            here = {(factor, level): text for factor, level, text in self._meaning_rows}
        else:
            self._loaded_meanings = {f: dict(levels) for f, levels in meanings.items()}
        self._meaning_rows = [
            [factor, level, here.get((factor, level),
                                     self._loaded_meanings.get(factor, {}).get(level, ""))]
            for factor, levels in factors.items() for level in levels]

    def _on_factors_changed(self) -> None:
        factors = self.factors()
        self._refresh_meanings(factors)
        for chamber_map in self.dfms:
            chamber_map.update_factors(factors, by_name=True)

    def _load_factor_table(self, factors: dict, kinds: dict[str, str]) -> None:
        """``FactorTable.load``: each row added emits *changed*, which the
        window answers before the next row is added."""
        self._loaded_kinds = dict(kinds)
        self._factor_rows = []
        for name, levels in (factors or {}).items():
            values = [str(v) for v in levels] if isinstance(levels, list) else \
                [part.strip() for part in str(levels or "").split(",") if part.strip()]
            self._factor_rows.append([str(name), kinds.get(str(name), ""), ", ".join(values)])
            self._on_factors_changed()

    def _set_kinds(self, kinds: dict[str, str]) -> None:
        self._loaded_kinds = dict(kinds)
        for row in self._factor_rows:
            row[1] = kinds.get(row[0].strip(), "")

    # ---- the type and the layout -----------------------------------------

    def _fill_type_combo(self, select: str | None = None) -> None:
        from . import experiment_types

        current = select or self.type_name
        names = [item.name for item in experiment_types.available_experiment_types(self.where())]
        self.type_name = current if current in names else names[0]

    def current_type(self):
        from . import experiment_types

        try:
            return experiment_types.get_experiment_type(self.type_name, self.where())
        except Exception:  # noqa: BLE001 - an unknown name is a Custom Experiment
            return experiment_types.get_experiment_type(None)

    def chamber_layout(self) -> str:
        item = self.current_type()
        return item.chamber_layout or str(self.layout or "two_well")

    def _on_type_changed(self) -> list[str]:
        """Take the type chosen.  Returns the chamber assignments the layout it
        sets leaves out, which the window asks about first (Yes, here)."""
        item = self.current_type()
        losing: list[str] = []
        if item.chamber_layout is not None:
            losing = self._set_layout(item.chamber_layout)
        self._last_type = item.name
        for chamber_map in self.dfms:
            chamber_map.set_progressive_ratio(item.has_module("ratio"))
        return losing

    def _set_layout(self, layout: str) -> list[str]:
        """Move to *layout*.  Returns the chamber assignments that move leaves
        out, which the window asks about first."""
        if layout == self._last_layout:
            self.layout = layout if layout in _LAYOUT_LABELS else None
            return []
        keep = 12 if layout == "single_well" else 6
        losing = [f"DFM {m.id} chamber {c}: {text}"
                  for m in self.dfms for c, text in m.assignments_beyond(keep)]
        self.layout = layout if layout in _LAYOUT_LABELS else None
        self._last_layout = layout
        for chamber_map in self.dfms:
            chamber_map.update_chamber_size(_layout_chamber_size(layout))
        return losing

    def has_sex_factor(self) -> bool:
        return any(name.strip().lower() == "sex" for name in self.factors()) or any(
            kind == "sex" for kind in self.kinds().values())

    def _mixed_for_sex_factor(self) -> None:
        if self.sex or not self.has_sex_factor():
            return
        self.sex = MIXED_SEX

    def has_genotype_factor(self) -> bool:
        return has_genotype_factor(self.factors(), self.kinds())

    def _mixed_for_genotype_factor(self) -> None:
        """With no genotype given, a Genotype factor of two or more levels makes
        the recording mixed (a genotype given is kept, and :meth:`problems` says
        it disagrees)."""
        loaded = about_mod.read_about(self.raw)
        if self.genotype or odd_genotype(loaded) or not self.has_genotype_factor():
            return
        self.genotype = about_mod.MIXED_GENOTYPE

    # ---- the DFMs ----------------------------------------------------------

    def _append_dfm(self, dfm_id: int, index: int | None = None) -> ChamberMap:
        index = len(self.dfms) if index is None else index
        chamber_map = ChamberMap(dfm_id, _layout_chamber_size(self.chamber_layout()))
        chamber_map.set_side_default(self._experiment_side())
        chamber_map.update_factors(self.factors())
        chamber_map.set_progressive_ratio(self.current_type().has_module("ratio"))
        self.dfms.insert(index, chamber_map)
        return chamber_map

    def add_dfm(self, dfm_id: int) -> ChamberMap:
        """*Add DFM* for DFM *dfm_id*: a tab in number order in the list."""
        index = next((i for i, m in enumerate(self.dfms) if m.id > dfm_id), len(self.dfms))
        return self._append_dfm(dfm_id, index)

    def found_dfms(self) -> list[int]:
        """The DFM ids the recording's files name: in the folder its config
        reads (data/, or data_folder:), else loose beside the config."""
        directory = self.where()
        if directory is None or not directory.is_dir():
            return []
        from . import layout as layout_mod
        from .project import dfm_ids_in_data, dfm_ids_in_folder

        try:
            if self.raw.get(layout_mod.DATA_FOLDER_KEY):
                location = layout_mod.data_location(str(directory), config=self.raw)
                return [] if location.problem else dfm_ids_in_folder(location.path)
            return dfm_ids_in_data(directory) or layout_mod.dfm_ids(directory)
        except Exception:  # noqa: BLE001 - finding DFMs is a convenience
            return []

    def _experiment_side(self) -> str:
        return _stated_side(self.design or self.raw.get("global")) or "left"

    def _program_path(self) -> Path | None:
        """The recording's ``Program.txt``: in the folder its config reads
        (``data/``, or ``data_folder:``), else, with no ``data_folder:``,
        beside the config (``ExperimentEditor._program_path``)."""
        directory = self.where()
        if directory is None or not directory.is_dir():
            return None
        from . import layout as layout_mod
        from .opto_program import find_program

        location = layout_mod.data_location(str(directory), config=self.raw)
        found = None if location.problem else find_program(location.path)
        if found is None and not self.raw.get(layout_mod.DATA_FOLDER_KEY):
            found = find_program(directory)
        return found

    def _opto_program(self):
        """The recording's ``Program.txt``, read, or ``None`` when it has none
        that reads."""
        from .opto_program import read_program

        try:
            found = self._program_path()
            return read_program(found) if found is not None else None
        except Exception:  # noqa: BLE001 - a program that does not read gives nothing
            return None

    def program(self) -> dict | None:
        """What ``Program.txt`` says the MCU ran, as the About tab shows it:
        ``path``, ``started``, ``summary`` and ``pymcu`` (the PyMCU that wrote
        it), or ``None`` when the recording has none that reads."""
        from .opto_program import program_summary, pymcu_version, read_program

        try:
            found = self._program_path()
            if found is None:
                return None
            program = read_program(found)
            return {"path": str(Path(found).resolve()),
                    "started": program.start.isoformat(timespec="minutes")
                    if program.start is not None else None,
                    "summary": program_summary(program) or None,
                    "pymcu": pymcu_version(program) or None}
        except Exception:  # noqa: BLE001 - what is shown from it is a convenience
            return None

    # ---- opening -------------------------------------------------------------

    def open(self, path: str | Path) -> "Form":
        """Open a ``flic_config.yaml``, or a folder: its config if it has one,
        and otherwise a new config for it, one DFM per DFM in its data
        (``ExperimentEditor._open_path``).  Raises :class:`DescriptionError`
        where the window says it opened nothing."""
        from .layout import MEMBER_FILENAME

        p = Path(path).expanduser()
        if p.is_file() and p.name == MEMBER_FILENAME:
            p = p.parent
        if p.is_dir():
            problem = _member_problem(p)
            if problem:
                raise DescriptionError(
                    f"{p} holds a {MEMBER_FILENAME} that names no config this editor "
                    f"can open: {problem}.  Correct its config: line, then open the "
                    "folder again.  Nothing was opened.")
        config = p if p.is_file() else _folder_config(p)
        if p.is_dir() and not config.exists() and (p / "flic_config.yml").exists():
            config = p / "flic_config.yml"
        if config.is_file():
            try:
                data = config.read_bytes()
                raw = yaml.safe_load(data.decode("utf-8")) or {}
            except Exception as err:  # noqa: BLE001
                raise DescriptionError(f"Could not read {config}: {err}") from None
            if not isinstance(raw, dict):
                raise DescriptionError(f"{config} is not a YAML mapping.")
            self.path = config
            self.read_bytes = data
            self.load_config(raw)
        else:
            self.path = config
            self.read_bytes = None
            self.load_config({})
            for dfm_id in self.found_dfms():
                self._append_dfm(dfm_id)
        return self

    def load_config(self, raw: dict) -> None:
        """Fill the form from *raw*, a parsed ``flic_config.yaml``."""
        self.raw = dict(raw)
        self._read_design()
        about = about_mod.read_about(raw)
        self._load_about(about)
        own = raw.get("global") if isinstance(raw.get("global"), dict) else {}
        shown = dict(self.design) if self.design else dict(own)
        self._load_design(shown, about)
        self._mixed_for_sex_factor()
        self._mixed_for_genotype_factor()
        self._note_declared()
        self.dfms = []
        chamber_size = _layout_chamber_size(self.chamber_layout())
        for node in dfm_nodes(raw):
            chamber_map = self._append_dfm(node["id"])
            chamber_map.load_dict(node, chamber_size)

    def _read_design(self) -> None:
        self.design, self.design_source = None, None
        if self.path is None:
            return
        from . import project as project_mod

        try:
            design, source = project_mod.design_for_member(self.path.parent)
        except Exception:  # noqa: BLE001 - a bad project.yaml governs nothing
            return
        if design:
            self.design, self.design_source = design, source

    def _note_declared(self) -> None:
        self._declared_at_load = {name: set(levels) for name, levels in self.factors().items()}

    def _load_about(self, about: dict) -> None:
        text = about_mod._text
        self.title = text(about.get("title"))
        self.purpose = text(about.get("purpose"))
        self.experimenter = text(about.get("experimenter")) or (self.person or "")
        self.series = text(about.get("series"))
        self.organism = text(about.get("organism")) or DEFAULT_ORGANISM
        self.age = text(about.get("age_at_start"))
        self.notes = text(about.get("notes"))
        words = about_mod.sex_values(about.get(about_mod.SEX_KEY))
        self.sex, self._other_sex = read_sex(words)
        self.genotype = read_genotype(about)
        protocol = about.get(about_mod.PROTOCOL_KEY)
        if isinstance(protocol, str):
            protocol = {"name": protocol}
        protocol = protocol if isinstance(protocol, dict) else {}
        self.protocol = {field: text(protocol.get(field)) for field in about_mod.PROTOCOL_FIELDS}

    def _type_and_layout(self, g: dict):
        from . import experiment_types

        raw_type = g.get("experiment_type")
        try:
            item = experiment_types.get_experiment_type(raw_type, self.where())
            legacy = None
        except ValueError:
            item = experiment_types.get_experiment_type(None)
            key = str(raw_type or "").lower()
            legacy = "single_well" if "single" in key else "two_well" if "two" in key else None
        if item.chamber_layout is not None:
            return item, item.chamber_layout
        params = g.get("params", g.get("parameters")) or {}
        size = params.get("chamber_size") if isinstance(params, dict) else None
        return item, (legacy or _normalise_layout(g.get("chamber_layout"))
                      or ("single_well" if str(size) == "1" else "two_well"))

    def _load_design(self, g: dict, about: dict) -> None:
        text = about_mod._text
        item, layout = self._type_and_layout(g)
        self._fill_type_combo(item.name)
        self._last_layout = layout
        self.layout = layout if layout in _LAYOUT_LABELS else None
        wells = g.get("well_names") if isinstance(g.get("well_names"), dict) else {}
        self.well_a = text(wells.get("A"))
        self.well_b = text(wells.get("B"))
        self.control = text(g.get("control_level"))
        notes = about_mod.factor_notes(about)
        factors = g.get("experimental_design_factors")
        factors = factors if isinstance(factors, dict) else {}
        self._load_factor_table(factors, {k: v["kind"] for k, v in notes.items()})
        self._refresh_meanings(self.factors(), {k: v["levels"] for k, v in notes.items()})
        self._on_type_changed()

    # ---- starting from another recording (ADR-0027, ADR-0028) -------------

    def start_from(self, source: str | Path) -> dict:
        """*Start from another recording…*: fill the form from *source*, a
        recording's ``flic_config.yaml`` or its folder.

        Returns what the window says and asks: ``refused`` (why nothing was
        taken, or ``""``), ``warnings`` (what it said and went on past),
        ``replaced`` (the lines of its *Replace what this recording says?*
        question, which a Job answers Yes to on the person's behalf only with
        ``--commit``), ``took`` (what was taken) and ``config`` (the other
        config's path); and, for ``describe``, ``maps``: the DFMs whose
        chamber map was taken or cleared."""
        answer: dict[str, Any] = {"refused": "", "warnings": [], "replaced": [],
                                  "took": [], "config": None, "maps": []}
        found = self._find_other_config(source, answer)
        if found is None:
            return answer
        config, other = found
        answer["config"] = str(config)
        their_design = self._design_of(other, config.parent)
        theirs = None
        if not self.design and _states_design(their_design) \
                and self._type_usable(their_design, config, answer):
            theirs = their_design
        factors_now = self.factors()
        factors = _declared(theirs) if theirs is not None else factors_now
        takes_map = theirs is not None or list(_declared(their_design)) == list(factors_now)
        load, clear = self._map_plan(other, clear_rest=theirs is not None
                                     and factors != factors_now) if takes_map else ({}, [])
        sides = self._side_plan(other)
        mine = self.about_section()
        earlier = about_mod.read_about(other)
        merged = _about_taken(mine, earlier, factors or None)

        changes = self._about_changes(mine, merged)
        if theirs is not None:
            changes += self._design_changes(theirs)
        changes += self._map_changes(load, clear)
        changes += self._side_changes(sides)
        answer["replaced"] = changes

        took: list[str] = []
        kept = self._maps_kept(load, clear) if theirs is not None else {}
        if theirs is not None:
            self._show_design(theirs)
            took.append("the design")
        self._keep_maps(kept, list(factors_now))
        mapped = self._take_map(load, clear)
        answer["maps"] = [*mapped, *clear]
        if mapped:
            took.append(f"the chamber map of DFM {', '.join(map(str, mapped))}")
        sided = self._take_sides(sides)
        if sided:
            took.append(f"the PI Direction of DFM {', '.join(map(str, sided))}")
        raw = {k: v for k, v in self.raw.items() if k != about_mod.ABOUT_KEY}
        self.raw = {**raw, about_mod.ABOUT_KEY: merged} if merged else raw
        self._load_about(merged)
        notes = about_mod.factor_notes(merged)
        self._set_kinds({k: v["kind"] for k, v in notes.items()})
        self._mixed_for_sex_factor()
        self._mixed_for_genotype_factor()
        self._refresh_meanings(self.factors(), {k: v["levels"] for k, v in notes.items()})
        self._note_declared()
        stated = [key for key, value in earlier.items()
                  if key != about_mod.RUN_KEY and _states(value)]
        if stated:
            took.insert(0, f"the About ({', '.join(map(str, stated))})")
        answer["took"] = took
        return answer

    def _about_changes(self, mine: dict, merged: dict) -> list[str]:
        lines: list[str] = []
        for key, label in _ABOUT_LABELS:
            here, there = about_mod._text(mine.get(key)), about_mod._text(merged.get(key))
            if here and here != there:
                lines.append(f"{label}: {_short(here)} → {_short(there)}")
        here = about_mod.sex_values(mine.get(about_mod.SEX_KEY))
        there = about_mod.sex_values(merged.get(about_mod.SEX_KEY))
        if here and here != there:
            lines.append(f"Sex: {', '.join(here)} → {', '.join(there) or 'none'}")
        here, there = read_genotype(mine), read_genotype(merged)
        if here and here != there:
            lines.append(f"Genotype: {here} → {there or 'none'}")
        here = _protocol_text(mine.get(about_mod.PROTOCOL_KEY))
        there = _protocol_text(merged.get(about_mod.PROTOCOL_KEY))
        if here and here != there:
            lines.append(f"Protocol: {_short(here)} → {_short(there) or 'none'}")
        before, after = about_mod.factor_notes(mine), about_mod.factor_notes(merged)
        differ = 0
        for factor, note in before.items():
            now = after.get(factor, {"kind": "", "levels": {}})
            differ += bool(note["kind"]) and note["kind"] != now["kind"]
            differ += sum(1 for level, text in note["levels"].items()
                          if text and text != now["levels"].get(level, ""))
        if differ:
            lines.append(f"Factor kinds and level meanings: {differ} "
                         f"{'entry' if differ == 1 else 'entries'}")
        return lines

    def _find_other_config(self, source, answer: dict) -> tuple[Path, dict] | None:
        from .layout import MEMBER_FILENAME

        try:
            given = Path(source).expanduser()
            if given.is_file() and given.name == MEMBER_FILENAME:
                given = given.parent
            config = _folder_config(given) if given.is_dir() else given
            if given.is_dir() and not config.exists() and (given / "flic_config.yml").exists():
                config = given / "flic_config.yml"
            if not config.is_file():
                answer["refused"] = f"No {CONFIG_NAME} found at {given}."
                return None
        except OSError as err:
            answer["refused"] = f"Could not read {source}: {err.strerror or err}"
            return None
        if self.path is not None and _same_path(config, self.path):
            answer["refused"] = ("That is this recording's own config.  Choose an "
                                 "earlier recording's.")
            return None
        try:
            data = config.read_bytes()
        except OSError:
            data = None
        other = _parse_config(data) if data is not None else None
        if other is None:
            answer["refused"] = f"{config} does not read as a config."
            return None
        return config, other

    @staticmethod
    def _design_of(config: dict, directory: Path) -> dict:
        from . import project as project_mod

        try:
            design, _source = project_mod.design_for_member(directory)
        except Exception:  # noqa: BLE001 - a bad project.yaml governs nothing
            design = None
        own = config.get("global")
        return dict(design) if design else dict(own) if isinstance(own, dict) else {}

    def _type_usable(self, theirs: dict, config: Path, answer: dict) -> bool:
        from . import experiment_types
        from .experiment_types import library, registry

        name = theirs.get("experiment_type")
        retired = {library.name_key(r) for r in registry.RETIRED_AS_LAYOUT}
        if name not in (None, "") and library.name_key(name) not in retired:
            try:
                experiment_types.get_experiment_type(name, self.where())
            except ValueError:
                answer["warnings"].append(
                    f"{config} names the Experiment Type {name!r}, which this recording "
                    "cannot use: it is neither in the lab's library nor beside this "
                    "config.  Its design was not taken; its About was.")
                return False
        return True

    def _design_changes(self, theirs: dict) -> list[str]:
        other, layout = self._type_and_layout(theirs)
        mine = self.current_type()
        changes: list[str] = []
        if not mine.is_custom and other.name != mine.name:
            changes.append(f"Experiment Type: {mine.display_name} → {other.display_name}")
        elif mine.layout_free and self.chamber_layout() == "single_well" \
                and layout != "single_well":
            changes.append(f"Chamber Layout: {_LAYOUT_LABELS['single_well']} → "
                           f"{_LAYOUT_LABELS.get(layout, layout)}")
        wells = theirs.get("well_names") if isinstance(theirs.get("well_names"), dict) else {}
        for label, here, value in (
                ("Well A", self.well_a, wells.get("A")),
                ("Well B", self.well_b, wells.get("B")),
                ("Control Level", self.control, theirs.get("control_level"))):
            here, there = here.strip(), about_mod._text(value)
            if here and here != there:
                changes.append(f"{label}: {here} → {there or 'none'}")
        here_factors, there_factors = self.factors(), _declared(theirs)
        if here_factors and here_factors != there_factors:
            changes.append(f"Design factors: {_factors_text(here_factors)} → "
                           f"{_factors_text(there_factors) or 'none'}")
        return changes

    def _map_plan(self, other: dict, *, clear_rest: bool) -> tuple[dict[int, dict], list[int]]:
        theirs_by_id = {node["id"]: node for node in dfm_nodes(other)}
        tabs = {m.id: m for m in self.dfms}
        load: dict[int, dict] = {}
        for dfm_id in (self.found_dfms() or sorted(tabs)):
            node = theirs_by_id.get(dfm_id)
            if node is None:
                continue
            shown = {k: node[k] for k in _DFM_KEYS[1:] if k in node}
            shown.setdefault("chambers", node.get("Chambers") or {})
            load[dfm_id] = shown
        clear = [dfm_id for dfm_id, chamber_map in tabs.items()
                 if clear_rest and dfm_id not in load and chamber_map.assignments_beyond(0)]
        return load, clear

    def _map_changes(self, load: dict[int, dict], clear: list[int]) -> list[str]:
        tabs = {m.id: m for m in self.dfms}
        replaced = [dfm_id for dfm_id, shown in load.items()
                    if dfm_id in tabs and tabs[dfm_id].assignments_beyond(0)
                    and _chamber_text(tabs[dfm_id].get_dict().get("chambers"))
                    != _chamber_text(shown.get("chambers"))]
        lines: list[str] = []
        if replaced:
            lines.append(f"Chambers of DFM {', '.join(map(str, replaced))}: "
                         "replaced by that recording's")
        if clear:
            lines.append(f"Chambers of DFM {', '.join(map(str, clear))}: cleared, since "
                         "that recording maps none and the factors change")
        return lines

    def _side_plan(self, other: dict) -> dict[int, str]:
        theirs_by_id = {node["id"]: node for node in dfm_nodes(other)}
        their_side = _stated_side(other.get("global"))
        tabs = {m.id: m for m in self.dfms}
        sides: dict[int, str] = {}
        for dfm_id in (self.found_dfms() or sorted(tabs)):
            if dfm_id not in theirs_by_id:
                continue
            side = _stated_side(theirs_by_id[dfm_id]) or their_side
            if side is not None:
                sides[dfm_id] = side
        return sides

    def _side_changes(self, sides: dict[int, str]) -> list[str]:
        tabs = {m.id: m for m in self.dfms}
        replaced = []
        for dfm_id, side in sides.items():
            chamber_map = tabs.get(dfm_id)
            here = chamber_map.pi_direction() if chamber_map and chamber_map.side_stated() \
                else None
            if here is not None and here != side:
                replaced.append(f"DFM {dfm_id} {here} → {side}")
        return [f"PI Direction: {', '.join(replaced)}"] if replaced else []

    def _take_sides(self, sides: dict[int, str]) -> list[int]:
        if _layout_chamber_size(self.chamber_layout()) != 2:
            return []
        tabs = {m.id: m for m in self.dfms}
        taken = [dfm_id for dfm_id in sides if dfm_id in tabs]
        for dfm_id in taken:
            tabs[dfm_id].set_pi_direction(sides[dfm_id])
        return taken

    def _show_design(self, theirs: dict) -> None:
        self._load_design(theirs, {})
        size = _layout_chamber_size(self.chamber_layout())
        factors = self.factors()
        for chamber_map in self.dfms:
            chamber_map.update_chamber_size(size)
            chamber_map.update_factors(factors)

    def _maps_kept(self, load: dict[int, dict], clear: list[int]) -> dict[int, tuple]:
        """The DFMs here with chambers assigned that taking the other design
        neither replaces nor clears, as they stand: :meth:`_keep_maps` puts
        them back once the design is shown, which loads its factors one at a
        time and would leave each chamber its first factor's level only."""
        return {m.id: (m.get_dict(), {chamber: m._row_levels(chamber - 1)
                                      for chamber, _text in m.assignments_beyond(0)})
                for m in self.dfms
                if m.id not in load and m.id not in clear and m.assignments_beyond(0)}

    def _keep_maps(self, kept: dict[int, tuple], factors_before: list[str]) -> None:
        size = _layout_chamber_size(self.chamber_layout())
        after = list(self.factors())
        tabs = {m.id: m for m in self.dfms}
        for dfm_id, (entry, rows) in kept.items():
            chambers = _levels_for(rows, factors_before, after)
            if tabs[dfm_id].pi_direction() is None:
                entry = _without_side(entry)    # the layout shown took its side away
            tabs[dfm_id].load_dict({**entry, "chambers": chambers}, size)

    def _take_map(self, load: dict[int, dict], clear: list[int]) -> list[int]:
        size = _layout_chamber_size(self.chamber_layout())
        tabs = {m.id: m for m in self.dfms}
        for dfm_id, shown in load.items():
            chamber_map = tabs.get(dfm_id) or self._append_dfm(dfm_id)
            kept = {k: v for k, v in chamber_map.get_dict().items() if k not in _DFM_KEYS[1:]}
            chamber_map.load_dict({**kept, **shown}, size)
        for dfm_id in clear:
            chamber_map = tabs[dfm_id]
            chamber_map.load_dict({k: v for k, v in chamber_map.get_dict().items()
                                   if k not in _DFM_KEYS[1:]}, size)
        return list(load)

    # ---- what is written ---------------------------------------------------

    def starting_values(self) -> dict[str, str]:
        """The About fields the form fills in for a recording that names
        none: the organism's default and, opened for a person, their handle as
        the experimenter."""
        values = {"organism": DEFAULT_ORGANISM}
        if self.person:
            values["experimenter"] = self.person
        if self.has_genotype_factor():
            ## A Genotype factor makes a blank genotype mixed: not typing either.
            values[about_mod.GENOTYPE_KEY] = about_mod.MIXED_GENOTYPE
        return values

    def about_section(self) -> dict:
        loaded = about_mod.read_about(self.raw)
        known = set(about_mod.KEY_ORDER)
        section: dict[str, Any] = {k: v for k, v in loaded.items() if k not in known}
        for key, value in (("title", self.title), ("purpose", self.purpose),
                           ("experimenter", self.experimenter), ("series", self.series),
                           ("organism", self.organism), ("age_at_start", self.age),
                           ("notes", self.notes)):
            section[key] = value.strip()
        chosen = self.sex
        ticked = ([chosen] if chosen else []) + self._other_sex
        was = about_mod.sex_values(loaded.get(about_mod.SEX_KEY))
        was_chosen, was_other = read_sex(was)
        same = was_chosen == chosen and sorted(was_other) == sorted(self._other_sex)
        section[about_mod.SEX_KEY] = was if same else ticked
        genotype = " ".join(self.genotype.split())
        if not genotype and odd_genotype(loaded):
            section[about_mod.GENOTYPE_KEY] = copy.deepcopy(loaded[about_mod.GENOTYPE_KEY])
        else:
            ## A Genotype factor of two or more levels makes a blank genotype
            ## mixed, whenever the factor came (the Lab Hub's GENOTYPE_PLAN.md).
            section[about_mod.GENOTYPE_KEY] = genotype or (
                about_mod.MIXED_GENOTYPE if self.has_genotype_factor() else "")
        loaded_protocol = loaded.get(about_mod.PROTOCOL_KEY)
        protocol = {k: v for k, v in loaded_protocol.items()
                    if k not in about_mod.PROTOCOL_FIELDS} \
            if isinstance(loaded_protocol, dict) else {}
        protocol.update({field: self.protocol[field].strip()
                         for field in about_mod.PROTOCOL_FIELDS})
        section[about_mod.PROTOCOL_KEY] = protocol
        section[about_mod.FACTORS_KEY] = self._factors_section(
            loaded.get(about_mod.FACTORS_KEY))
        cleaned = about_mod.clean_about(section)
        run = loaded.get(about_mod.RUN_KEY)
        if run not in (None, ""):
            cleaned = {about_mod.RUN_KEY: run, **cleaned}
        return cleaned

    def _factors_section(self, loaded: Any) -> dict:
        loaded = {str(name).strip(): body for name, body in loaded.items()} \
            if isinstance(loaded, dict) else {}
        declared = self.factors()
        kinds = self.kinds()
        meanings = self.meanings()
        out: dict[str, Any] = {}
        for name in [*loaded, *(n for n in declared if n not in loaded)]:
            body = loaded.get(name)
            if name not in declared:
                if name not in self._declared_at_load:
                    out[name] = copy.deepcopy(body)
                continue
            body = body if isinstance(body, dict) else {}
            entries = body.get("levels")
            entries = {str(level).strip(): entry for level, entry in entries.items()} \
                if isinstance(entries, dict) else {}
            shown_before = self._declared_at_load.get(name, set())
            levels: dict[str, Any] = {}
            for level in [*entries, *(v for v in declared[name] if v not in entries)]:
                if level in declared[name]:
                    value = about_mod.with_meaning(entries.get(level),
                                                   meanings.get(name, {}).get(level, ""))
                elif level not in shown_before:
                    value = copy.deepcopy(entries[level])
                else:
                    continue
                if value is not None:
                    levels[level] = value
            out[name] = {"kind": kinds.get(name, ""), "levels": levels,
                         **{k: copy.deepcopy(v) for k, v in body.items()
                            if k not in ("kind", "levels")}}
        return out

    def design_section(self) -> dict:
        item = self.current_type()
        g: dict[str, Any] = {}
        if not item.is_custom:
            g["experiment_type"] = item.name
        if item.layout_free:
            g["chamber_layout"] = self.chamber_layout()
        if self.chamber_layout() == "two_well":
            wells = {k: v.strip() for k, v in (("A", self.well_a), ("B", self.well_b))}
            wells = {k: v for k, v in wells.items() if v}
            if wells:
                g["well_names"] = wells
        factors = self.factors()
        if factors:
            g["experimental_design_factors"] = factors
        has_control = item.definition is not None and item.definition.treatment_control
        if has_control and self.control.strip():
            g["control_level"] = self.control.strip()
        return g

    def global_section(self, dfms: list[dict]) -> dict | None:
        own = self.raw.get("global")
        own = dict(own) if isinstance(own, dict) else {}
        if self.design:
            from . import project as project_mod

            config = {**self.raw, "dfms": dfms}
            wanted = project_mod.member_global(config, self.design, self.where())
            if wanted is None:
                return own or None
            return wanted or None
        rest = {k: v for k, v in own.items() if k not in _DESIGN_KEYS}
        params = rest.get("params")
        if isinstance(params, dict) and "chamber_size" in params:
            params = {k: v for k, v in params.items() if k != "chamber_size"}
            rest["params"] = params
        for key in ("params", "parameters"):
            if key in rest and not rest[key]:
                del rest[key]
        return {**self.design_section(), **rest}

    def collect(self) -> dict:
        """The whole config to write: the file as read, with ``about:``, the
        design and ``dfms:`` replaced by the form's."""
        from .layout import DATA_FOLDER_KEY

        raw = self.raw
        dfms = [m.get_dict() for m in self.dfms]
        about = self.about_section()
        unread = raw.get(about_mod.ABOUT_KEY)
        starting = self.starting_values()
        if unread is not None and not isinstance(unread, dict) \
                and all(starting.get(key) == value for key, value in about.items()):
            about = {}
        g = self.global_section(dfms)
        out: dict[str, Any] = {}
        if DATA_FOLDER_KEY in raw:
            out[DATA_FOLDER_KEY] = raw[DATA_FOLDER_KEY]
        if about:
            out[about_mod.ABOUT_KEY] = about
        elif raw.get(about_mod.ABOUT_KEY) is not None and not isinstance(
                raw[about_mod.ABOUT_KEY], dict):
            out[about_mod.ABOUT_KEY] = raw[about_mod.ABOUT_KEY]
        for key, value in raw.items():
            if key in (DATA_FOLDER_KEY, about_mod.ABOUT_KEY):
                continue
            if key == "global":
                if g:
                    out["global"] = g
            elif key in ("dfms", "DFMs"):
                if g and "global" not in out:
                    out["global"] = g
                out["dfms"] = dfms
            else:
                out[key] = value
        if g and "global" not in out:
            out["global"] = g
        out.setdefault("dfms", dfms)
        return out

    def problems(self) -> list[str]:
        """What Save shows first, in its words (``ExperimentEditor.problems``)."""
        return [message for _level, _where, message in self.findings()]

    def without_data(self) -> list[tuple[int, str, str]]:
        """The DFMs described that the data does not hold, with their fix
        (:func:`dfms_without_data`)."""
        return dfms_without_data([m.id for m in self.dfms], self.found_dfms())

    def id_problems(self) -> list[tuple[int, str, str]]:
        """The DFMs whose number cannot be saved as read, with their fix
        (:func:`dfm_id_problems`)."""
        return dfm_id_problems([(m.id, m._given_id) for m in self.dfms])

    def group_problems(self) -> list[tuple[int, str, str]]:
        """The Progressive Ratio DFMs whose chamber groups are left to a
        Program.txt that gives none, with their fix
        (:func:`program_group_problems`)."""
        return program_group_problems(self.current_type(), [m.get_dict() for m in self.dfms],
                                      self._opto_program,
                                      self.design or self.raw.get("global"))

    def findings(self) -> list[tuple[str, str | None, str]]:
        """:meth:`problems` as ``(level, where, message)``: ``error`` for what
        makes the analysis wrong (the chambers, a DFM twice, what the
        Experiment Type requires), ``warning`` for the rest, which ``about``
        calls warnings only (Scott's answer to F0's first question), and a
        DFM described that the data does not hold.  *where* is a key path in
        ``flic_config.yaml``."""
        found: list[tuple[str, str | None, str]] = []
        for index, chamber_map in enumerate(self.dfms):
            for chamber, message in chamber_map.chamber_findings():
                where = f"dfms[{index}].chambers" + (f".{chamber}" if chamber else "")
                found.append(("error", where, f"DFM {chamber_map.id}: {message}"))
        ids = [m.id for m in self.dfms]
        if len(ids) != len(set(ids)):
            found.append(("error", "dfms", "two DFM tabs have the same id"))
        found += [("error", f"dfms[{index}].id", message)
                  for index, message, _fix in self.id_problems()]
        found += [("error", f"dfms[{index}].paired_chambers", message)
                  for index, message, _fix in self.group_problems()]
        if not self.design:
            found += [("error", "global", message)
                      for message in self.current_type().validate(self.design_section())]
        if self.sex in about_mod.SEX_CHOICES and self.has_sex_factor():
            found.append((
                "warning", "about.sex",
                f"about.sex is {self.sex}, but the design has a Sex factor: a recording "
                "with more than one sex is mixed"))
        for where, message in about_mod.about_problems(
                self.about_section(), (self.design or self.design_section()).get(
                    "experimental_design_factors") or {}):
            found.append(("warning", where, message))
        found += [("warning", f"dfms[{index}]", message)
                  for index, message, _fix in self.without_data()]
        return found
