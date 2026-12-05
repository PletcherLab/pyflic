"""The Project design dialog's rules, without Qt.

``pyflic project init`` and ``pyflic project create`` write the
``project.yaml`` that **Initialize existing directory…** writes, without a
window.  The dialog (:class:`pyflic.base.design_editor.ProjectDesignDialog`)
holds a design in its widgets: it reads one into them (``_load_design``),
seeds what the Experiment Type decides (``_on_type_changed``) and builds
``design:`` back from them on Save (``_build_design``).  :class:`DesignForm`
holds the same values as plain data and does the same three things, method
for method, so that a design opened and saved here is written as the dialog
would write it.  ``tests/test_project_jobs.py`` holds the two to each other.

The dialog's helpers that need no widget live here too, and are imported
back into ``design_editor`` and ``config_editor``, where they were.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from . import experiment_types, slices as slices_mod
from .description import _form_params, _opto_index
from .experiment_types.progressive_ratio import PR_CONSTANT_FIELDS
from .opto_qc import DEFAULT_CONSTANTS as OPTO_DEFAULTS
from .opto_qc import OPTO_CONSTANT_FIELDS
from .program_facets import FACET_SOURCES, is_program_source

# ---------------------------------------------------------------------------
# The Slices table's helpers (from config_editor)
# ---------------------------------------------------------------------------

#: A Slice's own columns: (header, tooltip).
_SLICE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Name", "The Slice's name: letters, digits, _ and -.  It names the folder "
             "slices/<name>/ its QC and results are written to."),
    ("Start (min)", "The minute the Slice starts; blank is 0."),
    ("End (min)", "The minute the Slice ends, or end (or blank) for the end of the "
                  "recording."),
    ("Own group", "exclusion_group — the remove_chambers.csv group this Slice's "
                  "removals are read from and written to.  It is the Slice's name "
                  "unless you change it, and a blank cell becomes the name.  No two "
                  "analyses share one."),
    ("Also exclude", "also_exclude — further groups whose chambers this Slice also "
                     "leaves out, comma-separated.  Nothing is inherited from the "
                     "whole recording, and nothing is written to these."),
)
#: The auto-removal cutoffs a Slice may override (``slices.AUTO_REMOVAL_CONSTANTS``),
#: one column each: (key, header, kind, tooltip).  *kind* is ``cutoff`` (a
#: number, or ``off`` for YAML null: the filter off), ``number`` or ``switch``
#: (yes / no).  Blank takes the design's own; a key with no column here is
#: kept as the file says.
_SLICE_CONSTANT_COLUMNS: tuple[tuple[str, str, str, str], ...] = (
    ("min_untransformed_licks_cutoff", "Min licks", "cutoff",
     "min_untransformed_licks_cutoff for this Slice — blank takes the design's, a "
     "number overrides it, off turns the filter off.  A Slice is shorter than the "
     "recording, so a lower cutoff is often the point."),
    ("exclude_failed_opto_chambers", "Opto failed", "switch",
     "exclude_failed_opto_chambers for this Slice — blank takes the design's; yes "
     "excludes the chambers whose optogenetic light QC fails, no keeps and flags "
     "them."),
    ("opto_unexplained_fail_fraction", "Fail fraction", "number",
     "opto_unexplained_fail_fraction for this Slice — blank takes the design's; the "
     "fraction of a linkage group's lit time, 0 to 1, that unexplained light must "
     "reach to fail the group.  Not below the design's warning fraction."),
    ("opto_unexplained_min_sec", "Unexplained (s)", "number",
     "opto_unexplained_min_sec for this Slice — blank takes the design's; the "
     "seconds of unexplained light before the optogenetic light QC judges a group."),
)
#: The optogenetic light QC's columns, shown only where the design's are.
_SLICE_OPTO_KEYS = frozenset({"exclude_failed_opto_chambers",
                              "opto_unexplained_fail_fraction", "opto_unexplained_min_sec"})
#: A Slice's keys that have a column; any other is kept as the file says, so
#: the check names it rather than the editor dropping it.
_SLICE_BODY_KEYS = frozenset({"start", "end", "exclusion_group", "also_exclude",
                              "constants"})
_SLICE_KIND_WORDS = {"cutoff": "a number, or off", "number": "a number",
                     "switch": "yes or no"}


def _number_text(value: Any) -> str:
    """A number as a cell shows it, and anything else (``.inf``, a word) as
    written: ``_fmt_number`` cannot take an infinity."""
    try:
        if math.isfinite(float(value)):
            return _fmt_number(value)
    except (TypeError, ValueError):
        pass
    return str(value)


def _group_list(text: str) -> list[str]:
    """Comma-separated exclusion group names, blanks and repeats dropped."""
    out: list[str] = []
    for part in str(text or "").split(","):
        name = part.strip()
        if name and name not in out:
            out.append(name)
    return out


def _group_text(value: Any) -> str:
    """An ``also_exclude:`` value (a list, or one name) as a field shows it."""
    if value is None or value == "":
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def _slice_entries(node: Any) -> list[tuple[str, Any]]:
    """``slices:`` as (name, body) pairs in declared order: a mapping keyed by
    name, or the list of ``{name: ...}`` entries the loader also accepts."""
    if isinstance(node, Mapping):
        return [(str(k), v) for k, v in node.items()]
    if isinstance(node, list):
        out = []
        for item in node:
            body = dict(item) if isinstance(item, Mapping) else {}
            out.append((str(body.pop("name", "") or ""), body))
        return out
    return []


def _slice_constant_text(kind: str, value: Any) -> str:
    """A Slice's constant as its cell shows it."""
    if kind == "switch":
        state = _switch_value(value)
        if state is None:
            return "" if value is None else str(value)
        return "yes" if state else "no"
    if value is None:
        return "off" if kind == "cutoff" else ""
    return _number_text(value)


def _slice_constant(kind: str, text: str) -> tuple[Any, bool]:
    """A constant cell's text as its YAML value, and whether it could be read."""
    word = text.strip().lower()
    if kind == "switch":
        state = _switch_value(word)
        return state, state is not None
    if kind == "cutoff" and word in ("off", "none", "null"):
        return None, True
    try:
        value = float(text)
    except ValueError:
        return None, False
    if not math.isfinite(value):
        return None, False
    return slices_mod.tidy_minute(value), True


class _SliceKept:
    """A Slice's keys and constants that have no column, as the file stated
    them.  An object rather than a dict: Qt would turn a dict stored on an
    item into a sorted map and lose what it cannot convert."""

    __slots__ = ("body", "constants")

    def __init__(self, body: dict, constants: dict) -> None:
        self.body = body
        self.constants = constants


def _fmt_number(value: Any) -> str:
    """``13.0`` -> ``13``; anything else unchanged.  For placeholder text."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(f)) if f == int(f) else str(f)


def _number_or_text(text: str) -> Any:
    """*text* as an int when it is a whole number and a float otherwise — or
    the text itself when it is no number at all, so the type's validation
    names the mistake instead of the value silently vanishing."""
    try:
        value = float(text)
    except ValueError:
        return text
    return int(value) if value.is_integer() else value


#: The ``optogenetics:`` choices: (label, the value written to the yaml).
#: ``auto`` is the default and is written as nothing.
_OPTO_CHOICES: tuple[tuple[str, Any], ...] = (
    ("auto — Program.txt or light data", "auto"),
    ("yes — every DFM", True),
    ("no — none", False),
)


def _switch_value(value: Any) -> bool | None:
    """A yaml switch as True / False, or None when unset or unreadable."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "yes", "on", "1"):
            return True
        if s in ("false", "no", "off", "0"):
            return False
    return None

# ---------------------------------------------------------------------------
# The design dialog's constants (from design_editor)
# ---------------------------------------------------------------------------

#: The three optional auto-removal cutoffs, in the order the config editor
#: shows them.  Unchecked → YAML ``null`` (filter off); checked + blank →
#: inherit the type default; checked + number → override.
_CONSTANT_ROWS: tuple[tuple[str, str, str], ...] = (
    ("min_untransformed_licks_cutoff", "Min Untransformed Licks",
     "type default when checked and blank"),
    ("max_med_duration_cutoff", "Max Median Duration",
     "type default when checked and blank"),
    ("max_events_cutoff", "Max Events",
     "type default when checked and blank"),
    ("max_ceiling_minutes", "Max Minutes at Ceiling",
     "type default when checked and blank"),
)
#: The cutoffs that apply to a single-well layout too.
_EVERY_LAYOUT_KEYS = frozenset({"min_untransformed_licks_cutoff", "max_ceiling_minutes"})

#: Progressive Ratio's own constants, (key, label, tooltip) per row, from the
#: one description the Config Editor and the type's validation also read
#: (``experiment_types.progressive_ratio.PR_CONSTANT_FIELDS``): the switches
#: that decide which failed Chamber Groups auto-removal takes out, the light
#: QC's thresholds (pyflic.base.pr_light_qc) and the breaking point's
#: first-gap rule (pyflic.base.pr_breaking_point, ADR-0014).
_PR_SWITCH_ROWS: tuple[tuple[str, str, str], ...] = tuple(
    (f.key, f.label, f.tooltip) for f in PR_CONSTANT_FIELDS if f.group == "switch")
_PR_NUMBER_ROWS: tuple[tuple[str, str, str], ...] = tuple(
    (f.key, f.label, f.tooltip) for f in PR_CONSTANT_FIELDS if f.group == "light_qc")
_PR_BREAK_ROWS: tuple[tuple[str, str, str], ...] = tuple(
    (f.key, f.label, f.tooltip) for f in PR_CONSTANT_FIELDS if f.group == "break")
_PR_KEYS = {key for key, _l, _t in (*_PR_SWITCH_ROWS, *_PR_NUMBER_ROWS, *_PR_BREAK_ROWS)}
_MANAGED_KEYS = {key for key, _l, _p in _CONSTANT_ROWS} | _PR_KEYS
#: The optogenetic light QC's constants (``opto_qc.OPTO_CONSTANT_FIELDS``),
#: every type's; managed only while their group is shown.
_OPTO_KEYS = {f.key for f in OPTO_CONSTANT_FIELDS}


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _number(text: str):
    """A yaml-tidy number from *text* — ints stay ints.  Raises ValueError."""
    value = float(text)
    return int(value) if value == int(value) else value


# ---------------------------------------------------------------------------
# The widgets' values
# ---------------------------------------------------------------------------

#: The Chamber layout box's entries, in order.
_LAYOUTS = ("two_well", "single_well")
#: The Optogenetics box's values, in order (``_OPTO_CHOICES``).
_OPTO_VALUES = tuple(value for _label, value in _OPTO_CHOICES)


class DesignError(ValueError):
    """A design the dialog could not open either.  The message is a sentence."""


def _float_text(value: Any) -> str:
    """A constant as the dialog's line edits show it."""
    return f"{value:g}" if isinstance(value, float) else str(value)


class SliceTable:
    """The Slices table (``config_editor.SlicesWidget``) as rows of text:
    each row its cells, the keys it keeps as read, and the name it was
    loaded with.  Each method is the widget's method of the same name."""

    def __init__(self) -> None:
        self.tolerance = ""
        self.rows: list[dict[str, Any]] = []

    def _append(self, name: str, body: Any) -> None:
        body = dict(body) if isinstance(body, Mapping) else {}
        constants = body.get("constants")
        stated = dict(constants) if isinstance(constants, Mapping) else {}
        columns = {key for key, *_rest in _SLICE_CONSTANT_COLUMNS}
        extra_body = {k: v for k, v in body.items() if k not in _SLICE_BODY_KEYS}
        if constants is not None and not isinstance(constants, Mapping):
            extra_body["constants"] = constants
        extra_constants = {k: v for k, v in stated.items() if k not in columns}
        start, end = body.get("start"), body.get("end")
        open_end = (end is None
                    or (isinstance(end, str) and end.strip().lower() in slices_mod.OPEN_END_WORDS)
                    or (isinstance(end, float) and math.isinf(end)))
        cells = [name,
                 "" if start is None else _number_text(start),
                 "end" if open_end else _number_text(end),
                 str(body.get("exclusion_group") or name),
                 _group_text(body.get("also_exclude")),
                 *(_slice_constant_text(kind, stated[key]) if key in stated else ""
                   for key, _header, kind, _tip in _SLICE_CONSTANT_COLUMNS)]
        ## A table item holds its text as Qt does: the cell reads it back stripped.
        self.rows.append({"cells": cells, "kept": _SliceKept(extra_body, extra_constants),
                          "loaded": name})

    def load_values(self, global_cfg: Mapping[str, Any] | None) -> None:
        g = dict(global_cfg or {})
        tolerance = g.get("slice_tolerance_min")
        self.tolerance = "" if tolerance is None else _number_text(tolerance)
        self.rows = []
        for name, body in _slice_entries(g.get("slices")):
            self._append(name, body)

    def renamed(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for row in self.rows:
            loaded, name = row["loaded"] or "", row["cells"][0].strip()
            if loaded and name and name != loaded:
                out[loaded] = name
        return out

    def follow_renames(self, omit: Any) -> Any:
        renames = self.renamed()
        if not renames or not isinstance(omit, Mapping) \
                or not isinstance(omit.get("slices"), list):
            return omit
        out = dict(omit)
        out["slices"] = [renames.get(name, name) if isinstance(name, str) else name
                         for name in omit["slices"]]
        return out

    def get_values(self) -> tuple[dict[str, Any], list[str]]:
        out: dict[str, Any] = {}
        problems: list[str] = []
        text = self.tolerance.strip()
        if text:
            value, ok = _slice_constant("number", text)
            if ok and value >= 0:
                out["slice_tolerance_min"] = value
            else:
                problems.append(f"slice_tolerance_min: the coverage tolerance is a number "
                                f"of minutes, 0 or more, not {text!r}")
        from .opto_qc import opto_constant_problems

        declared: dict[str, Any] = {}
        for index, row in enumerate(self.rows):
            cells = [cell.strip() for cell in row["cells"]]
            name, start, end, own, others = cells[:5]
            extra = row["kept"]
            if not name:
                if any(cells) or extra.body or extra.constants:
                    problems.append(f"slices: row {index + 1} has no name")
                continue
            where = f"slices.{name}"
            if name in declared:
                problems.append(f"{where}: two Slices are named '{name}'")
                continue
            body: dict[str, Any] = {
                "start": _number_or_text(start) if start else 0,
                "end": "end" if end.lower() in slices_mod.OPEN_END_WORDS
                       else _number_or_text(end),
            }
            body["exclusion_group"] = own or name
            groups = _group_list(others)
            if groups:
                body["also_exclude"] = groups
            constants = dict(extra.constants)
            for (key, header, kind, _tip), cell in zip(_SLICE_CONSTANT_COLUMNS, cells[5:]):
                if not cell:
                    continue
                value, ok = _slice_constant(kind, cell)
                if not ok:
                    problems.append(f"{where}: {header} is {_SLICE_KIND_WORDS[kind]}, "
                                    f"not {cell!r}")
                    continue
                constants[key] = value
            problems += [f"{where}: {p}" for p in opto_constant_problems(
                {k: v for k, v in constants.items() if k in _SLICE_OPTO_KEYS})]
            if constants:
                body["constants"] = constants
            for key, value in extra.body.items():
                body.setdefault(key, value)
            declared[name] = body
        if declared:
            out["slices"] = declared
        return out, problems


def _spin_value(key: str, value: Any) -> int:
    """What a parameter's number box holds once *value* is set in it."""
    from .description import PARAM_RANGES

    try:
        number = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        raise DesignError(
            f"The design's params.{key} is {value!r}, which is not a number.  The "
            "Project design dialog cannot open this design either: correct it in the "
            "config it was read from.") from None
    low, high = PARAM_RANGES[key]
    return min(max(number, low), high)


class DesignForm:
    """The Project design dialog's values, as plain data.

    *where* is the folder the dialog's Directory field names, when it exists:
    a lab type is read from the copy beside its ``project.yaml`` first
    (ADR-0019).  Built, it holds what the dialog holds when it opens on a
    folder with nothing to read: the first type listed, and every field at
    its start.  :meth:`load_design` is ``_load_design``, :meth:`on_type_changed`
    is ``_on_type_changed`` and :meth:`build_design` is ``_build_design``.
    """

    def __init__(self, where: str | None = None) -> None:
        from .description import _PARAM_DEFAULTS, _PARAM_ORDER

        self.where = where
        self.type_names = [item.name for item in
                           experiment_types.available_experiment_types(where)]
        self.type_index = 0
        self.layout = _LAYOUTS[0]
        self.well_a = ""
        self.well_b = ""
        self.transform = True
        self.opto_index = 0
        self.facet_source_index = 0
        self.cutoffs = ""
        self.labels = ""
        self.exclusion = ""
        self.also_exclude = ""
        self.control_level = ""
        self.factors: list[tuple[str, str]] = []
        self.slices = SliceTable()
        defaults = _PARAM_DEFAULTS[2]
        self.params: dict[str, Any] = {key: defaults[key] for key in _PARAM_ORDER}
        self.constant_checks = {key: False for key, _l, _p in _CONSTANT_ROWS}
        self.constant_edits = {key: "" for key, _l, _p in _CONSTANT_ROWS}
        self.pr_switch_checks = {key: True for key, _l, _t in _PR_SWITCH_ROWS}
        self.pr_number_edits = {key: "" for key, _l, _t in (*_PR_NUMBER_ROWS, *_PR_BREAK_ROWS)}
        self.opto_switch_checks = {f.key: bool(OPTO_DEFAULTS.get(f.key))
                                   for f in OPTO_CONSTANT_FIELDS if f.group == "switch"}
        self.opto_number_edits = {f.key: "" for f in OPTO_CONSTANT_FIELDS if f.group != "switch"}
        self._loaded_constants: dict[str, Any] = {}
        self._loaded_omit: Any = None

    # ---- the boxes -------------------------------------------------------

    def type_name(self) -> str | None:
        return self.type_names[self.type_index] if self.type_names else None

    def experiment_type(self):
        try:
            return experiment_types.get_experiment_type(self.type_name(), self.where)
        except ValueError:
            return experiment_types.get_experiment_type(None)

    def chamber_layout(self) -> str:
        item = self.experiment_type()
        if item.chamber_layout is not None:
            return item.chamber_layout
        return self.layout or "two_well"

    def _find_type(self, name: str) -> int:
        return self.type_names.index(name) if name in self.type_names else -1

    @property
    def facet_source(self) -> str:
        return FACET_SOURCES[self.facet_source_index]

    @property
    def opto(self) -> Any:
        return _OPTO_VALUES[self.opto_index]

    def _load_params(self, values: Mapping[str, Any], chamber_size: int) -> None:
        """``ParamsForm.load_values`` in the global mode the dialog uses."""
        from .description import _PARAM_DEFAULTS, _PARAM_ORDER

        defaults = _PARAM_DEFAULTS.get(chamber_size, _PARAM_DEFAULTS[2])
        for key in _PARAM_ORDER:
            value = values[key] if key in values else defaults[key]
            if key == "pi_direction":
                if str(value) in ("left", "right"):
                    self.params[key] = str(value)
            elif key == "correct_for_dual_feeding":
                self.params[key] = bool(value)
            else:
                self.params[key] = _spin_value(key, value)

    # ---- _load_design ----------------------------------------------------

    def load_design(self, design_global: Mapping[str, Any] | None) -> None:
        g = dict(design_global or {})
        try:
            item = experiment_types.get_experiment_type(g.get("experiment_type"), self.where)
        except ValueError:
            item = experiment_types.get_experiment_type(None)
        self.type_index = max(self._find_type(item.name), 0)

        layout = item.chamber_layout or str(g.get("chamber_layout") or "two_well")
        self.layout = layout if layout in _LAYOUTS else _LAYOUTS[0]

        wells = g.get("well_names") or {}
        if not isinstance(wells, Mapping):
            raise DesignError(f"The design's well_names is {wells!r}; it is a mapping, "
                              "such as {A: sucrose, B: yeast}.")
        self.well_a = str(wells.get("A") or "")
        self.well_b = str(wells.get("B") or "")
        self.transform = bool(g.get("transform_licks", True))
        cutoffs = g.get("facet_cutoffs") or []
        self.cutoffs = ", ".join(str(c) for c in _iterable(cutoffs, "facet_cutoffs"))
        source = item.resolve_facet_source(g)
        self.facet_source_index = max(_index(FACET_SOURCES, source), 0)
        self.labels = ", ".join(str(v) for v in _iterable(g.get("facet_labels") or [],
                                                          "facet_labels"))
        self.exclusion = str(g.get("exclusion_group") or "")
        self.also_exclude = _group_text(g.get("also_exclude"))
        self.slices.load_values(g)
        self.control_level = str(g.get("control_level") or "")
        factors = g.get("experimental_design_factors") or {}
        if not isinstance(factors, Mapping):
            raise DesignError(f"The design's experimental_design_factors is {factors!r}; "
                              "it is a mapping of each factor to its levels.")
        self.factors = [(str(name), ", ".join(str(lv) for lv in levels)
                         if isinstance(levels, list) else str(levels))
                        for name, levels in factors.items()]

        chamber_size = 2 if layout == "two_well" else 1
        params = _form_params(g.get("params"))
        params.pop("chamber_size", None)
        self._load_params(params, chamber_size)
        constants = g.get("constants") or {}
        if not isinstance(constants, Mapping):
            raise DesignError(f"The design's constants is {constants!r}; it is a mapping "
                              "of each constant to its value.")
        self._loaded_constants = dict(constants)
        self._loaded_omit = g.get("omit")
        defaults = self.experiment_type().default_constants or {}
        for key in self.constant_edits:
            if key in constants:
                value = constants[key]
                enabled = value is not None
                text = "" if value is None else _float_text(value)
            else:
                enabled = defaults.get(key) is not None
                text = ""
            self.constant_checks[key] = enabled
            self.constant_edits[key] = text
        for key in self.pr_number_edits:
            value = constants.get(key)
            self.pr_number_edits[key] = "" if value is None else _float_text(value)
        for key in self.pr_switch_checks:
            self.pr_switch_checks[key] = _truthy(constants.get(key, True))
        for key in self.opto_number_edits:
            value = constants.get(key)
            self.opto_number_edits[key] = "" if value is None else _float_text(value)
        for key in self.opto_switch_checks:
            self.opto_switch_checks[key] = _truthy(
                constants.get(key, OPTO_DEFAULTS.get(key, False)))
        self.opto_index = _opto_index(g.get("optogenetics"))
        self.on_type_changed()

    # ---- _on_type_changed --------------------------------------------------

    def on_type_changed(self) -> None:
        item = self.experiment_type()
        if item.chamber_layout is not None:
            self.layout = item.chamber_layout if item.chamber_layout in _LAYOUTS \
                else _LAYOUTS[0]
        if getattr(item, "data_derived_facets", False):
            self.cutoffs = ""
        elif item.facets_fixed and item.facet_cutoffs:
            self.cutoffs = ", ".join(str(c) for c in item.facet_cutoffs)
        elif not self.cutoffs.strip() and item.facet_cutoffs:
            self.cutoffs = ", ".join(str(c) for c in item.facet_cutoffs)
        derived = bool(getattr(item, "data_derived_facets", False))
        if derived:
            self.labels = ", ".join(item.phase_labels)
        elif not self.labels.strip() and item.phase_labels:
            self.labels = ", ".join(item.phase_labels)
        self.apply_facet_widgets()
        defaults = item.default_constants or {}
        for key in self.constant_edits:
            value = defaults.get(key)
            if not self.constant_edits[key].strip():
                loaded = self._loaded_constants
                self.constant_checks[key] = (loaded[key] is not None if key in loaded
                                             else value is not None)
        for key, value in defaults.items():
            if key in self.constant_edits:
                continue
            if key in self.pr_number_edits and not self.pr_number_edits[key].strip():
                self.pr_number_edits[key] = _float_text(value)

    def apply_facet_widgets(self) -> None:
        if self.experiment_type().owns_facet_source:
            self.facet_source_index = max(_index(FACET_SOURCES, "cutoffs"), 0)

    # ---- _build_design -----------------------------------------------------

    def build_design(self) -> tuple[dict | None, list[str]]:
        """The ``design:`` the dialog's Save writes, or ``None`` and the
        message its Save shows instead."""
        item = self.experiment_type()
        chamber_size = 2 if self.chamber_layout() == "two_well" else 1

        facet_source = ("cutoffs" if item.owns_facet_source
                        else self.facet_source or "cutoffs")
        from_program = is_program_source(facet_source)
        cutoffs = None
        text = self.cutoffs.strip()
        if text and not item.facets_fixed and not from_program:
            try:
                cutoffs = [_number(v) for v in text.split(",") if v.strip()]
            except ValueError:
                return None, ["Facet cutoffs must be numbers, comma-separated."]

        constants: dict = {}
        type_defaults = item.default_constants or {}
        for key, label, _placeholder in _CONSTANT_ROWS:
            if chamber_size == 1 and key not in _EVERY_LAYOUT_KEYS:
                continue
            if not self.constant_checks[key]:
                if (type_defaults.get(key) is not None
                        or key in (self._loaded_constants or {})):
                    constants[key] = None
                continue
            text = self.constant_edits[key].strip()
            if not text:
                continue
            try:
                constants[key] = _number(text)
            except ValueError:
                return None, [f"{label} must be a number."]
        if _PR_KEYS & set(item.default_constants or {}):
            for key, checked in self.pr_switch_checks.items():
                constants[key] = checked
            for key, label, _tip in (*_PR_NUMBER_ROWS, *_PR_BREAK_ROWS):
                text = self.pr_number_edits[key].strip()
                if not text:
                    continue
                try:
                    constants[key] = _number(text)
                except ValueError:
                    return None, [f"{label} must be a number."]
        opto_on = self.opto is not False
        if opto_on:
            for key, checked in self.opto_switch_checks.items():
                if checked != bool(OPTO_DEFAULTS.get(key, False)):
                    constants[key] = checked
            for field in OPTO_CONSTANT_FIELDS:
                if field.group == "switch":
                    continue
                text = self.opto_number_edits[field.key].strip()
                if not text:
                    continue
                try:
                    constants[field.key] = _number(text)
                except ValueError:
                    return None, [f"{field.label} must be a number."]
        managed = _MANAGED_KEYS | (_OPTO_KEYS if opto_on else set())
        for key, value in self._loaded_constants.items():
            if key not in managed:
                constants.setdefault(key, value)

        wells = {}
        if chamber_size == 2:
            for key, value in (("A", self.well_a), ("B", self.well_b)):
                value = value.strip()
                if value:
                    wells[key] = value

        factors: dict[str, list[str]] = {}
        for name, levels in self.factors:
            name = name.strip()
            if name:
                factors[name] = [lv.strip() for lv in levels.strip().split(",") if lv.strip()]
        g = item.build_global(
            params=_layout_params(self.params, chamber_size),
            well_names=wells,
            constants=constants,
            factors=factors,
            facet_cutoffs=cutoffs,
            transform_licks=self.transform,
            facet_source=facet_source,
        )
        if item.chamber_layout is None:
            g["chamber_layout"] = self.chamber_layout()
        labels = [v.strip() for v in self.labels.split(",") if v.strip()]
        if getattr(item, "data_derived_facets", False) or from_program:
            labels = []
        if labels:
            n_cutoffs = len(g.get("facet_cutoffs") or item.facet_cutoffs or [])
            if len(labels) != n_cutoffs + 1:
                return None, [f"{n_cutoffs} cutoff(s) create {n_cutoffs + 1} phases — "
                              f"give {n_cutoffs + 1} names or none."]
            g["facet_labels"] = labels
        group = self.exclusion.strip()
        if group:
            g["exclusion_group"] = group
        others = _group_list(self.also_exclude)
        if others:
            g["also_exclude"] = others
        declared, slice_problems = self.slices.get_values()
        g.update(declared)
        level = self.control_level.strip()
        if level and item.definition is not None and item.definition.treatment_control:
            g["control_level"] = level
        opto = self.opto
        if isinstance(opto, bool):
            g["optogenetics"] = opto
        omit = self.slices.follow_renames(self._loaded_omit)
        if omit:
            g["omit"] = omit
        problems = (item.validate(g) + slice_problems
                    + slices_mod.slice_problems(g, item))
        if problems:
            ## The dialog shows them under one heading; a Job says each.
            return None, [f"This design is not valid: {problem}" for problem in problems]
        return {"global": g}, []


#: The params only a two-well chamber has: which well is A, and the
#: dual-feeding correction.  The dialog hides their rows on a single-well
#: layout (``ParamsForm.set_chamber_size``).
TWO_WELL_PARAMS = ("pi_direction", "correct_for_dual_feeding")


def _layout_params(params: Mapping[str, Any], chamber_size: int) -> dict:
    """The params the dialog's Save writes for *chamber_size*: on a
    single-well layout, none of the two-well ones, whose rows it hides and
    which neither the loader nor the analysis reads for one well."""
    return {key: value for key, value in params.items()
            if chamber_size == 2 or key not in TWO_WELL_PARAMS}


def _index(values, value) -> int:
    return values.index(value) if value in values else -1


def _iterable(value: Any, key: str):
    """What the dialog joins into a line edit: a list, or text letter by
    letter as Python iterates it.  Anything else stops the dialog too."""
    if isinstance(value, (list, tuple, str)):
        return value
    raise DesignError(f"The design's {key} is {value!r}; it is a list, such as [10, 70].")


def design_form(design_global: Mapping[str, Any] | None, where: str | None) -> DesignForm:
    """The dialog as **Initialize existing directory…** opens it on a folder
    whose design reads as *design_global*: built, prefilled, then the type's
    seeding run once more, as its constructor ends."""
    form = DesignForm(where)
    if design_global:
        form.load_design(design_global)
    form.on_type_changed()
    return form
