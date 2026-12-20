"""Migration checks for the Project overhaul (ADR-0005 through ADR-0008) and
for the Slices that brought separate windowed analyses back (ADR-0020).

There is no migration tool: the overhaul is a hard break, and this module is
the whole crossing.  It names each construct that no longer works and the form
that replaces it, so a config can be fixed by hand with the error in front of
you.  Nothing here writes to disk — orphaned output directories in particular
are only ever *reported*, because they may hold figures already published.

Consumed by ``pyflic lint``, which runs it beside the schema linter.

It also says what a run of each script would refuse (:func:`script_issues`,
the Lab Hub's batch plan, decision 3), so a mistyped step is found before an
overnight Batch Run, not in it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class MigrationIssue:
    severity: str      # "error" | "warning"
    message: str
    fix: str
    path: str | None = None

    def format(self) -> str:
        where = f"{self.path}: " if self.path else ""
        return f"{where}{self.severity}: {self.message}\n    fix: {self.fix}"


## The schema linter reports a block of the wrong shape (``global: must be a
## mapping``).  These checks read what they can of such a file and go on, so
## that ``pyflic lint`` gives every finding instead of stopping on one.
def _mapping(value) -> dict:
    """*value* if it is a mapping, else an empty one."""
    return value if isinstance(value, dict) else {}


def _items(value) -> list:
    """*value* if it is a list, else an empty one."""
    return value if isinstance(value, list) else []


def _load(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            return _mapping(yaml.safe_load(handle))
    except Exception:  # noqa: BLE001
        return {}


def check_config(config_path: Path, *, in_project: bool = False
                 ) -> list[MigrationIssue]:
    """Migration problems in one ``flic_config.yaml``."""
    from . import experiment_types
    from .yaml_config import PHYSICAL_DFM_KEYS, _normalize_param_overrides

    issues: list[MigrationIssue] = []
    rel = str(config_path)
    cfg = _load(config_path)
    global_cfg = _mapping(cfg.get("global"))

    # ---- experiment_type that is now a Chamber Layout (ADR-0007) --------
    raw_type = str(global_cfg.get("experiment_type") or "").strip()
    key = raw_type.lower().replace("-", "_").replace(" ", "_")
    if key in experiment_types.RETIRED_AS_LAYOUT:
        layout = "single_well" if "single" in key else "two_well"
        issues.append(MigrationIssue(
            "error",
            f"experiment_type: {raw_type} is no longer an experiment type — "
            f"it names a chamber layout",
            f"remove 'experiment_type' and set 'chamber_layout: {layout}' "
            f"under global: (this makes it a Custom Experiment, which is what "
            f"it always was)",
            rel))
        exp_type = experiment_types.get_experiment_type(None)
    else:
        try:
            exp_type = experiment_types.get_experiment_type(raw_type or None)
        except ValueError as err:
            issues.append(MigrationIssue(
                "error", str(err),
                "use one of the known experiment types, or remove the key for "
                "a Custom Experiment", rel))
            return issues
        for problem in exp_type.validate(global_cfg):
            issues.append(MigrationIssue(
                "error", problem,
                "delete the key — the experiment type owns it and derives its "
                "value (ADR-0007)", rel))

    # ---- chamber_size on an untyped config -----------------------------
    params = _mapping(global_cfg.get("params") or global_cfg.get("parameters"))
    if exp_type.layout_free and params.get("chamber_size") is not None:
        try:
            layouts = ["single_well" if int(params["chamber_size"]) == 1
                       else "two_well"]
        except (TypeError, ValueError):
            layouts = ["single_well", "two_well"]
        issues.append(MigrationIssue(
            "warning",
            "params.chamber_size is derived from the chamber layout now",
            "replace it with "
            + " or ".join(f"'chamber_layout: {layout}'" for layout in layouts)
            + " under global:", rel))

    # ---- per-DFM analysis overrides inside a Project (ADR-0005) ---------
    if in_project:
        if cfg.get("global"):
            issues.append(MigrationIssue(
                "warning",
                "this member states its own global: block",
                "delete it and inherit the project design, or make sure every "
                "key matches the design exactly — a mismatch is a load error",
                rel))
        for node in _items(cfg.get("dfms")):
            if not isinstance(node, dict):
                continue
            over = _mapping(node.get("params") or node.get("parameters"))
            ## The keys alone: a value the loader would refuse is the schema
            ## linter's to report.
            illegal = sorted(set(_normalize_param_overrides(dict.fromkeys(over)))
                             - PHYSICAL_DFM_KEYS)
            if illegal:
                issues.append(MigrationIssue(
                    "error",
                    f"DFM {node.get('id')} overrides analysis params {illegal}",
                    f"move them to the project design; only "
                    f"{sorted(PHYSICAL_DFM_KEYS)} may vary per DFM", rel))

    # ---- Script windows retired by Slices (ADR-0020) -------------------
    issues += script_window_issues(_items(cfg.get("scripts")), rel)

    # ---- What a run of each Experiment Script would refuse -------------
    issues += script_issues(_items(cfg.get("scripts")), rel, level="experiment",
                            holder=config_path.name, same_name="warning")

    # ---- Experiment Scripts named 'batch' (ADR-0006) -------------------
    for script in _items(cfg.get("scripts")):
        if isinstance(script, dict) and \
                str(script.get("name", "")).strip().lower() == "batch":
            issues.append(MigrationIssue(
                "warning",
                "an Experiment Script named 'batch' no longer has special "
                "meaning — subdir-batch mode is retired",
                "rename it (a Batch Run now executes a *Project* Script named "
                "by batch.yaml, one level up)", rel))
    return issues


def _window(holder: dict) -> tuple[float, float] | None:
    """The start/end a step or script states, or ``None`` for none (or the
    whole recording, ``0``/``0``)."""
    try:
        start = float(holder.get("start") or 0.0)
        end = float(holder.get("end") or 0.0)
    except (TypeError, ValueError):
        return None
    return None if (start, end) == (0.0, 0.0) else (start, end)


def _slice_example(start: float, end: float) -> str:
    from .slices import tidy_minute as tidy

    stop = "end" if end <= 0 else tidy(end)
    name = f"m{tidy(start)}_{stop}".replace(".", "p")
    return f"{name}: {{start: {tidy(start)}, end: {stop}}}"


def script_window_issues(scripts, rel: str | None = None) -> list[MigrationIssue]:
    """A step or script stating ``start``/``end`` (ADR-0020): retired, and
    skipped when it runs.  Each names the Slice that analyses those minutes on
    their own, as the old ``analysis_<start>_<end>/`` runs did."""
    issues: list[MigrationIssue] = []
    for script in scripts:
        if not isinstance(script, dict):
            continue
        name = str(script.get("name") or "?")
        windows: list[tuple[float, float]] = []
        if (w := _window(script)) is not None:
            windows.append(w)
        for step in _items(script.get("steps")):
            if isinstance(step, dict) and (w := _window(step)) is not None \
                    and w not in windows:
                windows.append(w)
        for start, end in windows:
            example = _slice_example(start, end)
            issues.append(MigrationIssue(
                "warning",
                f"script '{name}' states start/end ({start:g}, {end:g}): a script "
                f"window is retired, and a step that states one is skipped",
                f"declare a Slice under global: slices: (e.g. '{example}') and "
                f"name it with slice: on the steps or the script (ADR-0020)", rel))
    return issues


def script_issues(scripts, rel: str | None = None, *, level: str, holder: str,
                  same_name: str = "error") -> list[MigrationIssue]:
    """What a run of each script in *scripts* refuses before its first step:
    one error a problem, named as the run names it (an unknown action or
    setting, a value of the wrong kind or out of range, a required value left
    out, a step that is not a mapping, no steps).  *level* is
    ``"experiment"`` (a config's ``scripts:``, a Project's
    ``experiment_scripts:``) or ``"project"`` (``project.yaml``'s
    ``scripts:``); *holder* names the file or section holding them.

    A second script of one name is *same_name*: an error where a run refuses
    it (a Project's two lists), a warning in a member's config, where only
    the first can run.  What a Project Script's ``run_in_experiments`` names is
    checked when it runs, against the members.
    """
    from .script_editor.project_runner import validate_project_script
    from .script_editor.runner import validate_experiment_script

    kind = "Experiment Script" if level == "experiment" else "Project Script"
    issues: list[MigrationIssue] = []
    for script in scripts:
        name = script.get("name") if isinstance(script, dict) else None
        problems = (validate_experiment_script(script) if level == "experiment"
                    else validate_project_script(None, script))
        for problem in problems:
            issues.append(MigrationIssue(
                "error", f"{kind} '{name or '?'}' is not runnable: {problem}",
                "correct it in the Script Editor or in the YAML: a run refuses the "
                "whole script before its first step", rel))
    names = [str(s.get("name")) for s in scripts if isinstance(s, dict) and s.get("name")]
    for name in sorted({n for n in names if names.count(n) > 1}):
        issues.append(MigrationIssue(
            same_name,
            f"{holder} holds {names.count(name)} {kind}s named '{name}': only the "
            f"first can run", "rename the others", rel))
    return issues


def check_directory(directory: Path, *, in_project: bool = False
                    ) -> list[MigrationIssue]:
    """Migration problems in one Experiment Directory: its config, its extra
    YAMLs, and its orphaned output directories."""
    issues: list[MigrationIssue] = []
    rel = str(directory)

    ## A hidden file is no config: a Mac writing to a share or a USB drive
    ## leaves a ``._flic_config.yaml`` beside the config, which Windows and
    ## Linux list.
    configs = sorted(p for p in directory.glob("*.yaml")
                     if p.name not in ("project.yaml", "batch.yaml",
                                       "plot_specs.yaml", "experiment_type.yaml",
                                       ## Names the recording's config (ADR-0031).
                                       "flic_member.yaml")
                     and not p.name.startswith("."))
    configs += sorted(p for p in directory.glob("*.yml") if not p.name.startswith("."))
    canonical = directory / "flic_config.yaml"

    if len(configs) > 1:
        others = ", ".join(p.name for p in configs if p != canonical)
        issues.append(MigrationIssue(
            "error",
            f"{len(configs)} config YAMLs in one directory ({others} beside "
            f"flic_config.yaml) — an Experiment Directory holds exactly one",
            "keep one as flic_config.yaml and move the others into their own "
            "Experiment Directories; this cannot be automated because only "
            "you know which is canonical", rel))
    elif configs and not canonical.exists():
        issues.append(MigrationIssue(
            "error",
            f"the config is named {configs[0].name}, not flic_config.yaml",
            "rename it to flic_config.yaml", rel))

    for entry in sorted(directory.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name.endswith("_results"):
            issues.append(MigrationIssue(
                "warning",
                f"{entry.name}/ is an orphaned output directory — outputs go "
                f"to analysis/ now",
                "move anything you still need, then delete it; pyFLIC will "
                "never touch it", rel))
        elif entry.name.startswith(("analysis_", "qc_")):
            ## The window the folder was named after, when it says one: the
            ## Slice that analyses those minutes on their own again.
            match = re.fullmatch(r"(?:analysis|qc)_(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)",
                                 entry.name)
            slice_fix = ""
            if match:
                slice_fix = (f"to analyse those minutes on their own again, with "
                             f"their own exclusions, declare a Slice under global: "
                             f"slices: (e.g. '{_slice_example(float(match[1]), float(match[2]))}', "
                             f"ADR-0020); for the same windows as columns, ")
            issues.append(MigrationIssue(
                "warning",
                f"{entry.name}/ is an orphaned windowed output directory — a "
                f"time window is a Facet column or a Slice now (ADR-0008, ADR-0020)",
                f"{slice_fix}set 'facet_cutoffs' under global: to get the same "
                f"windows as columns in feeding_summary_facet.csv; pyFLIC never "
                f"reads, moves or deletes it", rel))
        elif entry.name == ".pyflic_cache":
            issues.append(MigrationIssue(
                "warning",
                ".pyflic_cache/ entries predate the facet change and will not "
                "be reused",
                "run 'pyflic clear-cache' on this directory to reclaim the "
                "space (correctness is unaffected — the keys simply miss)",
                rel))

    if canonical.exists():
        issues += check_config(canonical, in_project=in_project)
    return issues


def check_tree(root: Path) -> list[MigrationIssue]:
    """Migration problems anywhere under *root*, dispatching on marker files."""
    from .project import is_experiment_dir, is_project_dir

    issues: list[MigrationIssue] = []
    root = Path(root)

    if is_project_dir(root):
        meta = _load(root / "project.yaml")
        if not _mapping(meta.get("design")).get("global"):
            issues.append(MigrationIssue(
                "warning",
                "project.yaml has no design.global section, so members are "
                "validated against each other instead of against an authority",
                "add a design: global: block naming the shared settings "
                "(ADR-0005)", str(root)))
        ## The Experiment as a factor: true or false, or the Project will
        ## not load.
        from labkit.project import experiment as shared_experiment

        try:
            shared_experiment.is_on(meta)
        except ValueError as err:
            issues.append(MigrationIssue(
                "error", f"project.yaml: {err}, so the Project will not load",
                f"write {shared_experiment.OPTION}: true (the default) or "
                f"{shared_experiment.OPTION}: false, or tick or untick Treat each "
                "experiment as a factor in Project design…", str(root)))
        ## The central Experiment Scripts the Members share.
        issues += script_window_issues(_items(meta.get("experiment_scripts")),
                                       str(root / "project.yaml"))
        ## What a run of each would refuse, at its own level.
        issues += script_issues(_items(meta.get("experiment_scripts")),
                                str(root / "project.yaml"), level="experiment",
                                holder="experiment_scripts:")
        issues += script_issues(_items(meta.get("scripts")), str(root / "project.yaml"),
                                level="project", holder="project.yaml")
        for entry in sorted(root.iterdir()):
            if entry.is_dir() and is_experiment_dir(entry):
                issues += check_directory(entry, in_project=True)
        return issues

    if is_experiment_dir(root) or any(root.glob("*.yaml")):
        return check_directory(root)

    ## Not itself an experiment: treat it as a Batch and check the Projects
    ## under it, so `pyflic lint` on a study folder does something useful.
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and is_project_dir(entry):
            issues += check_tree(entry)
    return issues
