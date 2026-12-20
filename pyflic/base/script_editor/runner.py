"""Headless executor for **Experiment Scripts**.

This is the one implementation of "run these steps against this experiment".
It used to live inside ``AnalysisHubWindow._build_script_task``, closed over UI
state, which meant the ``run_in_experiments`` bridge (ADR-0005) had no way to
reach it.  Extracted here it serves both: the Hub wraps it in a worker thread
and collects figures, a Project Script calls it once per Member.

Every step's action mirrors one entry in :mod:`pyflic.base.script_editor.actions`.
Adding an action means adding it in both places.

A script is checked before its first step runs (:func:`validate_experiment_script`,
the Lab Hub's batch plan, decision 3): a step or a setting the catalogue does not
know, a value of the wrong kind or out of its range, a required value left out,
a step that is not a mapping, a script with no steps.  A step the experiment
cannot answer (a two-well step on a one-well recording) is not refused: it is
skipped with a line in the log, so that a central script broadcast across
members of mixed shape does what it can.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from ..utils import write_result_csv

#: Steps whose action is gated on the Chamber Layout rather than the
#: Experiment Type (ADR-0007).  ``requires_layout`` on the Action carries the
#: same information for the editor; this is the runtime half.
_LAYOUT_GATED = {"plot_well_comparison", "transition_matrix"}
_PR_GATED = {"plot_breaking_point", "paired_yoked_diff", "breaking_point",
             "plot_pr_cumulative_diff", "plot_pr_cumulative_licks",
             "plot_pr_still_responding",
             "pr_light_qc", "plot_pr_light_events", "plot_pr_resting_level"}
#: Steps that need an optogenetic experiment, of any type (optogenetics: yes,
#: or auto with a Program.txt or light data).
_OPTO_GATED = {"opto_light_qc", "plot_opto_light", "light_summary"}

#: Steps before which the ``constants:`` cutoffs are not applied (the batch
#: plan's decision 9: every other step reads the design as the cutoffs leave
#: it, as Run analysis does, whatever ran before it):
#:
#: * ``load``, which does nothing, and ``remove_chambers``, which the help
#:   puts first, so the cutoffs see the design it leaves;
#: * the QC steps, which describe the recording as it was loaded;
#: * the three that apply the cutoffs themselves, with their own log line.
_BEFORE_THE_CUTOFFS = {
    "load", "remove_chambers",
    "run_qc", "opto_light_qc", "plot_opto_light", "pr_light_qc",
    "plot_pr_light_events", "plot_pr_resting_level", "plot_program_timeline",
    "basic_analysis", "run_analysis", "run_plots",
}


def _as_list(value) -> list:
    """A ``list_str`` / ``list_float`` step parameter as a list.  The Script
    Editor stores a parameter nobody edited as its default text
    (``"Licks, Events, MedDuration"``), and a hand-written script may do the
    same: a string is split on commas, never iterated letter by letter."""
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [v for v in value if not (isinstance(v, str) and not v.strip())]
    return [value]


def _number(step: dict, key: str, default: float) -> float:
    """Setting *key* as a number, or *default* when the step leaves it out or
    blank: a hand-written ``binsize:`` with nothing after it is the default,
    as the help says, not ``float(None)`` (the batch audit's D11)."""
    from .actions import is_blank

    raw = step.get(key)
    return float(default) if is_blank(raw) else float(raw)


def _whole(step: dict, key: str, default: int) -> int:
    """Setting *key* as a whole number, or *default* when left out or blank."""
    from .actions import is_blank

    raw = step.get(key)
    return int(default) if is_blank(raw) else int(float(raw))


def _text(step: dict, key: str, default: str) -> str:
    """Setting *key* as text, or *default* when left out or blank: a blank
    ``group:`` is the script's name, never the text ``"None"``."""
    from .actions import is_blank

    raw = step.get(key)
    return str(default) if is_blank(raw) else str(raw).strip()


class ScriptContext:
    """Everything a run needs that is not the script itself.

    Defaults are the headless ones; the Hub overrides them with its spinbox
    values so a script run from the UI behaves exactly as before.
    """

    def __init__(self, *, binsize: float = 30.0, parallel: bool = True,
                 exclusion_group: str | None = None,
                 loader: Callable[..., Any] | None = None,
                 log: Callable[[str], None] | None = None):
        self.binsize = float(binsize)
        self.parallel = bool(parallel)
        self.exclusion_group = exclusion_group
        self.loader = loader
        self._log = log

    def log(self, message: str) -> None:
        if self._log is not None:
            self._log(message)
        else:
            print(message, flush=True)


def _slice_param(value, default: str | None = None) -> str | None:
    """A ``slice:`` parameter as a Slice name, or *default* when blank."""
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


def _save_figure(fig, path: Path, log) -> None:
    """Save a plotnine ggplot or a matplotlib Figure to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(fig, "save"):
        fig.save(str(path), dpi=300, verbose=False)
    else:
        fig.savefig(str(path), dpi=300, bbox_inches="tight")
    log(f"Wrote: {path}")


class _Outputs:
    """The files a script's steps wrote, so that a step writing over an
    earlier step's file says so (the batch audit's D18).

    A file's name carries the metric, not the mode, the bin or the window, so
    two ``plot_binned`` steps of one metric write one file.  The Project's
    pooling, the Selection's outputs and the Jobs read the files by those
    names, so the names stay, and the log says what was replaced."""

    def __init__(self, log: Callable[[str], None]):
        self._log = log
        self._by_path: dict[str, tuple[int, str]] = {}
        #: ``(index, action)`` of the step running now.
        self.step: tuple[int, str] = (0, "")

    def wrote(self, path, detail: str = "") -> None:
        """Say ``Wrote: <path>`` and note it."""
        self._log(f"Wrote: {path}{detail}")
        self.add(path)

    def add(self, *paths) -> None:
        """Note files this step wrote, saying which replace an earlier step's."""
        earlier: dict[tuple[int, str], list[str]] = {}
        for path in paths:
            if path is None:
                continue
            key = os.path.normcase(os.path.abspath(str(path)))
            before = self._by_path.get(key)
            if before is not None and before[0] != self.step[0]:
                earlier.setdefault(before, []).append(Path(path).name)
            self._by_path[key] = self.step
        for (index, action), names in earlier.items():
            self._log(f"[Note] this step replaces {', '.join(names)}, which step "
                      f"{index} ({action}) of this script wrote.")


def validate_experiment_script(script) -> list[str]:
    """What a run of Experiment Script *script* refuses, as lines that name
    each step; empty when it can run.

    The catalogue (:mod:`.actions`) is the authority: a step or a setting it
    does not know (``slice`` is a setting of every step, and the retired
    ``start``, ``end`` and ``plot_breaking_point``'s ``config`` still run), a
    value of the wrong kind or out of its choices or range, a required value
    left out, a step that is not a mapping, and a script with no steps.  A
    step the experiment cannot answer is not a problem here: it is skipped
    with a line when it runs.
    """
    from .actions import EXPERIMENT_REGISTRY, script_problems
    from .project_actions import PROJECT_ACTIONS_BY_NAME

    def elsewhere(name: str) -> str:
        if name in PROJECT_ACTIONS_BY_NAME:
            return (" — that is a Project Script's action: put it in a Project "
                    "Script, which runs this script in every member with "
                    "run_in_experiments")
        return ""

    return script_problems(script, EXPERIMENT_REGISTRY, unknown_hint=elsewhere)


def run_experiment_script(
    experiment,
    script: dict,
    *,
    context: ScriptContext | None = None,
    log: Callable[[str], None] | None = None,
) -> list[tuple[str, Any]]:
    """Run *script* against a loaded *experiment*.

    Returns ``[(title, figure), ...]`` for whatever the script drew, so the Hub
    can show them; a headless caller simply ignores the return value — the
    figures are on disk either way.

    The script is checked first (:func:`validate_experiment_script`), and a
    script with a problem raises :class:`ValueError` naming every one before
    any step runs.

    A step gated on a Chamber Layout or Experiment Type the experiment does not
    have is **skipped with a log line**, never an error: a central Experiment
    Script broadcast across members of mixed shape should do what it can.

    The ``constants:`` cutoffs are applied before the first step that reads
    the design (every step but those in ``_BEFORE_THE_CUTOFFS``), once per
    loaded experiment, as Run analysis applies them.

    A step works on the Slice its ``slice:`` names, or the script's
    (ADR-0020), loaded once the way *experiment* was; with neither, on
    *experiment* itself.  ``run_qc``, ``run_analysis`` and ``run_plots``
    without a Slice run the whole recording and every Slice the Selection
    keeps, as the Hub's buttons do.  The ``start``/``end`` a step once took
    are retired: a step that still states a window is skipped with a log line
    naming the Slice to declare, never run over a window nothing records.
    """
    from .actions import EXPERIMENT_REGISTRY

    problems = validate_experiment_script(script)
    if problems:
        name = script.get("name") if isinstance(script, dict) else None
        raise ValueError(f"Experiment Script '{name or '(unnamed)'}' is not runnable:\n  - "
                         + "\n  - ".join(problems))

    ctx = context or ScriptContext(log=log)
    if log is not None:
        ctx._log = log
    steps = script.get("steps") or []
    script_name = str(script.get("name") or "general")
    figures: list[tuple[str, Any]] = []
    script_slice = _slice_param(script.get("slice"))
    outputs = _Outputs(ctx.log)

    def window_for(step: dict) -> tuple[float, float]:
        ## What a pre-Slice script asked for: a step's start/end, else the
        ## script's.  (0, 0) is the whole of whatever is loaded.
        def value(key: str) -> float:
            raw = step.get(key, script.get(key))
            try:
                return float(raw or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return value("start"), value("end")

    slice_cache: dict[str | None, Any] = {}

    def experiment_for(name: str | None):
        """The experiment a step with Slice *name* works on, or ``None``
        when the recording does not cover the Slice."""
        from .. import slices as _slices

        if name is None or name == getattr(experiment, "slice_name", None):
            return experiment
        if name not in slice_cache:
            try:
                slice_cache[name] = experiment.load_slice(name)
            except _slices.SliceNotCovered as err:
                if experiment.experiment_dir is not None:
                    _slices.record_not_covered(experiment.experiment_dir, err)
                ctx.log(f"Slice {name}: not covered, left out ({err.reason})")
                slice_cache[name] = None
        return slice_cache[name]

    def save(fig, path: Path) -> None:
        _save_figure(fig, path, lambda _message: None)
        outputs.wrote(path)

    from .. import analytics
    from ..metrics import METRIC_DEFAULT_MODE
    from ..hedonic_experiment import HedonicFeedingExperiment
    from ..progressive_ratio_experiment import ProgressiveRatioExperiment
    from ..two_well_experiment import TwoWellExperiment

    for index, step in enumerate(steps, start=1):
        action = EXPERIMENT_REGISTRY.action_name(step)
        rm = (0.0, 0.0)
        outputs.step = (index, action)
        ctx.log(f"\n[Script step {index}/{len(steps)}] {action}")

        window = window_for(step)
        if window != (0.0, 0.0):
            if action == "load":
                ctx.log(f"[Note] start/end {window} on load are retired and change "
                        f"nothing (ADR-0020); declare a Slice and name it with slice:.")
            else:
                end = f"{window[1]:g}" if window[1] > 0 else "end"
                ctx.log(f"[Skip] {action}: start/end {window} are retired (ADR-0020). "
                        f"Declare a Slice with start: {window[0]:g}, end: {end} under "
                        f"global: slices: and name it with slice: on the step or the script.")
                continue
        for key in sorted(EXPERIMENT_REGISTRY.retired_for(action) - {"start", "end"}):
            if key in step:
                ctx.log(f"[Note] {key} on {action} is retired and changes nothing.")

        step_slice = _slice_param(step.get("slice"), script_slice)
        exp = experiment_for(step_slice)
        if exp is None:
            ctx.log(f"[Skip] {action}: the recording does not cover Slice {step_slice}.")
            continue
        if step_slice is not None:
            ctx.log(f"(Slice {step_slice})")

        if action in _LAYOUT_GATED and not isinstance(exp, TwoWellExperiment):
            ctx.log(f"[Skip] {action} requires a two-well chamber layout.")
            continue
        if action in ("weighted_duration", "plot_hedonic") \
                and not isinstance(exp, HedonicFeedingExperiment):
            ctx.log(f"[Skip] {action} requires a Hedonic experiment.")
            continue
        if action in _PR_GATED and not isinstance(exp, ProgressiveRatioExperiment):
            ctx.log(f"[Skip] {action} requires a Progressive Ratio experiment.")
            continue
        if action in _OPTO_GATED and not getattr(exp, "is_optogenetic", False):
            ctx.log(f"[Skip] {action} needs an optogenetic experiment (optogenetics: "
                    f"yes, or a data/Program.txt or light data).")
            continue

        if action not in _BEFORE_THE_CUTOFFS:
            from ..run_selection import apply_auto_removal

            outputs.add(apply_auto_removal(exp, ctx.log))

        analysis_dir = exp.analysis_dir

        if action == "load":
            ## Already loaded by the caller. Kept as a no-op so existing
            ## scripts (which all start with `load`) run unchanged.
            ctx.log("Experiment already loaded.")

        elif action == "remove_chambers":
            from ..exclusions import read_exclusions

            group = _text(step, "group", script_name)
            group_excl = read_exclusions(exp.experiment_dir).get(group, {})
            if not group_excl:
                ctx.log(f"  No chambers listed for group '{group}' in "
                        f"remove_chambers.csv.")
            else:
                _exclude_group(exp, group, group_excl, ctx.log)

        elif action == "write_summary":
            outputs.wrote(exp.write_summary())

        elif action == "basic_analysis":
            written = exp.execute_basic_analysis(range_minutes=rm, skip_qc=True)
            outputs.add(*[path for key, path in (written or {}).items()
                          if key != "qc_dir" and isinstance(path, (str, Path))])

        elif action == "run_qc":
            ## The QC Set minus the Selection (ADR-0018): with nothing left
            ## out, the files write_qc_reports writes.  Without a Slice, the
            ## whole recording and every Slice the Selection keeps (ADR-0020).
            from ..run_selection import SELECTED, each_slice, run_qc

            for target in each_slice(exp, only=SELECTED if step_slice is None else step_slice,
                                     log=ctx.log):
                run = run_qc(target, log=ctx.log)
                outputs.add(*run.written)
                ctx.log(f"QC reports → {target.qc_report_dir}")

        elif action in ("run_analysis", "run_plots"):
            ## The Hub's Run analysis and Generate plots: the set minus the
            ## Selection, over the same Slices as run_qc.
            from ..run_selection import SELECTED, each_slice, run_analysis, run_plots

            bs = _number(step, "binsize", ctx.binsize)
            for target in each_slice(exp, only=SELECTED if step_slice is None else step_slice,
                                     log=ctx.log):
                if action == "run_analysis":
                    run = run_analysis(target, binsize_min=bs, log=ctx.log)
                else:
                    ## A Slice's figures come back titled with its name, so
                    ## the Hub shows the Slice it shows from the same step.
                    run = run_plots(target, metric=_text(step, "metric", "Licks"),
                                    binsize_min=bs, log=ctx.log)
                    figures.extend(run.figures)
                outputs.add(*run.written)

        elif action == "feeding_csv":
            outputs.wrote(exp.write_feeding_summary(range_minutes=rm))

        elif action == "facet_csv":
            path = exp.write_feeding_summary_facet()
            if path is None:
                ctx.log("Skipped — experiment is not faceted.")
            else:
                outputs.wrote(path)

        elif action == "binned_csv":
            bs = _number(step, "binsize", ctx.binsize)
            df = exp.binned_feeding_summary(binsize_min=bs, range_minutes=rm,
                                            save=True)
            ctx.log(f"Binned rows: {len(df)}")
            outputs.add(analysis_dir / "binned_feeding_summary.csv")

        elif action == "weighted_duration":
            ## It returns the table; the file it writes is this one.
            exp.weighted_duration_summary(save=True, range_minutes=rm)
            outputs.wrote(analysis_dir / "treatment_means.csv")

        elif action == "plot_feeding_summary":
            fig = exp.plot_feeding_summary(range_minutes=rm)
            save(fig, analysis_dir / "feeding_summary.png")
            figures.append(("Feeding Summary", fig))

        elif action in ("plot_binned", "plot_dot"):
            metric = _text(step, "metric", "Licks")
            mode = _text(step, "mode", METRIC_DEFAULT_MODE.get(metric, "total"))
            safe = metric.replace("/", "_")
            if action == "plot_binned":
                bs = _number(step, "binsize", ctx.binsize)
                fig = exp.plot_binned_metric_by_treatment(
                    metric=metric, two_well_mode=mode, binsize_min=bs,
                    range_minutes=rm)
                save(fig, analysis_dir / f"binned_{safe}.png")
                figures.append((f"Binned: {metric}", fig))
            else:
                fig = exp.plot_dot_metric_by_treatment(
                    metric=metric, two_well_mode=mode, range_minutes=rm)
                save(fig, analysis_dir / f"dot_{safe}.png")
                figures.append((f"Dot: {metric}", fig))

        elif action == "plot_moving_window":
            metric = _text(step, "metric", "MedDuration")
            mode = _text(step, "mode", METRIC_DEFAULT_MODE.get(metric, "mean_ab"))
            fig = exp.plot_moving_window_metric_by_treatment(
                metric=metric, two_well_mode=mode,
                window_min=_number(step, "window", 60.0),
                step_min=_number(step, "step", 30.0), range_minutes=rm)
            safe = metric.replace("/", "_")
            save(fig, analysis_dir / f"moving_window_{safe}.png")
            figures.append((f"Moving window: {metric}", fig))

        elif action in ("plot_moving_median_chambers",
                        "plot_moving_median_treatment"):
            window = _number(step, "window", 60.0)
            mstep = _number(step, "step", 30.0)
            mode = _text(step, "mode", "mean_ab")
            if action == "plot_moving_median_chambers":
                fig = exp.plot_moving_median_duration_by_chamber(
                    window_min=window, step_min=mstep, two_well_mode=mode,
                    range_minutes=rm)
                name, title = ("moving_median_duration_chambers.png",
                               "Moving MedDuration: chambers")
            else:
                fig = exp.plot_moving_median_duration_by_treatment(
                    window_min=window, step_min=mstep, two_well_mode=mode,
                    range_minutes=rm)
                name, title = ("moving_median_duration_treatments.png",
                               "Moving MedDuration: treatments")
            save(fig, analysis_dir / name)
            figures.append((title, fig))

        elif action == "plot_well_comparison":
            metric = _text(step, "metric", "MedDuration")
            fig = exp.facet_plot_well_durations(metric=metric, range_minutes=rm)
            save(fig, analysis_dir / f"well_comparison_{metric}.png")
            figures.append((f"Well A vs B: {metric}", fig))

        elif action == "plot_hedonic":
            fig = exp.hedonic_feeding_plot(save=True, range_minutes=rm)
            ctx.log("Wrote hedonic feeding plot.")
            outputs.add(analysis_dir / "hedonic_feeding_plot.png")
            figures.append(("Hedonic Feeding Plot", fig))

        elif action == "plot_breaking_point":
            analysis_dir.mkdir(parents=True, exist_ok=True)
            for dfm_id in sorted(exp.dfms):
                fig = exp.plot_breaking_point_dfm(dfm_id)
                save(fig, analysis_dir / f"breaking_point_dfm{dfm_id}.png")
                figures.append((f"Breaking Point — DFM {dfm_id}", fig))

        elif action == "paired_yoked_diff":
            outputs.wrote(exp.write_paired_yoked_diff())

        elif action == "breaking_point":
            outputs.wrote(exp.write_breaking_point())
            if exp.simulated_yoked_enabled():
                outputs.wrote(exp.write_simulated_yoked_lights())
            ctx.log("\n".join(exp.breaking_point_lines()))

        elif action == "plot_pr_still_responding":
            fig = exp.plot_still_responding()
            save(fig, analysis_dir / "pr_still_responding.png")
            figures.append(("Still responding", fig))

        elif action == "plot_pr_cumulative_diff":
            bs = _number(step, "binsize", 1.0)
            outputs.wrote(exp.write_cumulative_diff(binsize_min=bs))
            fig = exp.plot_cumulative_diff(binsize_min=bs)
            save(fig, analysis_dir / "pr_cumulative_diff.png")
            figures.append(("Paired − yoked cumulative licks", fig))

        elif action == "plot_pr_cumulative_licks":
            bs = _number(step, "binsize", 1.0)
            for dfm_id in sorted(exp.dfms):
                fig = exp.plot_cumulative_licks_dfm(dfm_id, binsize_min=bs)
                save(fig, analysis_dir / f"pr_cumulative_licks_dfm{dfm_id}.png")
                figures.append((f"Training-aligned traces — DFM {dfm_id}", fig))

        elif action == "pr_light_qc":
            for path in exp.write_light_qc().values():
                outputs.wrote(path)
            lines = exp.light_qc_lines()
            ctx.log("\n".join(lines) if lines else "Light QC: every chamber group is ok.")

        elif action == "opto_light_qc":
            for path in exp.opto.write().values():
                outputs.wrote(path)
            lines = exp.opto.lines()
            ctx.log("\n".join(lines) if lines
                    else "Opto light QC: every linkage group is ok.")

        elif action == "light_summary":
            from ..light_summary import write as write_light_tables

            for path in write_light_tables(exp, range_minutes=rm).values():
                outputs.wrote(path)

        elif action == "plot_opto_light":
            bs = _number(step, "binsize", 10.0)
            out_dir = Path(exp.qc_dir) / "opto"
            for dfm_id in exp.opto.dfm_ids():
                fig = exp.opto.plot_dfm(dfm_id, binsize_min=bs)
                save(fig, out_dir / f"opto_light_dfm{dfm_id}.png")
                figures.append((f"Light explained by licks — DFM {dfm_id}", fig))

        elif action in ("plot_pr_light_events", "plot_pr_resting_level"):
            light_events = action == "plot_pr_light_events"
            stem = "pr_light_events" if light_events else "pr_resting_level"
            label = ("Licks per light event" if light_events
                     else "Sucrose Well resting level")
            for dfm_id in sorted(exp.dfms):
                fig = (exp.plot_light_events_dfm(dfm_id) if light_events
                       else exp.plot_resting_level_dfm(dfm_id))
                save(fig, analysis_dir / f"{stem}_dfm{dfm_id}.png")
                figures.append((f"{label} — DFM {dfm_id}", fig))

        elif action == "tidy_export":
            kind = _text(step, "kind", "feeding").lower()
            df = analytics.tidy_events(exp, kind=kind)
            out = analysis_dir / f"tidy_{kind}_events.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(df, out, index=False)
            outputs.wrote(out, f"  ({len(df)} bouts)")

        elif action == "bootstrap":
            ## The catalogue's default (param_default): PI on a two-well
            ## layout; a single-well one has no PI.
            metric = _text(step, "metric",
                           "PI" if isinstance(exp, TwoWellExperiment) else "Licks")
            ## A seed left blank draws a fresh one; left out, the default 0.
            seed = step.get("seed", 0)
            res = analytics.bootstrap_metric(
                exp, metric=metric, two_well_mode=_text(step, "mode", "total"),
                n_boot=_whole(step, "n_boot", 2000),
                ci=_number(step, "ci", 0.95), range_minutes=rm,
                seed=None if seed is None or str(seed).strip() == "" else int(float(seed)))
            out = analysis_dir / f"bootstrap_{metric}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(res.summary, out, index=False)
            outputs.wrote(out, f"\n{res.summary.to_string(index=False)}")

        elif action == "compare":
            metric = _text(step, "metric", "MedDuration")
            model = _text(step, "model", "aov")
            factors = step.get("factors")
            res = analytics.compare_treatments(
                exp, metric=metric, two_well_mode=_text(step, "mode", "A"),
                model=model,
                factors=tuple(_as_list(factors)) or None,
                range_minutes=rm)
            out = analysis_dir / f"compare_{metric}_{model}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(res.table, out, index=False)
            if res.posthoc is not None:
                posthoc = out.with_name(out.stem + "_posthoc.csv")
                write_result_csv(res.posthoc, posthoc, index=False)
                outputs.add(posthoc)
            outputs.wrote(out, f"\n{res.table.to_string(index=False)}")

        elif action == "light_phase_summary":
            df = analytics.light_phase_summary(exp)
            out = analysis_dir / "light_phase_summary.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(df, out, index=False)
            outputs.wrote(out, f"  ({len(df)} rows)")

        elif action == "param_sensitivity":
            param = _text(step, "parameter", "feeding_event_link_gap")
            values = [float(v) for v in _as_list(step.get("values"))]
            if not values:
                ## The check refuses it first; never a sweep of nothing.
                raise ValueError("param_sensitivity needs values: the numbers to sweep")
            res = analytics.parameter_sensitivity(
                exp, parameter=param, values=values, range_minutes=rm)
            out = analysis_dir / f"param_sensitivity_{param}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(res.grid, out, index=False)
            outputs.wrote(out, f"\n{res.grid.to_string(index=False)}")

        elif action == "transition_matrix":
            df = analytics.bout_transition_matrix(exp)
            out = analysis_dir / "bout_transition_matrix.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            write_result_csv(df, out, index=False)
            outputs.wrote(out, f"  ({len(df)} rows)")

        elif action == "plot_program_timeline":
            from ..program_timeline import plot_dfm, timeline_dfms, timeline_path

            ## Gated like the opto light QC, here rather than in _OPTO_GATED
            ## so the action stays one block.
            if not getattr(exp, "is_optogenetic", False):
                ctx.log(f"[Skip] {action} needs an optogenetic experiment (optogenetics: "
                        f"yes, or a data/Program.txt or light data).")
                continue
            ids = timeline_dfms(exp)
            if not ids:
                ctx.log("No DFM has a Program.txt section or firmware 4.0.0 Paradigm "
                        "columns: no Program timeline to draw.")
            bs = _number(step, "binsize", 10.0)
            for dfm_id in ids:
                fig = plot_dfm(exp, dfm_id, binsize_min=bs)
                save(fig, timeline_path(exp.qc_dir, dfm_id))
                figures.append((f"Program timeline — DFM {dfm_id}", fig))

        elif action == "pdf_report":
            from ..pdf_report import write_experiment_report

            metrics = _as_list(step.get("metrics")) or ("Licks", "Events", "MedDuration")
            path = write_experiment_report(
                exp, metrics=tuple(metrics),
                binsize_min=_number(step, "binsize", ctx.binsize),
                range_minutes=rm)
            outputs.wrote(path)

        else:
            ## The check refuses an unknown action before any step runs; one
            ## that reaches here is a step the catalogue lists and this
            ## runner lacks, and never a silent skip.
            raise ValueError(f"step {index}: the runner has no action {action!r}")

    return figures


def _exclude_group(exp, group: str, chambers_by_dfm: dict, log) -> None:
    """Take exclusion group *group*'s chambers out of *exp*'s design, and add
    them to what its load excluded (the batch audit's D6).

    The load's own group stays its group, and *group* joins it as one it
    also excludes (as a Slice's ``also_exclude`` does), so ``summary.txt``
    names both and counts every chamber, and a later run on the same member
    does not take this step's chambers for a change in ``remove_chambers.csv``.
    """
    from .. import slices
    from ..exclusions import read_exclusion_notes

    remove = {(int(dfm), int(chamber)) for dfm, chambers in chambers_by_dfm.items()
              for chamber in chambers}
    ## Each chamber's treatment, before the design forgets it, for the report.
    treatment_of = {(int(tc.dfm_id), int(tc.chamber_index)): name
                    for name, treatment in exp.design.treatments.items()
                    for tc in treatment.chambers}
    exp.excluded_treatments = {**(getattr(exp, "excluded_treatments", None) or {}),
                               **{key: treatment_of[key] for key in remove
                                  if key in treatment_of}}
    exp._remove_chambers_from_design(remove)
    for dfm_id, chambers in sorted(chambers_by_dfm.items()):
        log(f"  DFM {dfm_id}: removed chamber(s) {sorted(chambers)}")
    log(f"  Total: {len(remove)} chamber(s) removed (group '{group}').")

    def merged(before) -> dict[int, list[int]]:
        together: dict[int, set[int]] = {int(d): set(c) for d, c in (before or {}).items()}
        for dfm_id, chamber in remove:
            together.setdefault(dfm_id, set()).add(chamber)
        return {d: sorted(c) for d, c in sorted(together.items())}

    exp.excluded_chambers = merged(exp.excluded_chambers)
    if not exp.exclusion_group:
        exp.exclusion_group = group
    elif group not in slices.exclusion_groups(exp.exclusion_group, exp.also_exclude):
        exp.also_exclude = (*exp.also_exclude, group)
        if exp.exclusions_read is not None:
            exp.exclusions_read = merged(exp.exclusions_read)
    notes = read_exclusion_notes(exp.experiment_dir).get(group) or {}
    exp.exclusion_notes = {**notes, **(getattr(exp, "exclusion_notes", None) or {})}
    total = sum(len(chambers) for chambers in exp.excluded_chambers.values())
    log(f"  Excluded now: {total} chamber(s), group {exp.exclusion_groups_label()}.")
