"""Action catalogue for the Script Editor.

Every entry here mirrors one branch of the dispatch table in
the dispatch in :mod:`pyflic.base.script_editor.runner`.  This module is the
only place the parameter schema lives — the Palette, Canvas, Inspector, and
YAML preview all consume it.

Adding a new action involves:

1. Registering it in :mod:`pyflic.base.script_editor.runner` (the executor)
2. Appending an entry here (the editor)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

## Qt-free: lint (a Lookup) and a headless Batch Run read the catalogue.
## The windows that draw it import pyFLIC's choices for the UI kit
## (``pyflic.base.ui``) themselves.
from labkit.ui.theme import Category

# ---------------------------------------------------------------------------
# Metric catalogues (imported lazily to avoid cycles).
# ---------------------------------------------------------------------------

def _two_well_binned_metrics() -> list[tuple[str, str, str]]:
    from ..metrics import TWO_WELL_BINNED
    return list(TWO_WELL_BINNED)


def _single_well_binned_metrics() -> list[tuple[str, str, str]]:
    from ..metrics import SINGLE_WELL_BINNED
    return list(SINGLE_WELL_BINNED)


def _well_cmp_metrics() -> list[str]:
    from ..metrics import WELL_CMP_METRICS
    return list(WELL_CMP_METRICS)


def _metric_default_mode() -> dict[str, str]:
    from ..metrics import METRIC_DEFAULT_MODE
    return dict(METRIC_DEFAULT_MODE)


# ---------------------------------------------------------------------------
# Parameter schema — a tiny ad-hoc type system.
# ---------------------------------------------------------------------------

ParamType = Literal[
    "choice",     # fixed list of options
    "metric",     # binned-metric catalogue (two-well vs single-well aware)
    "well_metric",# well-comparison metric catalogue
    "float",      # number with optional unit
    "int",
    "bool",
    "string",
    "list_str",   # comma-separated list of strings
    "list_float", # comma-separated list of floats
]

#: What an action can require: a two-well Chamber Layout, or an Analysis
#: Module the experiment's type includes (ADR-0019).
Requires = Literal["two_well", "hedonic", "ratio"]


def capabilities_for(global_cfg: dict | None, where=None) -> frozenset[str] | None:
    """The ``requires`` keys an experiment answers to: ``two_well`` for a
    two-well layout, and the id of every Analysis Module its type includes.
    *global_cfg* is its ``global:`` (the Project's design for a Member) and
    *where* its directory, whose ``experiment_type.yaml`` a lab type is read
    from.  ``None`` when the type cannot be resolved."""
    from ..experiment_types import get_experiment_type

    g = global_cfg or {}
    try:
        etype = get_experiment_type(g.get("experiment_type"), where)
        layout = etype.resolve_chamber_layout(g)
    except ValueError:
        return None
    caps = set(etype.module_ids)
    if layout == "two_well":
        caps.add("two_well")
    return frozenset(caps)


def requirement_text(requires: str) -> str:
    """What *requires* asks of an experiment, in words."""
    if requires == "two_well":
        return "a two-well chamber layout"
    try:
        from ..analysis_modules import get_module

        return f"an experiment type with the {get_module(requires).title} module"
    except KeyError:
        return repr(requires)


def unmet(requires: str | None, capabilities) -> str | None:
    """Why an action that *requires* something cannot run with
    *capabilities* (:func:`capabilities_for`), or ``None`` when it can."""
    if not requires or requires in (capabilities or ()):
        return None
    return f"Requires {requirement_text(requires)}."


@dataclass(frozen=True)
class Param:
    """Declarative metadata for one step parameter."""

    key: str
    label: str
    type: ParamType
    note: str = ""
    default: Any = None
    choices: list[str] | None = None       # explicit choice list
    unit: str = ""                          # displayed after numeric inputs
    inheritable: bool = False               # a box that leaves it to the script
                                            # or the Hub ("use the script's Slice",
                                            # "use the Hub's Bin size", "leave unset")
    derived_from: str | None = None         # default derived from another key
    required: bool = False                  # needed: the step has no default
                                            # for it when it runs
    two_well_default: Any = None            # the default on a two-well layout,
                                            # where it differs (param_default)
    minimum: float | None = None            # a number's smallest value
    maximum: float | None = None            # a number's largest value


def param_default(p: Param, capabilities=None) -> Any:
    """*p*'s default for an experiment with *capabilities*
    (:func:`capabilities_for`): its ``two_well_default`` on a two-well
    layout, else its ``default``, which every layout has."""
    if p.two_well_default is not None and "two_well" in (capabilities or ()):
        return p.two_well_default
    return p.default


@dataclass(frozen=True)
class Action:
    """Declarative metadata for one action (one step kind)."""

    action: str                             # canonical string in YAML
    label: str                              # short human label
    blurb: str                              # one-line description for tiles
    icon: str                               # key from ui.icons._GLYPHS
    category: Category
    produces: Literal["figure", "csv", "pdf", "none"]
    params: list[Param] = field(default_factory=list)
    requires: Requires | None = None        # experiment-type gating
    notes: str = ""                         # longer help for the inspector


# ---------------------------------------------------------------------------
# Reusable param building blocks.
# ---------------------------------------------------------------------------

_SLICE = Param(
    key="slice", label="Slice", type="string",
    note="The Slice of the recording the step works on, by the name the "
         "design gives it (ADR-0020): its own clip, exclusions and outputs "
         "under slices/<name>/. Leave blank to inherit the script-level "
         "value, or, with none, the whole recording.",
    default=None, inheritable=True,
)
#: A bin's width, in minutes: the range of the Hub's Bin size box.
BIN_MINUTES = (0.5, 600.0)

_BINSIZE = Param(
    key="binsize", label="Bin size", type="float",
    note="Time-bin width in minutes.",
    default=None, unit="min", inheritable=True,
    minimum=BIN_MINUTES[0], maximum=BIN_MINUTES[1],
)
_MM_WINDOW = Param(
    key="window", label="Window", type="float",
    note="Sliding-window width in minutes.",
    default=60.0, unit="min", minimum=0.5,
)
_MM_STEP = Param(
    key="step", label="Step", type="float",
    note="Distance the window advances each step, in minutes.",
    default=30.0, unit="min", minimum=0.5,
)


# ---------------------------------------------------------------------------
# The catalogue.
# ---------------------------------------------------------------------------

ACTIONS: list[Action] = [
    # ── LOAD ─────────────────────────────────────────────────────────────
    Action(
        action="load",
        label="Load experiment",
        blurb="Does nothing: the member is loaded before a script runs. Kept so "
              "older scripts run unchanged.",
        icon="load", category=Category.LOAD, produces="none",
        params=[
            Param(key="parallel", label="Load DFMs in parallel", type="bool",
                  note="Changes nothing: the member is already loaded. Parallel "
                       "loading is on by default; turn it off with the Hub's "
                       "Load DFMs in parallel option.",
                  default=None, inheritable=True),
        ],
        notes="A step's slice: parameter, or the script's, chooses the Slice "
              "a step works on; the start and end this step once took are "
              "retired (ADR-0020).",
    ),
    Action(
        action="write_summary",
        label="Write summary",
        blurb="Write summary.txt capturing excluded chambers and experiment metadata.",
        icon="csv", category=Category.LOAD, produces="csv",
        notes="Writes experiment_dir/analysis/summary.txt with experiment metadata, "
              "design table, and any excluded chambers. Safe to call at any point "
              "in the script — e.g. right after remove_chambers.",
    ),
    Action(
        action="remove_chambers",
        label="Remove chambers",
        blurb="Apply chamber exclusions from remove_chambers.csv.",
        icon="remove", category=Category.LOAD, produces="none",
        params=[
            Param(key="group", label="Exclusion group", type="string",
                  note="Named exclusion group in remove_chambers.csv. "
                       "Defaults to the script name when left blank.",
                  default=None),
        ],
        notes="Reads remove_chambers.csv in the project directory and removes "
              "the chambers listed under the named group from the loaded "
              "experiment design.  Leave 'group' blank to use the script's "
              "own name as the group key.",
    ),

    # ── ANALYZE ──────────────────────────────────────────────────────────
    Action(
        action="basic_analysis",
        label="Basic analysis",
        blurb="Run the built-in feeding-summary analysis pipeline.",
        icon="basic", category=Category.ANALYZE, produces="none",
        params=[_SLICE],
    ),
    Action(
        action="run_qc",
        label="Run QC",
        blurb="The QC Set minus the Selection: QC reports and signal plots into qc/.",
        icon="qc", category=Category.QC, produces="none",
        params=[_SLICE],
        notes="What the Hub's Run QC runs: every item of the QC Set the "
              "experiment's global.omit.qc does not leave out — integrity "
              "report, data breaks, simultaneous feeding and bleeding matrices "
              "(two-well), the per-DFM Raw Signal, Baselined and Cumulative "
              "Licks plots the QC Viewer shows, the optogenetic light QC and "
              "Program timeline, and Progressive Ratio's light QC.  With "
              "nothing left out it writes what write_qc_reports writes.  "
              "Without a slice it runs the whole recording and every Slice "
              "global.omit.slices does not leave out, as the Hub does.",
    ),
    Action(
        action="run_analysis",
        label="Run analysis",
        blurb="The core, then the Analysis Set minus the Selection; the report last.",
        icon="basic", category=Category.ANALYZE, produces="csv",
        params=[_BINSIZE, _SLICE],
        notes="What the Hub's Run analysis runs, for the whole recording and "
              "every Slice global.omit.slices does not leave out (only the "
              "step's slice, when it names one).  The core always runs first: "
              "the auto-removal and removed_chambers.csv, summary.txt, "
              "feeding_summary.csv and, with Facets, feeding_summary_facet.csv.  "
              "Then every item of the Analysis Set the experiment's "
              "global.omit.analyses does not leave out (binned summary, event "
              "statistics, the light tables, the type's own tables), and the "
              "experiment report last.  summary.txt lists what was left out "
              "and what did not apply.  The bin size is the binned summary's "
              "and the report's.",
    ),
    Action(
        action="feeding_csv",
        label="Write feeding CSV",
        blurb="Dump the per-chamber feeding summary to a CSV file.",
        icon="csv", category=Category.ANALYZE, produces="csv",
        params=[_SLICE],
    ),
    Action(
        action="facet_csv",
        label="Write faceted feeding CSV",
        blurb="The per-chamber feeding summary for each Facet.",
        icon="csv", category=Category.ANALYZE, produces="csv",
        notes="Writes analysis/feeding_summary_facet.csv, which run_analysis "
              "also writes as part of its core.  Skipped with a log line when "
              "the experiment has no Facets.",
    ),
    Action(
        action="binned_csv",
        label="Write binned feeding CSV",
        blurb="Per-chamber feeding metrics binned over time.",
        icon="binned", category=Category.ANALYZE, produces="csv",
        params=[_BINSIZE, _SLICE],
    ),
    Action(
        action="weighted_duration",
        label="Write weighted-duration CSV",
        blurb="Weighted-duration summary (hedonic paradigm).",
        icon="weighted", category=Category.ANALYZE, produces="csv",
        requires="hedonic",
        params=[_SLICE],
        notes="Writes analysis/treatment_means.csv: per treatment and well, the "
              "chambers' median bout duration, plain and weighted by events.",
    ),
    Action(
        ## The action key stays ``tidy_export``: it is written into every
        ## script on disk, and the label is what people read, not what they
        ## type.  "Tidy" named the shape of the file; this names what is in
        ## it — one row per feeding or tasting event, with its own time,
        ## duration, licks and intensity.
        action="tidy_export",
        label="Event statistics",
        blurb="One row per individual event: time, duration, licks, intensity.",
        icon="tidy", category=Category.ANALYZE, produces="csv",
        params=[
            Param(key="kind", label="Event kind", type="choice",
                  choices=["feeding", "tasting"],
                  note="Which event class to export.",
                  default="feeding"),
            _SLICE,
        ],
    ),
    Action(
        action="bootstrap",
        label="Bootstrap CIs",
        blurb="Non-parametric bootstrap confidence intervals for a metric.",
        icon="bootstrap", category=Category.ANALYZE, produces="csv",
        params=[
            ## A single-well layout has no PI; the runner falls back the
            ## same way when a step names no metric.
            Param(key="metric", label="Metric", type="string",
                  note="Metric name (e.g. PI, Licks, MedDuration, Events). "
                       "PI by default on a two-well layout, Licks on a "
                       "single-well one, which has no PI.",
                  default="Licks", two_well_default="PI"),
            Param(key="mode", label="Mode", type="choice",
                  choices=["total", "A", "B", "diff"],
                  note="Two-well only: which well, their sum (total) or A − B "
                       "(diff), for a metric with an A and a B column.",
                  default="total"),
            Param(key="n_boot", label="Bootstrap iterations", type="int",
                  note="More = tighter CIs but slower.",
                  default=2000, minimum=1),
            Param(key="ci", label="CI level", type="float",
                  note="e.g. 0.95 for 95% confidence intervals.",
                  default=0.95, minimum=0.01, maximum=0.999),
            Param(key="seed", label="Random seed", type="int",
                  note="Optional — set for reproducibility.",
                  default=0, minimum=0),
            _SLICE,
        ],
    ),
    Action(
        action="compare",
        label="Compare treatments",
        blurb="ANOVA or linear mixed model across treatment groups.",
        icon="compare", category=Category.ANALYZE, produces="csv",
        params=[
            Param(key="metric", label="Metric", type="string",
                  note="Metric to compare across groups.",
                  default="MedDuration"),
            Param(key="mode", label="Mode", type="choice",
                  choices=["total", "A", "B", "mean_ab"],
                  note="Which well/aggregation.",
                  default="A"),
            Param(key="model", label="Statistical model", type="choice",
                  choices=["aov", "lmm"],
                  note="aov = analysis of variance; lmm = linear mixed model.",
                  default="aov"),
            Param(key="factors", label="Factors", type="list_str",
                  note="Optional comma-separated list of design factors to "
                       "include in the model.",
                  default=None),
            _SLICE,
        ],
    ),
    Action(
        action="light_phase_summary",
        label="Light-phase summary",
        blurb="Feeding summary split by light / dark phase.",
        icon="lightphase", category=Category.ANALYZE, produces="csv",
        params=[],
    ),
    Action(
        action="param_sensitivity",
        label="Parameter sensitivity sweep",
        blurb="Vary a detection parameter and record the effect on metrics.",
        icon="sensitivity", category=Category.ANALYZE, produces="csv",
        params=[
            Param(key="parameter", label="Parameter to sweep", type="choice",
                  choices=["feeding_event_link_gap", "feeding_threshold",
                           "feeding_minimum", "tasting_minimum",
                           "tasting_maximum", "feeding_minevents",
                           "tasting_minevents", "baseline_window_minutes",
                           "samples_per_second"],
                  note="Detection parameter to vary.",
                  default="feeding_event_link_gap"),
            Param(key="values", label="Values", type="list_float",
                  note="Comma-separated numeric values to sweep through.",
                  default=None, required=True),
            _SLICE,
        ],
    ),
    Action(
        action="transition_matrix",
        label="Bout transition matrix",
        blurb="Transition probabilities between bout types.",
        icon="transition", category=Category.ANALYZE, produces="csv",
        requires="two_well",
        params=[_SLICE],
    ),
    Action(
        action="pdf_report",
        label="Write PDF report",
        blurb="The experiment report: QC, the inference figures with statistics, appendices.",
        icon="pdf", category=Category.ANALYZE, produces="pdf",
        params=[
            Param(key="metrics", label="Metrics to include", type="list_str",
                  note="Comma-separated metric names, e.g. "
                       "Licks, Events, MedDuration.",
                  default="Licks, Events, MedDuration"),
            _BINSIZE, _SLICE,
        ],
    ),

    # ── PLOTS ────────────────────────────────────────────────────────────
    Action(
        action="run_plots",
        label="Generate plots",
        blurb="The Plot Set minus the Selection, each figure saved into analysis/.",
        icon="plot", category=Category.PLOTS, produces="figure",
        params=[
            Param(key="metric", label="Metric", type="metric",
                  note="The Chosen metric: the binned time course's and the "
                       "dot plot's.",
                  default="Licks"),
            _BINSIZE, _SLICE,
        ],
        notes="What the Hub's Generate plots runs: every item of the Plot Set "
              "the experiment's global.omit.plots does not leave out — the "
              "feeding summary, Well A vs B (two-well), the binned time course "
              "and dot plot of the metric, and the type's own figures — for the "
              "whole recording and every Slice global.omit.slices does not leave "
              "out (only the step's slice, when it names one).",
    ),
    Action(
        action="plot_feeding_summary",
        label="Feeding summary plot",
        blurb="Bar / jitter plot of per-chamber feeding metrics.",
        icon="feeding", category=Category.PLOTS, produces="figure",
        params=[_SLICE],
    ),
    Action(
        action="plot_binned",
        label="Binned time-course plot",
        blurb="Line plot of a metric binned over time, by treatment.",
        icon="binned", category=Category.PLOTS, produces="figure",
        params=[
            Param(key="metric", label="Metric", type="metric",
                  note="Which metric to plot.",
                  default="Licks"),
            Param(key="mode", label="Mode", type="choice",
                  choices=["total", "A", "B", "mean_ab"],
                  note="Which well/aggregation.",
                  default=None, derived_from="metric"),
            _BINSIZE, _SLICE,
        ],
    ),
    Action(
        action="plot_dot",
        label="Dot plot",
        blurb="Jittered dot plot of a (non-binned) metric by treatment.",
        icon="dot", category=Category.PLOTS, produces="figure",
        params=[
            Param(key="metric", label="Metric", type="metric",
                  note="Which metric to plot.",
                  default="Licks"),
            Param(key="mode", label="Mode", type="choice",
                  choices=["total", "A", "B", "mean_ab"],
                  note="Which well/aggregation.",
                  default=None, derived_from="metric"),
            _SLICE,
        ],
        notes="One point per chamber, mean ± SEM over each treatment. On a "
              "Progressive Ratio member it is instead one point per Chamber "
              "Group — the paired-minus-yoked difference in the metric, "
              "panelled by Facet — because pooling a paired fly with its own "
              "yoked control averages an effect with its control.",
    ),
    Action(
        action="plot_moving_window",
        label="Moving window metric (treatments)",
        blurb="Treatment mean ± SEM of any feeding metric over a sliding window.",
        icon="plot", category=Category.PLOTS, produces="figure",
        params=[
            Param(key="metric", label="Metric", type="metric",
                  note="Which metric to plot.",
                  default="MedDuration"),
            Param(key="mode", label="Mode", type="choice",
                  choices=["total", "A", "B", "mean_ab"],
                  note="Which well/aggregation.",
                  default=None, derived_from="metric"),
            _MM_WINDOW, _MM_STEP, _SLICE,
        ],
        notes="The moving-window counterpart to the binned plot: the same "
              "metric set, but values are computed over overlapping windows "
              "(see 'window'/'step') rather than disjoint bins, giving a "
              "smoother time course. Per-treatment mean ± SEM across chambers.",
    ),
    Action(
        action="plot_moving_median_chambers",
        label="Moving median duration (chambers)",
        blurb="Time-dependent median bout duration, one line per chamber, by treatment.",
        icon="binned", category=Category.PLOTS, produces="figure",
        params=[
            _MM_WINDOW, _MM_STEP,
            Param(key="mode", label="Mode", type="choice",
                  choices=["mean_ab", "A", "B"],
                  note="Two-well only: average wells A/B or pick one. "
                       "Ignored for single-well designs.",
                  default="mean_ab"),
            _SLICE,
        ],
        notes="Median feeding-bout duration computed over a sliding window "
              "(see 'window'/'step'), drawn as one trajectory per chamber and "
              "coloured by treatment. Not part of any standard analysis.",
    ),
    Action(
        action="plot_moving_median_treatment",
        label="Moving median duration (treatments)",
        blurb="Treatment mean ± SEM of the time-dependent median bout duration.",
        icon="plot", category=Category.PLOTS, produces="figure",
        params=[
            _MM_WINDOW, _MM_STEP,
            Param(key="mode", label="Mode", type="choice",
                  choices=["mean_ab", "A", "B"],
                  note="Two-well only: average wells A/B or pick one. "
                       "Ignored for single-well designs.",
                  default="mean_ab"),
            _SLICE,
        ],
        notes="Per-treatment mean (± SEM across chambers) of the sliding-window "
              "median feeding-bout duration at each time point. Not part of any "
              "standard analysis.",
    ),
    Action(
        action="plot_well_comparison",
        label="Well A vs B comparison",
        blurb="Side-by-side comparison of a metric for well A vs well B.",
        icon="well", category=Category.PLOTS, produces="figure",
        requires="two_well",
        params=[
            Param(key="metric", label="Metric", type="well_metric",
                  note="Which metric to compare.",
                  default="MedDuration"),
            _SLICE,
        ],
    ),
    Action(
        action="plot_hedonic",
        label="Hedonic feeding plot",
        blurb="Hedonic-specific feeding plot.",
        icon="feeding", category=Category.PLOTS, produces="figure",
        requires="hedonic",
        params=[_SLICE],
    ),
    Action(
        action="paired_yoked_diff",
        label="Paired − yoked difference table",
        blurb="Per chamber group, per Facet: paired minus yoked (progressive ratio).",
        icon="csv", category=Category.ANALYZE, produces="csv",
        requires="ratio",
        params=[],
        notes="Writes analysis/paired_yoked_diff.csv — one row per chamber "
              "group per Facet (Training, Test), the primary table for "
              "Progressive Ratio statistics.",
    ),
    Action(
        action="breaking_point",
        label="Breaking point table",
        blurb="Per chamber group: the paired fly's breaking point (progressive ratio).",
        icon="csv", category=Category.ANALYZE, produces="csv",
        requires="ratio",
        params=[],
        notes="Writes analysis/pr_breaking_point.csv — one row per chamber group: "
              "the lick-backed Test light events the paired fly completed before "
              "its first pause longer than pr_break_gap_min, the minute of the "
              "last one, whether the count is censored (still responding when the "
              "Test window ended) and the Test minutes it saw — and logs the table "
              "with its sensitivity to the gap.",
    ),
    Action(
        action="pr_light_qc",
        label="Light QC table",
        blurb="Per chamber group: did the paired fly earn its light? (progressive ratio)",
        icon="qc", category=Category.QC, produces="csv",
        requires="ratio",
        params=[],
        notes="Writes analysis/pr_light_qc.csv (one row per chamber group: "
              "training and Test light events, lick-free light events, the "
              "licks-per-event trend, the Sucrose Well resting level, flags and "
              "verdict) and analysis/pr_light_events.csv (one row per Test light "
              "event), and logs every flagged group.  Self-triggered light and "
              "implausible training fail a group, and with "
              "exclude_failed_pr_groups on (the default) auto-removal takes both "
              "of its chambers out.",
    ),
    Action(
        action="opto_light_qc",
        label="Opto light QC table",
        blurb="Per linkage group: was the light where the licks were? (optogenetic)",
        icon="qc", category=Category.QC, produces="csv",
        params=[],
        notes="Writes qc/opto/: opto_light_qc.csv (one row per linkage group: lit "
              "time, the unexplained light and the minute it began, what the "
              "emulated firmware trigger saw, flags and verdict), "
              "opto_light_intervals.csv, opto_light_events.csv and opto_program.csv "
              "(data/Program.txt as read), and logs every flagged group.  Runs on "
              "any optogenetic experiment, whatever its type: optogenetics: yes, or "
              "auto with a Program.txt or light data.  Skipped otherwise.",
    ),
    Action(
        action="plot_opto_light",
        label="Light explained by licks (QC)",
        blurb="Per DFM: lit time explained and unexplained by trigger-well licks.",
        icon="plot", category=Category.QC, produces="figure",
        params=[
            Param(key="binsize", label="Bin size", type="float", unit="min",
                  note="Width of the time bins.", default=10.0,
                  minimum=BIN_MINUTES[0], maximum=BIN_MINUTES[1]),
        ],
        notes="One column per linkage group: lit time per bin, explained by a "
              "trigger-well lick or touch within the light's decay and unexplained, "
              "and below it the time the emulated firmware trigger read the "
              "trigger wells above threshold with no lick (needs Program.txt).  "
              "Writes qc/opto/opto_light_dfm<id>.png.",
    ),
    Action(
        action="plot_pr_cumulative_diff",
        label="Cumulative difference curve",
        blurb="Paired − yoked cumulative licks since training end, by treatment.",
        icon="plot", category=Category.PLOTS, produces="figure",
        requires="ratio",
        params=[
            Param(key="binsize", label="Bin size", type="float", unit="min",
                  note="Resolution of the cumulative curve.", default=1.0,
                  minimum=BIN_MINUTES[0], maximum=BIN_MINUTES[1]),
        ],
        notes="Mean ± SEM per treatment across chamber groups, the individual "
              "group traces faint behind. Also writes "
              "analysis/pr_cumulative_diff.csv, which the Project pools for the "
              "timecourse_pr_diff figure.",
    ),
    Action(
        action="plot_pr_cumulative_licks",
        label="Training-aligned traces (QC)",
        blurb="Per DFM: paired and yoked cumulative licks since training end.",
        icon="plot", category=Category.PLOTS, produces="figure",
        requires="ratio",
        params=[
            Param(key="binsize", label="Bin size", type="float", unit="min",
                  note="Resolution of the cumulative curve.", default=1.0,
                  minimum=BIN_MINUTES[0], maximum=BIN_MINUTES[1]),
        ],
        notes="One panel per chamber group; light-on bins are drawn as points "
              "and lick-free light events as rings on the paired trace.  A QC "
              "figure, not a result: a group auto-removal took out stays in, "
              "its strip saying why.",
    ),
    Action(
        action="plot_pr_light_events",
        label="Licks per light event (QC)",
        blurb="Per DFM: sucrose licks credited to each Test light event.",
        icon="plot", category=Category.QC, produces="figure",
        requires="ratio",
        params=[],
        notes="One panel per chamber group.  A working progressive ratio "
              "climbs; lick-free light events are hollow red rings, the dashed "
              "line is the group's trend and the grey one the requirement "
              "estimated across the experiment.  Writes "
              "analysis/pr_light_events_dfm<id>.png.",
    ),
    Action(
        action="plot_pr_resting_level",
        label="Sucrose Well resting level (QC)",
        blurb="Per DFM: the paired Sucrose Well's raw level over the recording.",
        icon="plot", category=Category.QC, produces="figure",
        requires="ratio",
        params=[],
        notes="One panel per chamber group: the per-minute median raw signal of "
              "the paired chamber's Sucrose Well against the DFM's other Sucrose "
              "Wells, light onsets as a rug and training end dashed.  A well "
              "that creeps up while its light fires ever more often is a sensor, "
              "not a fly.  Writes analysis/pr_resting_level_dfm<id>.png.",
    ),
    Action(
        action="plot_breaking_point",
        label="Breaking-point plots",
        blurb="Per-DFM ΔLicks per light-on period since training end.",
        icon="plot", category=Category.PLOTS, produces="figure",
        requires="ratio",
        params=[],
        notes="One panel per chamber, the group's breaking point in the paired "
              "strip.  A dashed line marks the break (the last light event the "
              "breaking point counts), onsets past it are grey and lick-free "
              "light events hollow red.  Writes "
              "analysis/breaking_point_dfm<id>.png.",
    ),
    Action(
        action="plot_pr_still_responding",
        label="Still-responding curve",
        blurb="Fraction of paired flies reaching each ratio, by treatment.",
        icon="plot", category=Category.PLOTS, produces="figure",
        requires="ratio",
        params=[],
        notes="Kaplan-Meier: per treatment, the fraction of paired flies whose "
              "breaking point reached each ratio, a censored fly (still "
              "responding when its Test window ended) as a tick.  Writes "
              "analysis/pr_still_responding.png.",
    ),
    Action(
        action="plot_program_timeline",
        label="Program timeline",
        blurb="Per DFM: the Program Intervals, and each well's Phase, Activations and light.",
        icon="plot", category=Category.QC, produces="figure",
        params=[
            Param(key="binsize", label="Bin size", type="float", unit="min",
                  note="Width of the bins of each well's light heat strip.", default=10.0,
                  minimum=BIN_MINUTES[0], maximum=BIN_MINUTES[1]),
        ],
        notes="A band of Program Intervals coloured by Paradigm type and labelled by "
              "Paradigm name (with the Cycle of a repeating program), then one lane per "
              "well: its Acclimation (Phase A) shaded, its Activations as ticks and the "
              "share of each bin its LED was on, the chamber's Role in the label.  A "
              "firmware 4.0.0 recording draws it from its own Paradigm columns; an older "
              "one needs data/Program.txt, laid out by clock time, and shows OptoCol1 only.  "
              "Runs on any optogenetic experiment.  Writes "
              "qc/program/program_timeline_dfm<id>.png.",
    ),
    Action(
        action="light_summary",
        label="Light summary CSV",
        blurb="Per chamber and per well: what the light did (optogenetic)",
        icon="csv", category=Category.ANALYZE, produces="csv",
        params=[],
        notes="Writes the light table into analysis/: light_summary.csv (one row per "
              "chamber: lit time, Activations, Acclimation, Firmware Events and the "
              "Paradigm type's own measures, with the feeding summary's Treatment, "
              "factor and Role columns), light_wells.csv (one row per well) and, for "
              "a faceted experiment, their _facet variants.  Firmware 4.0.0 "
              "recordings read the firmware's own counts; older ones have the "
              "OptoCol1 light only.  Runs on any optogenetic experiment, whatever "
              "its type.  Skipped otherwise.",
    ),
]

class Registry:
    """The actions one script level offers, which the editor's palette,
    canvas and inspector read, and which a run checks a script against: an
    Experiment Script's (:data:`EXPERIMENT_REGISTRY`) or a Project Script's
    (``project_actions.PROJECT_REGISTRY``).  The levels never mix (ADR-0005).

    *always* are settings every step of the level takes, whether or not its
    action shows a field for them (``slice``, ADR-0020); *retired* are
    settings still read, by action (``None`` for every step), which a check
    lets pass; *fold_case* says the level's runner reads an action's name
    without regard to case; *unknown* is what a check calls an action the
    level does not know.
    """

    def __init__(self, actions, *, always=(), retired=None,
                 fold_case: bool = False, unknown: str = "unknown action") -> None:
        self.actions = tuple(actions)
        self._index = {a.action: a for a in self.actions}
        self.always = {p.key: p for p in always}
        self._retired = {key: frozenset(names) for key, names in (retired or {}).items()}
        self.fold_case = fold_case
        self.unknown = unknown

    def get(self, name: str):
        return self._index.get(name)

    def by_category(self) -> dict[Category, list]:
        """The actions grouped by category, preserving insertion order."""
        out: dict[Category, list] = {}
        for a in self.actions:
            out.setdefault(a.category, []).append(a)
        return out

    def action_name(self, step) -> str:
        """The action *step* names, read as the level's runner reads it."""
        raw = step.get("action") if isinstance(step, dict) else None
        if raw is None:
            return ""
        name = str(raw).strip()
        return name.lower() if self.fold_case else name

    def retired_for(self, action: str) -> frozenset[str]:
        """The retired settings a step of *action* may still carry."""
        return self._retired.get(None, frozenset()) | self._retired.get(action, frozenset())


EXPERIMENT_REGISTRY = Registry(
    ACTIONS, always=(_SLICE,), fold_case=True,
    ## start/end on any step are skipped with a line naming the Slice to
    ## declare (ADR-0020); plot_breaking_point's config was retired 2026-09-22.
    retired={None: ("start", "end"), "plot_breaking_point": ("config",)},
)


def get_action(name: str) -> Action | None:
    return EXPERIMENT_REGISTRY.get(name)


def actions_by_category() -> dict[Category, list[Action]]:
    """Return actions grouped by category, preserving insertion order."""
    return EXPERIMENT_REGISTRY.by_category()


# ---------------------------------------------------------------------------
# Metric helpers — bridge between a step's parameter schema and the
# layout-aware metric lists in pyflic.base.metrics.
# ---------------------------------------------------------------------------

def metric_choices(kind: str, is_two_well: bool) -> list[tuple[str, str]]:
    """Return [(display_label, metric_key), ...] for a metric-typed param."""
    if kind == "well_metric":
        return [(m, m) for m in _well_cmp_metrics()]
    catalogue = _two_well_binned_metrics() if is_two_well else _single_well_binned_metrics()
    return [(display, metric) for display, metric, _mode in catalogue]


def default_mode_for_metric(metric: str) -> str | None:
    return _metric_default_mode().get(metric)


# ---------------------------------------------------------------------------
# Step helpers.
# ---------------------------------------------------------------------------

def describe_step(step: dict[str, Any], registry: Registry | None = None) -> str:
    """Return a one-line chip summary used on canvas step cards.

    Non-None values from ``step`` (excluding ``action``) are rendered as
    ``key: value`` segments joined by ' · '.  *registry* is the script
    level's (the Experiment Script's by default).
    """
    action_name = step.get("action", "")
    act = (registry or EXPERIMENT_REGISTRY).get(action_name)
    if act is None:
        return "(unknown action)"
    parts: list[str] = []
    for p in act.params:
        if p.key not in step:
            continue
        v = step[p.key]
        if v is None or v == "":
            continue
        if isinstance(v, list):
            rendered = ", ".join(str(x) for x in v)
        elif isinstance(v, bool):
            rendered = "on" if v else "off"
        else:
            rendered = str(v)
        if p.unit:
            rendered = f"{rendered} {p.unit}"
        parts.append(f"{p.key}: {rendered}")
    return " · ".join(parts) if parts else "(no parameters)"


# ---------------------------------------------------------------------------
# The check a run makes before its first step (the Lab Hub's batch plan,
# decision 3), and the warnings a step card shows.
# ---------------------------------------------------------------------------

def is_blank(value) -> bool:
    """A value a step leaves blank, which means the setting's default: a
    hand-written ``binsize:`` with nothing after it, ``""`` or ``[]``."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return not value
    return False


def _as_number(value) -> float | None:
    """*value* as a finite number, or ``None``: a number or its text, never
    ``True``/``False``."""
    import math

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _items(value) -> list | None:
    """A list setting's items, from a list or from text split on commas; a
    lone number is a list of one.  ``None`` for anything else."""
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [item for item in value if not is_blank(item)]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [value]
    return None


def _shown(value) -> str:
    return repr(value) if isinstance(value, str) else str(value)


def setting_problem(p, value) -> str | None:
    """Why *value* is not one setting *p* takes, or ``None`` when it is (or is
    blank, which means *p*'s default)."""
    if is_blank(value):
        return None
    kind = p.type
    if kind == "bool":
        if not isinstance(value, bool):
            return f"{_shown(value)} is not true or false (write it without quotes)"
        return None
    if kind in ("int", "float"):
        number = _as_number(value)
        if number is None:
            return f"{_shown(value)} is not a number"
        if kind == "int" and not number.is_integer():
            return f"{_shown(value)} is not a whole number"
        low, high = getattr(p, "minimum", None), getattr(p, "maximum", None)
        if low is not None and number < low:
            return f"{_shown(value)} is below its smallest value, {low:g}"
        if high is not None and number > high:
            return f"{_shown(value)} is above its largest value, {high:g}"
        return None
    if kind in ("list_str", "list_float"):
        items = _items(value)
        if items is None or any(isinstance(item, (list, tuple, dict, set, bool))
                                for item in items):
            return f"{_shown(value)} is not a list (write it as a, b, c)"
        if kind == "list_float":
            for item in items:
                if _as_number(item) is None:
                    return f"{_shown(item)} is not a number"
        return None
    if isinstance(value, (list, tuple, dict, set, bool)):
        return f"{_shown(value)} is not a single {'name' if kind != 'choice' else 'choice'}"
    if kind == "choice" and p.choices and str(value).strip() not in p.choices:
        return f"{_shown(value)} is not one of {', '.join(p.choices)}"
    return None


def _did_you_mean(word: str, candidates) -> str:
    import difflib

    close = difflib.get_close_matches(word, list(candidates), n=1, cutoff=0.6)
    return f" (did you mean {close[0]}?)" if close else ""


def step_problems(step, registry: Registry | None = None, *,
                  unknown_hint: Callable[[str], str] | None = None) -> list[str]:
    """What a run refuses in *step*, a step of *registry*'s level (the
    Experiment Script's by default), as lines that each begin with the
    setting they are about; empty when it can run.

    Refused: a step that is not a mapping with an action, an action or a
    setting the level does not know (its retired settings and its *always*
    settings excepted), a value of the wrong kind or outside its choices or
    range, and a required setting left blank.  *unknown_hint* may say where
    an unknown action belongs (another level's action)."""
    registry = registry or EXPERIMENT_REGISTRY
    if not isinstance(step, dict):
        example = (step.strip() if isinstance(step, str) and step.strip()
                   else "<name>")
        return [f"is not a mapping with an action (write it as '- action: {example}')"]
    name = registry.action_name(step)
    if not name:
        return ["has no action"]
    act = registry.get(name)
    if act is None:
        hint = unknown_hint(name) if unknown_hint else ""
        return [f"{registry.unknown} '{name}'"
                + (hint or _did_you_mean(name, (a.action for a in registry.actions)))]
    params = {p.key: p for p in act.params}
    settable = {**registry.always, **params}
    retired = registry.retired_for(name)
    problems: list[str] = []
    for key, value in step.items():
        key = str(key)
        if key == "action" or key in retired:
            continue
        p = settable.get(key)
        if p is None:
            known = sorted(settable)
            problems.append(f"{key}: not a setting of {name}"
                            + (_did_you_mean(key, known)
                               or (f" (its settings: {', '.join(known)})" if known
                                   else " (it takes none)")))
            continue
        why = setting_problem(p, value)
        if why:
            problems.append(f"{key}: {why}")
    for p in act.params:
        if p.required and is_blank(step.get(p.key)):
            noun = ("list" if p.type.startswith("list_")
                    else "name" if p.type == "string" else "value")
            problems.append(f"{p.key}: {name} needs a '{p.key}' {noun}")
    return problems


def script_problems(script, registry: Registry | None = None, *,
                    unknown_hint: Callable[[str], str] | None = None) -> list[str]:
    """What a run refuses in *script*, each step's problems headed
    ``step <n>:``; empty when it can run.  A script with no steps is refused:
    it would "succeed" having done nothing."""
    if not isinstance(script, dict):
        return ["is not a mapping with a name and steps"]
    steps = script.get("steps")
    if is_blank(steps):
        return ["has no steps"]
    if not isinstance(steps, (list, tuple)):
        return ["steps: is not a list of steps"]
    return [f"step {index}: {problem}"
            for index, step in enumerate(steps, start=1)
            for problem in step_problems(step, registry, unknown_hint=unknown_hint)]


def validation_issues(step: dict[str, Any], *, experiment_type=None,
                      registry: Registry | None = None) -> list[str]:
    """Return a list of human-readable warnings for *step*; *experiment_type*
    is the experiment's capabilities (:func:`capabilities_for`), *registry*
    the script level's (the Experiment Script's by default).

    The step card's warnings: what the experiment cannot run (a run skips
    it), then everything a run refuses (:func:`step_problems`)."""
    registry = registry or EXPERIMENT_REGISTRY
    if not isinstance(step, dict):
        return step_problems(step, registry)
    act = registry.get(registry.action_name(step))
    if act is None:
        return [f"Unknown action: {step.get('action')!r}"]
    issues: list[str] = []
    problem = unmet(act.requires, experiment_type)
    if problem:
        issues.append(problem)
    issues.extend(step_problems(step, registry))
    return issues
