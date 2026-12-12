"""The Experiment as a factor when a Project pools its Members.

The Lab Hub's ``docs/PROJECT_REPLICATES_PLAN.md``, okayed by Scott on 2026-12-11. An
*experiment* is one Member of a Project; the *Experiment factor* is which Member a
chamber came from. One option for each Project, ``experiment_factor`` at the top of its
``project.yaml``, on unless it says ``false``. It sits outside ``design:``, so changing
it asks only for the Combined Analysis to be built again, never a Member's analysis.

What every Lab App shares is pyLabKit's (:mod:`labkit.project.experiment`): reading the
option, telling whether the factor can be estimated, moving a value to the average
experiment, and the words. pyFLIC's models are here:

* **The headline comparison** of two treatments is the linear model ``Value ~ Treatment
  + Experiment`` on the chambers (:func:`fixed_pairs`), each DFM kept inside its
  experiment as the rows already are; Holm-adjusted when more than two treatments are
  compared. The pooled test that ignores the experiment and the mixed model with DFM
  nested within Experiment stay beside it.
* **Do the experiments differ?** For each measure and Facet, the joint test of the
  Experiment terms in that model: its ANOVA row (:func:`test_measure`). A count or a
  rate (:data:`LOG_MEASURES`, such as Licks) is fitted through a log link instead, a
  quasi-Poisson model, so that its correction is a factor.
* **The correction:** when they differ at p < 0.05, each value is moved to the average
  experiment by the model's own estimate of its experiment's effect, estimated beside
  the treatments.
* **The treatment by experiment interaction** is tested by comparing the model with it
  to the model without, and only ever reported as a warning.
* **When the experiment cannot be told apart from the treatment**, the factor is left
  out and the reason is said.

Pure: no Qt. statsmodels is imported when a model is fitted.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from labkit.project import experiment as shared
from labkit.project.experiment import Correction, Verdict

#: The option's key in ``project.yaml``, at the top of the file.
OPTION = shared.OPTION
#: The option's words, the same in every Lab App.
LABEL = shared.LABEL
TOOLTIP = shared.TOOLTIP
#: The level at which the experiments are said to differ.
ALPHA = shared.ALPHA

#: The measures analysed as a count or a rate, fitted through a log link so that an
#: experiment's effect, and its correction, is a factor: an experiment that licked
#: twice as much overall is halved.  Every other measure is corrected by a difference.
LOG_MEASURES: frozenset[str] = frozenset({
    "Licks", "Events",
    "Activations", "ActivationsPerHour", "FirmwareEvents", "LightOnsets",
    "AcclimationActivations", "MainActivations", "Suppressions", "CutOffs",
    "LicksPerMinLit", "LicksPerMinDark",
    ## The light events a paired fly earned before its break (Progressive Ratio).
    "BreakingPoint", "SimulatedYokedBreakingPoint",
})

#: The tables a pooled figure draws from, and the corrected table written beside each:
#: the feeding table (Facets when the design has them), the light table, and under
#: the Ratio module the breaking point and the Paired-Yoked Difference.
FEEDING, LIGHT, BREAKING, DIFF = "feeding", "light", "breaking", "diff"

#: Why a model that cannot be fitted leaves the values as measured.
NOT_FITTED = "the model could not be fitted to these values"
#: An experiment effect larger than this, on the log scale, is a fit that ran away (an
#: experiment with no value above zero), not an estimate: e^12 is 160,000 times.
_RUNAWAY = 12.0


def read_option(meta: object) -> bool:
    """``experiment_factor`` as *meta* (``project.yaml`` read) states it, true when it
    states nothing.  Raises ValueError, in words, on a value that is neither true nor
    false."""
    return shared.is_on(meta if isinstance(meta, Mapping) else None)


def link_for(metric: str) -> str:
    """``"log"`` for a count or a rate, ``"identity"`` for any other measure.  A
    well's own column of one (``LicksA``, ``EventsB``) is one too."""
    name = str(metric)
    if name not in LOG_MEASURES and name[-1:] in ("A", "B"):
        name = name[:-1]
    return "log" if name in LOG_MEASURES else "identity"


def scale_word(link: str) -> str:
    """How a correction on *link* is made, as a table says it."""
    return "factor" if link == "log" else "difference"


# --------------------------------------------------------------------------- the models


def _coded(data: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """*data* with its treatments and experiments as safe level names (``t0``,
    ``e0``, …), so that no level's own name can trouble the formula; and the maps
    from each code back to the name."""
    treatments = sorted({str(t) for t in data["Treatment"]})
    experiments = sorted({str(e) for e in data["Experiment"]})
    t_code = {name: f"t{i}" for i, name in enumerate(treatments)}
    e_code = {name: f"e{i}" for i, name in enumerate(experiments)}
    coded = pd.DataFrame({
        "Value": pd.to_numeric(data["Value"], errors="coerce").astype(float),
        "T": data["Treatment"].astype(str).map(t_code),
        "E": data["Experiment"].astype(str).map(e_code),
    }, index=data.index).dropna(subset=["Value"])
    return (coded, {code: name for name, code in t_code.items()},
            {code: name for name, code in e_code.items()})


def _formula(coded: pd.DataFrame, *, interaction: bool = False) -> str:
    if coded["T"].nunique() < 2:
        return "Value ~ C(E)"
    return "Value ~ C(T) * C(E)" if interaction else "Value ~ C(T) + C(E)"


def _fit(coded: pd.DataFrame, link: str, *, interaction: bool = False):
    """The model on *coded*: least squares, or a quasi-Poisson model (a Poisson
    family through its log link, the scale estimated from the Pearson residuals) for
    a count or a rate."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    formula = _formula(coded, interaction=interaction)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if link == "log":
            return smf.glm(formula, coded, family=sm.families.Poisson()).fit(scale="X2")
        return smf.ols(formula, coded).fit()


def _interaction_p(coded: pd.DataFrame, additive, link: str) -> float | None:
    """Whether the treatment's effect differs between experiments: the model with the
    treatment-by-experiment terms against the model without (an F test of the change
    in residual sum of squares, or of deviance for a quasi-Poisson model).  ``None``
    with one treatment, or when no interaction can be estimated."""
    from scipy import stats as sstats

    if coded["T"].nunique() < 2:
        return None
    try:
        full = _fit(coded, link, interaction=True)
        df_diff = float(additive.df_resid) - float(full.df_resid)
        if df_diff <= 0 or full.df_resid <= 0:
            return None
        if link == "log":
            scale = float(full.scale)
            if not scale > 0:
                return None
            f_value = (float(additive.deviance) - float(full.deviance)) / df_diff / scale
            p = float(sstats.f.sf(max(f_value, 0.0), df_diff, float(full.df_resid)))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _f, p, _df = full.compare_f_test(additive)
            p = float(p)
    except Exception:  # noqa: BLE001 - a warning not given is better than a wrong one
        return None
    return p if math.isfinite(p) else None


def fixed_pairs(data: pd.DataFrame, *, against: str | None = None
                ) -> dict[tuple[str, str], float]:
    """The headline comparison of every pair of treatments in *data*
    (``Treatment, Experiment, Value``): the linear model ``Value ~ Treatment +
    Experiment`` and, for each pair, the p of the difference between their
    coefficients; Holm-adjusted when there are more than two treatments.  With
    *against* (a control level), only each other treatment against it, keyed
    ``(against, level)`` and Holm-adjusted across them when there are more than
    one: the family a Dunnett test would hold.  ``{}`` when the Experiment factor
    cannot be estimated beside the treatments
    (:func:`labkit.project.experiment.why_not`) or the model leaves nothing to
    test against."""
    if data is None or data.empty:
        return {}
    coded, t_name, _e_name = _coded(data)
    if coded["T"].nunique() < 2 or shared.why_not(coded["T"], coded["E"]):
        return {}
    try:
        fit = _fit(coded, "identity")
    except Exception:  # noqa: BLE001
        return {}
    if not fit.df_resid > 0:
        return {}
    names = [str(n) for n in fit.params.index]
    codes = sorted(t_name)
    if against is not None:
        reference = next((code for code, name in t_name.items() if name == str(against)), None)
        if reference is None:
            return {}
        wanted = [(reference, code) for code in codes if code != reference]
    else:
        wanted = list(itertools.combinations(codes, 2))

    def column(code: str) -> int | None:
        name = f"C(T)[T.{code}]"
        return names.index(name) if name in names else None

    raw: dict[tuple[str, str], float] = {}
    for a, b in wanted:
        contrast = np.zeros(len(names))
        ia, ib = column(a), column(b)
        if ib is not None:
            contrast[ib] += 1.0
        if ia is not None:
            contrast[ia] -= 1.0
        if not contrast.any():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = float(np.asarray(fit.t_test(contrast).pvalue).ravel()[0])
        except Exception:  # noqa: BLE001
            continue
        if math.isfinite(p):
            raw[(t_name[a], t_name[b])] = p
    if len(wanted) > 1 and raw:
        from statsmodels.stats.multitest import multipletests

        pairs = list(raw)
        adjusted = multipletests([raw[pair] for pair in pairs], method="holm")[1]
        raw = {pair: float(p) for pair, p in zip(pairs, adjusted)}
    return raw


def fixed_zero(data: pd.DataFrame) -> float | None:
    """Is one treatment's mean different from zero, with the Experiment as a fixed
    factor?  The intercept of ``Value ~ Experiment`` in sum coding, which is the mean
    of the experiments' means; ``None`` with fewer than two experiments or nothing to
    test against."""
    import statsmodels.formula.api as smf

    if data is None or data.empty or data["Experiment"].nunique() < 2:
        return None
    coded, _t, _e = _coded(data.assign(Treatment="one"))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.ols("Value ~ C(E, Sum)", coded).fit()
        if not fit.df_resid > 0:
            return None
        p = float(fit.pvalues["Intercept"])
    except Exception:  # noqa: BLE001
        return None
    return p if math.isfinite(p) else None


# --------------------------------------------------------------------------- one measure


@dataclass(frozen=True, eq=False)
class MeasureTest:
    """What the Project found of its experiments, for one measure in one Facet.

    *index* holds the rows of the frame the model was fitted on, and *experiments*
    each row's experiment, so the correction can be applied to the rows a figure
    draws and a table holds."""

    metric: str
    phase: str
    verdict: Verdict
    link: str
    correction: Correction | None = None
    index: pd.Index | None = None
    experiments: pd.Series | None = None

    @property
    def corrected(self) -> bool:
        """Whether this measure's values in this Facet are moved before pooling."""
        return self.correction is not None and self.verdict.differ

    def amounts(self) -> dict[str, float]:
        """Each experiment's amount: taken away (a difference) or divided by (a
        factor)."""
        if self.correction is None:
            return {}
        return {str(e): float(self.correction.amount(e)) for e in self.correction.shifts}

    def change_text(self) -> str:
        """What moving to the average experiment does to each experiment's values:
        ``rep1 -0.12; rep2 +0.12`` on a difference, ``rep1 ×0.8; rep2 ×1.25`` by a
        factor."""
        out = []
        for name, amount in self.amounts().items():
            if self.link == "log":
                out.append(f"{name} ×{1.0 / amount:.4g}")
            else:
                out.append(f"{name} {-amount:+.4g}")
        return "; ".join(out)

    def row(self, table: str = "") -> dict:
        """One row of ``<project>_ExperimentTests.csv``: *table* is the stem of the
        table the test was made on (``Summary_Facet``)."""
        found = self.verdict.row()
        out = {"table": table, "measure": self.metric, "facet": self.phase}
        out.update({k: v for k, v in found.items() if k != "measure"})
        out["scale"] = scale_word(self.link)
        out["change"] = self.change_text() if self.corrected else ""
        return out


def measure_label(metric: str, phase: str, single: bool) -> str:
    """The measure as a sentence names it: ``Licks``, or ``Licks, 0-60 min``."""
    return str(metric) if single else f"{metric}, {phase}"


def test_measure(data: pd.DataFrame, metric: str, phase: str, *, label: str | None = None,
                 link: str | None = None) -> MeasureTest:
    """The experiments' test for *metric* in one Facet: *data* holds the observations
    (``Treatment, Experiment, Value``, on the frame's index), as
    :func:`pyflic.base.analytics.comparison_data` gives them."""
    link = link or link_for(metric)
    label = label or str(metric)
    experiments = data["Experiment"].astype(str)
    reason = shared.why_not(data["Treatment"].astype(str), experiments)
    if reason:
        return MeasureTest(metric, phase, Verdict(label, why_not=reason), link,
                           index=data.index, experiments=experiments)
    coded, _t_name, e_name = _coded(data)
    if link == "log" and (coded["Value"] < 0).any():
        link = "identity"
    try:
        fit = _fit(coded, link)
        effects = shared.effects_from_params(
            {str(k): float(v) for k, v in fit.params.items()}, "C(E)", sorted(e_name))
        values = list(effects.values())
        if not all(math.isfinite(v) for v in values) or (
                link == "log" and max(abs(v) for v in values) > _RUNAWAY):
            raise ValueError("no usable estimate")
        p = shared.joint_test(fit, "C(E)") if fit.df_resid > 0 else None
    except Exception:  # noqa: BLE001 - said, as the reason the values stay as measured
        return MeasureTest(metric, phase, Verdict(label, why_not=NOT_FITTED), link,
                           index=data.index, experiments=experiments)
    correction = Correction.from_effects({e_name[code]: v for code, v in effects.items()},
                                         link)
    verdict = Verdict(label, p=p, interaction_p=_interaction_p(coded, fit, link))
    return MeasureTest(metric, phase, verdict, link, correction=correction,
                       index=data.index, experiments=experiments)


def test_frames(frames: Sequence[tuple[str, pd.DataFrame]], metrics: Sequence[str], *,
                transformed: bool = False) -> list[MeasureTest]:
    """The experiments' test for every metric in every ``(Facet, frame)``, as the
    treatment comparisons see them.  Nothing when the frames hold fewer than two
    experiments: a Project of one experiment has no factor."""
    from .analytics import comparison_data

    found = {str(e) for _label, frame in frames
             if frame is not None and "Experiment" in frame.columns
             for e in frame["Experiment"].dropna()}
    if len(found) < 2:
        return []
    single = len(frames) == 1
    tests: list[MeasureTest] = []
    for metric in metrics:
        for phase, frame in frames:
            data = comparison_data(frame, metric, transformed=transformed)
            if data is None or data.empty:
                continue
            tests.append(test_measure(data, metric, str(phase),
                                      label=measure_label(metric, str(phase), single)))
    return tests


# --------------------------------------------------------------------------- the values


def corrected_values(tests: Sequence[MeasureTest], values: pd.Series,
                     experiments: pd.Series) -> pd.Series | None:
    """*values* (one per row of a frame), each row a corrected test covers moved to the
    average experiment; ``None`` when no test corrects."""
    corrected = [t for t in tests if t.corrected]
    if not corrected:
        return None
    out = pd.to_numeric(values, errors="coerce").astype(float).copy()
    names = experiments.astype(str)
    for test in corrected:
        rows = test.index.intersection(out.index)
        if not len(rows):
            continue
        amounts = names.loc[rows].map(lambda e, c=test.correction: c.amount(e)
                                      if e in c.shifts else np.nan)
        if test.link == "log":
            out.loc[rows] = out.loc[rows] / amounts
        else:
            out.loc[rows] = out.loc[rows] - amounts
    return out


def corrected_table(frame: pd.DataFrame, tests: Sequence[MeasureTest],
                    values_of, keep: Sequence[str]) -> pd.DataFrame | None:
    """The corrected table written beside *frame*: its columns *keep* (those it has),
    then one column for each measure a test corrects, holding the value its pooled
    figure shows, corrected where the experiments differ and as measured elsewhere.
    *values_of(metric)* gives a measure's values as the figure reads them.  ``None``
    when nothing is corrected."""
    measures = list(dict.fromkeys(t.metric for t in tests if t.corrected))
    if not measures or frame is None or "Experiment" not in frame.columns:
        return None
    out = frame[[c for c in keep if c in frame.columns]].copy()
    for metric in measures:
        values = corrected_values([t for t in tests if t.metric == metric],
                                  values_of(metric), frame["Experiment"])
        out[metric] = values
    return out


# --------------------------------------------------------------------------- the words


def figure_caption(tests: Sequence[MeasureTest]) -> str:
    """The caption under a pooled figure of one measure: what the experiments' test
    found in each Facet, then any warning.  ``""`` without a test."""
    if not tests:
        return ""
    if len(tests) == 1:
        parts = [tests[0].verdict.caption()]
    else:
        parts = [f"{t.phase}: {t.verdict.caption()}" for t in tests]
    parts += [(t.verdict.warning() if len(tests) == 1 else f"{t.phase}: {t.verdict.warning()}")
              for t in tests if t.verdict.warning()]
    return "  ".join(parts)


def timecourse_caption(tests: Sequence[MeasureTest], metric: str, *,
                       kind: str = "a time course",
                       own: str = "mean is drawn as a thin line beside the pooled line") -> str:
    """The caption under a pooled time course of *metric*, which has no model and is
    never corrected (plan decision 9): whether each experiment's own line is drawn.
    *kind* and *own* name another such figure (a survival curve) and what it draws."""
    if not tests:
        return ""
    differ = [t for t in tests if t.verdict.differ]
    if differ:
        where = ("" if len(tests) == 1
                 else " in " + ", ".join(t.phase for t in differ))
        lowest = min(t.verdict.p for t in differ if t.verdict.p is not None)
        return (f"Not corrected: {kind} has no model.  The experiments differ "
                f"for {metric}{where} ({shared.format_p(lowest)}), so each experiment's own "
                f"{own}.")
    reasons = {t.verdict.why_not for t in tests if t.verdict.why_not}
    if reasons and len(reasons) == 1 and all(t.verdict.why_not for t in tests):
        return f"Pooled as measured: {reasons.pop()}."
    return f"Pooled as measured: the experiments do not differ for {metric}."


def differ_in(tests: Sequence[MeasureTest]) -> bool:
    """Whether the experiments differ in any of *tests*."""
    return any(t.verdict.differ for t in tests)


def stats_lines(tests: Sequence[MeasureTest]) -> list[str]:
    """The Stats text's sentences, one or two for each measure and Facet."""
    out: list[str] = []
    for test in tests:
        out += [f"  {line}" for line in test.verdict.sentences()]
    return out


def tests_frame(tests: Sequence[tuple[str, MeasureTest]]) -> pd.DataFrame:
    """``<project>_ExperimentTests.csv``: one row for each ``(table, test)``."""
    columns = ["table", "measure", "facet", "experiment_factor", "experiment_p",
               "corrected", "interaction_p", "note", "scale", "change"]
    return pd.DataFrame([test.row(table) for table, test in tests], columns=columns)


def summary(tests: Sequence[MeasureTest]) -> dict:
    """What a Job's answer says of the experiments: the measures corrected, those
    whose treatment effect differs between experiments, and why the factor was left
    out where it was."""
    return {
        "corrected": [t.verdict.measure for t in tests if t.corrected],
        "effect_differs": [t.verdict.measure for t in tests if t.verdict.interaction],
        "not_a_factor": sorted({t.verdict.why_not for t in tests if t.verdict.why_not}),
    }
