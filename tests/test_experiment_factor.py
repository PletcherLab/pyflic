"""The Experiment as a factor when a Project pools its Members.

The Lab Hub's ``docs/PROJECT_REPLICATES_PLAN.md`` (okayed 2026-12-11), pyFLIC's
part: one option, ``experiment_factor`` at the top of ``project.yaml``, on
unless it says false.  With it on and more than one Member pooled:

* the headline treatment comparison is ``Value ~ Treatment + Experiment``
  (``p_fixed``), the pooled test and the mixed model beside it;
* each measure is tested, Facet by Facet, for a difference between the
  experiments, and where they differ its pooled figures are moved to the
  average experiment and a corrected table is written beside the table as
  measured, which does not change;
* the interaction is only a warning; a factor that cannot be told apart from
  the treatment is left out and said.

With it off, or one Member, everything is as it was.  Fixtures only: fake
Member summaries, no recording.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pyflic.base import experiment_factor as ef
from pyflic.base import pubfigures
from pyflic.base import report_layout as rl
from pyflic.base.migration_lint import check_tree
from pyflic.base.project import Project, create_project_file, project_file_payload

DESIGN = {
    "global": {
        "experiment_type": "Hedonic",
        "transform_licks": False,
        "params": {"feeding_threshold": 20, "samples_per_second": 5},
        "well_names": {"A": "S5", "B": "S5Y5"},
        "experimental_design_factors": {"TreatmentNew": ["Ctrl", "Exp"]},
    }
}

MEMBER = {"dfms": [{"id": 1, "params": {"pi_direction": "left"},
                    "chambers": {1: "Ctrl", 2: "Exp"}}]}

#: Two experiments whose PI differs by 0.2 throughout, treatment effect 0.5.
SHIFTED = {"rep1": {"Ctrl": [0.10, 0.20, 0.15, 0.12], "Exp": [0.60, 0.70, 0.65, 0.61]},
           "rep2": {"Ctrl": [0.32, 0.42, 0.37, 0.35], "Exp": [0.82, 0.92, 0.87, 0.85]}}
#: Two experiments alike, but for noise.
ALIKE = {"rep1": {"Ctrl": [0.10, 0.20, 0.15, 0.12], "Exp": [0.60, 0.70, 0.65, 0.61]},
         "rep2": {"Ctrl": [0.18, 0.11, 0.14, 0.16], "Exp": [0.66, 0.59, 0.71, 0.62]}}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _summary(values: dict) -> pd.DataFrame:
    rows = []
    for treatment, pis in values.items():
        for index, pi in enumerate(pis):
            rows.append({"Treatment": treatment, "DFM": 1 + index % 2, "Chamber": index + 1,
                         "PI": pi, "LicksA": 100 + 50 * pi, "LicksB": 50})
    return pd.DataFrame(rows)


def _project(tmp_path: Path, members: dict, **top) -> Path:
    """A Project whose Members have saved the summaries *members* gives
    (``{name: {treatment: [PI, ...]}}``); *top* goes at the top of
    ``project.yaml``."""
    root = tmp_path / "proj"
    _write(root / "project.yaml", {"name": "proj", **top, "design": DESIGN})
    for name, values in members.items():
        _write(root / name / "flic_config.yaml", MEMBER)
        (root / name / "data").mkdir(parents=True, exist_ok=True)
        (root / name / "data" / "DFM1_0.csv").write_text("Sample,Seconds\n")
        out = root / name / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        _summary(values).to_csv(out / "feeding_summary.csv", index=False)
    return root


def _observations(effects: dict[str, float], *, treatment: float = 1.0, n: int = 6,
                  seed: int = 0) -> pd.DataFrame:
    """Chambers of two treatments in each experiment, the experiment adding
    *effects[e]*."""
    rng = np.random.default_rng(seed)
    rows = []
    for e, shift in effects.items():
        for t, effect in (("Ctrl", 0.0), ("Exp", treatment)):
            for k in range(n):
                rows.append({"Treatment": t, "Experiment": e, "DFM": 1 + k % 2,
                             "Value": 10 + shift + effect + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the models


def test_the_headline_comparison_has_the_experiment_in_it():
    data = _observations({"rep1": 0.0, "rep2": 3.0})
    p = ef.fixed_pairs(data)
    assert set(p) == {("Ctrl", "Exp")} and p[("Ctrl", "Exp")] < 1e-6


def test_more_than_two_treatments_are_holm_adjusted():
    data = _observations({"rep1": 0.0, "rep2": 1.0})
    third = data[data["Treatment"] == "Ctrl"].assign(Treatment="Mid")
    third["Value"] += 0.1
    p = ef.fixed_pairs(pd.concat([data, third], ignore_index=True))
    assert len(p) == 3 and all(0 <= v <= 1 for v in p.values())


def test_a_factor_that_cannot_be_told_apart_from_the_treatment_is_left_out():
    data = _observations({"rep1": 0.0, "rep2": 2.0})
    confounded = data[((data["Experiment"] == "rep1") & (data["Treatment"] == "Ctrl"))
                      | ((data["Experiment"] == "rep2") & (data["Treatment"] == "Exp"))]
    assert ef.fixed_pairs(confounded) == {}
    test = ef.test_measure(confounded, "PI", "Whole recording")
    assert not test.corrected and test.verdict.why_not
    assert test.verdict.caption().startswith("Pooled as measured: ")


def test_experiments_that_differ_are_moved_to_the_average_experiment():
    data = _observations({"rep1": 0.0, "rep2": 3.0})
    test = ef.test_measure(data, "PI", "Whole recording")
    assert test.corrected and test.verdict.p < 0.05
    assert test.verdict.caption().startswith("Corrected for the experiment: ")
    moved = ef.corrected_values([test], data["Value"], data["Experiment"])
    means = moved.groupby(data["Experiment"]).mean()
    assert abs(means["rep1"] - means["rep2"]) < 0.05
    ## Units kept: the grand mean is where it was.
    assert moved.mean() == pytest.approx(data["Value"].mean(), abs=0.05)


def test_experiments_that_do_not_differ_are_pooled_as_measured():
    data = _observations({"rep1": 0.0, "rep2": 0.0}, seed=3)
    test = ef.test_measure(data, "PI", "Whole recording")
    assert not test.corrected
    assert test.verdict.caption().startswith("Pooled as measured: the experiments do not differ")
    assert ef.corrected_values([test], data["Value"], data["Experiment"]) is None


def test_a_count_is_corrected_by_a_factor():
    data = _observations({"rep1": 0.0, "rep2": 0.0})
    data["Value"] = np.where(data["Experiment"] == "rep2", data["Value"] * 3, data["Value"])
    test = ef.test_measure(data, "Licks", "Whole recording")
    assert test.link == "log" and test.corrected
    assert test.row()["scale"] == "factor" and "×" in test.row()["change"]
    moved = ef.corrected_values([test], data["Value"], data["Experiment"])
    ratio = moved[data["Experiment"] == "rep2"].mean() / moved[data["Experiment"] == "rep1"].mean()
    assert ratio == pytest.approx(1.0, abs=0.05)


def test_a_treatment_effect_that_differs_between_experiments_is_a_warning():
    data = _observations({"rep1": 0.0, "rep2": 0.0})
    data.loc[(data["Experiment"] == "rep2") & (data["Treatment"] == "Exp"), "Value"] += 3.0
    test = ef.test_measure(data, "PI", "Whole recording")
    assert test.verdict.interaction
    assert "The treatment's effect differs between experiments" in ef.figure_caption([test])


def test_the_mean_of_the_experiments_is_tested_against_zero():
    data = _observations({"rep1": 0.0, "rep2": 2.0})
    data = data[data["Treatment"] == "Ctrl"].copy()
    assert ef.fixed_zero(data) < 1e-6
    data["Value"] -= data.groupby("Experiment")["Value"].transform("mean")
    assert ef.fixed_zero(data) > 0.5


# --------------------------------------------------------------------------- the option


def test_the_option_is_on_unless_project_yaml_says_false(tmp_path):
    assert Project(_project(tmp_path / "a", SHIFTED)).experiment_factor is True
    assert Project(_project(tmp_path / "b", SHIFTED, experiment_factor=False)) \
        .experiment_factor is False


def test_an_option_neither_true_nor_false_stops_the_load_in_words(tmp_path):
    root = _project(tmp_path, SHIFTED, experiment_factor="maybe")
    with pytest.raises(ValueError, match=r"experiment_factor must be true or false"):
        Project(root)
    issues = [i for i in check_tree(root) if i.severity == "error"]
    assert any("experiment_factor" in i.message for i in issues)


def test_the_option_is_written_at_the_top_outside_the_design(tmp_path):
    root = tmp_path / "p"
    create_project_file(root, "p", "notes", design=DESIGN, experiment_factor=False)
    text = (root / "project.yaml").read_text()
    assert list(yaml.safe_load(text))[:4] == ["name", "notes", "experiment_factor", "design"]
    assert "experiment_factor" not in yaml.safe_load(text)["design"]["global"]
    ## Not given: the file keeps what it says.
    payload = project_file_payload(root, "p", "notes", DESIGN)
    assert payload["experiment_factor"] is False


# --------------------------------------------------------------------------- the Combined Analysis


def test_the_combined_analysis_corrects_where_the_experiments_differ(tmp_path):
    root = _project(tmp_path, SHIFTED)
    found = Project(root).build_combined_analysis()
    analysis = root / "analysis"
    assert str(analysis / "proj_ExperimentTests.csv") in found["written"]
    assert str(analysis / "proj_Summary_corrected.csv") in found["written"]
    assert found["experiment"]["factor"] is True and "PI" in found["experiment"]["corrected"]

    tests = pd.read_csv(analysis / "proj_ExperimentTests.csv")
    assert list(tests.columns) == ["table", "measure", "facet", "experiment_factor",
                                   "experiment_p", "corrected", "interaction_p", "note",
                                   "scale", "change"]
    pi = tests[tests["measure"] == "PI"].iloc[0]
    assert pi["table"] == "Summary" and bool(pi["corrected"]) and pi["scale"] == "difference"

    corrected = pd.read_csv(analysis / "proj_Summary_corrected.csv")
    measured = pd.read_csv(analysis / "proj_Summary.csv")
    assert list(corrected[["Experiment", "DFM", "Chamber", "Treatment"]].itertuples(
        index=False)) == list(measured[["Experiment", "DFM", "Chamber", "Treatment"]]
                              .itertuples(index=False))
    means = corrected.groupby("Experiment")["PI"].mean()
    assert abs(means["rep1"] - means["rep2"]) < 1e-9
    assert corrected["PI"].mean() == pytest.approx(measured["PI"].mean())

    stats = (analysis / "proj_Stats.txt").read_text()
    assert "p_fixed  : linear model with the Experiment as a fixed factor" in stats
    assert "Experiment as a factor (experiment_factor: true in project.yaml)" in stats
    assert "PI: Corrected for the experiment" in stats
    assert "* p_fixed < 0.05, or p_pooled where p_fixed is n/a" in stats


def test_the_tables_as_measured_do_not_change_with_the_option(tmp_path):
    on = _project(tmp_path / "on", SHIFTED)
    off = _project(tmp_path / "off", SHIFTED, experiment_factor=False)
    Project(on).build_combined_analysis()
    Project(off).build_combined_analysis()
    for name in ("proj_Summary.csv", "proj_Excluded.csv"):
        assert (on / "analysis" / name).read_bytes() == (off / "analysis" / name).read_bytes()


def test_with_the_option_off_nothing_is_tested_or_written(tmp_path):
    root = _project(tmp_path, SHIFTED)
    Project(root).build_combined_analysis()
    assert (root / "analysis" / "proj_Summary_corrected.csv").is_file()
    _write(root / "project.yaml", {"name": "proj", "experiment_factor": False,
                                   "design": DESIGN})
    found = Project(root).build_combined_analysis()
    ## A rebuild removes what it no longer backs.
    assert not (root / "analysis" / "proj_Summary_corrected.csv").exists()
    assert not (root / "analysis" / "proj_ExperimentTests.csv").exists()
    assert found["experiment"] == {"factor": False, "corrected": [], "effect_differs": [],
                                   "not_a_factor": []}
    stats = (root / "analysis" / "proj_Stats.txt").read_text()
    assert "p_fixed" not in stats and "Experiment as a factor" not in stats
    assert "* p_pooled < 0.05" in stats


def test_a_project_of_one_member_has_no_factor(tmp_path):
    root = _project(tmp_path, {"rep1": SHIFTED["rep1"]})
    found = Project(root).build_combined_analysis()
    assert not (root / "analysis" / "proj_ExperimentTests.csv").exists()
    assert found["experiment"]["corrected"] == []
    stats = (root / "analysis" / "proj_Stats.txt").read_text()
    assert "p_fixed" not in stats


def test_experiments_alike_are_pooled_as_measured_and_no_table_is_corrected(tmp_path):
    root = _project(tmp_path, ALIKE)
    found = Project(root).build_combined_analysis()
    assert (root / "analysis" / "proj_ExperimentTests.csv").is_file()
    assert not (root / "analysis" / "proj_Summary_corrected.csv").exists()
    assert "PI" not in found["experiment"]["corrected"]
    assert "PI: Pooled as measured: the experiments do not differ" in \
        (root / "analysis" / "proj_Stats.txt").read_text()


def test_a_confounded_design_is_said_and_analysed_without_the_factor(tmp_path):
    root = _project(tmp_path, {"rep1": {"Ctrl": SHIFTED["rep1"]["Ctrl"]},
                               "rep2": {"Exp": SHIFTED["rep2"]["Exp"]}})
    project = Project(root)
    found = project.build_combined_analysis()
    assert found["experiment"]["not_a_factor"] and not found["experiment"]["corrected"]
    summary, facet, _missing = project.combined_frames()
    rows = project.comparison_rows(summary, facet)
    assert rows and all(row["p_fixed"] is None for row in rows)
    assert all(row["significant"] == (row["p_pooled"] < 0.05) for row in rows)


# --------------------------------------------------------------------------- the figures and the report


def test_a_pooled_figure_draws_the_corrected_values_and_says_so(tmp_path):
    root = _project(tmp_path, SHIFTED)
    project = Project(root)
    project.build_combined_analysis()
    facet, _binned = pubfigures.project_frames(project)
    pooled = pubfigures.pooled_data(project, "faceted_pi", facet, facet=facet)
    means = pooled.data.groupby("Experiment")["Value"].mean()
    assert abs(means["rep1"] - means["rep2"]) < 1e-9
    assert pooled.caption.startswith("Corrected for the experiment: the experiments differ")
    figure = pubfigures.build_figure("faceted_pi", pooled.data,
                                     pubfigures.default_spec("faceted_pi"),
                                     pubfigures.PlotStyle(), caption=pooled.caption)
    assert figure.labels.caption.replace("\n", " ") == pooled.caption

    off = Project(_project(tmp_path / "off", SHIFTED, experiment_factor=False))
    off.build_combined_analysis()
    facet, _binned = pubfigures.project_frames(off)
    pooled = pubfigures.pooled_data(off, "faceted_pi", facet, facet=facet)
    assert pooled.caption == ""
    means = pooled.data.groupby("Experiment")["Value"].mean()
    assert means["rep2"] - means["rep1"] == pytest.approx(0.22375, abs=1e-6)


def test_a_time_course_is_never_corrected_but_draws_each_experiments_line(tmp_path):
    root = _project(tmp_path, SHIFTED)
    project = Project(root)
    project.build_combined_analysis()
    facet, _binned = pubfigures.project_frames(project)
    binned = pd.concat([
        _summary(values).assign(Experiment=name, Minutes=minutes)
        for name, values in SHIFTED.items() for minutes in (15.0, 45.0)], ignore_index=True)
    pooled = pubfigures.pooled_data(project, "timecourse_pi", binned, facet=facet)
    assert pooled.experiment_lines
    assert pooled.caption.startswith("Not corrected: a time course has no model.")
    assert pooled.data["Value"].tolist() == pubfigures.timecourse_data(binned, "PI")["Value"] \
        .tolist()
    figure = pubfigures.build_figure("timecourse_pi", pooled.data,
                                     pubfigures.default_spec("timecourse_pi"),
                                     pubfigures.PlotStyle(), caption=pooled.caption,
                                     experiment_lines=True)
    ## One thin line per treatment and experiment, under the pooled lines.
    assert sum(1 for layer in figure.layers if layer.geom.__class__.__name__ == "geom_line") == 2


def test_the_report_says_what_was_corrected(tmp_path):
    from pyflic.base.project_report import _cover, _results_blocks

    root = _project(tmp_path, SHIFTED)
    project = Project(root)
    project.build_combined_analysis()
    summary, facet, missing = project.combined_frames()
    experiment = [test for _table, test in project.experiment_results(summary, facet)]
    cover = _cover(project, summary, missing, experiment=experiment)
    callouts = [b for b in cover if isinstance(b, rl.Callout) and b.title == "Experiment"]
    assert callouts and "PI" in callouts[0].text
    blocks = _results_blocks(project, summary, facet, experiment=experiment)
    plots = [p for b in blocks if isinstance(b, rl.PlotRow) for p in b.plots]
    assert any((p.caption or "").startswith("Corrected for the experiment") for p in plots)
    tables = [b for b in blocks if isinstance(b, rl.Table)]
    assert any("p (experiments)" in t.frame.columns for t in tables)
    headline = next(t for t in tables if "p (pooled)" in t.frame.columns)
    assert "Pooled test" in headline.frame.columns
