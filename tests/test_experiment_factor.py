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


# --------------------------------------------------------------------------- the rest of the Project statistics


def test_a_wells_own_count_is_fitted_through_a_log_link():
    assert ef.link_for("LicksA") == "log" and ef.link_for("EventsB") == "log"
    assert ef.link_for("BreakingPoint") == "log"
    assert ef.link_for("dLicksA") == "identity" and ef.link_for("PI") == "identity"


def test_each_level_against_the_control_is_holm_adjusted_as_dunnetts_family():
    data = _observations({"rep1": 0.0, "rep2": 1.0})
    third = data[data["Treatment"] == "Ctrl"].assign(Treatment="Mid")
    third["Value"] += 0.1
    data = pd.concat([data, third], ignore_index=True)
    against = ef.fixed_pairs(data, against="Ctrl")
    assert set(against) == {("Ctrl", "Exp"), ("Ctrl", "Mid")}
    two = ef.fixed_pairs(data[data["Treatment"] != "Mid"], against="Ctrl")
    assert set(two) == {("Ctrl", "Exp")}
    ## Two levels against the control: Holm makes the larger p no smaller.
    raw = ef.fixed_pairs(data[data["Treatment"] != "Exp"], against="Ctrl")
    assert against[("Ctrl", "Mid")] >= raw[("Ctrl", "Mid")] - 1e-12
    assert ef.fixed_pairs(data, against="Nothing") == {}


def _roles(effects: dict[str, float], *, n: int = 5, seed: int = 1) -> pd.DataFrame:
    """Chambers of two Roles and two genotypes in each experiment, Self 5
    above Unlit, Gr5a 4 above w1118, the experiment adding *effects[e]*."""
    rng = np.random.default_rng(seed)
    rows = []
    for e, shift in effects.items():
        for genotype, g in (("w1118", 0.0), ("Gr5a", 4.0)):
            for role, r in (("Self", 5.0), ("Unlit", 0.0)):
                for k in range(n):
                    rows.append({"Treatment": "T1", "Experiment": e, "DFM": 1 + k % 2,
                                 "Genotype": genotype, "Role": role,
                                 "Licks": 50 + shift + g + r + rng.normal(0, 1.0)})
    return pd.DataFrame(rows)


def test_the_role_comparison_has_the_experiment_in_it():
    from pyflic.base import control_comparisons as cc

    frame = _roles({"rep1": 0.0, "rep2": 20.0})
    frames = [("Whole recording", frame)]
    before = cc.role_rows(frames, ("Self", "Unlit"), ["Licks"])
    assert all(r["p_fixed"] is None and r["experiment_test"] is None for r in before)
    rows = cc.role_rows(frames, ("Self", "Unlit"), ["Licks"], experiment=True)
    (row,) = rows
    assert row["p_fixed"] < 1e-6 and row["p_fixed"] < row["p"]
    assert row["significant"] is True
    test = row["experiment_test"]
    assert test.corrected and test.link == "log" and test.phase == "T1"

    blocks = cc.role_blocks(frames, ("Self", "Unlit"), plot_frame=frame, pooled=True,
                            experiment=True)
    table = next(b for b in blocks if isinstance(b, rl.Table))
    assert {"p", "p (pooled)", "p (experiments)"} <= set(table.frame.columns)
    assert table.frame["p"].iloc[0] == pytest.approx(row["p_fixed"])
    assert table.frame["p (pooled)"].iloc[0] == pytest.approx(row["p"])
    plot = next(b for b in blocks if isinstance(b, rl.Plot))
    assert plot.caption.startswith("Corrected for the experiment")
    member = cc.role_blocks(frames, ("Self", "Unlit"), plot_frame=frame)
    assert "p (pooled)" not in next(b for b in member if isinstance(b, rl.Table)).frame


def test_the_treatment_control_has_the_experiment_in_it():
    from pyflic.base import control_comparisons as cc

    frame = _roles({"rep1": 0.0, "rep2": 20.0})
    frames = [("Whole recording", frame)]
    rows = cc.control_rows(frames, "Genotype", "w1118", ["Genotype", "Role"], ["Licks"],
                           experiment=True)
    assert {(r["stratum"], r["level"]) for r in rows} == {("Role Self", "Gr5a"),
                                                          ("Role Unlit", "Gr5a")}
    for r in rows:
        assert r["p_fixed"] is not None and r["p_fixed"] < 0.05 and r["significant"]
        assert r["experiment_test"].corrected
    blocks = cc.control_blocks(frames, "Genotype", "w1118", factors=["Genotype", "Role"],
                               plot_frame=frame, pooled=True, experiment=True)
    table = next(b for b in blocks if isinstance(b, rl.Table))
    assert {"p", "p (pooled)", "p (experiments)"} <= set(table.frame.columns)
    note = next(b for b in blocks if isinstance(b, rl.Paragraph)
                and b.text.startswith("n and Mean"))
    assert "Holm-adjusted" in note.text
    plot = next(b for b in blocks if isinstance(b, rl.Plot))
    assert plot.caption.startswith("Role Self: Corrected for the experiment")


def test_a_comparison_whose_effect_differs_between_experiments_warns():
    from pyflic.base import control_comparisons as cc

    frame = _roles({"rep1": 0.0, "rep2": 0.0})
    ## In rep2 the Self chambers lose their lead over Unlit, and more.
    frame.loc[(frame["Experiment"] == "rep2") & (frame["Role"] == "Self"), "Licks"] -= 15
    blocks = cc.role_blocks([("Whole recording", frame)], ("Self", "Unlit"),
                            plot_frame=frame, experiment=True)
    warning = next(b for b in blocks if isinstance(b, rl.Callout))
    assert warning.tone == "warning" and "the Role's effect differs" in warning.text


def _breaking(effects: dict[str, float], n: int = 6) -> pd.DataFrame:
    rows = []
    for e, factor in effects.items():
        for t, base in (("Ctrl", 6), ("Exp", 12)):
            for k in range(n):
                rows.append({"Experiment": e, "DFM": 1 + k % 2, "Group": k + 1,
                             "Treatment": t, "BreakingPoint": round(base * factor) + k % 3,
                             "Censored": k == 0, "BreakMin": 10.0 + k})
    return pd.DataFrame(rows)


def test_the_breaking_point_figures_are_corrected_by_a_factor(tmp_path):
    project = Project(_project(tmp_path, SHIFTED))
    bp = _breaking({"rep1": 1.0, "rep2": 2.0})
    pooled = pubfigures.pooled_data(project, "dot_pr_breaking_point", bp)
    assert pooled.caption.startswith("Corrected for the experiment")
    means = pooled.data.assign(Experiment=bp["Experiment"]).groupby("Experiment")[
        "BreakingPoint"].mean()
    assert means["rep2"] / means["rep1"] == pytest.approx(1.0, abs=0.05)
    figure = pubfigures.build_figure("dot_pr_breaking_point", pooled.data,
                                     pubfigures.default_spec("dot_pr_breaking_point"),
                                     pubfigures.PlotStyle(), caption=pooled.caption)
    said = figure.labels.caption.replace("\n", " ")
    assert said.startswith(pooled.caption) and "censored" in said

    shown, caption = project.corrected_figure(bp, "BreakingPoint", table=ef.BREAKING)
    assert caption == pooled.caption and shown is not bp
    results = [("BreakingPoint", t) for t in project.figure_tests(
        bp, "BreakingPoint", table=ef.BREAKING)]
    tables = project.corrected_tables(results, {"BreakingPoint": bp})
    assert {"Experiment", "Treatment", "Censored", "BreakingPoint"} <= set(
        tables["BreakingPoint"].columns)

    off = Project(_project(tmp_path / "off", SHIFTED, experiment_factor=False))
    assert pubfigures.pooled_data(off, "dot_pr_breaking_point", bp).caption == ""


def test_the_still_responding_curve_draws_each_experiments_curve():
    from pyflic.base import report_content as rc

    bp = _breaking({"rep1": 1.0, "rep2": 2.0})

    def steps(figure):
        return sum(1 for layer in figure.layers if layer.geom.__class__.__name__ == "geom_step")

    assert steps(rc.still_responding_plot(bp)) == 1
    assert steps(rc.still_responding_plot(bp, experiment_lines=True)) == 2
    tests = [ef.test_measure(
        pd.DataFrame({"Treatment": bp["Treatment"], "Experiment": bp["Experiment"],
                      "Value": bp["BreakingPoint"]}), "BreakingPoint", "Test")]
    caption = ef.timecourse_caption(tests, "the breaking point", kind="a survival curve",
                                    own="curve is drawn thin beside the pooled one")
    assert caption.startswith("Not corrected: a survival curve has no model.")


def test_the_paired_against_yoked_figure_says_why_it_is_not_corrected():
    from pyflic.base import yoked_report as yr

    rng = np.random.default_rng(3)
    rows = []
    for e, shift in (("rep1", 0.0), ("rep2", 8.0)):
        for t in ("Ctrl", "Exp"):
            for k in range(5):
                paired, yoked = 30 + shift + rng.normal(0, 1), 20 + rng.normal(0, 1)
                rows.append({"Experiment": e, "Treatment": t, "Facet": "Whole recording",
                             "DFM": 1, "Group": k + 1, "PairedLicks": paired,
                             "YokedLicks": yoked, "dLicks": paired - yoked})
    frame = pd.DataFrame(rows)
    (plot,) = yr.yoked_figure_blocks(frame, experiment=True)
    assert "Not corrected for the experiment" in plot.caption
    assert "The experiments differ for dLicks" in plot.caption
    (member,) = yr.yoked_figure_blocks(frame)
    assert "experiment" not in member.caption


def test_the_paired_yoked_time_course_follows_the_difference_in_licks():
    rng = np.random.default_rng(5)
    diff = pd.DataFrame([{"Experiment": e, "Treatment": t, "Facet": "Test",
                          "dLicksA": 40 + shift + (10 if t == "Exp" else 0) + rng.normal(0, 2)}
                         for e, shift in (("rep1", 0.0), ("rep2", 30.0))
                         for t in ("Ctrl", "Exp") for _k in range(5)])
    asked = []

    class Stub:
        transform_licks = False

        def combined_diff_frame(self):
            return diff

        def figure_tests(self, frame, metric, *, transformed=False, table=ef.FEEDING):
            asked.append((metric, table))
            return [ef.test_measure(ef_data(frame, metric), metric, "Test")]

    def ef_data(frame, metric):
        return pd.DataFrame({"Treatment": frame["Treatment"], "Experiment": frame["Experiment"],
                             "Value": frame[metric]})

    curve = pd.DataFrame([{"Experiment": e, "Treatment": t, "Group": k, "Minutes": m,
                           "DiffCumLicks": m * (1 + k)}
                          for e in ("rep1", "rep2") for t in ("Ctrl", "Exp")
                          for k in range(3) for m in (5.0, 10.0)])
    pooled = pubfigures.pooled_data(Stub(), "timecourse_pr_diff", curve)
    assert asked == [("dLicksA", ef.DIFF)]
    assert pooled.experiment_lines
    assert pooled.caption.startswith("Not corrected: a time course has no model.  The "
                                     "experiments differ for the paired − yoked difference")
