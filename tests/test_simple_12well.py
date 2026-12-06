"""The Simple 12-well Experiment Type (ADR-0032).

One fly in each of a single-well DFM's twelve chambers, one food, no light:
the shipped type fixes the layout, expects no light, includes no Analysis
Module and leaves out every preference figure.  A Project of it pools its
treatments like any other, and its statistics test the time between feeding
events as well as licks, events and bout durations, as every single-well
layout's do (``metrics.SINGLE_WELL_TESTED``).

Also here: the Project Report's pooled figures for a Project with no Facets,
which this type has by default and which drew none before.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from opto_fixtures import interval_line, program_text
from pyflic.base import experiment_types as et
from pyflic.base import opto_program as op
from pyflic.base import report_layout as rl
from pyflic.base.metrics import SINGLE_WELL_TESTED
from pyflic.base.project import Project
from pyflic.base.run_jobs import report_job, run_analysis_job

NAME = "Simple12Well"
PARAMS = {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
          "tasting_maximum": 4, "feeding_event_link_gap": 2, "samples_per_second": 5}
#: Odd chambers fed, even starved.
CHAMBERS = {c: ("Fed" if c % 2 else "Starved") for c in range(1, 13)}


def write_csv(directory: Path, *, minutes: float = 20.0, seed: int = 1,
              silent=()) -> None:
    """Five samples a second; every well feeds but those in *silent*, a
    starved fly (even well) twice as often as a fed one, with bouts whose
    length and spacing vary so every tested metric differs between chambers."""
    n = int(minutes * 60 * 5)
    rng = np.random.default_rng(seed)
    cols: dict[str, object] = {"Sample": np.arange(1, n + 1), "Seconds": np.arange(n) / 5.0}
    for w in range(1, 13):
        sig = rng.normal(0.0, 0.3, size=n)
        every = 150 if w % 2 == 0 else 300
        start = 40 + int(rng.integers(0, 30))
        while start + 14 < n and w not in silent:
            length = int(rng.integers(6, 14))
            sig[start:start + length] += 10.0 + rng.normal(0, 0.5, size=length)
            start += every + int(rng.integers(-60, 60))
        cols[f"W{w}"] = np.round(sig, 3)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(directory / "DFM1_0.csv", index=False)


def design(experiment_type: str | None = NAME, **extra) -> dict:
    g = {"transform_licks": False, "params": dict(PARAMS),
         "experimental_design_factors": {"Treatment": ["Fed", "Starved"]}, **extra}
    if experiment_type is not None:
        g["experiment_type"] = experiment_type
    return {"global": g}


def make_project(root: Path, *, members=("run1", "run2"), chambers=None,
                 silent: dict | None = None, **design_args) -> Path:
    """A Project of *members*; *silent* maps a member to the wells where its
    flies never feed."""
    root.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": root.name, "design": design(**design_args)}, sort_keys=False))
    for n, name in enumerate(members):
        write_csv(root / name / "data", seed=n + 1, silent=(silent or {}).get(name, ()))
        (root / name / "flic_config.yaml").write_text(yaml.safe_dump(
            {"dfms": [{"id": 1, "chambers": dict(chambers or CHAMBERS)}]},
            sort_keys=False))
    return root


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


def errors(answer: dict) -> list[str]:
    return [p["message"] for p in answer["problems"] if p["level"] == "error"]


# ---------------------------------------------------------------------------
# The definition
# ---------------------------------------------------------------------------

def test_it_ships_owns_the_single_well_layout_and_expects_no_light():
    etype = et.get_experiment_type(NAME)
    assert etype.is_shipped and etype.resolved_from == "shipped"
    assert etype.display_name == "Simple 12-well"
    assert etype.chamber_layout == "single_well" and not etype.layout_free
    assert etype.resolve_chamber_size({}) == 1
    assert etype.light == "none"
    assert etype.module_ids == ()
    assert etype.required_wells is None
    assert etype.definition.factors == ()          # the Design names its own


@pytest.mark.parametrize("spelling", ["simple12well", "Simple_12Well", "simple 12-well"])
def test_it_is_named_without_case_spaces_hyphens_or_underscores(spelling):
    assert et.get_experiment_type(spelling).name == NAME


def test_its_report_has_no_preference_figure():
    etype = et.get_experiment_type(NAME)
    assert etype.report_set("single_well") == [
        "faceted_licks", "faceted_events", "faceted_medduration",
        "timecourse_licks", "timecourse_events"]


def test_a_config_of_it_states_no_layout():
    etype = et.get_experiment_type(NAME)
    assert etype.validate({"experiment_type": NAME}) == []
    problems = etype.validate({"experiment_type": NAME, "chamber_layout": "single_well",
                               "params": {"chamber_size": 1}})
    assert any("'chamber_layout' is owned" in p for p in problems)
    assert any("'params.chamber_size' is owned" in p for p in problems)


def _program(thresholds) -> op.OptoProgram:
    return op.parse_program(program_text({1: {"intervals": [interval_line(thresholds)]}}))


def test_a_lit_program_is_refused_and_one_with_every_well_off_is_not():
    etype = et.get_experiment_type(NAME)
    assert etype.light_problems(_program([-1] * 12)) == []
    open_loop = etype.light_problems(_program([0] + [-1] * 11))
    assert open_loop and "OpenLoop" in open_loop[0] and "expects no light" in open_loop[0]
    assert etype.light_problems(_program([20] + [-1] * 11))


# ---------------------------------------------------------------------------
# A Project of it
# ---------------------------------------------------------------------------

def test_a_project_pools_its_treatments_and_tests_the_time_between_events(tmp_path):
    root = make_project(tmp_path / "starved")
    answer = quiet(run_analysis_job, root)
    assert answer["ok"], errors(answer)
    project = Project(root)
    assert project.experiment_type.name == NAME
    assert project.chamber_layout == "single_well"
    assert project.metrics() == list(SINGLE_WELL_TESTED)

    stats = (root / "analysis" / "starved_Stats.txt").read_text(encoding="utf-8")
    assert "Experiment type   : Simple 12-well" in stats
    tested = {line.split()[0] for line in stats.splitlines()
              if "Whole recording" in line}
    assert tested == set(SINGLE_WELL_TESTED)
    assert "PI" not in tested and "MeanInt" not in tested

    summary = pd.read_csv(root / "analysis" / "starved_Summary.csv")
    assert set(summary["Experiment"]) == {"run1", "run2"}
    assert not any(c.endswith(("A", "B")) and c[:-1] in ("Licks", "Events")
                   for c in summary.columns)


def test_its_reports_show_the_time_between_events(tmp_path):
    root = make_project(tmp_path / "starved")
    assert quiet(run_analysis_job, root)["ok"]

    member = quiet(report_job, root / "run1")
    assert member["ok"], errors(member)
    text = Path(member["result"]["markdown"]).read_text(encoding="utf-8")
    assert "A simple feeding assay" in text                 # the type's intro
    assert "Median time between events (s)" in text
    assert "Mean time between events (s)" in text
    assert "Preference" not in text

    pooled = quiet(report_job, root)
    assert pooled["ok"], errors(pooled)
    text = Path(pooled["result"]["markdown"]).read_text(encoding="utf-8")
    assert "| Median time between events (s) |" in text
    assert "| Mean time between events (s) |" in text


@pytest.mark.parametrize("experiment_type,extra", [
    (NAME, {}),
    (None, {"chamber_layout": "two_well", "well_names": {"A": "sucrose", "B": "yeast"},
            "chambers": {c: ("Fed" if c % 2 else "Starved") for c in range(1, 7)}}),
])
def test_a_project_with_no_facets_draws_its_pooled_figures(tmp_path, experiment_type,
                                                            extra):
    """The report gave its faceted figures the facet table, which a Project
    with no Facets does not have, so it drew none: they draw from the pooled
    summary, as the Plot Editor's do."""
    from pyflic.base.project_report import _results_blocks

    root = make_project(tmp_path / "plain", experiment_type=experiment_type, **extra)
    assert quiet(run_analysis_job, root)["ok"]
    project = Project(root)
    summary, facet, _missing = project.combined_frames()
    assert facet is None or facet.empty
    blocks = quiet(_results_blocks, project, summary, facet)
    plots = [p for b in blocks if isinstance(b, rl.PlotRow) for p in b.plots]
    titles = [p.title for p in plots]
    assert "Licks (faceted)" in titles and "Events (faceted)" in titles


# ---------------------------------------------------------------------------
# A fly that never fed
# ---------------------------------------------------------------------------

def test_a_chamber_with_no_feeding_event_is_left_out_of_the_time_between():
    """R's interval rule gives a chamber that never fed one interval, the
    whole window; the comparisons leave its time between events out, as
    they leave out its bout durations (ADR-0032)."""
    from pyflic.base.analytics import treatment_comparisons

    frame = pd.DataFrame({
        "Treatment": ["Fed"] * 4 + ["Starved"] * 4,
        "Events": [0, 0, 5, 6, 10, 12, 11, 9],
        "Licks": [0, 0, 50, 60, 100, 120, 110, 90],
        "MedTimeBtw": [3600.0, 3600.0, 300.0, 280.0, 120.0, 110.0, 130.0, 125.0],
        "MeanTimeBtw": [3600.0, 3600.0, 320.0, 290.0, 140.0, 115.0, 135.0, 128.0],
    })
    rows = {r["metric"]: r for r in treatment_comparisons(
        [("Whole recording", frame)], ["Licks", "MedTimeBtw", "MeanTimeBtw"])}
    assert (rows["Licks"]["a"], rows["Licks"]["n_a"]) == ("Fed", 4)
    assert rows["MedTimeBtw"]["n_a"] == 2 and rows["MedTimeBtw"]["mean_a"] == 290.0
    assert rows["MeanTimeBtw"]["n_a"] == 2 and rows["MeanTimeBtw"]["mean_a"] == 305.0
    assert rows["MedTimeBtw"]["n_b"] == 4


def test_a_project_leaves_a_fly_that_never_fed_out_of_the_time_between(tmp_path):
    root = make_project(tmp_path / "starved", silent={"run1": (1,)})
    assert quiet(run_analysis_job, root)["ok"]
    ## The feeding summary keeps R's value: the whole 20-minute window.
    summary = pd.read_csv(root / "run1" / "analysis" / "feeding_summary.csv")
    unfed = summary[summary["Chamber"] == 1].iloc[0]
    assert unfed["Events"] == 0 and unfed["MedTimeBtw"] == pytest.approx(1200.0, abs=1)

    stats = (root / "analysis" / "starved_Stats.txt").read_text(encoding="utf-8")
    counts = {}
    for line in stats.splitlines():
        if "Whole recording" not in line:
            continue
        words = line.split()
        a, b, n_a, n_b = words[3], words[4], int(words[5]), int(words[6])
        counts[words[0]] = {a: n_a, b: n_b}
    assert counts["Licks"] == {"Fed": 12, "Starved": 12}
    assert counts["MedTimeBtw"] == {"Fed": 11, "Starved": 12}
    assert counts["MeanTimeBtw"] == {"Fed": 11, "Starved": 12}
