"""What a script step, a Project Script and a Batch Run do (the Lab Hub's
batch plan, decisions 2, 8, 9 and 10; pyFLIC's D1, D3 to D8, D11, D18 and D23
of its batch audit).

* A two-well "(A+B avg)" metric is drawn as the average of the wells (D1).
* A Project in which a member failed is a failed Project, and so is the
  Batch Run and the command line (D3).
* The chambers the ``constants:`` cutoffs remove are removed before any step
  or plot reads the feeding summary, so Generate plots draws the same on a
  fresh load as after Run analysis (D4).
* ``remove_chambers`` adds a group to what the load excluded (D6).
* ``run_all_analyses`` writes each member's report unless told not to, and
  ``render_publication_figures`` draws the default figures without a
  ``plot_specs.yaml``, as their buttons do (D7, D8).
* A blank number is the default, never a crash (D11).
* A step that writes over an earlier step's file says so (D18).
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pandas as pd
import pytest
import yaml

from pyflic.base import batch as batch_mod
from pyflic.base.project import Project
from pyflic.base.script_editor import project_runner
from pyflic.base.script_editor.project_runner import run_project_script
from pyflic.base.script_editor.runner import ScriptContext, run_experiment_script
from pyflic.base.yaml_config import load_experiment_yaml

from opto_fixtures import make_opto_dir


def _quiet(call, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args, **kwargs)


def _load(root: Path):
    return _quiet(load_experiment_yaml, root, parallel=False, use_disk_cache=False)


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str)
                    else yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _project_dir(root: Path, members=("rep1", "rep2"), **extra) -> Path:
    """A Project whose members a Batch Run finds: a config and a DFM file each."""
    _write(root / "project.yaml", {"name": root.name,
                                   "design": {"global": {"chamber_layout": "two_well"}},
                                   **extra})
    for name in members:
        _write(root / name / "data" / "DFM1_0.csv", "Sample,Seconds\n")
        _write(root / name / "flic_config.yaml", {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    return root


class _Figure:
    def savefig(self, path, **_kwargs):
        Path(path).write_bytes(b"png")


class _Recorder:
    """An experiment that records what each step asked of it."""

    #: The auto-removal (D4) is not what these tests look at.
    filtered_chambers = "applied"

    def __init__(self, root: Path):
        self.experiment_dir = root
        self.analysis_dir = root / "analysis"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        self.calls: list[tuple[str, dict]] = []

    def __getattr__(self, name):
        def call(*_args, **kwargs):
            self.calls.append((name, kwargs))
            return _Figure() if name.startswith("plot_") else []
        return call

    def asked(self, name: str) -> list[dict]:
        return [kwargs for called, kwargs in self.calls if called == name]


def _run(exp, *steps, name="s", context=None) -> list[str]:
    lines: list[str] = []
    run_experiment_script(exp, {"name": name, "steps": list(steps)},
                          context=context, log=lines.append)
    return lines


# ---------------------------------------------------------------------------
# D1: "Med Duration (A+B avg)" is the average
# ---------------------------------------------------------------------------

def test_each_two_well_metric_defaults_to_the_mode_its_label_says():
    """The single-well table, all total, overwrote the two-well defaults."""
    from pyflic.base.metrics import METRIC_DEFAULT_MODE, TWO_WELL_BINNED

    for label, metric, mode in TWO_WELL_BINNED:
        assert METRIC_DEFAULT_MODE[metric] == mode, label
    assert METRIC_DEFAULT_MODE["MedDuration"] == "mean_ab"
    assert METRIC_DEFAULT_MODE["MeanDuration"] == "mean_ab"
    assert METRIC_DEFAULT_MODE["MedTimeBtw"] == "mean_ab"


def test_a_plot_step_with_no_mode_and_generate_plots_draw_the_average(tmp_path):
    from pyflic.base import run_selection as rs
    from pyflic.base.script_editor.actions import default_mode_for_metric

    exp = _Recorder(tmp_path)
    _run(exp, {"action": "plot_binned", "metric": "MedDuration"},
         {"action": "plot_dot", "metric": "MeanDuration"},
         {"action": "plot_moving_window", "metric": "MedTimeBtw"})
    assert exp.asked("plot_binned_metric_by_treatment")[0]["two_well_mode"] == "mean_ab"
    assert exp.asked("plot_dot_metric_by_treatment")[0]["two_well_mode"] == "mean_ab"
    assert exp.asked("plot_moving_window_metric_by_treatment")[0]["two_well_mode"] == "mean_ab"
    ## Generate plots' Chosen metric figures, and the editor's derived default.
    assert rs._metric_mode(rs._Context(None, print, metric="MedDuration")) == "mean_ab"
    assert default_mode_for_metric("MedDuration") == "mean_ab"


# ---------------------------------------------------------------------------
# D11: a blank number is its default
# ---------------------------------------------------------------------------

def test_a_blank_setting_takes_its_default(tmp_path, monkeypatch):
    from pyflic.base import analytics
    from pyflic.base import pdf_report

    boot: list[dict] = []
    monkeypatch.setattr(analytics, "bootstrap_metric", lambda _e, **kw: (
        boot.append(kw) or type("R", (), {"summary": pd.DataFrame()})()))
    report: list[dict] = []
    monkeypatch.setattr(pdf_report, "write_experiment_report",
                        lambda _e, **kw: report.append(kw) or tmp_path / "r.pdf")
    kinds: list[str] = []
    monkeypatch.setattr(analytics, "tidy_events",
                        lambda _e, kind: kinds.append(kind) or pd.DataFrame())

    exp = _Recorder(tmp_path)
    lines = _run(exp,
                 {"action": "binned_csv", "binsize": None},
                 {"action": "plot_binned", "metric": "Licks", "binsize": "", "mode": None},
                 {"action": "pdf_report", "binsize": None},
                 {"action": "plot_moving_window", "window": None, "step": None},
                 {"action": "bootstrap", "metric": "Licks", "n_boot": None, "ci": None},
                 {"action": "tidy_export", "kind": None},
                 {"action": "remove_chambers", "group": None},
                 name="mine", context=ScriptContext(binsize=12.0))
    assert exp.asked("binned_feeding_summary")[0]["binsize_min"] == 12.0
    binned = exp.asked("plot_binned_metric_by_treatment")[0]
    assert (binned["binsize_min"], binned["two_well_mode"]) == (12.0, "total")
    assert report[0]["binsize_min"] == 12.0
    moving = exp.asked("plot_moving_window_metric_by_treatment")[0]
    assert (moving["window_min"], moving["step_min"]) == (60.0, 30.0)
    assert (boot[0]["n_boot"], boot[0]["ci"]) == (2000, 0.95)
    assert kinds == ["feeding"]
    assert (tmp_path / "analysis" / "tidy_feeding_events.csv").is_file()
    ## The group is the script's name, as the help says, never 'None'.
    assert any("group 'mine'" in line for line in lines)
    assert not any("'None'" in line for line in lines)


# ---------------------------------------------------------------------------
# D5: a mistyped kind writes nothing under the mistyped name
# ---------------------------------------------------------------------------

def test_a_mistyped_event_kind_is_refused(tmp_path):
    from pyflic.base import analytics

    with pytest.raises(ValueError, match="tastings"):
        analytics.tidy_events(object(), kind="tastings")
    exp = _Recorder(tmp_path)
    with pytest.raises(ValueError, match="kind"):
        _run(exp, {"action": "tidy_export", "kind": "tastings"})
    assert not list((tmp_path / "analysis").iterdir())


# ---------------------------------------------------------------------------
# D18: a step that writes over an earlier step's file says so
# ---------------------------------------------------------------------------

def test_a_step_that_replaces_an_earlier_steps_file_says_which(tmp_path, monkeypatch):
    from pyflic.base import analytics

    monkeypatch.setattr(analytics, "bootstrap_metric", lambda _e, **kw: type(
        "R", (), {"summary": pd.DataFrame({"x": [1]})})())
    exp = _Recorder(tmp_path)
    lines = _run(exp,
                 {"action": "plot_binned", "metric": "Licks", "mode": "A"},
                 {"action": "plot_binned", "metric": "Licks", "mode": "B"},
                 {"action": "bootstrap", "metric": "Licks", "mode": "A"},
                 {"action": "plot_dot", "metric": "Licks"},
                 {"action": "bootstrap", "metric": "Licks", "mode": "B"})
    replaced = [line for line in lines if line.startswith("[Note] this step replaces")]
    assert len(replaced) == 2, lines
    assert "binned_Licks.png" in replaced[0] and "step 1" in replaced[0]
    assert "bootstrap_Licks.csv" in replaced[1] and "step 3" in replaced[1]


# ---------------------------------------------------------------------------
# D4: the cutoffs' chambers are out before any step or plot
# ---------------------------------------------------------------------------

@pytest.fixture
def cut(tmp_path) -> Path:
    """A one-well recording whose lick cutoff removes 8 of its 12 chambers."""
    root = make_opto_dir(tmp_path / "cut", program=None, light_cases=False,
                         constants={"min_untransformed_licks_cutoff": 1})
    assert len(_load(root).feeding_summary()) == 12
    return root


def _rows(root: Path) -> int:
    return len(pd.read_csv(root / "analysis" / "feeding_summary.csv"))


def test_feeding_csv_alone_leaves_out_the_chambers_the_cutoffs_remove(cut):
    _quiet(_run, _load(cut), {"action": "feeding_csv"})
    assert _rows(cut) == 4
    _quiet(_run, _load(cut), {"action": "run_analysis"})
    assert _rows(cut) == 4


def test_generate_plots_draws_the_same_on_a_fresh_load_as_after_run_analysis(cut):
    def dots(figures) -> int:
        return len(dict(figures)["Dot: Licks"].data)

    fresh = _quiet(run_experiment_script, _load(cut), {"name": "hub", "steps": [
        {"action": "run_plots", "metric": "Licks"}]}, log=lambda _m: None)
    after = _quiet(run_experiment_script, _load(cut), {"name": "hub", "steps": [
        {"action": "run_analysis"}, {"action": "run_plots", "metric": "Licks"}]},
        log=lambda _m: None)
    assert dots(fresh) == dots(after) == 4


def test_generate_plots_itself_removes_them_and_says_what_it_wrote(cut):
    from pyflic.base import run_selection as rs

    exp = _load(cut)
    lines: list[str] = []
    run = _quiet(rs.run_plots, exp, metric="Licks", log=lines.append, keep_figures=False)
    assert len(exp.filtered_chambers) == 8
    assert cut / "analysis" / "removed_chambers.csv" in run.written
    assert any("Auto-removal" in line and "8 chamber(s)" in line for line in lines)


def test_qc_steps_see_the_recording_as_loaded(cut):
    """QC describes the recording, so no cutoff is applied before it."""
    exp = _load(cut)
    _quiet(_run, exp, {"action": "run_qc"})
    assert exp.filtered_chambers is None


def test_write_summary_reports_the_cutoffs_chambers(cut):
    _quiet(_run, _load(cut), {"action": "write_summary"})
    text = (cut / "analysis" / "summary.txt").read_text(encoding="utf-8")
    assert "Total: 8 chamber(s)" in text


# ---------------------------------------------------------------------------
# D6: remove_chambers adds to what the load excluded
# ---------------------------------------------------------------------------

def test_remove_chambers_adds_its_group_to_the_loads(tmp_path):
    from pyflic.base.exclusions import write_exclusions

    root = make_opto_dir(tmp_path / "exp", program=None, light_cases=False)
    write_exclusions(root, "general", {1: [5]})
    write_exclusions(root, "extra", {1: [9]})
    exp = _load(root)
    assert exp.excluded_chambers == {1: [5]}
    _quiet(_run, exp, {"action": "remove_chambers", "group": "extra"},
           {"action": "write_summary"})
    assert exp.excluded_chambers == {1: [5, 9]}
    assert exp.exclusion_group == "general"
    ## The file has not changed since the load: nothing to announce.
    assert exp.exclusions_changed() is None
    text = (root / "analysis" / "summary.txt").read_text(encoding="utf-8")
    assert "'general' + 'extra'" in text
    assert "DFM 1: chamber(s) [5, 9]" in text
    chambers = {int(c) for c in exp.feeding_summary()["Chamber"]}
    assert not chambers & {5, 9}


def test_remove_chambers_of_the_loads_own_group_changes_nothing(tmp_path):
    from pyflic.base.exclusions import write_exclusions

    root = make_opto_dir(tmp_path / "exp", program=None, light_cases=False)
    write_exclusions(root, "general", {1: [5]})
    exp = _load(root)
    _quiet(_run, exp, {"action": "remove_chambers", "group": "general"})
    assert exp.excluded_chambers == {1: [5]}
    assert exp.exclusion_groups_label() == "'general'"
    assert exp.exclusions_changed() is None


# ---------------------------------------------------------------------------
# D3: a member that failed fails its Project, the Batch Run and the command
# ---------------------------------------------------------------------------

@pytest.fixture
def failing_members(monkeypatch):
    ran: list[str] = []

    def fail(_project, member, _recipe, _log):
        ran.append(member)
        raise RuntimeError(f"{member} broke")

    monkeypatch.setattr(project_runner, "_run_experiment_script", fail)
    return ran


def test_a_project_whose_members_failed_fails_after_running_every_member(
        tmp_path, failing_members):
    root = _project_dir(tmp_path / "P", experiment_scripts=[
        {"name": "std", "steps": [{"action": "feeding_csv"}]}])
    lines: list[str] = []
    with pytest.raises(RuntimeError, match=r"2 member\(s\) failed") as err:
        run_project_script(Project(root), {"name": "s", "steps": [
            {"action": "run_in_experiments", "script": "std"},
            {"action": "project_report"}]}, log=lines.append)
    assert failing_members == ["rep1", "rep2"]
    assert "rep1" in str(err.value) and "rep2" in str(err.value)
    assert any("0/2 member(s) ok" in line for line in lines)
    ## The step failed, so the next one did not run on its results.
    assert not any("Create project report" in line for line in lines)


def test_a_batch_whose_members_all_failed_is_a_failed_batch(tmp_path, failing_members):
    batch = tmp_path / "batch"
    script = [{"name": "batch", "steps": [{"action": "run_in_experiments", "script": "std"}]}]
    central = [{"name": "std", "steps": [{"action": "feeding_csv"}]}]
    for name in ("ProjA", "ProjB"):
        _project_dir(batch / name, experiment_scripts=central, scripts=script)
    lines: list[str] = []
    results = batch_mod.run_batch(batch, log=lines.append)
    assert set(results) == {"ProjA", "ProjB"}
    assert all(message != "ok" for message in results.values())
    assert any("[ProjA] FAILED" in line for line in lines)
    ## The last line says how many completed and names the rest.
    assert lines[-1] == ("Batch Run complete: 0/2 Project(s) succeeded; "
                         "not completed: ProjA, ProjB.")
    summary = batch_mod.Batch(batch).run(log=lambda _m: None)
    assert (summary["succeeded"], summary["failed"]) == (0, 2)


def test_a_batch_that_succeeded_says_so_last(tmp_path, monkeypatch):
    monkeypatch.setattr(project_runner, "_run_experiment_script",
                        lambda *_a: None)
    batch = tmp_path / "batch"
    _project_dir(batch / "ProjA", experiment_scripts=[
        {"name": "std", "steps": [{"action": "feeding_csv"}]}],
        scripts=[{"name": "batch", "steps": [
            {"action": "run_in_experiments", "script": "std"}]}])
    lines: list[str] = []
    assert batch_mod.run_batch(batch, log=lines.append) == {"ProjA": "ok"}
    assert lines[-1] == "Batch Run complete: 1/1 Project(s) succeeded."


def test_a_project_the_batch_has_not_is_named_as_it_was_given(tmp_path, monkeypatch):
    """Windows compares names without regard to case: the name was folded to
    compare it, and the log then said ``ghost`` for ``Ghost``."""
    import ntpath

    monkeypatch.setattr(batch_mod.os.path, "normcase", ntpath.normcase)
    batch = tmp_path / "batch"
    _project_dir(batch / "ProjA", experiment_scripts=[], scripts=[])
    lines: list[str] = []
    assert batch_mod.run_batch(batch, project_names=["Sept/Ghost"], log=lines.append) == {}
    assert lines[0] == "[Sept/Ghost] not a Project in this Batch — ignored"


def test_a_typo_in_the_experiment_script_fails_the_project_before_it_runs(
        tmp_path, failing_members):
    batch = tmp_path / "batch"
    _project_dir(batch / "ProjA",
                 experiment_scripts=[{"name": "typo", "steps": [{"action": "basic_analysys"}]}],
                 scripts=[{"name": "batch", "steps": [
                     {"action": "run_in_experiments", "script": "typo"}]}])
    results = batch_mod.run_batch(batch, log=lambda _m: None)
    assert "basic_analysys" in results["ProjA"]
    assert failing_members == []


# ---------------------------------------------------------------------------
# D7 and D8: a script step does what its button does
# ---------------------------------------------------------------------------

def test_run_all_analyses_writes_member_reports_unless_told_not_to(tmp_path):
    from pyflic.base.script_editor.project_actions import PROJECT_ACTIONS_BY_NAME

    project = Project(_project_dir(tmp_path / "P"))
    asked: list[dict] = []
    project.run_all = lambda **kw: asked.append(kw) or []
    run_project_script(project, {"name": "s", "steps": [{"action": "run_all_analyses"}]},
                       log=lambda _m: None)
    run_project_script(project, {"name": "s", "steps": [
        {"action": "run_all_analyses", "reports": False}]}, log=lambda _m: None)
    assert [kw["make_reports"] for kw in asked] == [True, False]
    reports = next(p for p in PROJECT_ACTIONS_BY_NAME["run_all_analyses"].params
                   if p.key == "reports")
    assert reports.default is True


def test_render_publication_figures_draws_the_defaults_without_plot_specs(
        tmp_path, monkeypatch):
    from pyflic.base import pubfigures

    project = Project(_project_dir(tmp_path / "P"))
    assert not (Path(project.project_directory) / pubfigures.SPECS_FILENAME).exists()
    asked: list[dict] = []
    monkeypatch.setattr(pubfigures, "render_all",
                        lambda p, **kw: asked.append(kw) or ["a.svg", "b.svg"])
    lines: list[str] = []
    run_project_script(project, {"name": "s", "steps": [
        {"action": "render_publication_figures"}]}, log=lines.append)
    assert len(asked) == 1
    assert asked[0]["fmt"] == "svg" and asked[0]["only"] is None
    assert any("2 figure(s) written" in line for line in lines)
    assert not any("skipped" in line for line in lines)


# ---------------------------------------------------------------------------
# D23: validate_design reports the Project it checked
# ---------------------------------------------------------------------------

def test_validate_design_reports_the_project_as_it_is_on_disk(tmp_path):
    root = _project_dir(tmp_path / "P")
    project = Project(root)
    project.warnings.append("a note from an earlier load")
    _write(root / "rep3" / "data" / "DFM1_0.csv", "Sample,Seconds\n")
    _write(root / "rep3" / "flic_config.yaml", {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    lines: list[str] = []
    run_project_script(project, {"name": "s", "steps": [{"action": "validate_design"}]},
                       log=lines.append)
    assert any("3 member(s)" in line for line in lines), lines
    assert not any("a note from an earlier load" in line for line in lines)
