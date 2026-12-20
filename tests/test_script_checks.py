"""What a script check refuses before anything runs (the Lab Hub's batch plan,
decision 3; pyFLIC's D12, D14, D15, D16 and D24 of its batch audit).

A run of an Experiment Script or a Project Script refuses, naming the step:

* a step it does not know, and a step that is not a mapping;
* a setting it does not know, except the retired ones (``start``, ``end``,
  and ``config`` on ``plot_breaking_point``), which still run as before;
* a value of the wrong kind, outside its choices or outside its range;
* a required value left out (only what has no default when the step runs);
* a script with no steps, and a script whose name two scripts share.

A step that does not apply to the experiment (a two-well step on a one-well
recording) is not refused: it is skipped with a line in the log, as before.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pyflic.base.project import Project
from pyflic.base.script_editor.actions import ACTIONS, step_problems, validation_issues
from pyflic.base.script_editor.project_actions import PROJECT_ACTIONS
from pyflic.base.script_editor.project_runner import (run_project_script,
                                                      validate_project_script)
from pyflic.base.script_editor.runner import (run_experiment_script,
                                              validate_experiment_script)


def _make_project(tmp_path: Path, **extra) -> Project:
    root = tmp_path / "proj"
    payload = {"name": "proj", "design": {"global": {"chamber_layout": "two_well"}}}
    payload.update(extra)
    root.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    for name in ("rep1", "rep2"):
        (root / name / "data").mkdir(parents=True)
        (root / name / "flic_config.yaml").write_text(
            yaml.safe_dump({"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]}),
            encoding="utf-8")
    return Project(root)


class _Untouchable:
    """An experiment no step may reach: a refused script runs nothing."""

    analysis_dir = Path("/nonexistent")

    def __getattr__(self, name):
        raise AssertionError(f"a step ran: it asked for {name}")


def _problems(*steps) -> list[str]:
    return validate_experiment_script({"name": "s", "steps": list(steps)})


# ---------------------------------------------------------------------------
# D14: an Experiment Script is checked, and refused before its first step
# ---------------------------------------------------------------------------

def test_a_mistyped_step_is_refused_naming_it():
    problems = _problems({"action": "basic_analysys"}, {"action": "feeding_cvs"})
    assert any(p.startswith("step 1:") and "basic_analysys" in p for p in problems)
    assert any(p.startswith("step 2:") and "feeding_cvs" in p for p in problems)


def test_a_refused_experiment_script_runs_no_step():
    script = {"name": "typo", "steps": [{"action": "load"}, {"action": "feeding_cvs"}]}
    with pytest.raises(ValueError, match=r"Experiment Script 'typo' is not runnable") as err:
        run_experiment_script(_Untouchable(), script, log=lambda _m: None)
    assert "step 2" in str(err.value) and "feeding_cvs" in str(err.value)


def test_a_misspelt_setting_is_refused_and_the_right_one_suggested():
    problems = _problems({"action": "binned_csv", "bin_size": 5})
    assert len(problems) == 1
    assert "bin_size" in problems[0] and "binsize" in problems[0]


def test_a_project_action_in_an_experiment_script_says_where_it_belongs():
    problems = _problems({"action": "build_combined_analysis"})
    assert problems and "Project Script" in problems[0]


def test_slice_is_a_setting_of_every_step_and_the_retired_ones_still_run():
    """``slice:`` is honoured on every step (ADR-0020), though 18 actions show
    no field for it; ``start``/``end`` are retired and skipped with a line;
    ``config`` on ``plot_breaking_point`` was retired on 2026-09-22."""
    assert _problems({"action": "light_summary", "slice": "early"}) == []
    assert _problems({"action": "feeding_csv", "start": 0, "end": 360}) == []
    assert _problems({"action": "plot_breaking_point", "config": 1}) == []


def test_every_step_the_catalogue_adds_passes_the_check():
    """What the palette adds, with every default filled in, is never refused."""
    from pyflic.base.script_editor.actions import param_default

    for capabilities in (frozenset(), frozenset({"two_well"})):
        for act in ACTIONS:
            step = {"action": act.action}
            for p in act.params:
                value = param_default(p, capabilities)
                if value is not None:
                    step[p.key] = value
            if act.action == "param_sensitivity":
                step["values"] = [1.0, 2.0]
            assert step_problems(step) == [], step


def test_the_hubs_own_steps_pass_the_check():
    """The Hub's Run QC, Run analysis and Generate plots are one-step scripts."""
    assert _problems({"action": "run_qc"},
                     {"action": "run_analysis", "binsize": 5.0},
                     {"action": "run_plots", "metric": "Events", "binsize": 30.0},
                     {"action": "run_plots", "metric": "Licks", "binsize": 0.5,
                      "slice": "early"}) == []


# ---------------------------------------------------------------------------
# D12: a step that is not a mapping
# ---------------------------------------------------------------------------

def test_a_step_written_as_a_bare_name_is_a_problem_not_a_crash():
    problems = validate_experiment_script({"name": "s", "steps": ["binned_csv"]})
    assert problems == ["step 1: is not a mapping with an action (write it as "
                        "'- action: binned_csv')"]
    with pytest.raises(ValueError, match="not runnable"):
        run_experiment_script(_Untouchable(), {"name": "s", "steps": ["binned_csv"]},
                              log=lambda _m: None)


def test_a_project_step_that_is_not_a_mapping_is_a_problem(tmp_path):
    project = _make_project(tmp_path)
    problems = validate_project_script(project, {"name": "s", "steps": ["run_all_analyses"]})
    assert problems and problems[0].startswith("step 1: is not a mapping")
    problems = validate_project_script(project, {"name": "s",
                                                 "steps": {"action": "validate_design"}})
    assert problems == ["steps: is not a list of steps"]


def test_a_step_without_an_action_is_a_problem():
    assert _problems({"metric": "Licks"}) == ["step 1: has no action"]


def test_only_given_as_a_number_names_a_member_that_is_not_there(tmp_path):
    project = _make_project(
        tmp_path, experiment_scripts=[{"name": "std", "steps": [{"action": "feeding_csv"}]}])
    problems = validate_project_script(project, {"name": "s", "steps": [
        {"action": "run_in_experiments", "script": "std", "only": 5}]})
    assert any("'5'" in p and "not in this project" in p for p in problems)


# ---------------------------------------------------------------------------
# D24: a script with no steps
# ---------------------------------------------------------------------------

def test_a_script_with_no_steps_is_refused_at_both_levels(tmp_path):
    assert validate_experiment_script({"name": "s"}) == ["has no steps"]
    assert validate_experiment_script({"name": "s", "steps": []}) == ["has no steps"]
    project = _make_project(tmp_path)
    assert validate_project_script(project, {"name": "s"}) == ["has no steps"]
    with pytest.raises(ValueError, match="has no steps"):
        run_project_script(project, {"name": "s"}, log=lambda _m: None)


def test_a_named_experiment_script_with_no_steps_is_refused_by_the_project(tmp_path):
    project = _make_project(tmp_path, experiment_scripts=[{"name": "empty"}])
    problems = validate_project_script(project, {"name": "s", "steps": [
        {"action": "run_in_experiments", "script": "empty"}]})
    assert any("empty" in p and "has no steps" in p for p in problems)


# ---------------------------------------------------------------------------
# D14 through a Project: run_in_experiments checks what it will run
# ---------------------------------------------------------------------------

def test_a_project_checks_the_experiment_script_it_runs_in_members(tmp_path):
    project = _make_project(tmp_path, experiment_scripts=[
        {"name": "typo", "steps": [{"action": "basic_analysys"}]}])
    problems = validate_project_script(project, {"name": "s", "steps": [
        {"action": "run_in_experiments", "script": "typo"}]})
    assert any("'typo'" in p and "basic_analysys" in p for p in problems)


def test_a_members_own_script_is_checked_too(tmp_path):
    project = _make_project(tmp_path)
    config = Path(project.experiment_dir("rep1")) / "flic_config.yaml"
    payload = yaml.safe_load(config.read_text())
    payload["scripts"] = [{"name": "local", "steps": [{"action": "binned_csv",
                                                       "bin_size": 5}]}]
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    project = Project(project.project_directory)
    problems = validate_project_script(project, {"name": "s", "steps": [
        {"action": "run_in_experiments", "script": "local"}]})
    assert any("rep1" in p and "bin_size" in p for p in problems)


# ---------------------------------------------------------------------------
# Two scripts of one name
# ---------------------------------------------------------------------------

def test_two_project_scripts_of_one_name_are_refused(tmp_path):
    project = _make_project(tmp_path, scripts=[
        {"name": "batch", "steps": [{"action": "validate_design"}]},
        {"name": "batch", "steps": [{"action": "project_report"}]}])
    problems = validate_project_script(project, project.find_script("batch"))
    assert any("2 Project Scripts named 'batch'" in p for p in problems)


def test_two_experiment_scripts_of_one_name_are_refused(tmp_path):
    project = _make_project(tmp_path, experiment_scripts=[
        {"name": "std", "steps": [{"action": "feeding_csv"}]},
        {"name": "std", "steps": [{"action": "binned_csv"}]}])
    problems = validate_project_script(project, {"name": "s", "steps": [
        {"action": "run_in_experiments", "script": "std"}]})
    assert any("2 Experiment Scripts named 'std'" in p and "experiment_scripts" in p
               for p in problems)


# ---------------------------------------------------------------------------
# D15: "required" means what has no default when the step runs
# ---------------------------------------------------------------------------

def test_only_what_has_no_default_at_run_time_is_required():
    required = {(a.action, p.key) for a in (*ACTIONS, *PROJECT_ACTIONS)
                for p in a.params if p.required}
    assert required == {("param_sensitivity", "values"), ("run_in_experiments", "script")}


def test_a_bare_step_whose_settings_have_defaults_is_not_flagged():
    """The runner supplies the default; the editor flagged them anyway."""
    for action in ("run_plots", "plot_moving_window", "plot_binned", "plot_dot",
                   "plot_well_comparison", "bootstrap", "compare"):
        assert _problems({"action": action}) == [], action
        assert validation_issues({"action": action},
                                 experiment_type=frozenset({"two_well"})) == [], action


def test_a_sweep_with_no_values_is_refused():
    """It ran, wrote a 4-byte CSV and said Wrote:."""
    for step in ({"action": "param_sensitivity", "parameter": "feeding_threshold"},
                 {"action": "param_sensitivity", "values": []},
                 {"action": "param_sensitivity", "values": ""}):
        problems = _problems(step)
        assert len(problems) == 1 and "values" in problems[0], step


# ---------------------------------------------------------------------------
# D16: values are checked: choices, kinds and ranges
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step, key", [
    ({"action": "plot_binned", "mode": "sum"}, "mode"),
    ({"action": "tidy_export", "kind": "tastings"}, "kind"),
    ({"action": "compare", "model": "glm"}, "model"),
    ({"action": "binned_csv", "binsize": 0.0}, "binsize"),
    ({"action": "binned_csv", "binsize": -1}, "binsize"),
    ({"action": "binned_csv", "binsize": 601}, "binsize"),
    ({"action": "binned_csv", "binsize": "ten"}, "binsize"),
    ({"action": "plot_moving_window", "window": 0}, "window"),
    ({"action": "bootstrap", "n_boot": 0}, "n_boot"),
    ({"action": "bootstrap", "n_boot": 2.5}, "n_boot"),
    ({"action": "bootstrap", "ci": 1.5}, "ci"),
    ({"action": "bootstrap", "seed": -3}, "seed"),
    ({"action": "param_sensitivity", "values": "1, two"}, "values"),
    ({"action": "load", "parallel": "false"}, "parallel"),
    ({"action": "remove_chambers", "group": ["a", "b"]}, "group"),
    ({"action": "plot_binned", "metric": ["Licks"]}, "metric"),
])
def test_a_wrong_value_is_refused_naming_its_setting(step, key):
    problems = _problems(step)
    assert len(problems) == 1, problems
    assert problems[0].startswith(f"step 1: {key}"), problems


@pytest.mark.parametrize("step", [
    {"action": "binned_csv", "binsize": 0.5},
    {"action": "binned_csv", "binsize": 600},
    {"action": "binned_csv", "binsize": "10"},
    {"action": "bootstrap", "n_boot": 500, "ci": 0.9, "seed": 7},
    {"action": "bootstrap", "n_boot": 500.0},
    {"action": "param_sensitivity", "values": "1, 2.5"},
    {"action": "param_sensitivity", "values": [1, 2.5]},
    {"action": "compare", "factors": "Genotype, Sex"},
    {"action": "pdf_report", "metrics": ["Licks", "Events"]},
    {"action": "remove_chambers", "group": 3},
])
def test_a_right_value_in_either_written_form_passes(step):
    assert _problems(step) == []


def test_a_blank_value_means_the_default_and_is_never_refused():
    """D11: a hand-written ``binsize:`` with nothing after it."""
    assert _problems({"action": "binned_csv", "binsize": None},
                     {"action": "plot_binned", "metric": "Licks", "mode": None},
                     {"action": "remove_chambers", "group": ""},
                     {"action": "bootstrap", "n_boot": None, "seed": None},
                     {"action": "tidy_export", "kind": None}) == []


def test_every_number_has_a_range():
    """A number with no smallest value let the editor write binsize: 0.0."""
    for act in ACTIONS:
        for p in act.params:
            if p.type in ("int", "float"):
                assert p.minimum is not None, (act.action, p.key)


def test_a_project_value_is_checked_too(tmp_path):
    project = _make_project(tmp_path)
    for step, key in (({"action": "run_all_analyses", "reports": "false"}, "reports"),
                      ({"action": "render_publication_figures", "format": "png"}, "format"),
                      ({"action": "generate_ai_narrative", "provider": "gemini"}, "provider"),
                      ({"action": "project_report", "ai_sumary": True}, "ai_sumary")):
        problems = validate_project_script(project, {"name": "s", "steps": [step]})
        assert len(problems) == 1 and problems[0].startswith(f"step 1: {key}"), problems


def test_the_editor_flags_what_the_run_refuses():
    """The step card's warning and the run's refusal say the same thing."""
    issues = validation_issues({"action": "binned_csv", "bin_size": 5})
    assert any("bin_size" in i for i in issues)
    issues = validation_issues({"action": "plot_binned", "mode": "sum"})
    assert any("mode" in i for i in issues)


# ---------------------------------------------------------------------------
# The catalogue loads no Qt: lint, a Lookup, checks scripts with it, and a
# headless Batch Run picks its script with it
# ---------------------------------------------------------------------------

def test_the_catalogue_and_a_batchs_choice_of_script_load_no_qt(tmp_path):
    import os
    import subprocess
    import sys

    _make_project(tmp_path, scripts=[{"name": "batch", "steps": [
        {"action": "validate_design"}]}])
    env = {k: v for k, v in os.environ.items()
           if k not in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")}
    script = (
        "import sys\n"
        "from pyflic.base.batch import resolve_designated_script\n"
        "from pyflic.base.project import Project\n"
        "from pyflic.base.script_editor.runner import validate_experiment_script\n"
        f"chosen, source = resolve_designated_script(None, [], Project({str(tmp_path / 'proj')!r}))\n"
        "assert chosen['name'] == 'batch', chosen\n"
        "assert validate_experiment_script({'name': 's', 'steps': [{'action': 'x'}]})\n"
        "import pyflic.base.script_editor as package\n"
        "assert 'ScriptEditorWindow' in package.__all__\n"
        "qt = sorted(m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'qtawesome'))\n"
        "sys.stdout.write(f'RESULT {qt}')\n")
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                          capture_output=True, timeout=120)
    assert done.stdout.decode().strip() == "RESULT []", done.stderr.decode(errors="replace")
