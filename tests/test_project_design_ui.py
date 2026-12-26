"""The Design as an authority the user can actually state and every Member
carries: the project.yaml editor, the two script levels, and the config
editor's refusal to let a Member contradict its Project (ADR-0005).

Headless — the widgets are driven directly.  What is asserted is the contract:
where a setting may be *edited*, what a save *writes*, and which tile is live.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from pyflic.base import project as project_mod  # noqa: E402
from pyflic.base.config_editor import FLICConfigEditor  # noqa: E402
from pyflic.base.design_editor import ProjectDesignDialog  # noqa: E402
from pyflic.base.hub import AnalysisHubWindow  # noqa: E402

DESIGN_GLOBAL = {
    "experiment_type": "hedonic",
    "transform_licks": False,
    "params": {"feeding_threshold": 42, "samples_per_second": 5},
    "well_names": {"A": "S5", "B": "S5Y5"},
    "experimental_design_factors": {"Genotype": ["w1118", "CS"],
                                    "Sex": ["M", "F"]},
    "constants": {"min_untransformed_licks_cutoff": 20},
}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "Proj"
    _write(root / "project.yaml",
           {"name": "Proj", "design": {"global": DESIGN_GLOBAL},
            "scripts": [{"name": "batch", "steps": []}]})
    for dfm in (1, 2):
        (root / "rep1" / "data").mkdir(parents=True, exist_ok=True)
        (root / "rep1" / "data" / f"DFM{dfm}_0.csv").write_text(
            "Sample,Seconds\n", encoding="utf-8")
    _write(root / "rep1" / "flic_config.yaml",
           {"dfms": [{"id": 1, "chambers": {1: "w1118, M", 2: "CS, F"}}],
            "scripts": [{"name": "mine", "steps": [{"action": "load"}]}]})
    return root


# ---------------------------------------------------------------------------
# The project.yaml editor
# ---------------------------------------------------------------------------

def test_design_dialog_round_trips_an_existing_design(app, project):
    dialog = ProjectDesignDialog(start_dir=str(project))

    assert dialog.type_combo.currentData() == "Hedonic"
    assert dialog.well_a_edit.text() == "S5"
    assert dialog.transform_check.isChecked() is False
    assert dialog.factors_widget.get_factors() == \
        DESIGN_GLOBAL["experimental_design_factors"]

    built = dialog._build_design()["global"]
    assert built["params"]["feeding_threshold"] == 42
    assert built["experimental_design_factors"] == \
        DESIGN_GLOBAL["experimental_design_factors"]
    ## The type owns the layout: it is derived, never written (ADR-0007).
    assert "chamber_layout" not in built


def test_design_dialog_writes_project_yaml(app, tmp_path):
    root = tmp_path / "fresh"
    root.mkdir()
    dialog = ProjectDesignDialog(start_dir=str(root))
    dialog.name_edit.setText("Fresh")
    dialog.factors_widget.load_factors({"Treatment": ["Ctrl", "Exp"]})
    dialog.well_a_edit.setText("S5")
    dialog.well_b_edit.setText("S5Y5")
    dialog._save()

    assert dialog.saved_dir == str(root)
    written = yaml.safe_load((root / "project.yaml").read_text())
    assert written["name"] == "Fresh"
    assert written["design"]["global"]["experimental_design_factors"] == \
        {"Treatment": ["Ctrl", "Exp"]}
    ## Every Project ships a visible default Project Script.
    assert [s["name"] for s in written["scripts"]] == ["batch"]


def test_the_experiment_factor_box_round_trips_project_yaml(app, tmp_path):
    """Treat each experiment as a factor: ticked for a new Project, saved at
    the top of project.yaml outside design:, and read back as saved; a value
    the file holds that is neither true nor false offers the default, so
    Save mends it (the Lab Hub's replicates plan)."""
    root = tmp_path / "fresh"
    root.mkdir()
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert dialog.experiment_box.text() == "Treat each experiment as a factor"
    assert dialog.experiment_box.isChecked()
    dialog.factors_widget.load_factors({"Treatment": ["Ctrl", "Exp"]})
    dialog._save()
    written = yaml.safe_load((root / "project.yaml").read_text())
    assert written["experiment_factor"] is True
    assert "experiment_factor" not in written["design"]["global"]

    dialog = ProjectDesignDialog(start_dir=str(root))
    assert dialog.experiment_box.isChecked()
    dialog.experiment_box.setChecked(False)
    dialog._save()
    assert yaml.safe_load((root / "project.yaml").read_text())["experiment_factor"] is False
    assert not ProjectDesignDialog(start_dir=str(root)).experiment_box.isChecked()

    text = (root / "project.yaml").read_text().replace("experiment_factor: false",
                                                       "experiment_factor: maybe")
    (root / "project.yaml").write_text(text)
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert dialog.experiment_box.isChecked()
    dialog._save()
    assert yaml.safe_load((root / "project.yaml").read_text())["experiment_factor"] is True


@pytest.mark.parametrize("name", ["drug:trial", "a/b", "trial.", "CON"])
def test_a_new_project_name_windows_cannot_make_is_refused(app, tmp_path, monkeypatch, name):
    """The name goes into the Project's tables and report: one Windows cannot
    make is refused on every computer (Scott, 2026-12-12)."""
    root = tmp_path / "fresh"
    root.mkdir()
    dialog = ProjectDesignDialog(start_dir=str(root))
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)
    dialog.name_edit.setText(name)
    dialog.factors_widget.load_factors({"Treatment": ["Ctrl", "Exp"]})
    dialog._save()
    assert dialog.saved_dir is None and not (root / "project.yaml").exists()
    assert warned and warned[0].startswith(f"The Project cannot be named '{name}': ")


def test_a_new_project_is_never_made_in_a_folder_of_another_name(app, tmp_path, monkeypatch):
    """Windows drops the dot a folder's name ends in without a word: a Project
    given a name of its own in ``trial.`` was made in ``trial``."""
    dialog = ProjectDesignDialog(start_dir=str(tmp_path))
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)
    dialog.dir_edit.setText(str(tmp_path / "trial."))
    dialog.name_edit.setText("drug trial")
    dialog.factors_widget.load_factors({"Treatment": ["Ctrl", "Exp"]})
    dialog._save()
    if dialog.saved_dir is None:
        assert warned == ["The Project's folder cannot be named 'trial.': it ends in a dot or "
                          "a space, which Windows drops from a name.  Choose another name."]
        assert os.listdir(tmp_path) == []
    else:                                      # macOS and Linux make it as given
        assert os.listdir(tmp_path) == ["trial."] and not warned


def test_a_project_name_already_saved_is_taken_as_it_is(app, tmp_path, monkeypatch):
    root = tmp_path / "old"
    _write(root / "project.yaml", {"name": "drug:trial", "design": {"global": {
        "experimental_design_factors": {"Treatment": ["Ctrl", "Exp"]}}}})
    dialog = ProjectDesignDialog(start_dir=str(root))
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)
    dialog._save()
    assert dialog.saved_dir == str(root) and not warned
    assert yaml.safe_load((root / "project.yaml").read_text(
        encoding="utf-8"))["name"] == "drug:trial"


def test_design_dialog_refuses_an_experiment_directory(app, tmp_path,
                                                       monkeypatch):
    root = tmp_path / "standalone"
    _write(root / "flic_config.yaml", {"dfms": []})
    dialog = ProjectDesignDialog(start_dir=str(root))
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)
    dialog._save()

    assert dialog.saved_dir is None
    assert not (root / "project.yaml").exists()
    assert warned and "Experiment Directory" in warned[0]


def test_phase_names_must_match_the_cutoffs(app, tmp_path, monkeypatch):
    dialog = ProjectDesignDialog(start_dir=str(tmp_path))
    dialog.cutoffs_edit.setText("10, 70")
    dialog.labels_edit.setText("Only, Two")
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)

    assert dialog._build_design() is None
    assert warned and "3 names" in warned[0]


def test_design_dialog_optional_auto_filter_checkboxes(app, tmp_path):
    """Unchecked cutoffs write null; checked + blank inherit (omit the key)."""
    root = tmp_path / "opt"
    _write(root / "project.yaml", {"name": "Opt", "design": {"global": {
        "experiment_type": "Hedonic",
        "well_names": {"A": "S5", "B": "S5Y5"},
        "constants": {"max_events_cutoff": None},
    }}})
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert not dialog.constant_checks["max_events_cutoff"].isChecked()
    assert dialog.constant_checks["min_untransformed_licks_cutoff"].isChecked()
    assert dialog.constant_edits["min_untransformed_licks_cutoff"].text() == ""

    constants = dialog._build_design()["global"]["constants"]
    assert constants["max_events_cutoff"] is None
    assert "min_untransformed_licks_cutoff" not in constants

    dialog.constant_checks["min_untransformed_licks_cutoff"].setChecked(True)
    dialog.constant_edits["min_untransformed_licks_cutoff"].setText("35")
    constants = dialog._build_design()["global"]["constants"]
    assert constants["min_untransformed_licks_cutoff"] == 35


def test_an_unchecked_cutoff_the_type_has_no_default_for_writes_nothing(app, tmp_path):
    """Null turns a *typed* cutoff off (ADR-0011).  Custom has no lick cutoff,
    so an unchecked box is already off, and a look-and-save of a design that
    says nothing of it must not add ``min_untransformed_licks_cutoff: null``.
    A null the file states is kept."""
    root = tmp_path / "custom"
    _write(root / "project.yaml", {"name": "C", "design": {"global": {
        "experiment_type": "Custom", "chamber_layout": "single_well"}}})
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert not dialog.constant_checks["min_untransformed_licks_cutoff"].isChecked()
    assert "min_untransformed_licks_cutoff" not in (
        dialog._build_design()["global"].get("constants") or {})

    stated = tmp_path / "stated"
    _write(stated / "project.yaml", {"name": "S", "design": {"global": {
        "experiment_type": "Custom", "chamber_layout": "single_well",
        "constants": {"min_untransformed_licks_cutoff": None}}}})
    dialog = ProjectDesignDialog(start_dir=str(stated))
    constants = dialog._build_design()["global"]["constants"]
    assert constants["min_untransformed_licks_cutoff"] is None


# ---------------------------------------------------------------------------
# Members inherit it
# ---------------------------------------------------------------------------

def test_member_config_shows_the_design_and_refuses_to_edit_it(app, project):
    editor = FLICConfigEditor(project / "rep1" / "flic_config.yaml")

    assert editor._design is not None
    assert editor._design_banner.text().startswith("<b>These settings")
    ## Shown — the member's editor is where someone looks for what is in force.
    assert editor._global_params.get_values()["feeding_threshold"] == 42
    assert editor._factors_widget.get_factors() == \
        DESIGN_GLOBAL["experimental_design_factors"]
    ## …but not edited here.
    assert not editor._experiment_type_combo.isEnabled()
    assert not editor._well_a_edit.isEnabled()
    assert not editor._global_params._input_widgets[
        "feeding_threshold"].isEnabled()


def test_member_save_writes_the_design_copy_and_keeps_its_scripts(
        app, project, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    ## The editor confirms a save with a modal box; headless it would block.
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: None))
    path = project / "rep1" / "flic_config.yaml"
    editor = FLICConfigEditor(path)
    editor._write_yaml(path)

    written = yaml.safe_load(path.read_text())
    ## The Design Copy only (ADR-0025): the file reads on its own, and every
    ## analysis setting is still inherited from the authority.
    assert written["global"] == project_mod.design_copy(DESIGN_GLOBAL)
    assert "params" not in written["global"]
    ## The member's own scripts are not this editor's to delete.
    assert [s["name"] for s in written["scripts"]] == ["mine"]
    assert written["dfms"][0]["chambers"] == {1: "w1118, M", 2: "CS, F"}
    ## And the Project still loads, which is the whole point of the refusal.
    assert project_mod.Project(project).member_names == ["rep1"]


def test_design_factors_split_a_members_chamber_assignments(app, project):
    editor = FLICConfigEditor(project / "rep1" / "flic_config.yaml")
    table = editor._dfm_widgets[0]._chamber_table

    headers = [table.horizontalHeaderItem(i).text()
               for i in range(table.columnCount())]
    assert headers == ["Chamber", "Genotype", "Sex"]
    assert [table.item(0, c).text() for c in (1, 2)] == ["w1118", "M"]


def test_only_physical_keys_may_be_overridden_inside_a_project(app, project):
    editor = FLICConfigEditor(project / "rep1" / "flic_config.yaml")
    checks = editor._dfm_widgets[0]._params_form._enable_checks

    assert checks["pi_direction"].isEnabled()
    assert not checks["feeding_threshold"].isEnabled()


def test_a_standalone_experiment_stays_free(app, tmp_path):
    path = tmp_path / "solo" / "flic_config.yaml"
    _write(path, {"global": {"params": {"feeding_threshold": 7}},
                  "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    editor = FLICConfigEditor(path)

    assert editor._design is None
    assert editor._global_params._input_widgets["feeding_threshold"].isEnabled()
    assert "global" in editor._collect_yaml()


# ---------------------------------------------------------------------------
# Reinforcing the design in members already on disk
# ---------------------------------------------------------------------------

def test_adopt_design_writes_the_design_copy_and_nothing_else(tmp_path, project):
    member = project / "rep1" / "flic_config.yaml"
    payload = yaml.safe_load(member.read_text())
    payload["global"] = {"params": {"feeding_threshold": 999}}
    payload["about"] = {"title": "Rep 1"}
    _write(member, payload)

    stating = project_mod.members_stating_global(project)
    assert stating == [("rep1", False)]
    with pytest.raises(ValueError):
        project_mod.Project(project)   # the deviation is fatal, as designed

    assert project_mod.adopt_design(project) == ["rep1"]
    after = yaml.safe_load(member.read_text())
    ## The analysis setting is gone (the design owns it); the description of
    ## the recording is copied in, so the config reads on its own (ADR-0025).
    assert after["global"] == project_mod.design_copy(DESIGN_GLOBAL)
    assert "params" not in after["global"]
    assert [s["name"] for s in after["scripts"]] == ["mine"]
    assert after["about"] == {"title": "Rep 1"}
    assert project_mod.Project(project).member_names == ["rep1"]
    assert project_mod.adopt_design(project) == []      # nothing left to do


def test_adopt_design_refuses_without_a_design(tmp_path):
    root = tmp_path / "NoDesign"
    _write(root / "project.yaml", {"name": "NoDesign"})
    _write(root / "rep1" / "flic_config.yaml",
           {"global": {"params": {}}, "dfms": []})

    with pytest.raises(ValueError):
        project_mod.adopt_design(root)


# ---------------------------------------------------------------------------
# The two script levels sit in their own tiles
# ---------------------------------------------------------------------------

def test_scripts_tile_waits_for_a_loaded_member(app, project):
    hub = AnalysisHubWindow(target=str(project))
    try:
        assert hub.project is not None
        assert hub.experiment is None
        ## Project Scripts are the Project's, and live in its panel.
        assert hub.project_script.count()
        assert hub.run_project_script_btn.isEnabled()
        ## The Scripts tile is the member level: nothing loaded, nothing to run.
        assert hub.tiles["scripts"].is_dimmed()
        assert not hub.run_experiment_script_btn.isEnabled()
        assert not hub.edit_scripts_btn.isEnabled()
        for card in hub.panels["scripts"].cards():
            assert card.is_dimmed()
    finally:
        hub.close()


def test_project_design_button_says_when_there_is_no_design(app, tmp_path):
    root = tmp_path / "Bare"
    _write(root / "project.yaml", {"name": "Bare"})
    _write(root / "rep1" / "flic_config.yaml", {"dfms": []})
    hub = AnalysisHubWindow(target=str(root))
    try:
        assert "(none set)" in hub.design_btn.text()
        assert hub.design_btn.isEnabled()
    finally:
        hub.close()


def test_a_progressive_ratio_design_saves_with_its_fixed_phase_names(app, tmp_path,
                                                                    monkeypatch):
    """The type names Training and Test itself and has no cutoffs to count
    them against; the dialog must neither refuse the save nor write
    facet_cutoffs / facet_labels (ADR-0013)."""
    root = tmp_path / "pr"
    root.mkdir()
    dialog = ProjectDesignDialog(start_dir=str(root))
    dialog.type_combo.setCurrentIndex(dialog.type_combo.findData("ProgressiveRatio"))
    dialog.name_edit.setText("PR")
    dialog.well_a_edit.setText("Sucrose")
    dialog.well_b_edit.setText("Yeast")
    warned: list[str] = []
    monkeypatch.setattr(dialog, "_warn", warned.append)

    assert dialog.labels_edit.text() == "Training, Test"
    assert not dialog.labels_edit.isEnabled()
    assert not dialog.cutoffs_edit.isEnabled()
    dialog._save()

    assert warned == []
    assert dialog.saved_dir == str(root)
    g = yaml.safe_load((root / "project.yaml").read_text())["design"]["global"]
    assert g["experiment_type"] == "ProgressiveRatio"
    assert "facet_cutoffs" not in g and "facet_labels" not in g
    assert g["constants"]["require_training_complete"] is True


def test_the_progressive_ratio_light_qc_settings_round_trip(app, tmp_path):
    """The light QC's switches and thresholds are fields for a Progressive
    Ratio design, hidden for any other type, and a constant the form has no
    field for survives the save instead of being dropped."""
    root = tmp_path / "pr"
    _write(root / "project.yaml", {"name": "PR", "design": {"global": {
        "experiment_type": "ProgressiveRatio",
        "well_names": {"A": "Sucrose", "B": "Yeast"},
        "constants": {"exclude_failed_pr_groups": False,
                      "require_training_complete": False,
                      "pr_lick_free_run": 8, "my_own_note": 3},
    }}})
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert not dialog.pr_qc_group.isHidden()
    assert dialog.pr_switch_checks["exclude_failed_pr_groups"].isChecked() is False
    assert dialog.pr_number_edits["pr_lick_free_run"].text() == "8"
    assert dialog.pr_number_edits["pr_trend_min_rho"].text() == "0.3"
    assert "pr_lick_free_run" in dialog.pr_number_edits["pr_lick_free_run"].toolTip()

    constants = dialog._build_design()["global"]["constants"]
    assert constants["exclude_failed_pr_groups"] is False
    assert constants["require_training_complete"] is False
    assert constants["pr_lick_free_run"] == 8
    assert constants["my_own_note"] == 3

    dialog.type_combo.setCurrentIndex(dialog.type_combo.findData("Hedonic"))
    assert dialog.pr_qc_group.isHidden()


def test_the_progressive_ratio_breaking_point_settings_round_trip(app, tmp_path):
    """The breaking point's gap and Test window cap are fields for a
    Progressive Ratio design (ADR-0014): a stated gap loads, a blank cap is
    not written, and both hide for any other type."""
    root = tmp_path / "pr"
    _write(root / "project.yaml", {"name": "PR", "design": {"global": {
        "experiment_type": "ProgressiveRatio",
        "well_names": {"A": "Sucrose", "B": "Yeast"},
        "constants": {"pr_break_gap_min": 90},
    }}})
    dialog = ProjectDesignDialog(start_dir=str(root))
    assert not dialog.pr_break_group.isHidden()
    assert dialog.pr_number_edits["pr_break_gap_min"].text() == "90"
    assert dialog.pr_number_edits["pr_test_window_min"].text() == ""
    assert "pr_test_window_min" in dialog.pr_number_edits["pr_test_window_min"].toolTip()

    constants = dialog._build_design()["global"]["constants"]
    assert constants["pr_break_gap_min"] == 90
    assert "pr_test_window_min" not in constants
    dialog.pr_number_edits["pr_test_window_min"].setText("600")
    assert dialog._build_design()["global"]["constants"]["pr_test_window_min"] == 600

    dialog.type_combo.setCurrentIndex(dialog.type_combo.findData("Hedonic"))
    assert dialog.pr_break_group.isHidden()


def test_a_standalone_config_keeps_constants_it_has_no_field_for(app, tmp_path):
    path = tmp_path / "solo" / "flic_config.yaml"
    _write(path, {"global": {"experiment_type": "ProgressiveRatio",
                             "well_names": {"A": "Sucrose", "B": "Yeast"},
                             "constants": {"exclude_failed_pr_groups": False,
                                           "pr_lick_free_run": 9}},
                  "dfms": [{"id": 1, "paired_chambers": [1, 3, 5],
                            "chambers": {1: "Ctrl", 2: "Ctrl"}}]})
    editor = FLICConfigEditor(path)
    constants = editor._collect_yaml()["global"]["constants"]
    assert constants["exclude_failed_pr_groups"] is False
    assert constants["pr_lick_free_run"] == 9


def test_the_progressive_ratio_groups_have_help(app, tmp_path):
    from labkit.help import HelpButton

    dialog = ProjectDesignDialog(start_dir=str(tmp_path / "new"))
    refs = {g: [b.ref for b in g.findChildren(HelpButton)]
            for g in (dialog.pr_qc_group, dialog.pr_break_group)}
    assert refs[dialog.pr_qc_group] == ["concepts-progressive-ratio#light-qc"]
    assert refs[dialog.pr_break_group] == ["concepts-progressive-ratio#breaking-point"]


def test_a_typed_path_fills_the_form_only_once_it_is_finished(app, tmp_path):
    """Typing towards one folder passes through others: an intermediate path
    that is a Project must not reload the form over what was edited, and
    leaving the field after only looking at it changes nothing."""
    other = tmp_path / "Other"
    _write(other / "project.yaml", {"name": "Other", "design": {"global": {
        "experiment_type": "hedonic", "well_names": {"A": "X", "B": "Y"},
        "constants": {"hand_written": 7}}}})
    dialog = ProjectDesignDialog(start_dir=str(tmp_path / "fresh"))
    dialog.notes_edit.setPlainText("my notes")

    dialog.dir_edit.setText(str(other))          # typed, not yet finished
    assert dialog.notes_edit.toPlainText() == "my notes"
    assert dialog.well_a_edit.text() == ""

    dialog.dir_edit.editingFinished.emit()
    assert dialog.name_edit.text() == "Other" and dialog.well_a_edit.text() == "X"

    dialog.well_a_edit.setText("edited")
    dialog.dir_edit.editingFinished.emit()       # focus left, nothing typed
    assert dialog.well_a_edit.text() == "edited"


def test_a_folder_filled_from_keeps_none_of_the_last_folders_constants(app, tmp_path):
    """A constant the form has no field for belongs to the project.yaml it
    was read from, not to the next folder the dialog is pointed at."""
    other = tmp_path / "Other"
    _write(other / "project.yaml", {"name": "Other", "design": {"global": {
        "experiment_type": "hedonic", "well_names": {"A": "X", "B": "Y"},
        "constants": {"hand_written": 7}}}})
    dialog = ProjectDesignDialog(start_dir=str(other))
    assert dialog._build_design()["global"]["constants"]["hand_written"] == 7

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    dialog.dir_edit.setText(str(fresh))
    dialog.dir_edit.editingFinished.emit()
    assert "hand_written" not in (dialog._build_design()["global"].get("constants") or {})
