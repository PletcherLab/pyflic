"""Names that become file names, held to Windows' rule on every system.

A Project called "Diet: pilot" wrote every combined table, the Stats, the
Markdown and the PDF into hidden streams of an empty file ``Diet`` on Windows,
and the Job still answered ``ok``.  A new name Windows cannot hold is now
refused where it is typed, on Linux too; an old Project keeps its name, and
its files are named so that Windows can hold them.

Qt-free but for the dialog's tests, which skip without PyQt6.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from pyflic.base import project as project_mod
from pyflic.base.portable_names import file_stem, name_problem
from pyflic.base.project_jobs import project_create

#: A two-well design, as tests/test_project.py and tests/test_project_jobs.py write one.
DESIGN = {"experiment_type": "Hedonic", "transform_licks": False,
          "params": {"feeding_threshold": 20, "samples_per_second": 5},
          "well_names": {"A": "S5", "B": "S5Y5"},
          "experimental_design_factors": {"Treatment": ["Ctrl", "Exp"]}}
MEMBER = {"dfms": [{"id": 1, "params": {"pi_direction": "left"},
                    "chambers": {1: "Ctrl", 2: "Exp"}}]}

#: Names Windows holds: each names its files exactly as before.
SAFE = ["proj", "Diet pilot", "Diet-pilot_2026", "Régime µ test", "pilot.v2", "CON_trial",
        "a" * 120, "  spaced  "]


@pytest.mark.parametrize("name", SAFE)
def test_a_name_windows_can_hold_keeps_its_file_names(name):
    assert file_stem(name) == name


@pytest.mark.parametrize("name, stem", [
    ("Diet: pilot", "Diet_ pilot"),
    ('a<b>c"d/e\\f|g?h*i', "a_b_c_d_e_f_g_h_i"),
    ("line\nbreak", "line_break"),
])
def test_each_character_windows_refuses_becomes_an_underscore(name, stem):
    assert file_stem(name) == stem
    assert not name_problem(file_stem(name) + "_Summary.csv")


@pytest.mark.parametrize("name, words", [
    ("Diet: pilot", "Windows cannot have “:” in a file name"),
    ("a?b*", "Windows cannot have “?” or “*” in a file name"),
    ("a/b\\c", "Windows cannot have “/” or “\\” in a file name"),
    ("tab\there", "a line break or another control character"),
    ("pilot.", "ends with a full stop or a space"),
    ("pilot ", "ends with a full stop or a space"),
    ("CON", "Windows keeps the name “CON” for a device"),
    ("nul.backup", "Windows keeps the name “nul” for a device"),
    ("Com7", "for a device"),
    ("LPT1", "for a device"),
])
def test_a_name_windows_cannot_hold_is_said_why(name, words):
    assert words in name_problem(name)


@pytest.mark.parametrize("name", SAFE[:-1] + ["COM10", "console", "CONx.txt"])
def test_a_name_windows_can_hold_has_no_problem(name):
    assert name_problem(name) == ""


# --------------------------------------------------------------------------- new names


def test_a_new_projects_name_is_refused_when_windows_cannot_hold_it(tmp_path):
    assert "“:”" in project_mod.new_name_problem(tmp_path / "new", "Diet: pilot")
    assert project_mod.new_name_problem(tmp_path / "new", "Diet pilot") == ""
    ## With no name typed, the Project is named after its folder.
    assert project_mod.new_name_problem(tmp_path / "pilot.") != ""
    assert project_mod.new_name_problem(tmp_path / "pilot") == ""


def test_an_old_projects_own_name_is_never_refused(tmp_path):
    """It still saves; only a new name is held to the rule."""
    folder = tmp_path / "old"
    folder.mkdir()
    (folder / "project.yaml").write_text(yaml.safe_dump({"name": "Diet: pilot"}),
                                         encoding="utf-8")
    assert project_mod.new_name_problem(folder) == ""
    assert project_mod.new_name_problem(folder, "Diet: pilot") == ""
    assert project_mod.new_name_problem(folder, "Diet: pilot 2") != ""


def _recording(folder: Path) -> Path:
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "DFM1_0.csv").write_text("Sample,W1\n1,0\n")
    (folder / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": DESIGN, **MEMBER}, sort_keys=False))
    return folder


@pytest.mark.parametrize("commit", [False, True])
def test_project_create_refuses_a_name_windows_cannot_hold(tmp_path, commit):
    runs = [str(_recording(tmp_path / "filed" / "runA"))]
    answer = project_create(tmp_path / "mine", runs, "name: 'Diet: pilot'\n", commit=commit)
    assert not answer["ok"] and answer["wrote"] == []
    [error] = [p for p in answer["problems"] if p["level"] == "error"]
    assert error["where"] == "name"
    assert error["message"].startswith("A Project cannot be called “Diet: pilot”: Windows "
                                       "cannot have “:” in a file name")
    assert "--design" in error["fix"]
    assert not (tmp_path / "mine").exists()
    ## A name Windows holds is made as before.
    answer = project_create(tmp_path / "mine", runs, "name: Diet pilot\n", commit=commit)
    assert answer["ok"], answer["problems"]


def test_project_create_refuses_a_folder_name_it_would_take(tmp_path):
    """Nothing is made: on Windows the folder could not be either."""
    runs = [str(_recording(tmp_path / "filed" / "runA"))]
    for commit in (False, True):
        answer = project_create(tmp_path / "Diet: pilot", runs, commit=commit)
        [error] = [p for p in answer["problems"] if p["level"] == "error"]
        assert error["where"] is None and "“:”" in error["message"]
        assert "folder of another name" in error["fix"]
        assert answer["wrote"] == [] and sorted(os.listdir(tmp_path)) == ["filed"]


# --------------------------------------------------------------------------- the dialog


@pytest.fixture
def dialog_for(monkeypatch):
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from pyflic.base.design_editor import ProjectDesignDialog

    made = []

    def make(folder: Path):
        dialog = ProjectDesignDialog(start_dir=str(folder))
        dialog.warned = []
        monkeypatch.setattr(dialog, "_warn", dialog.warned.append)
        made.append(dialog)
        return dialog

    yield make
    for dialog in made:
        dialog.deleteLater()


def test_the_design_dialog_refuses_a_new_name_windows_cannot_hold(tmp_path, dialog_for):
    root = tmp_path / "fresh"
    root.mkdir()
    dialog = dialog_for(root)
    dialog.name_edit.setText("Diet: pilot")
    dialog.factors_widget.load_factors({"Treatment": ["Ctrl", "Exp"]})
    dialog.well_a_edit.setText("S5")
    dialog.well_b_edit.setText("S5Y5")
    dialog._save()
    assert dialog.saved_dir is None and not (root / "project.yaml").exists()
    assert dialog.warned == ["A Project cannot be called “Diet: pilot”: Windows cannot have "
                             "“:” in a file name, and pyFLIC names the Project's result files "
                             "after it.  Choose another Project name."]
    dialog.name_edit.setText("Diet pilot")
    dialog._save()
    assert dialog.saved_dir == str(root)
    assert yaml.safe_load((root / "project.yaml").read_text())["name"] == "Diet pilot"


def test_the_design_dialog_saves_an_old_project_under_its_own_name(tmp_path, dialog_for):
    root = tmp_path / "old"
    root.mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "Diet: pilot", "design": {"global": DESIGN}}, sort_keys=False),
        encoding="utf-8")
    dialog = dialog_for(root)
    assert dialog.name_edit.text() == "Diet: pilot"
    dialog._save()
    assert dialog.warned == [] and dialog.saved_dir == str(root)
    assert yaml.safe_load((root / "project.yaml").read_text())["name"] == "Diet: pilot"


# --------------------------------------------------------------------------- an old Project's files


def test_an_old_project_with_such_a_name_writes_real_files(tmp_path):
    """Its Combined Analysis, its report and the figures find one name."""
    import pandas as pd

    from pyflic.base import pubfigures
    from pyflic.base.project_report import report_path

    root = tmp_path / "old"
    (root / "project.yaml").parent.mkdir(parents=True)
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "Diet: pilot", "design": {"global": DESIGN}}, sort_keys=False),
        encoding="utf-8")
    for member in ("rep1", "rep2"):
        (root / member / "data").mkdir(parents=True)
        (root / member / "data" / "DFM1_0.csv").write_text("Sample,Seconds\n")
        (root / member / "flic_config.yaml").write_text(yaml.safe_dump(MEMBER,
                                                                       sort_keys=False))
        (root / member / "analysis").mkdir()
        pd.DataFrame([{"Treatment": t, "DFM": 1, "Chamber": c, "PI": 0.1 * c,
                       "LicksA": 100 + c, "LicksB": 50}
                      for c, t in enumerate(["Ctrl", "Exp", "Ctrl", "Exp"], 1)]).to_csv(
            root / member / "analysis" / "feeding_summary.csv", index=False)
    project = project_mod.Project(root)
    assert project.name == "Diet: pilot"
    written = project.build_combined_analysis()["written"]
    ## Read off the folder: on Windows, "Diet: pilot_Summary.csv" was a stream
    ## of a file "Diet", which the folder's listing shows empty.
    listed = sorted(os.listdir(root / "analysis"))
    assert "Diet_ pilot_Summary.csv" in listed and "Diet_ pilot_Stats.txt" in listed
    assert sorted(os.path.basename(p) for p in written) == listed
    assert not [name for name in os.listdir(root) if name.startswith("Diet") and ":" in name]
    assert pubfigures.project_frames(project)[0] is not None
    assert Path(report_path(project)) == root / "Diet_ pilot_report.pdf"
