"""The Experiment Editor: a recording's about:, design and chambers.

Headless — the widgets are driven directly.  What is asserted is the
contract: it writes about:, the design keys and dfms:, keeps everything else
the file holds exactly as read, writes a config the loader accepts, and
inside a Project writes the Design Copy (ADR-0024, ADR-0025).
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLineEdit, QMessageBox, QPlainTextEdit  # noqa: E402

from pyflic.base import project as project_mod  # noqa: E402
from pyflic.base.experiment_editor import ExperimentEditor  # noqa: E402
from pyflic.base.yaml_config import load_experiment_yaml  # noqa: E402
from pyflic.base.yaml_lint import lint_flic_config  # noqa: E402

FULL = {
    "data_folder": "../elsewhere/data",
    "global": {
        "experiment_type": "Hedonic",
        "params": {"feeding_threshold": 22, "chamber_size": 2},
        "transform_licks": False,
        "well_names": {"A": "S5", "B": "S5Y5"},
        "constants": {"min_untransformed_licks_cutoff": 15},
        "slices": {"early": {"start": 0, "end": 60}},
        "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]},
    },
    "dfms": [{"id": 1, "optogenetics": False, "params": {"pi_direction": "right"},
              "note": "lid cracked",
              "chambers": {1: "Ctrl", 2: "Exp"}}],
    "scripts": [{"name": "mine", "steps": [{"action": "load"}]}],
}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_dialogs(monkeypatch):
    """Every confirmation answers Yes, so nothing blocks headless."""
    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name,
                            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _dfm_csv(folder: Path, dfm_id: int, n: int = 600) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cols = {"Sample": list(range(1, n + 1)), "Seconds": [i / 5.0 for i in range(n)]}
    for w in range(1, 13):
        cols[f"W{w}"] = [0] * n
    pd.DataFrame(cols).to_csv(folder / f"DFM{dfm_id}_0.csv", index=False)


def _set_kind(editor: ExperimentEditor, row: int, kind: str) -> None:
    combo = editor.factor_table.table.cellWidget(row, 1)
    combo.setCurrentIndex(combo.findData(kind))


def test_saving_changes_only_about_the_design_and_chambers(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, FULL)
    editor = ExperimentEditor(path)
    try:
        assert editor.type_combo.currentData() == "Hedonic"
        assert not editor.layout_combo.isEnabled()           # Hedonic owns it
        assert editor.factor_table.factors() == {"Genotype": ["Ctrl", "Exp"]}
        editor.title_edit.setText("Hedonic, replicate 1")
        editor.experimenter_edit.setText("scott")
        editor.sex_buttons["female"].setChecked(True)
        editor.protocol_edits["name"].setPlainText("FLIC hedonic")
        _set_kind(editor, 0, "genotype")
        editor.meaning_table.item(1, 2).setText("R12C11 > GtACR1")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()

    saved = _read(path)
    assert list(saved) == ["data_folder", "about", "global", "dfms", "scripts"]
    assert saved["about"] == {
        "title": "Hedonic, replicate 1", "experimenter": "scott", "sex": ["female"],
        "organism": "Drosophila melanogaster",          # the default, when none is named
        "genotype": "mixed",                            # its Genotype factor says which
        "protocol": {"name": "FLIC hedonic"},
        "factors": {"Genotype": {"kind": "genotype", "levels": {"Exp": "R12C11 > GtACR1"}}},
    }
    expected_global = {k: v for k, v in FULL["global"].items()}
    expected_global["params"] = {"feeding_threshold": 22}   # the layout says the size
    assert saved["global"] == expected_global
    assert saved["dfms"] == FULL["dfms"]                    # hidden keys kept
    assert saved["scripts"] == FULL["scripts"]
    assert saved["data_folder"] == FULL["data_folder"]


def test_reopening_shows_what_was_saved(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {**FULL, "about": {"title": "T", "sex": ["female", "mixed"],
                                    "lab_book": "p. 12",
                                    "factors": {"Genotype": {"kind": "genotype",
                                                             "levels": {"Ctrl": "w1118"}}}}})
    editor = ExperimentEditor(path)
    try:
        assert editor.title_edit.text() == "T"
        assert editor.sex() == "mixed"                       # [female, mixed] reads as mixed
        assert "read as mixed" in editor.other_sex_label.text()
        assert editor.factor_table.kinds() == {"Genotype": "genotype"}
        assert editor.meaning_table.meanings() == {"Genotype": {"Ctrl": "w1118"}}
        about = editor.about_section()
        assert about["sex"] == ["female", "mixed"]          # untouched: as the file had it
        assert about["lab_book"] == "p. 12"                 # no field, kept
    finally:
        editor.close()


def test_renaming_a_level_drops_its_meaning_and_keeps_the_others(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, FULL)
    editor = ExperimentEditor(path)
    try:
        editor.meaning_table.item(0, 2).setText("control cross")
        editor.meaning_table.item(1, 2).setText("experimental cross")
        editor.factor_table.table.item(0, 2).setText("Ctrl, Exp2")
        assert editor.meaning_table.meanings() == {"Genotype": {"Ctrl": "control cross"}}
        ## The chamber columns follow the factors too.
        assert editor._dfm_widgets[0].levels_for_column(1) == ["Ctrl", "Exp2"]
    finally:
        editor.close()


def test_a_new_recording_gets_a_config_the_loader_and_linter_accept(app, tmp_path):
    folder = tmp_path / "FLICMCU_11_21_2026_12_01"
    for dfm_id in (1, 2):
        _dfm_csv(folder / "data", dfm_id)
    (folder / "data" / "Program.txt").write_text(
        (Path(__file__).parent / "fixtures" / "Program_simple.txt").read_text())
    editor = ExperimentEditor(folder)
    try:
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 2]
        assert "DFM 1, 2" in editor.data_label.text()
        assert editor.started_label.text().startswith("Started ")
        editor.title_edit.setText("New recording")
        editor.factor_table.add_row("Treatment", "treatment", ["Ctrl", "Drug"])
        table = editor._dfm_widgets[0]._chamber_table
        from PyQt6.QtWidgets import QTableWidgetItem
        table.setItem(0, 1, QTableWidgetItem("Ctrl"))
        table.setItem(1, 1, QTableWidgetItem("Drug"))
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()

    saved = _read(folder / "flic_config.yaml")
    assert saved["about"]["title"] == "New recording"
    assert saved["global"] == {
        "chamber_layout": "two_well",
        "experimental_design_factors": {"Treatment": ["Ctrl", "Drug"]},
    }                        # every DFM states its own params: (ADR-0029)
    assert saved["dfms"][0]["chambers"] == {1: "Ctrl", 2: "Drug"}
    assert [d["params"] for d in saved["dfms"]] == [{"pi_direction": "left"}] * 2
    assert not [i for i in lint_flic_config(folder / "flic_config.yaml")
                if i.severity == "error"]
    exp = load_experiment_yaml(folder, eager=False, use_disk_cache=False)
    assert sorted(exp.dfms) == [1, 2]


def test_choosing_a_type_that_shrinks_the_plate_can_be_declined(app, tmp_path, monkeypatch):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {"global": {"chamber_layout": "single_well", "params": {}},
                  "dfms": [{"id": 1, "chambers": {10: "Ctrl"}}]})
    editor = ExperimentEditor(path)
    try:
        assert editor.chamber_layout() == "single_well"
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: QMessageBox.StandardButton.No))
        editor.type_combo.setCurrentIndex(editor.type_combo.findData("Hedonic"))
        assert editor.type_combo.currentData() == "Custom"
        assert editor.chamber_layout() == "single_well"
        assert editor._dfm_widgets[0].get_dict()["chambers"] == {10: "Ctrl"}
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# Inside a Project
# ---------------------------------------------------------------------------

DESIGN = {"experiment_type": "Hedonic", "params": {"feeding_threshold": 20},
          "well_names": {"A": "S5", "B": "S5Y5"},
          "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}


def _member(tmp_path: Path, config: dict) -> Path:
    root = tmp_path / "Proj"
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": DESIGN}})
    _write(root / "rep1" / "flic_config.yaml", config)
    _dfm_csv(root / "rep1" / "data", 1)
    return root / "rep1" / "flic_config.yaml"


def test_a_member_shows_the_design_and_saves_the_design_copy(app, tmp_path):
    path = _member(tmp_path, {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    editor = ExperimentEditor(path)
    try:
        assert editor.design_banner.isVisible() or editor.design_banner.text()
        assert not editor.type_combo.isEnabled()
        assert not editor.factor_table.add_button.isEnabled()
        assert editor.factor_table.factors() == DESIGN["experimental_design_factors"]
        _set_kind(editor, 0, "genotype")             # the kind is the recording's
        editor.title_edit.setText("rep1")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    saved = _read(path)
    assert saved["global"] == project_mod.design_copy(DESIGN)
    assert saved["about"]["factors"] == {"Genotype": {"kind": "genotype"}}
    assert project_mod.Project(path.parent.parent).member_names == ["rep1"]


def test_a_conflicting_member_keeps_its_description(app, tmp_path):
    own = {"experiment_type": "Hedonic", "well_names": {"A": "S5", "B": "Yeast"}}
    path = _member(tmp_path, {"global": own, "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    editor = ExperimentEditor(path)
    try:
        editor.title_edit.setText("rep1")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["global"] == own


# ---------------------------------------------------------------------------
# dfms: in its mapping form
# ---------------------------------------------------------------------------

def test_a_config_whose_dfms_are_keyed_by_id_keeps_its_chambers(app, tmp_path):
    """``dfms:`` may be a mapping keyed by DFM id, as the loader and the Config
    Editor read it: the editor must show those DFMs, not save an empty list."""
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {"global": {"chamber_layout": "two_well", "params": {}},
                  "dfms": {1: {"chambers": {1: "Ctrl", 2: "Exp"}},
                           4: {"params": {"pi_direction": "right"},
                               "chambers": {3: "Exp"}}}})
    editor = ExperimentEditor(path)
    try:
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 4]
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    saved = _read(path)
    assert saved["dfms"] == [{"id": 1, "params": {"pi_direction": "left"},  # ADR-0029
                              "chambers": {1: "Ctrl", 2: "Exp"}},
                             {"id": 4, "params": {"pi_direction": "right"},
                              "chambers": {3: "Exp"}}]


# ---------------------------------------------------------------------------
# about: as a catalogue leaves it (ADR-0026)
# ---------------------------------------------------------------------------
#
# A catalogue that files the recording rewrites about: to match its record:
# it writes run:, and inside a level's mapping term:, label: and role:.  The
# editor shows run:, edits only a level's definition, and writes back
# everything it does not show.

ABOUT = {
    "run": "R-20261121-scott-01",
    "title": "Hedonic, replicate 1",
    "purpose": "Whether silencing MBON10 changes hedonic feeding.",
    "experimenter": "scott",
    "series": "hedonic-2026",
    "organism": "Drosophila melanogaster",
    "sex": ["female"],
    "genotype": "mixed",      # its Genotype factor says which (the Lab Hub's GENOTYPE_PLAN.md)
    "age_at_start": "5-7 days",
    "protocol": {"name": "FLIC hedonic", "version": "2", "link": "https://example.org/h",
                 "x_doi": "kept"},
    "notes": "Lid 3 was replaced.",
    "factors": {
        "Genotype": {
            "kind": "genotype",
            "levels": {
                "Exp": "R12C11-GAL4 > UAS-GtACR1",
                "Ctrl": {"definition": "w1118 > UAS-GtACR1", "term": "GEN-0012",
                         "label": "w1118 x UAS-GtACR1", "role": "reference",
                         "x_other": "kept"},
            },
            "x_factor": "kept",
        },
    },
    "x_lab": {"a": 1},
}
ABOUT_ORDER = ["run", "title", "purpose", "experimenter", "series", "organism", "sex",
               "genotype", "age_at_start", "protocol", "notes", "factors", "x_lab"]


def _filed(tmp_path: Path, about: dict = ABOUT, name: str = "exp") -> Path:
    path = tmp_path / name / "flic_config.yaml"
    _write(path, {**FULL, "about": about})
    return path


def _meaning(editor: ExperimentEditor, factor: str, level: str):
    table = editor.meaning_table
    for row in range(table.rowCount()):
        if (table.item(row, 0).text(), table.item(row, 1).text()) == (factor, level):
            return table.item(row, 2)
    raise AssertionError(f"no row for {factor} {level}")


def test_a_save_that_edits_nothing_keeps_about_as_a_catalogue_left_it(app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    about = _read(path)["about"]
    assert about == ABOUT
    assert list(about) == ABOUT_ORDER
    ## Unknown keys beside kind: and levels: are a factor's too, and the levels
    ## stay in the order the file had them.
    assert about["factors"]["Genotype"]["x_factor"] == "kept"
    assert list(about["factors"]["Genotype"]["levels"]) == ["Exp", "Ctrl"]


def test_editing_a_meaning_changes_only_the_definition(app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        assert _meaning(editor, "Genotype", "Ctrl").text() == "w1118 > UAS-GtACR1"
        _meaning(editor, "Genotype", "Ctrl").setText("the control cross")
        _meaning(editor, "Genotype", "Exp").setText("the silenced cross")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    about = _read(path)["about"]
    levels = about["factors"]["Genotype"]["levels"]
    was = ABOUT["factors"]["Genotype"]["levels"]["Ctrl"]
    assert levels["Ctrl"] == {**was, "definition": "the control cross"}
    assert list(levels["Ctrl"])[0] == "definition"
    assert levels["Exp"] == "the silenced cross"             # text stays text
    about["factors"]["Genotype"]["levels"] = ABOUT["factors"]["Genotype"]["levels"]
    assert about == ABOUT                                    # and nothing else changed


def test_a_meaning_cleared_from_a_mapping_keeps_its_other_keys(app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        _meaning(editor, "Genotype", "Ctrl").setText("")
        _meaning(editor, "Genotype", "Exp").setText("  ")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    levels = _read(path)["about"]["factors"]["Genotype"]["levels"]
    assert levels == {"Ctrl": {"term": "GEN-0012", "label": "w1118 x UAS-GtACR1",
                               "role": "reference", "x_other": "kept"}}


def test_run_is_shown_never_edited_and_written_back_first(app, tmp_path):
    from PyQt6.QtWidgets import QLabel

    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        assert editor.run_label.text() == "Filed as R-20261121-scott-01"
        assert not editor.run_label.isHidden()
        assert type(editor.run_label) is QLabel              # nothing to type into
        editor.title_edit.setText("A better title")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    about = _read(path)["about"]
    assert list(about)[0] == "run"
    assert about["run"] == "R-20261121-scott-01"
    assert about["title"] == "A better title"

    plain = tmp_path / "unfiled" / "flic_config.yaml"
    _write(plain, {**FULL, "about": {"title": "Not filed yet"}})
    editor = ExperimentEditor(plain)
    try:
        assert editor.run_label.isHidden()
        assert editor.run_label.text() == ""
        assert editor.write(plain, confirm=False)
    finally:
        editor.close()
    assert "run" not in _read(plain)["about"]


def test_what_the_form_never_showed_is_kept_and_what_a_rename_removes_is_dropped(
        app, tmp_path):
    """The design here declares Genotype: Ctrl, Exp.  The file also describes
    a level and a factor it does not declare: they have no row, so they are
    written back as read (and still warned of).  A level renamed in this
    editor loses its description, as it always has."""
    old = {"definition": "retired cross", "term": "GEN-0009"}
    dose = {"kind": "treatment", "levels": {"2": "2% sucrose"}}
    path = _filed(tmp_path, {"title": "T", "factors": {
        "Genotype": {"kind": "genotype",
                     "levels": {"Ctrl": "w1118", "Old": old,
                                "Exp": {"definition": "x", "term": "GEN-0002"}}},
        "Dose": dose}})
    editor = ExperimentEditor(path)
    try:
        editor.factor_table.table.item(0, 2).setText("Ctrl, Exp2")
        assert any("Old" in problem for problem in editor.problems())
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    factors = _read(path)["about"]["factors"]
    assert factors == {"Genotype": {"kind": "genotype",
                                    "levels": {"Ctrl": "w1118", "Old": old}},
                       "Dose": dose}


def test_a_level_declared_here_shows_what_the_file_already_says_about_it(app, tmp_path):
    old = {"definition": "retired cross", "term": "GEN-0009"}
    path = _filed(tmp_path, {"factors": {"Genotype": {"levels": {"Ctrl": "w1118",
                                                                   "Old": old}}}})
    editor = ExperimentEditor(path)
    try:
        editor.factor_table.table.item(0, 2).setText("Ctrl, Exp, Old")
        assert _meaning(editor, "Genotype", "Old").text() == "retired cross"
        ## A rename and back: the file's words return, not a blank.
        editor.factor_table.table.item(0, 2).setText("Control, Exp, Old")
        editor.factor_table.table.item(0, 2).setText("Ctrl, Exp, Old")
        assert _meaning(editor, "Genotype", "Ctrl").text() == "w1118"
        ## What is typed in a row that stays is kept, a blank included.
        _meaning(editor, "Genotype", "Ctrl").setText("")
        editor.factor_table.table.item(0, 2).setText("Ctrl, Exp, Old, New")
        assert _meaning(editor, "Genotype", "Ctrl").text() == ""
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["factors"] == {"Genotype": {"levels": {"Old": old}}}


def test_a_factor_named_here_takes_the_kind_the_file_gives_it(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {"about": {"factors": {"Dose": {"kind": "treatment",
                                                 "levels": {"2": "2% sucrose"}}}},
                  "global": {"chamber_layout": "two_well", "params": {}},
                  "dfms": [{"id": 1}]})
    editor = ExperimentEditor(path)
    try:
        assert editor.factor_table.factors() == {}
        editor.factor_table.add_row()
        editor.factor_table.table.item(0, 0).setText("Dose")
        editor.factor_table.table.item(0, 2).setText("2, 4")
        assert editor.factor_table.kinds() == {"Dose": "treatment"}
        assert _meaning(editor, "Dose", "2").text() == "2% sucrose"
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["factors"] == {
        "Dose": {"kind": "treatment", "levels": {"2": "2% sucrose"}}}


def test_sex_is_written_as_the_file_had_it_until_it_is_changed(app, tmp_path):
    path = _filed(tmp_path, {"sex": ["Male", "female", "mixed"]})
    editor = ExperimentEditor(path)
    try:
        assert editor.write(path, confirm=False)
        assert _read(path)["about"]["sex"] == ["Male", "female", "mixed"]
        editor.sex_buttons["male"].setChecked(True)
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["sex"] == ["male"]


def test_an_about_that_is_not_a_mapping_is_kept_until_something_is_typed(app, tmp_path):
    path = _filed(tmp_path, "see the lab book")
    editor = ExperimentEditor(path)
    try:
        assert editor.write(path, confirm=False)
        assert _read(path)["about"] == "see the lab book"
        editor.title_edit.setText("A title")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"] == {"title": "A title", "organism": "Drosophila melanogaster",
                                    "genotype": "mixed"}      # its Genotype factor's


# ---------------------------------------------------------------------------
# A file that changed on disk since the editor read it (ADR-0026)
# ---------------------------------------------------------------------------

def _rewritten(path: Path) -> dict:
    """What a catalogue, the Config Editor and the Script Editor did to the
    file while this editor had it open."""
    config = _read(path)
    config["about"] = {**config["about"], "run": "R-20261121-scott-02",
                       "title": "Rewritten elsewhere", "x_lab": {"a": 2}}
    config["about"]["factors"]["Genotype"]["levels"]["Ctrl"]["term"] = "GEN-0099"
    config["global"]["params"]["feeding_threshold"] = 30
    config["dfms"][0]["params"] = {"pi_direction": "left"}
    config["dfms"][0]["chambers"] = {1: "Exp", 2: "Exp"}
    config["scripts"] = [{"name": "theirs", "steps": [{"action": "load"}]}]
    _write(path, config)
    return config


def _never_asked(*_args):
    pytest.fail("asked about a file that did not change on disk")


def test_a_file_changed_on_disk_is_not_written_until_the_person_chooses(app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        editor.notes_edit.setPlainText("Typed here.")
        theirs = _rewritten(path)
        asked: list = []

        def cancel(file, readable):
            asked.append((Path(file), readable))
            return "cancel"

        editor._ask_changed_on_disk = cancel
        assert editor.write(path, confirm=False) is False
        assert asked == [(path, True)]                       # it said so
        assert _read(path) == theirs                         # and wrote nothing
        assert editor.notes_edit.toPlainText() == "Typed here."

        ## Reload: the form shows the file as it now is.  Still nothing written.
        assert editor.write(path, confirm=False, if_changed="reload") is False
        assert _read(path) == theirs
        assert editor.title_edit.text() == "Rewritten elsewhere"
        assert editor.notes_edit.toPlainText() == ABOUT["notes"]
        assert editor.run_label.text() == "Filed as R-20261121-scott-02"

        ## Read again, the file is this editor's to save without a question.
        editor._ask_changed_on_disk = _never_asked
        assert editor.write(path, confirm=False)
        assert _read(path)["about"] == theirs["about"]
        assert editor.write(path, confirm=False)             # nor after its own save
    finally:
        editor.close()


def test_overwriting_writes_what_this_editor_edits_over_the_file_as_it_now_is(
        app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        editor.notes_edit.setPlainText("Typed here.")
        _meaning(editor, "Genotype", "Ctrl").setText("the control cross")
        theirs = _rewritten(path)
        assert editor.write(path, confirm=False, if_changed="overwrite")
        saved = _read(path)
        about = saved["about"]
        ctrl = about["factors"]["Genotype"]["levels"]["Ctrl"]
        ## What the form has a field for is this editor's ...
        assert about["notes"] == "Typed here."
        assert about["title"] == ABOUT["title"]
        assert ctrl["definition"] == "the control cross"
        assert saved["dfms"][0]["chambers"] == {1: "Ctrl", 2: "Exp"}
        ## ... and everything it has none for is as the file now has it.
        assert about["run"] == "R-20261121-scott-02"
        assert ctrl["term"] == "GEN-0099"
        assert about["x_lab"] == {"a": 2}
        assert saved["global"]["params"] == {"feeding_threshold": 30}
        assert saved["global"]["constants"] == theirs["global"]["constants"]
        assert saved["scripts"] == theirs["scripts"]
        assert saved["dfms"][0]["params"] == {"pi_direction": "left"}
        assert saved["dfms"][0]["note"] == "lid cracked"
        assert saved["data_folder"] == theirs["data_folder"]
        ## The form now shows the file it wrote, and saves it again unasked.
        assert editor.run_label.text() == "Filed as R-20261121-scott-02"
        assert editor.notes_edit.toPlainText() == "Typed here."
        editor._ask_changed_on_disk = _never_asked
        assert editor.write(path, confirm=False)
        assert _read(path) == saved
    finally:
        editor.close()


def test_a_file_that_no_longer_reads_is_replaced_only_when_the_person_says_so(
        app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        path.write_text("about: [not closed", encoding="utf-8")
        seen: list = []

        def answer(_file, readable):
            seen.append(readable)
            return "cancel" if len(seen) == 1 else "overwrite"

        editor._ask_changed_on_disk = answer
        assert editor.write(path, confirm=False) is False
        assert path.read_text(encoding="utf-8") == "about: [not closed"
        assert editor.write(path, confirm=False)
        assert seen == [False, False]                        # nothing there to keep
    finally:
        editor.close()
    assert _read(path)["about"] == ABOUT


def test_a_file_that_vanished_is_written_again_without_a_question(app, tmp_path):
    path = _filed(tmp_path)
    editor = ExperimentEditor(path)
    try:
        path.unlink()
        editor._ask_changed_on_disk = _never_asked
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"] == ABOUT


def test_a_config_written_while_a_new_one_was_being_described_is_noticed(app, tmp_path):
    folder = tmp_path / "new"
    _dfm_csv(folder / "data", 1)
    editor = ExperimentEditor(folder)
    try:
        editor.title_edit.setText("Described here")
        theirs = {"about": {"title": "Described elsewhere"},
                  "global": {"chamber_layout": "two_well", "params": {}},
                  "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]}
        _write(folder / "flic_config.yaml", theirs)
        assert editor.write(folder / "flic_config.yaml", confirm=False,
                            if_changed="cancel") is False
        assert _read(folder / "flic_config.yaml") == theirs
    finally:
        editor.close()


def test_saving_as_into_another_folder_does_not_take_run_along(app, tmp_path, monkeypatch):
    from pyflic.base import experiment_editor as module

    path = _filed(tmp_path)
    other = tmp_path / "rep2" / "flic_config.yaml"
    other.parent.mkdir()
    monkeypatch.setattr(module.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(other), "")))
    editor = ExperimentEditor(path)
    try:
        editor._save_as()
        assert editor.run_label.isHidden()                   # this file is not filed
        assert editor.write(other, confirm=False)
    finally:
        editor.close()
    assert _read(other)["about"] == {k: v for k, v in ABOUT.items() if k != "run"}
    assert _read(path)["about"] == ABOUT                     # the one it was read from

    ## A copy beside the config is the same recording's, and keeps it.
    beside = path.with_name("flic_config_copy.yaml")
    editor = ExperimentEditor(path)
    try:
        assert editor.write(beside, confirm=False)
    finally:
        editor.close()
    assert _read(beside)["about"] == ABOUT


# ---------------------------------------------------------------------------
# Start from another recording (ADR-0027, amending ADR-0026)
# ---------------------------------------------------------------------------
#
# Replicate recordings share nearly everything.  The action takes an earlier
# recording's config and fills the form with everything it can: the whole
# About but run:, the design (unless a Project design governs this one), and
# the chamber map and each DFM's PI Direction (ADR-0028) for the DFMs this
# recording's data holds.  What that would
# replace of what this recording already says is asked about once, and No
# changes nothing.  Nothing is written until the person saves.

SHARED = ("experimenter", "series", "organism", "sex", "genotype", "age_at_start", "protocol",
          "factors")
#: The earlier recording's whole About but its run:, which is what is taken.
TAKEN = {k: v for k, v in ABOUT.items() if k != "run"}
EARLIER = {
    "about": ABOUT,
    "global": FULL["global"],
    "dfms": [{"id": 1, "optogenetics": False, "params": {"pi_direction": "right"},
              "note": "lid cracked", "chambers": {1: "Ctrl", 2: "Exp"}},
             {"id": 2, "chambers": {1: "Exp"}},
             {"id": 3, "chambers": {3: "Ctrl", 4: "Exp"}}],
    "scripts": FULL["scripts"],
}


def _earlier(tmp_path: Path, config: dict = EARLIER) -> Path:
    path = tmp_path / "rep1" / "flic_config.yaml"
    _write(path, config)
    return path


def _questions(monkeypatch, answer=QMessageBox.StandardButton.Yes) -> list[str]:
    """Record what the editor asks, answering *answer*."""
    asked: list[str] = []

    def question(*args, **_kwargs):
        asked.append(" ".join(str(a) for a in args if isinstance(a, str)))
        return answer

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return asked


def test_starting_from_another_recording_takes_everything_but_run_after_asking(
        app, tmp_path, monkeypatch):
    mine = {"run": "R-20261128-scott-01", "title": "Replicate 2", "purpose": "Mine.",
            "notes": "My notes.", "experimenter": "someone", "organism": "D. simulans",
            "x_mine": True}
    path = _filed(tmp_path, mine, name="rep2")
    earlier = _earlier(tmp_path)
    before = path.read_bytes()

    ## Declined: nothing changes.
    asked = _questions(monkeypatch, QMessageBox.StandardButton.No)
    editor = ExperimentEditor(path)
    try:
        form = editor.collect()
        assert editor.start_from(earlier) is False
        assert editor.collect() == form
    finally:
        editor.close()
    assert len(asked) == 1

    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        editor.purpose_edit.setPlainText("Mine, as just typed.")
        assert editor.start_from(earlier.parent)             # a folder holding one
        assert path.read_bytes() == before                   # nothing is written yet
        ## One question names everything stated here that is replaced.
        assert len(asked) == 1
        for line in ("Title: Replicate 2 → Hedonic, replicate 1",
                     "Purpose: Mine, as just typed. →", "Experimenter: someone → scott",
                     "Organism: D. simulans →", "Notes: My notes. → Lid 3 was replaced."):
            assert line in asked[0]
        assert "R-20261128" not in asked[0]                  # run: is not replaced
        ## The form shows what was taken.
        assert editor.title_edit.text() == "Hedonic, replicate 1"
        assert editor.purpose_edit.toPlainText() == ABOUT["purpose"]
        assert editor.notes_edit.toPlainText() == "Lid 3 was replaced."
        assert editor.run_label.text() == "Filed as R-20261128-scott-01"
        assert editor.experimenter_edit.text() == "scott"
        assert editor.series_edit.text() == "hedonic-2026"
        assert editor.organism_edit.text() == "Drosophila melanogaster"
        assert editor.sex() == "female"
        assert editor.age_edit.text() == "5-7 days"
        assert editor.protocol_edits["link"].text() == "https://example.org/h"
        assert editor.factor_table.kinds() == {"Genotype": "genotype"}
        assert _meaning(editor, "Genotype", "Ctrl").text() == "w1118 > UAS-GtACR1"
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    ## Every field, mapping keys and unknown keys included; never its run:.
    assert _read(path)["about"] == {**TAKEN, "run": "R-20261128-scott-01", "x_mine": True}
    assert _read(earlier) == EARLIER                         # and it is only read


def test_a_field_the_earlier_recording_leaves_blank_stays_as_it_is_here(
        app, tmp_path, monkeypatch):
    path = _filed(tmp_path, {"title": "Replicate 2", "notes": "My notes."}, name="rep2")
    earlier = _earlier(tmp_path, {**EARLIER, "about": {"experimenter": "scott",
                                                       "title": "  ", "notes": None}})
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier)
        assert asked == []                                   # nothing stated is replaced
        assert editor.title_edit.text() == "Replicate 2"
        assert editor.notes_edit.toPlainText() == "My notes."
        assert editor.experimenter_edit.text() == "scott"
    finally:
        editor.close()


def test_a_design_here_is_replaced_with_its_chamber_map_after_asking(
        app, tmp_path, monkeypatch):
    path = _filed(tmp_path, {"title": "Replicate 2"}, name="rep2")
    other = {"about": {**ABOUT, "factors": {
                 "Genotype": {"kind": "genotype",
                              "levels": {"Ctrl": "w1118", "Exp": "the cross",
                                         "Other": "the third"}},
                 "Dose": {"kind": "treatment", "levels": {"1": "1 mM"}}}},
             "global": {"chamber_layout": "single_well", "params": {},
                        "experimental_design_factors": {
                            "Genotype": ["Ctrl", "Exp", "Other"], "Dose": ["1"]}},
             "dfms": [{"id": 1, "chambers": {1: "Other, 1", 9: "Ctrl, 1"}}]}
    earlier = _earlier(tmp_path, other)
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier)
        assert len(asked) == 1
        for line in ("Experiment Type: Hedonic", "Well A: S5 → none",
                     "Design factors: Genotype (Ctrl, Exp) → Genotype (Ctrl, Exp, Other); "
                     "Dose (1)", "Chambers of DFM 1: replaced"):
            assert line in asked[0]
        assert editor.type_combo.currentData() == "Custom"
        assert editor.chamber_layout() == "single_well"
        assert editor.factor_table.factors() == {"Genotype": ["Ctrl", "Exp", "Other"],
                                                 "Dose": ["1"]}
        assert editor._dfm_widgets[0].get_dict()["chambers"] == {1: "Other, 1", 9: "Ctrl, 1"}
        about = editor.about_section()
    finally:
        editor.close()
    assert about["title"] == "Hedonic, replicate 1"
    assert about["factors"] == other["about"]["factors"]


def test_a_dfm_the_earlier_recording_does_not_map_is_cleared_when_the_factors_change(
        app, tmp_path, monkeypatch):
    path = tmp_path / "rep2" / "flic_config.yaml"
    _write(path, {"global": {"chamber_layout": "two_well", "params": {},
                             "experimental_design_factors": {"Diet": ["Low", "High"]}},
                  "dfms": [{"id": 1, "chambers": {1: "Low"}},
                           {"id": 4, "optogenetics": False, "chambers": {2: "High"}}]})
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(_earlier(tmp_path))
        assert "Chambers of DFM 4: cleared" in asked[0]
        assert [w.get_dict() for w in editor._dfm_widgets] == [
            {"id": 1, "params": {"pi_direction": "right"},   # its side (ADR-0028)
             "chambers": {1: "Ctrl", 2: "Exp"}},
            {"id": 4, "optogenetics": False,                 # its own keys stay
             "params": {"pi_direction": "left"}}]                # its side, filled in
    finally:
        editor.close()


def test_a_new_recording_takes_the_design_and_the_chamber_map_for_its_dfms(
        app, tmp_path, monkeypatch):
    folder = tmp_path / "FLICMCU_11_28_2026_09_30"
    for dfm_id in (1, 3, 5):
        _dfm_csv(folder / "data", dfm_id)
    earlier = _earlier(tmp_path)
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(folder)
    try:
        assert editor.start_from(earlier)
        assert asked == []                                   # nothing here to replace
        assert not (folder / "flic_config.yaml").exists()    # nothing written yet
        assert editor.type_combo.currentData() == "Hedonic"
        assert editor.factor_table.factors() == {"Genotype": ["Ctrl", "Exp"]}
        assert editor.well_a_edit.text() == "S5"
        ## The chamber map of the DFMs this recording's data holds: DFM 2 is
        ## the earlier recording's alone, and DFM 5 this one's.  A DFM's
        ## other overrides and notes are the earlier recording's own; its
        ## side is taken (ADR-0028).
        assert [w.get_dict() for w in editor._dfm_widgets] == [
            {"id": 1, "params": {"pi_direction": "right"},   # its side (ADR-0028)
             "chambers": {1: "Ctrl", 2: "Exp"}},
            {"id": 3, "params": {"pi_direction": "left"}, "chambers": {3: "Ctrl", 4: "Exp"}},
            {"id": 5, "params": {"pi_direction": "left"}}]  # sides filled in (ADR-0029)
        editor.title_edit.setText("Hedonic, replicate 2")
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    saved = _read(folder / "flic_config.yaml")
    assert list(saved) == ["about", "global", "dfms"]
    assert saved["about"] == {**TAKEN, "title": "Hedonic, replicate 2"}
    ## The design, and none of the earlier recording's analysis settings.
    assert saved["global"] == {
        "experiment_type": "Hedonic", "well_names": {"A": "S5", "B": "S5Y5"},
        "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}
    assert not [i for i in lint_flic_config(folder / "flic_config.yaml")
                if i.severity == "error"]
    assert sorted(load_experiment_yaml(folder, eager=False, use_disk_cache=False).dfms) \
        == [1, 3, 5]


def test_a_progressive_ratio_replicate_takes_its_chamber_groups_with_the_map(
        app, tmp_path, monkeypatch):
    six = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Exp", 6: "Exp"}
    other = {"global": {"experiment_type": "ProgressiveRatio",
                        "well_names": {"A": "Sucrose", "B": "Yeast"}},
             "dfms": {1: {"params": {"pi_direction": "left"},
                          "paired_chambers": [1, 4, 5], "chambers": six},
                      2: {"chamber_groups": "single", "chambers": six},
                      3: {"chambers": six}}}
    folder = tmp_path / "pr2"
    for dfm_id in (1, 2, 3):
        _dfm_csv(folder / "data", dfm_id)
    earlier = _earlier(tmp_path, other)
    editor = ExperimentEditor(folder)
    try:
        assert editor.start_from(earlier)
        assert editor.type_combo.currentData() == "ProgressiveRatio"
        assert [w.get_dict() for w in editor._dfm_widgets] == [
            {"id": 1, "params": {"pi_direction": "left"},    # its side (ADR-0028)
             "paired_chambers": [1, 4, 5], "chambers": six},
            {"id": 2, "params": {"pi_direction": "left"}, "chamber_groups": "single", "chambers": six},
            {"id": 3, "params": {"pi_direction": "left"}, "chambers": six}]  # its groups: Program.txt's
    finally:
        editor.close()


def test_a_design_stated_here_is_replaced_only_after_asking(app, tmp_path, monkeypatch):
    stated = {"global": {"experiment_type": "Hedonic", "params": {},
                         "well_names": {"A": "Sucrose", "B": "Yeast"}},
              "dfms": [{"id": 1}]}
    path = tmp_path / "rep2" / "flic_config.yaml"
    _write(path, stated)
    earlier = _earlier(tmp_path)

    asked = _questions(monkeypatch, QMessageBox.StandardButton.No)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier) is False
        assert len(asked) == 1 and "Well A" in asked[0] and "Sucrose" in asked[0]
        ## Declined: nothing is taken, the About included.
        assert editor.well_a_edit.text() == "Sucrose"
        assert editor.factor_table.factors() == {}
        assert editor._dfm_widgets[0].get_dict() == {"id": 1, "params": {"pi_direction": "left"}}
        assert editor.experimenter_edit.text() == ""
    finally:
        editor.close()

    asked = _questions(monkeypatch, QMessageBox.StandardButton.Yes)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier)
        assert len(asked) == 1
        assert editor.well_a_edit.text() == "S5"
        assert editor.factor_table.factors() == {"Genotype": ["Ctrl", "Exp"]}
        assert editor._dfm_widgets[0].get_dict() == {"id": 1,
                                                     "params": {"pi_direction": "right"},
                                                     "chambers": {1: "Ctrl", 2: "Exp"}}
        assert editor.experimenter_edit.text() == "scott"
    finally:
        editor.close()
    assert _read(path) == stated                             # still nothing written


def test_a_design_that_agrees_with_what_is_stated_here_is_taken_unasked(
        app, tmp_path, monkeypatch):
    path = tmp_path / "rep2" / "flic_config.yaml"
    _write(path, {"global": {"experiment_type": "Hedonic", "params": {},
                             "well_names": {"A": "S5"}},
                  "dfms": [{"id": 1}]})
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(_earlier(tmp_path))
        assert asked == []
        assert editor.well_b_edit.text() == "S5Y5"
        assert editor.factor_table.factors() == {"Genotype": ["Ctrl", "Exp"]}
    finally:
        editor.close()


def test_a_member_keeps_the_projects_design_and_takes_the_rest(
        app, tmp_path, monkeypatch):
    path = _member(tmp_path, {"dfms": [{"id": 1}]})
    other = {**EARLIER, "global": {**EARLIER["global"],
                                   "well_names": {"A": "Water", "B": "Yeast"}}}
    earlier = tmp_path / "elsewhere" / "flic_config.yaml"
    _write(earlier, other)
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier)
        assert asked == []
        assert editor.well_a_edit.text() == "S5"             # the Project design's
        ## Its factors are the design's, so its chamber map is taken.
        assert editor._dfm_widgets[0].get_dict() == {"id": 1,
                                                     "params": {"pi_direction": "right"},
                                                     "chambers": {1: "Ctrl", 2: "Exp"}}
        assert editor.factor_table.kinds() == {"Genotype": "genotype"}
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    saved = _read(path)
    assert saved["global"] == project_mod.design_copy(DESIGN)
    assert saved["about"] == TAKEN

    ## A recording whose factors are not the design's: its map is not taken.
    _write(earlier, {**other, "global": {**other["global"],
                                         "experimental_design_factors": {"Diet": ["Low"]}},
                     "dfms": [{"id": 1, "chambers": {1: "Low"}}]})
    _write(path, {"dfms": [{"id": 1}]})
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(earlier)
        assert editor._dfm_widgets[0].get_dict() == {"id": 1, "params": {"pi_direction": "left"}}
        assert editor.factor_table.factors() == DESIGN["experimental_design_factors"]
    finally:
        editor.close()


def test_the_earlier_recording_may_be_a_member_whose_design_is_its_projects(
        app, tmp_path, monkeypatch):
    member = _member(tmp_path, {"about": ABOUT,
                                "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]})
    folder = tmp_path / "new"
    _dfm_csv(folder / "data", 1)
    editor = ExperimentEditor(folder)
    try:
        assert editor.start_from(member)
        assert editor.type_combo.currentData() == "Hedonic"
        assert editor.factor_table.factors() == DESIGN["experimental_design_factors"]
        assert editor._dfm_widgets[0].get_dict() == {"id": 1, "params": {"pi_direction": "left"},
                                                     "chambers": {1: "Ctrl", 2: "Exp"}}
    finally:
        editor.close()


def test_starting_from_nothing_usable_changes_nothing(app, tmp_path, monkeypatch):
    path = _filed(tmp_path)
    said: list[str] = []
    for name in ("warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(
            lambda *a, **k: said.append(" ".join(str(x) for x in a if isinstance(x, str)))))
    broken = tmp_path / "broken" / "flic_config.yaml"
    broken.parent.mkdir()
    broken.write_text("about: [not closed", encoding="utf-8")
    editor = ExperimentEditor(path)
    try:
        before = editor.collect()
        assert editor.start_from(path) is False              # its own config
        assert editor.start_from(tmp_path / "no_such_folder") is False
        assert editor.start_from(broken) is False
        assert len(said) == 3
        assert editor.collect() == before
    finally:
        editor.close()


def test_the_action_is_on_the_about_tab_and_in_the_file_menu(app, tmp_path, monkeypatch):
    from pyflic.base import experiment_editor as module

    path = _filed(tmp_path, {"title": "Replicate 2"}, name="rep2")
    earlier = _earlier(tmp_path)
    chosen: list[str] = []

    def pick(*args, **_kwargs):
        chosen.append(args[1])
        return str(earlier), ""

    monkeypatch.setattr(module.QFileDialog, "getOpenFileName", staticmethod(pick))
    editor = ExperimentEditor(path)
    try:
        actions = [a.text() for a in editor.menuBar().actions()[0].menu().actions()]
        assert "Start &from another recording…" in actions
        editor.start_from_button.click()
        assert len(chosen) == 1
        assert editor.experimenter_edit.text() == "scott"
    finally:
        editor.close()


def _lab_type(folder: Path, monkeypatch) -> None:
    """A lab Experiment Type with a Treatment control, in a library of its own."""
    from pyflic.base.experiment_types import library
    from pyflic.base.experiment_types.definition import parse_definition

    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(library.ENV_LIBRARY, str(folder))
    definition, problems = parse_definition(
        {"name": "GenoPanel", "chamber_layout": "two_well", "required_wells": ["A", "B"],
         "factors": ["Genotype"], "control": {"treatment": "Genotype"}})
    assert problems == []
    library.save_to_library(definition)


PANEL = {"global": {"experiment_type": "GenoPanel",
                    "well_names": {"A": "Sucrose", "B": "Yeast"},
                    "experimental_design_factors": {"Genotype": ["w1118", "Gr5a"]},
                    "control_level": "w1118"},
         "dfms": [{"id": 1, "chambers": {1: "w1118", 2: "Gr5a"}}]}


def test_a_lab_types_control_level_is_part_of_the_design_taken(app, tmp_path, monkeypatch):
    _lab_type(tmp_path / "library", monkeypatch)
    folder = tmp_path / "new"
    _dfm_csv(folder / "data", 1)
    earlier = _earlier(tmp_path, PANEL)
    editor = ExperimentEditor(folder)
    try:
        assert editor.start_from(earlier)
        assert editor.type_combo.currentData() == "GenoPanel"
        assert editor.design_section() == PANEL["global"]

        ## Another control level stated here is something to ask about.
        editor.control_edit.setText("Gr5a")
        editor.factor_table.table.setRowCount(0)
        for widget in editor._dfm_widgets:
            widget.load_dict({"id": 1}, 2)
        asked = _questions(monkeypatch, QMessageBox.StandardButton.No)
        assert editor.start_from(earlier) is False
        assert len(asked) == 1 and "Control Level: Gr5a → w1118" in asked[0]
        assert editor.control_edit.text() == "Gr5a"
    finally:
        editor.close()


def test_a_design_of_a_type_unknown_here_is_not_taken(app, tmp_path, monkeypatch):
    folder = tmp_path / "new"
    _dfm_csv(folder / "data", 1)
    earlier = _earlier(tmp_path, {**PANEL, "about": ABOUT})
    said: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda *a, **k: said.append(" ".join(str(x) for x in a if isinstance(x, str)))))
    editor = ExperimentEditor(folder)
    try:
        assert editor.start_from(earlier)
        assert len(said) == 1 and "GenoPanel" in said[0]
        ## The design is not guessed at, nor a map of factors not declared here.
        assert editor.type_combo.currentData() == "Custom"
        assert editor.factor_table.factors() == {}
        assert editor._dfm_widgets[0].get_dict() == {"id": 1, "params": {"pi_direction": "left"}}
        assert editor.experimenter_edit.text() == "scott"
    finally:
        editor.close()


def test_saving_as_over_another_recordings_config_keeps_that_recordings_run(app, tmp_path):
    """Save As may replace another recording's config, but run: is the id of
    the recording in that folder: this one's is not written there, and that
    one's is not lost."""
    path = _filed(tmp_path)
    other = _filed(tmp_path, {"run": "R-20261128-scott-01", "title": "Replicate 2"},
                   name="rep2")
    editor = ExperimentEditor(path)
    try:
        assert editor.write(other, confirm=False)
        assert editor.run_label.text() == "Filed as R-20261128-scott-01"
        assert "R-20261128-scott-01" not in editor.statusBar().currentMessage()
        assert "run:" in editor.statusBar().currentMessage()
    finally:
        editor.close()
    about = _read(other)["about"]
    assert list(about)[0] == "run"
    assert about == {**ABOUT, "run": "R-20261128-scott-01"}
    assert _read(path)["about"] == ABOUT


def test_starting_from_another_recording_leaves_run_exactly_as_read(app, tmp_path):
    """Even a run: that is not text: it is the catalogue's, and is written
    back as read whatever else the form takes in."""
    path = _filed(tmp_path, {"run": ["R-20261128-scott-01"], "title": "Replicate 2"},
                  name="rep2")
    editor = ExperimentEditor(path)
    try:
        assert editor.start_from(_earlier(tmp_path))
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    about = _read(path)["about"]
    assert list(about)[0] == "run"
    assert about["run"] == ["R-20261128-scott-01"]
    assert about["experimenter"] == "scott"


def test_a_dfm_in_the_data_with_no_tab_gets_one_when_its_map_is_taken(app, tmp_path):
    """A config that lists none of the DFMs its data holds: starting from an
    earlier recording adds the tabs it has a chamber map for, and no other."""
    folder = tmp_path / "rep2"
    for dfm_id in (1, 3, 5):
        _dfm_csv(folder / "data", dfm_id)
    _write(folder / "flic_config.yaml",
           {"global": {"chamber_layout": "two_well", "params": {}}, "dfms": []})
    editor = ExperimentEditor(folder)
    try:
        assert editor._dfm_widgets == []
        assert editor.start_from(_earlier(tmp_path))
        assert [w.get_dict() for w in editor._dfm_widgets] == [
            {"id": 1, "params": {"pi_direction": "right"},   # its side (ADR-0028)
             "chambers": {1: "Ctrl", 2: "Exp"}},
            {"id": 3, "params": {"pi_direction": "left"}, "chambers": {3: "Ctrl", 4: "Exp"}}]
        assert "Not here yet: 5" in editor.data_label.text()
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# The protocol, from Program.txt (ADR-0027)
# ---------------------------------------------------------------------------
#
# Program.txt names no protocol and no version.  The About tab shows what the
# MCU ran and which PyMCU wrote the file, read each time and never saved, and
# *Use for protocol* copies them into Protocol and Version where those are
# blank.

FIXTURES = Path(__file__).parent / "fixtures"


def test_what_the_program_ran_is_shown_and_copied_only_into_blank_fields(app, tmp_path):
    folder = tmp_path / "rec"
    _dfm_csv(folder / "data", 1)
    (folder / "data" / "Program.txt").write_text((FIXTURES / "Program_v4.txt").read_text())
    editor = ExperimentEditor(folder)
    try:
        assert editor._program_form.isRowVisible(editor._program_row)
        assert "progressive ratio PR10 5.5 h" in editor.program_label.text()
        assert "PyMCU 4.x" in editor.program_label.text()
        editor.protocol_edits["name"].setPlainText("FLIC progressive ratio")
        assert editor.use_program_for_protocol() == ["version"]
        assert editor.protocol_edits["name"].toPlainText() == "FLIC progressive ratio"
        assert editor.protocol_edits["version"].text() == "PyMCU 4.x"
        assert not editor.use_program_button.isEnabled()    # nothing blank to fill
        editor.protocol_edits["name"].clear()
        assert editor.use_program_for_protocol() == ["name"]
        assert editor.protocol_edits["name"].toPlainText().startswith("DFM 1: closed loop")
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    protocol = _read(folder / "flic_config.yaml")["about"]["protocol"]
    assert protocol["version"] == "PyMCU 4.x"


def test_without_a_program_the_row_is_hidden_and_nothing_is_saved_from_it(app, tmp_path):
    folder = tmp_path / "rec"
    _dfm_csv(folder / "data", 1)
    editor = ExperimentEditor(folder)
    try:
        assert not editor._program_form.isRowVisible(editor._program_row)
        assert editor.use_program_for_protocol() == []
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    ## Nothing from a program; only the organism's default.
    assert _read(folder / "flic_config.yaml")["about"] == {"organism": "Drosophila melanogaster"}


def test_an_instrument_folder_keeps_its_program_beside_the_config(app, tmp_path):
    """PyMCU writes the DFM files and Program.txt into one folder, and a
    config may be put straight into it: the start and the program are read
    there, as the DFMs already were."""
    folder = tmp_path / "FLICMCU_10_12_2026_20_00"
    _dfm_csv(folder, 1)
    (folder / "Program.txt").write_text((FIXTURES / "Program_v4.txt").read_text())
    editor = ExperimentEditor(folder)
    try:
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1]
        assert editor.started_label.text() == "Started 2026-10-12 20:00, from Program.txt"
        assert editor._program_form.isRowVisible(editor._program_row)
    finally:
        editor.close()

    ## A config that names its data folder reads the program there and only there.
    _write(folder / "flic_config.yaml", {"data_folder": "elsewhere", "dfms": []})
    (folder / "elsewhere").mkdir()
    editor = ExperimentEditor(folder)
    try:
        assert editor.started_label.text().startswith("Program.txt not found")
        assert not editor._program_form.isRowVisible(editor._program_row)
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# The protocol, written out (2026-12-17, the Lab Hub's PROTOCOL_BOX_PLAN.md)
# ---------------------------------------------------------------------------
#
# Protocol: is a box of several lines, as tall as Notes:, so a person can
# write the protocol out.  It is saved as about.protocol.name with its lines
# as typed and only the ends trimmed.  Tab moves on to the next field.
# Version: and Link: stay one line.


def _type_lines(box, *lines: str) -> None:
    """Type each of *lines* into *box*, ending each with Return."""
    for line in lines:
        QTest.keyClicks(box, line)
        QTest.keyClick(box, Qt.Key.Key_Return)


def test_the_protocol_is_a_box_as_tall_as_notes_that_keeps_its_lines(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, FULL)
    editor = ExperimentEditor(path)
    try:
        box = editor.protocol_edits["name"]
        assert isinstance(box, QPlainTextEdit)
        assert (box.minimumHeight(), box.maximumHeight()) == (
            editor.notes_edit.minimumHeight(), editor.notes_edit.maximumHeight()) == (90, 90)
        assert editor._program_form.labelForField(box).text() == "Protocol:"
        assert box.placeholderText() == "Such as FLIC progressive ratio"
        assert box.tabChangesFocus()
        assert all(isinstance(editor.protocol_edits[field], QLineEdit)
                   for field in ("version", "link"))
        _type_lines(box, "Starved 24 h on 1% agar.", "", "PR10 for 5.5 h, sucrose in well A.")
        QTest.keyClick(box, Qt.Key.Key_Tab)                  # moves on; never typed
        assert "\t" not in box.toPlainText()
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    written = "Starved 24 h on 1% agar.\n\nPR10 for 5.5 h, sucrose in well A."
    assert _read(path)["about"]["protocol"] == {"name": written}    # its lines, ends trimmed

    editor = ExperimentEditor(path)
    try:
        assert editor.protocol_edits["name"].toPlainText() == written
    finally:
        editor.close()


def test_tab_moves_from_the_protocol_box_to_version(app, tmp_path):
    editor = ExperimentEditor(tmp_path / "rec")
    try:
        editor.show()
        editor.activateWindow()
        if not QTest.qWaitForWindowActive(editor, 1000):  # pragma: no cover
            pytest.skip("this platform will not activate the window")
        box = editor.protocol_edits["name"]
        box.setFocus()
        QTest.keyClick(box, Qt.Key.Key_Tab)
        assert QApplication.focusWidget() is editor.protocol_edits["version"]
        assert box.toPlainText() == ""
    finally:
        editor.close()


## Purpose: and Notes: move on with Tab too, as the Protocol box does (the
## Lab Hub's PROTOCOL_BOX_PLAN.md, PB5).
@pytest.mark.parametrize("box_name", ["purpose_edit", "notes_edit"])
def test_tab_moves_on_from_purpose_and_notes(app, tmp_path, box_name):
    editor = ExperimentEditor(tmp_path / "rec")
    try:
        editor.show()
        editor.activateWindow()
        if not QTest.qWaitForWindowActive(editor, 1000):  # pragma: no cover
            pytest.skip("this platform will not activate the window")
        box = getattr(editor, box_name)
        box.setFocus()
        QTest.keyClicks(box, "Two lines,")
        QTest.keyClick(box, Qt.Key.Key_Return)
        QTest.keyClicks(box, "as typed.")
        QTest.keyClick(box, Qt.Key.Key_Tab)                  # moves on; never typed
        assert QApplication.focusWidget() is not box
        if box_name == "purpose_edit":
            assert QApplication.focusWidget() is editor.experimenter_edit
        assert box.toPlainText() == "Two lines,\nas typed."
    finally:
        editor.close()


@pytest.mark.parametrize("protocol", ["FLIC v2", {"name": "FLIC v2", "version": "2"}],
                         ids=["plain_string", "one_line"])
def test_a_protocol_written_on_one_line_opens_as_it_did(app, tmp_path, protocol):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {**FULL, "about": {"title": "T", "protocol": protocol}})
    editor = ExperimentEditor(path)
    try:
        assert editor.protocol_edits["name"].toPlainText() == "FLIC v2"
        assert editor.about_section()["protocol"] == (
            {"name": "FLIC v2"} if isinstance(protocol, str) else protocol)
        editor.protocol_edits["name"].clear()
        ## A protocol with no name is left out, as before.
        assert "name" not in editor.about_section().get("protocol", {})
    finally:
        editor.close()


def test_use_for_protocol_fills_a_blank_box_and_leaves_a_typed_one(app, tmp_path):
    folder = tmp_path / "rec"
    _dfm_csv(folder / "data", 1)
    (folder / "data" / "Program.txt").write_text((FIXTURES / "Program_v4.txt").read_text())
    editor = ExperimentEditor(folder)
    try:
        box = editor.protocol_edits["name"]
        editor.protocol_edits["version"].setText("3")
        assert editor.use_program_button.isEnabled()          # Protocol is blank
        _type_lines(box, "Starved 24 h.", "PR10 for 5.5 h.")
        assert not editor.use_program_button.isEnabled()      # the box says it is typed
        assert editor.use_program_for_protocol() == []
        assert box.toPlainText() == "Starved 24 h.\nPR10 for 5.5 h.\n"
        box.clear()
        assert editor.use_program_button.isEnabled()
        assert editor.use_program_for_protocol() == ["name"]
        assert box.toPlainText().startswith("DFM 1: closed loop")
        assert editor.protocol_edits["version"].text() == "3"
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# Column widths
# ---------------------------------------------------------------------------

def test_a_factors_name_and_kind_get_room_and_the_levels_do_not_take_it_all(app, tmp_path):
    editor = ExperimentEditor(tmp_path / "rec")
    try:
        editor.factor_table.add_row("Genotype", "genotype", ["Ctrl", "MBON10"])
        editor.resize(980, 760)
        editor.show()
        editor.tabs.setCurrentIndex(1)
        app.processEvents()
        for table in (editor.factor_table.table, editor.meaning_table):
            width = table.viewport().width()
            first, second, last = (table.columnWidth(c) for c in range(3))
            assert first >= 0.29 * width and second >= 0.2 * width
            assert last <= 0.5 * width
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# The organism's default (2026-11-22): Drosophila melanogaster, a value and not a hint
# ---------------------------------------------------------------------------


def test_a_recording_that_names_no_organism_saves_drosophila_melanogaster(app, tmp_path):
    """Nearly every study in the lab is on Drosophila melanogaster, so the box starts with
    it as a value, which Save writes; a grey hint looked like one but was never saved."""
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, FULL)
    editor = ExperimentEditor(path)
    try:
        assert editor.organism_edit.text() == "Drosophila melanogaster"
        assert "Drosophila melanogaster" != editor.organism_edit.placeholderText()
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["organism"] == "Drosophila melanogaster"


def test_an_organism_the_file_names_is_kept(app, tmp_path):
    path = _filed(tmp_path, {**ABOUT, "organism": "Drosophila simulans"})
    editor = ExperimentEditor(path)
    try:
        assert editor.organism_edit.text() == "Drosophila simulans"
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["organism"] == "Drosophila simulans"


def test_an_organism_emptied_by_the_person_saves_none(app, tmp_path):
    path = _filed(tmp_path, {k: v for k, v in ABOUT.items() if k != "organism"})
    editor = ExperimentEditor(path)
    try:
        assert editor.organism_edit.text() == "Drosophila melanogaster"
        editor.organism_edit.clear()
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert "organism" not in _read(path)["about"]


def test_a_new_recording_starts_with_drosophila_melanogaster(app, tmp_path):
    folder = tmp_path / "FLICMCU_11_22_2026_09_00"
    _dfm_csv(folder / "data", 1)
    editor = ExperimentEditor(folder)
    try:
        assert editor.organism_edit.text() == "Drosophila melanogaster"
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# The experimenter, opened for a person (2026-11-28)
# ---------------------------------------------------------------------------
#
# Opened for the Lab Hub's Current Person, a recording that names no
# experimenter starts with their handle, as the organism starts with its
# default: a value, which Save writes, not a hint.  The command line that hands
# the person over is tested in test_handover.py.


def test_a_recording_that_names_no_experimenter_starts_with_the_persons_handle(app, tmp_path):
    path = _filed(tmp_path, {k: v for k, v in ABOUT.items() if k != "experimenter"})
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.experimenter_edit.text() == "ada"
        assert editor.experimenter_edit.placeholderText() != "ada"
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    about = _read(path)["about"]
    assert about["experimenter"] == "ada"
    assert list(about) == [k for k in ABOUT_ORDER if k in about]   # in its place


def test_a_new_recording_starts_with_the_persons_handle(app, tmp_path):
    folder = tmp_path / "FLICMCU_11_28_2026_09_00"
    _dfm_csv(folder / "data", 1)
    editor = ExperimentEditor(folder, person="ada")
    try:
        assert editor.experimenter_edit.text() == "ada"
        assert editor.organism_edit.text() == "Drosophila melanogaster"
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    assert _read(folder / "flic_config.yaml")["about"] == {
        "experimenter": "ada", "organism": "Drosophila melanogaster"}
    empty = ExperimentEditor(person="ada")                # no recording open yet
    try:
        assert empty.experimenter_edit.text() == "ada"
    finally:
        empty.close()


def test_an_experimenter_the_file_names_is_never_replaced_by_the_person(app, tmp_path):
    path = _filed(tmp_path)                               # names scott
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.experimenter_edit.text() == "scott"
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"] == ABOUT                  # a save that edits nothing


def test_an_experimenter_emptied_by_the_person_saves_none(app, tmp_path):
    path = _filed(tmp_path, {k: v for k, v in ABOUT.items() if k != "experimenter"})
    editor = ExperimentEditor(path, person="ada")
    try:
        editor.experimenter_edit.clear()
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert "experimenter" not in _read(path)["about"]


def test_opened_for_nobody_a_recording_that_names_no_experimenter_names_none(app, tmp_path):
    path = _filed(tmp_path, {k: v for k, v in ABOUT.items() if k != "experimenter"})
    editor = ExperimentEditor(path)
    try:
        assert editor.person is None
        assert editor.experimenter_edit.text() == ""
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert "experimenter" not in _read(path)["about"]


def test_an_about_that_is_not_a_mapping_is_kept_though_the_person_fills_the_experimenter(
        app, tmp_path):
    """The handle is a starting value, like the organism's default, and is not typing."""
    path = _filed(tmp_path, "see the lab book")
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.experimenter_edit.text() == "ada"
        assert editor.write(path, confirm=False)
        assert _read(path)["about"] == "see the lab book"
        editor.organism_edit.clear()                      # clearing is not typing either
        assert editor.write(path, confirm=False)
        assert _read(path)["about"] == "see the lab book"
        editor.title_edit.setText("A title")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"] == {"title": "A title", "experimenter": "ada",
                                    "genotype": "mixed"}      # its Genotype factor's


def test_starting_from_another_recording_treats_the_persons_handle_as_stated_here(
        app, tmp_path, monkeypatch):
    """What *Start from another recording…* did before the person came: the handle
    is in the form, so it is what this recording says.  An earlier recording that
    names another experimenter replaces it after asking; one that names none keeps it."""
    path = _filed(tmp_path, {"title": "Replicate 2"}, name="rep2")
    earlier = _earlier(tmp_path)                          # names scott

    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.start_from(earlier)
        assert len(asked) == 1
        assert "Experimenter: ada → scott" in asked[0]
        assert editor.experimenter_edit.text() == "scott"
    finally:
        editor.close()

    asked = _questions(monkeypatch, QMessageBox.StandardButton.No)
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.start_from(earlier) is False
        assert editor.experimenter_edit.text() == "ada"   # No changes nothing
    finally:
        editor.close()

    silent = _earlier(tmp_path, {**EARLIER, "about": {"series": "hedonic-2026"}})
    asked = _questions(monkeypatch)
    editor = ExperimentEditor(path, person="ada")
    try:
        assert editor.start_from(silent)
        assert asked == []                                # nothing stated here is replaced
        assert editor.experimenter_edit.text() == "ada"
        assert editor.series_edit.text() == "hedonic-2026"
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# File → Open folder…
# ---------------------------------------------------------------------------

def test_open_folder_starts_a_config_for_a_bare_folder_and_loads_one_that_is_there(
        app, tmp_path, monkeypatch):
    from pyflic.base import experiment_editor as module

    bare = tmp_path / "FLICMCU_11_22_2026_09_00"      # as PyMCU writes it
    for dfm_id in (1, 2):
        _dfm_csv(bare, dfm_id)
    (bare / "Program.txt").write_text((FIXTURES / "Program_v4.txt").read_text())
    described = _filed(tmp_path, {"title": "Replicate 1"}, name="rep1")
    chosen: list[Path] = []

    def pick(*args, **_kwargs):
        return str(chosen.pop(0))

    monkeypatch.setattr(module.QFileDialog, "getExistingDirectory", staticmethod(pick))
    editor = ExperimentEditor()
    try:
        actions = {a.text(): a for a in editor.menuBar().actions()[0].menu().actions()}
        assert actions["Open &folder…"].shortcut().toString() == "Ctrl+Shift+O"

        chosen.append(bare)
        actions["Open &folder…"].trigger()
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 2]
        assert editor.started_label.text().startswith("Started 2026-10-12")
        assert "No flic_config.yaml here yet" in editor.statusBar().currentMessage()
        assert not (bare / "flic_config.yaml").exists()  # nothing written until a save

        chosen.append(described.parent)
        actions["Open &folder…"].trigger()
        assert editor.title_edit.text() == "Replicate 1"
        assert editor._current_path == described

        chosen.append("")                                # cancelled: nothing changes
        actions["Open &folder…"].trigger()
        assert editor._current_path == described
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# A DFM's number
# ---------------------------------------------------------------------------
#
# A DFM's id is what its data files say it is, and the list down the left
# names each one.  The Experiment Editor has no box to change it.  Add DFM,
# under that list, adds the next DFM: the first the data holds that has no
# tab yet, else the one after the highest listed, in number order.

def test_add_dfm_adds_the_next_dfm_to_the_list_and_its_number_is_never_edited(
        app, tmp_path, monkeypatch):
    from pyflic.base.config_editor import DFMWidget

    folder = tmp_path / "rec"
    for dfm_id in (1, 2, 3):
        _dfm_csv(folder / "data", dfm_id)
    _write(folder / "flic_config.yaml", {"global": {"chamber_layout": "two_well", "params": {}},
                                         "dfms": [{"id": 1}, {"id": 3}]})
    editor = ExperimentEditor(folder)
    try:
        widget = editor._dfm_widgets[0]
        assert not widget._id_card.isVisibleTo(widget)       # no box to change it in
        ## The buttons are in the list's column, not under the page.
        assert editor.dfm_tabs.nav_column.isAncestorOf(editor.add_dfm_button)
        assert editor.dfm_tabs.nav_column.isAncestorOf(editor.remove_dfm_button)

        def listed():
            return [editor.dfm_tabs.tabText(i) for i in range(editor.dfm_tabs.count())]

        editor.add_dfm_button.click()                        # in the data, no tab yet
        assert listed() == ["DFM 1", "DFM 2", "DFM 3"]
        assert editor.dfm_tabs.currentIndex() == 1           # and it is shown
        editor.add_dfm_button.click()                        # the data has no more
        assert listed() == ["DFM 1", "DFM 2", "DFM 3", "DFM 4"]
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 2, 3, 4]

        editor.dfm_tabs.setCurrentIndex(1)
        editor.remove_dfm_button.click()
        assert listed() == ["DFM 1", "DFM 3", "DFM 4"]
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 3, 4]
        assert editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    assert [node["id"] for node in _read(folder / "flic_config.yaml")["dfms"]] == [1, 3, 4]

    ## The Config Editor's tab keeps its box.
    full = DFMWidget(dfm_id=1)
    assert full._id_card.isVisibleTo(full)
    full.deleteLater()


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="folder permissions are POSIX's, and do not stop root")
def test_a_folder_that_can_be_listed_but_not_entered_is_refused_not_a_crash(app, tmp_path):
    """On Python 3.13 ``Path.exists()`` raises PermissionError inside a folder
    that can be listed but not entered: the editor raised out of its
    constructor, and from the File menu's slot PyQt aborts the program."""
    folder = tmp_path / "locked"
    _write(folder / "flic_config.yaml", {"dfms": [{"id": 1}]})
    other = tmp_path / "other"
    _write(other / "flic_config.yaml", {"dfms": [{"id": 1}]})
    folder.chmod(0o644)
    try:
        editor = ExperimentEditor(folder)
        try:
            assert editor._current_path is None
            editor.open_path(other)
            assert editor._current_path == other / "flic_config.yaml"
            editor.open_path(folder)                      # from File → Open folder…
            assert editor._current_path == other / "flic_config.yaml"
            assert editor.start_from(folder) is False     # Start from another recording…
        finally:
            editor.close()
    finally:
        folder.chmod(0o755)


# ---- sex: one of female, male or mixed ------------------------------------

@pytest.mark.parametrize("word", ["female", "male", "mixed"])
def test_each_sex_round_trips_as_a_one_word_list(app, tmp_path, word):
    path = _filed(tmp_path, {"title": "T"})
    editor = ExperimentEditor(path)
    try:
        editor.sex_buttons[word].setChecked(True)
        assert editor.sex() == word
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["sex"] == [word]
    editor = ExperimentEditor(path)
    try:
        assert editor.sex() == word
    finally:
        editor.close()


def test_choosing_one_sex_unchecks_the_others_and_a_second_click_clears(app, tmp_path):
    editor = ExperimentEditor(_filed(tmp_path, {"title": "T"}))
    try:
        editor.sex_buttons["female"].click()
        editor.sex_buttons["male"].click()
        assert editor.sex() == "male"
        assert [b.isChecked() for b in editor.sex_buttons.values()] == [w == "male" for w in editor.sex_buttons]
        editor.sex_buttons["male"].click()
        assert editor.sex() == ""
        assert not editor.about_section().get("sex")
    finally:
        editor.close()


def test_a_list_of_both_sexes_reads_as_mixed_and_stays_byte_identical(app, tmp_path):
    path = _filed(tmp_path, {"title": "T", "sex": ["female", "male"]})
    editor = ExperimentEditor(path)
    try:
        assert editor.sex() == "mixed"
        assert "female, male" in editor.other_sex_label.text()
        assert editor.write(path, confirm=False)      # the first save sets the file's layout
        first = path.read_bytes()
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert path.read_bytes() == first
    assert _read(path)["about"]["sex"] == ["female", "male"]


def test_save_lists_a_dfm_described_with_no_data_and_no_keeps_the_file(app, tmp_path,
                                                                       monkeypatch):
    """The Save asks first, in the words and with the fix ``describe set``
    gives; **No** saves nothing.  The line above the DFM list is as it was."""
    folder = tmp_path / "exp"
    for dfm_id in (1, 2):
        _dfm_csv(folder / "data", dfm_id)
    path = folder / "flic_config.yaml"
    _write(path, {"dfms": [{"id": i, "chambers": {1: "a"}} for i in (1, 2, 4)]})
    before = path.read_bytes()
    message = ("DFM 4 is described, but the data holds no DFM 4 (it holds DFM 1, 2): "
               "QC and the analysis skip it.")
    fix = ("Put DFM 4's files in the data or, if it was not run, remove it in the "
           "Experiment Editor.")
    editor = ExperimentEditor(path)
    try:
        assert editor.problems() == [message]
        assert editor.data_label.text() == "The data has DFM 1, 2.  No data for: 4."
        asked = _questions(monkeypatch, QMessageBox.StandardButton.No)
        assert editor.write(path) is False
        assert asked == [f"Save with problems? This config has problems:\n\n"
                         f"  \u2022 {message}  {fix}\n\nSave anyway?"]
        assert path.read_bytes() == before
        asked = _questions(monkeypatch)
        assert editor.write(path) is True and len(asked) == 1
        assert [d["id"] for d in _read(path)["dfms"]] == [1, 2, 4]
    finally:
        editor.close()


def test_no_dfm_is_said_to_have_no_data_before_the_data_is_there(app, tmp_path):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {"dfms": [{"id": 1, "chambers": {1: "a"}}]})
    editor = ExperimentEditor(path)
    try:
        assert editor.problems() == []
        assert editor.data_label.text() == "No DFM files found for this recording yet."
    finally:
        editor.close()


def test_a_sex_factor_makes_it_mixed_and_a_single_sex_beside_it_is_a_problem(app, tmp_path):
    design = {**FULL["global"], "experimental_design_factors": {"Sex": ["F", "M"]}}
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, {**FULL, "global": design, "about": {"title": "T"}})
    editor = ExperimentEditor(path)
    try:
        assert editor.sex() == "mixed"
        assert "mixed: the design has a Sex factor" in editor.other_sex_label.text()
        assert not any("Sex factor" in p for p in editor.problems())
        editor.sex_buttons["female"].setChecked(True)
        assert any("design has a Sex factor" in p for p in editor.problems())
    finally:
        editor.close()


def test_words_that_are_not_sexes_are_kept(app, tmp_path):
    path = _filed(tmp_path, {"title": "T", "sex": ["female", "mated"]})
    editor = ExperimentEditor(path)
    try:
        assert editor.sex() == "female"
        assert "mated" in editor.other_sex_label.text()
        editor.sex_buttons["mixed"].setChecked(True)
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["sex"] == ["mixed", "mated"]


# ---- The genotype (the Lab Hub's docs/GENOTYPE_PLAN.md) --------------------------------


def test_the_genotype_field_sits_after_sex_and_keeps_what_the_file_says(app, tmp_path):
    from labkit.description.genotype_field import GenotypeField

    path = _filed(tmp_path, {**ABOUT, "genotype": "GEN-0012"})
    editor = ExperimentEditor(path)
    try:
        assert isinstance(editor.genotype_field, GenotypeField)
        assert editor.genotype() == "GEN-0012"
        assert editor.write(path, confirm=False)
        assert _read(path)["about"]["genotype"] == "GEN-0012"
        assert any("about.genotype is GEN-0012" in line for line in editor.problems())
        editor.genotype_field.box.setEditText("w1118 x UAS-GtACR1")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["genotype"] == "w1118 x UAS-GtACR1"


def test_a_genotype_factor_shows_mixed_as_soon_as_it_is_there(app, tmp_path):
    path = _filed(tmp_path, {"title": "T"})
    editor = ExperimentEditor(path)
    try:
        assert editor.genotype() == "mixed"                 # its Genotype factor, Ctrl and Exp
        assert editor.genotype_field.note.text()
        editor.genotype_field.box.setEditText("")           # cleared, the save says mixed
        assert editor.genotype() == ""
        editor.factor_table.add_row("Line", "", ["a", "b"])
        assert editor.genotype() == "mixed"                 # and the field says so again
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["genotype"] == "mixed"


# ---------------------------------------------------------------------------
# A save that changes only the About changes no setting
# ---------------------------------------------------------------------------
#
# LabData takes a config's digest by value: the settings PyYAML reads, without
# about: (its Part 13, item 6).  Retitling a filed recording must leave that
# digest as it was.  The editor's rules that change a setting on any save are
# not exercised here: a two-well DFM stating no side is given the one it is
# read with (ADR-0029), an empty global params: is dropped (ADR-0030), so is
# params.chamber_size, which the layout states (ADR-0007), and a DFM's
# settings are written in the form's own spelling.  The configs below are as
# this editor and LabData write them, so none of these applies.

#: A recording as LabData's test store files one: a shipped one-well type,
#: settings stated, nulls, and global: in its own order.
FILED_ONE_WELL = {
    "about": {"run": "R-20261202-rachel-01", "title": "Standard example",
              "experimenter": "rachel"},
    "global": {
        "experiment_type": "Simple12Well",
        "experimental_design_factors": {"Treatment": ["Fed", "Starved"]},
        "transform_licks": False,
        "params": {"baseline_window_minutes": 3, "feeding_threshold": 20,
                   "feeding_minimum": 10, "tasting_minimum": 5, "tasting_maximum": 20,
                   "feeding_minevents": 1, "tasting_minevents": 1,
                   "samples_per_second": 5, "feeding_event_link_gap": 5},
        "constants": {"min_untransformed_licks_cutoff": None, "max_ceiling_minutes": None},
        "exclusion_group": "general",
        "optogenetics": False,
    },
    "dfms": [{"id": 1, "chambers": {c: ("Fed" if c % 2 else "Starved")
                                    for c in range(1, 13)}}],
}


def _settings(path: Path) -> str:
    """The config's settings as LabData's digest takes them: what PyYAML
    reads, without about:, compared by value (20 is not 20.0)."""
    settings = {k: v for k, v in _read(path).items() if k != "about"}
    return yaml.safe_dump(settings, sort_keys=True, allow_unicode=True)


#: FULL as this editor writes it: no params.chamber_size.
FILED_TWO_WELL = {**FULL, "about": ABOUT,
                  "global": {**FULL["global"], "params": {"feeding_threshold": 22}}}


@pytest.mark.parametrize("cfg", [FILED_TWO_WELL, FILED_ONE_WELL],
                         ids=["two_well", "filed_one_well"])
def test_a_save_that_changes_only_the_about_changes_no_setting(app, tmp_path, cfg):
    path = tmp_path / "exp" / "flic_config.yaml"
    _write(path, cfg)
    before = _settings(path)
    editor = ExperimentEditor(path)
    try:
        editor.title_edit.setText("Retitled after filing")
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert _read(path)["about"]["title"] == "Retitled after filing"
    assert _settings(path) == before
