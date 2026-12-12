"""``pyflic describe set`` and ``describe show`` against the Experiment Editor.

The request's F2 acceptance, held here with the real Editor (headless):

* a config written by ``describe set`` opens in the Editor with no problem
  shown, and *File → Save* there leaves the file byte for byte the same;
* a config saved by the Editor, read with ``describe show`` and written with
  ``describe set`` to a fresh copy of the recording, is byte for byte the
  same;
* each refusal and each warning the Editor gives, the Job gives the same;
* sex is female, male or mixed.

The Job's own rules (dry runs, read-only folders, the command line, no Qt)
are in ``tests/test_jobs.py``; the form itself is pinned to the Editor in
``tests/test_description_editor.py``.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base import describe  # noqa: E402
from pyflic.base.experiment_editor import WINDOW_TITLE, ExperimentEditor  # noqa: E402

PERSON = "ada"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def said(monkeypatch) -> list[str]:
    """What the Editor says or asks, every question answered Yes."""
    out: list[str] = []

    def record(*args, **_kwargs):
        out.append(" ".join(str(a) for a in args if isinstance(a, str) and a != WINDOW_TITLE))
        return QMessageBox.StandardButton.Yes

    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(record))
    return out


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else yaml.safe_dump(payload, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


def _dfm_csv(folder: Path, dfm_id: int, n: int = 20) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    cols = {"Sample": list(range(1, n + 1)), "Seconds": [i / 5.0 for i in range(n)]}
    for w in range(1, 13):
        cols[f"W{w}"] = [0] * n
    pd.DataFrame(cols).to_csv(folder / f"DFM{dfm_id}_0.csv", index=False)


def _recording(folder: Path, ids=(1, 2), config=None) -> Path:
    for dfm_id in ids:
        _dfm_csv(folder / "data", dfm_id)
    if config is not None:
        _write(folder / "flic_config.yaml", config)
    return folder


def _set(folder: Path, description, *, commit: bool = False, json_text: bool = False,
         **kwargs) -> dict:
    text = json.dumps(description) if json_text else yaml.safe_dump(description,
                                                                      sort_keys=False)
    return describe.set_description(folder, text, person=PERSON, commit=commit, **kwargs)


def _messages(answer: dict, level: str | None = None) -> list[str]:
    return [p["message"] for p in answer["problems"] if level in (None, p["level"])]


def _editor_keeps_it(path: Path, person: str = PERSON) -> None:
    """The Experiment Editor opens *path* with no problem shown, and saving
    there leaves it byte for byte as it is."""
    before = path.read_bytes()
    editor = ExperimentEditor(initial_path=path, person=person)
    try:
        assert editor.problems() == []
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# What describe set writes, the Editor keeps
# ---------------------------------------------------------------------------

ABOUT = {
    "run": "R-20261121-scott-01",
    "title": "Hedonic, replicate 1",
    "purpose": "Whether silencing MBON10 changes hedonic feeding.",
    "experimenter": "scott",
    "series": "hedonic-2026",
    "organism": "Drosophila melanogaster",
    "sex": ["female"],
    "age_at_start": "5-7 days",
    "protocol": {"name": "FLIC hedonic", "version": "2", "link": "https://example.org/h",
                 "x_doi": "kept"},
    "notes": "Lid 3 was replaced.",
    "factors": {"Genotype": {"kind": "genotype", "levels": {
        "Exp": "R12C11-GAL4 > UAS-GtACR1",
        "Ctrl": {"definition": "w1118 > UAS-GtACR1", "term": "GEN-0012",
                 "label": "w1118 x UAS-GtACR1", "role": "reference", "x_other": "kept"}},
        "x_factor": "kept"}},
    "x_lab": {"a": 1},
}

FULL = {
    "data_folder": "data",
    "about": ABOUT,
    "global": {
        "experiment_type": "Hedonic",
        "params": {"feeding_threshold": 22, "chamber_size": 2},
        "transform_licks": False,
        "well_names": {"A": "S5", "B": "S5Y5"},
        "constants": {"min_untransformed_licks_cutoff": 15},
        "slices": {"early": {"start": 0, "end": 60}},
        "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]},
    },
    "dfms": [{"id": 1, "optogenetics": False, "params": {"pi_direction": "right",
                                                         "feeding_minimum": 9},
              "note": "lid cracked", "chambers": {1: "Ctrl", 2: "Exp"}},
             {"id": 2, "chambers": {1: "Exp", 2: "Ctrl"}}],
    "scripts": [{"name": "mine", "steps": [{"action": "load"}]}],
}

SIX = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Exp", 6: "Exp"}

DESCRIPTIONS = {
    "factors and meanings": (None, {
        "about": {"title": "Hedonic replicate 1", "sex": "female", "purpose": "Why.",
                  "protocol": {"name": "FLIC hedonic", "version": 2},
                  "factors": {"Genotype": {"kind": "genotype",
                                           "levels": {"Ctrl": "w1118", "Exp": "GtACR1"}}}},
        "global": {"experiment_type": "Hedonic", "well_names": {"A": "sucrose", "B": "yeast"},
                   "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp", 3: "Ctrl"}},
                 {"id": 2, "params": {"pi_direction": "right"}, "chambers": {"1": "Exp"}}]}),
    "two factors, chambers as lists": (None, {
        "global": {"experimental_design_factors": {"G": ["a", "b"], "D": "x, y"}},
        "dfms": {1: {"chambers": {1: ["a", "x"], 2: "b, y"}}}}),
    "treatments named directly": (None, {
        "about": {"sex": "mixed"},
        "dfms": [{"id": 2, "chambers": {1: "Ctrl food", 4: "high-salt"}}]}),
    "progressive ratio": (None, {
        "global": {"experiment_type": "ProgressiveRatio",
                   "well_names": {"A": "Sucrose", "B": "Yeast"}},
        "dfms": [{"id": 1, "paired_chambers": [1, 4, 5], "chambers": SIX},
                 {"id": 2, "chamber_groups": "single", "chambers": SIX}]}),
    "single well": (None, {
        "global": {"chamber_layout": "single_well"},
        ## DFM 2, which the data holds: the Editor's Save warns of a DFM with no data.
        "dfms": [{"id": 1, "chambers": {12: "T", 7: "U"}}, {"id": 2, "chambers": {1: "T"}}]}),
    "a filed config, a few fields changed": (FULL, {
        "about": {"title": "Hedonic, replicate 1 (redone)", "notes": None,
                  "factors": {"Genotype": {"levels": {"Ctrl": "w1118 again"}}}},
        "dfms": [{"id": 2, "chambers": {1: "Ctrl", 2: "Exp", 3: "Exp"}}]}),
    "a filed config, nothing stated": (FULL, {}),
    "a filed config, the whole of show's description": (FULL, "show"),
}


@pytest.mark.parametrize("name", list(DESCRIPTIONS))
def test_what_describe_set_writes_the_editor_opens_clean_and_saves_unchanged(
        app, tmp_path, said, name):
    config, description = DESCRIPTIONS[name]
    folder = _recording(tmp_path / "rec", config=config)
    if description == "show":
        description = describe.show(folder, PERSON)["description"]
    answer = _set(folder, description, commit=True)
    assert answer["ok"], answer["problems"]
    assert not _messages(answer, "error")
    path = folder / "flic_config.yaml"
    assert path.is_file()
    _editor_keeps_it(path)
    ## Nothing beside it but what the Editor writes.
    assert sorted(p.name for p in folder.iterdir()) == ["data", "flic_config.yaml"]


def test_what_a_filed_config_keeps(app, tmp_path):
    folder = _recording(tmp_path / "rec", config=FULL)
    answer = _set(folder, DESCRIPTIONS["a filed config, a few fields changed"][1], commit=True)
    assert answer["ok"]
    saved = yaml.safe_load((folder / "flic_config.yaml").read_text(encoding="utf-8"))
    about = saved["about"]
    assert list(about)[0] == "run" and about["run"] == ABOUT["run"]
    assert about["title"] == "Hedonic, replicate 1 (redone)" and "notes" not in about
    assert about["x_lab"] == {"a": 1} and about["protocol"]["x_doi"] == "kept"
    ctrl = about["factors"]["Genotype"]["levels"]["Ctrl"]
    assert ctrl == {"definition": "w1118 again", "term": "GEN-0012",
                    "label": "w1118 x UAS-GtACR1", "role": "reference", "x_other": "kept"}
    assert saved["scripts"] == FULL["scripts"] and saved["data_folder"] == "data"
    assert saved["global"]["constants"] == FULL["global"]["constants"]
    assert "chamber_size" not in saved["global"]["params"]
    assert saved["dfms"][0] == {"id": 1, "optogenetics": False,
                                "params": {"feeding_minimum": 9, "pi_direction": "right"},
                                "chambers": {1: "Ctrl", 2: "Exp"}, "note": "lid cracked"}
    assert saved["dfms"][1]["chambers"] == {1: "Ctrl", 2: "Exp", 3: "Exp"}
    assert "about.run" in answer["result"]["kept"]


def test_a_member_is_described_and_keeps_its_projects_design(app, tmp_path, said):
    root = tmp_path / "Proj"
    design = {"experiment_type": "Hedonic", "params": {"feeding_threshold": 20},
              "well_names": {"A": "S5", "B": "S5Y5"},
              "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": design}})
    folder = _recording(root / "rep1")
    description = {"about": {"title": "rep1", "factors": {"Genotype": {"kind": "genotype"}}},
                   "global": {"experiment_type": "Hedonic"},
                   "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}
    answer = _set(folder, description, commit=True)
    assert answer["ok"], answer["problems"]
    _editor_keeps_it(folder / "flic_config.yaml")
    ## Its design is the Project's: another one is refused, in the Editor's words.
    answer = _set(folder, {"global": {"well_names": {"A": "x", "B": "y"}}})
    assert not answer["ok"]
    assert _messages(answer, "error") == [
        f"This recording is a member of the Project at {root / 'project.yaml'}.  Its design "
        "is the Project's, shown here and edited there."]


def test_a_lab_type_is_copied_beside_the_recording_as_the_editor_copies_it(
        app, tmp_path, said, monkeypatch):
    from pyflic.base.experiment_types import library
    from pyflic.base.experiment_types.definition import parse_definition

    monkeypatch.setenv(library.ENV_LIBRARY, str(tmp_path / "library"))
    definition, problems = parse_definition(
        {"name": "GenoPanel", "chamber_layout": "two_well", "required_wells": ["A", "B"],
         "factors": ["Genotype"], "control": {"treatment": "Genotype"}})
    assert problems == []
    library.save_to_library(definition)
    description = {"global": {"experiment_type": "GenoPanel",
                              "well_names": {"A": "Sucrose", "B": "Yeast"},
                              "experimental_design_factors": {"Genotype": ["w1118", "Gr5a"]},
                              "control_level": "w1118"},
                   "dfms": [{"id": 1, "chambers": {1: "w1118", 2: "Gr5a"}}]}
    ## The Editor, given the same, writes the same two files.
    mine = _recording(tmp_path / "by-editor", ids=(1,))
    editor = ExperimentEditor(initial_path=mine, person=PERSON)
    try:
        editor.type_combo.setCurrentIndex(editor.type_combo.findData("GenoPanel"))
        editor.well_a_edit.setText("Sucrose")
        editor.well_b_edit.setText("Yeast")
        editor.factor_table.add_row("Genotype", "", ["w1118", "Gr5a"])
        editor.control_edit.setText("w1118")
        table = editor._dfm_widgets[0]._chamber_table
        table.item(0, 1).setText("w1118")
        table.item(1, 1).setText("Gr5a")
        assert editor.write(mine / "flic_config.yaml", confirm=False)
    finally:
        editor.close()

    folder = _recording(tmp_path / "rec", ids=(1,))
    dry = _set(folder, description)
    copy = folder / "experiment_type.yaml"
    assert dry["would_write"] == [str(folder / "flic_config.yaml"), str(copy)]
    answer = _set(folder, description, commit=True)
    assert answer["ok"] and answer["wrote"] == dry["would_write"]
    for name in ("flic_config.yaml", "experiment_type.yaml"):
        assert (folder / name).read_bytes() == (mine / name).read_bytes(), name
    _editor_keeps_it(folder / "flic_config.yaml")

    ## A shipped type takes the copy away, as the Editor's Save does.
    answer = _set(folder, {"global": {"experiment_type": "Hedonic"}})
    assert answer["would_remove"] == [str(copy)]
    assert _set(folder, {"global": {"experiment_type": "Hedonic"}}, commit=True)["removed"] \
        == [str(copy)]
    assert not copy.exists()


# ---------------------------------------------------------------------------
# What the Editor saved, show reads and set writes again
# ---------------------------------------------------------------------------

SAVED = {
    "described": {"about": {"title": "Replicate 2", "experimenter": "bo",
                            "organism": "Drosophila simulans", "sex": ["male"],
                            "protocol": {"name": "FLIC", "link": "https://x.org"},
                            "factors": {"G": {"kind": "genotype",
                                              "levels": {"a": "the a", "b": "the b"}}}},
                  "global": {"chamber_layout": "two_well",
                             "well_names": {"A": "sucrose"},
                             "experimental_design_factors": {"G": ["a", "b"],
                                                             "D": ["x", "y"]}},
                  "dfms": [{"id": 1, "params": {"pi_direction": "right"},
                            "chambers": {1: "a, x", 2: "b, y"}},
                           {"id": 2, "chambers": {6: "a, y"}}]},
    ## DFM 3 states neither key: its groups are Program.txt's (SAVED_PROGRAMS).
    "progressive ratio": {"about": {"experimenter": "bo", "sex": "mixed"},
                          "global": {"experiment_type": "ProgressiveRatio",
                                     "well_names": {"A": "Sucrose", "B": "Yeast"}},
                          "dfms": {1: {"paired_chambers": [2, 3, 6], "chambers": SIX},
                                   2: {"chamber_groups": "single", "chambers": SIX},
                                   3: {"chambers": {1: "Ctrl"}}}},
    "single well": {"about": {"experimenter": "bo", "title": "One well"},
                    "global": {"chamber_layout": "single_well",
                               "params": {"chamber_size": 1}},
                    "dfms": [{"id": 2, "chambers": {11: "T", 12: "U"}}]},
}


#: The Program.txt a SAVED recording's data holds: each DFM's paired chambers.
SAVED_PROGRAMS = {"progressive ratio": {3: (1, 4, 5)}}


@pytest.mark.parametrize("name", list(SAVED))
def test_a_config_the_editor_saved_is_written_again_by_show_and_set(app, tmp_path, said, name):
    """To a fresh copy of the recording, with no config: every key of these
    configs is one the Editor edits."""
    from opto_fixtures import pr_program

    config = SAVED[name]
    ids = sorted(n["id"] if isinstance(n, dict) and "id" in n else n
                 for n in (config["dfms"] if isinstance(config["dfms"], list)
                           else config["dfms"]))
    original = _recording(tmp_path / "original", ids=ids, config=config)
    if name in SAVED_PROGRAMS:
        (original / "data" / "Program.txt").write_text(pr_program(SAVED_PROGRAMS[name]),
                                                       encoding="utf-8")
    editor = ExperimentEditor(initial_path=original, person=PERSON)
    try:
        assert editor.write(original / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    saved = (original / "flic_config.yaml").read_bytes()
    shown = describe.show(original, PERSON)
    assert shown["kept"] == [] and shown["saved_as_is"]

    fresh = tmp_path / "fresh"
    shutil.copytree(original / "data", fresh / "data")
    answer = _set(fresh, shown["description"], commit=True, json_text=True)
    assert answer["ok"], answer["problems"]
    assert (fresh / "flic_config.yaml").read_bytes() == saved
    assert not _messages(answer, "warning")


def test_a_filed_config_the_editor_saved_is_written_again_over_its_old_self(
        app, tmp_path, said):
    """With what only the Editor keeps (run:, a level's term:, scripts, a DFM's
    overrides), the fresh copy is the recording as it was before that save."""
    original = _recording(tmp_path / "original", config=FULL)
    fresh = tmp_path / "fresh"
    shutil.copytree(original, fresh)
    editor = ExperimentEditor(initial_path=original, person=PERSON)
    try:
        editor.title_edit.setText("A new title")
        table = editor._dfm_widgets[1]._chamber_table
        table.item(2, 1).setText("Exp")
        assert editor.write(original / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    description = describe.show(original, PERSON)["description"]
    answer = _set(fresh, description, commit=True, json_text=True)
    assert answer["ok"], answer["problems"]
    assert (fresh / "flic_config.yaml").read_bytes() == \
        (original / "flic_config.yaml").read_bytes()


# ---------------------------------------------------------------------------
# The Editor's refusals and warnings, word for word
# ---------------------------------------------------------------------------

TWO = {"global": {"experimental_design_factors": {"G": ["a", "b"], "D": ["x", "y"]}},
       "dfms": [{"id": 1}]}

#: Configs in a state the Editor's Save warns about: (config, levels of its problems).
STATES = {
    "a level that is not declared": ({**TWO, "dfms": [{"id": 1, "chambers": {1: "a, q"}}]},
                                     ["error"]),
    "a chamber short of a level": ({"global": TWO["global"],
                                    "dfms": [{"id": 1, "chambers": {1: ", y", 2: "a, x"}}]},
                                   ["error"]),
    "a chamber group split": ({"global": {"experiment_type": "ProgressiveRatio",
                                          "well_names": {"A": "S", "B": "Y"}},
                               "dfms": [{"id": 1, "paired_chambers": [1, 3, 5],
                                         "chambers": {1: "Ctrl", 2: "Exp"}}]}, ["error"]),
    "a DFM twice": ({"dfms": [{"id": 1, "chambers": {1: "a"}}, {"id": 1}]}, ["error"]),
    "a DFM with no data": ({"dfms": [{"id": 1, "chambers": {1: "a"}},
                                     {"id": 4, "chambers": {1: "a"}}]}, ["warning"]),
    "the wells Hedonic requires": ({"global": {"experiment_type": "Hedonic",
                                               "well_names": {"A": "S"}},
                                    "dfms": [{"id": 1}]}, ["error"]),
    "one sex beside a Sex factor": ({"about": {"sex": "female"},
                                     "global": {"experimental_design_factors":
                                                {"Sex": ["F", "M"]}}}, ["warning"]),
    "a long title on two lines": ({"about": {"title": "x" * 70 + "\nmore"}},
                                  ["warning", "warning"]),
    "about.factors beyond the design": ({"about": {"factors": {
        "G": {"kind": "strain", "levels": {"a": "the a", "q": "not declared"}},
        "Gone": {"kind": "diet"}}},
        "global": {"experimental_design_factors": {"G": ["a", "b"]}}},
        ["warning", "warning", "warning"]),
}


@pytest.mark.parametrize("name", list(STATES))
def test_the_job_gives_the_editors_problems_in_its_words(app, tmp_path, said, name):
    config, levels = STATES[name]
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        expected = editor.problems()
    finally:
        editor.close()
    answer = _set(folder, {})
    assert _messages(answer) == expected
    assert [p["level"] for p in answer["problems"]] == levels
    assert answer["ok"] is ("error" not in levels)
    shown = describe.show(folder, PERSON)
    assert [p["message"] for p in shown["problems"]] == expected
    ## Refused, nothing is written; warned, the commit writes.
    before = (folder / "flic_config.yaml").read_bytes()
    committed = _set(folder, {}, commit=True)
    assert committed["ok"] is answer["ok"]
    if not answer["ok"]:
        assert committed["wrote"] == [] and (folder / "flic_config.yaml").read_bytes() == before


def _typed_in_editor(folder: Path, typing) -> list[str]:
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        typing(editor)
        return editor.problems()
    finally:
        editor.close()


def _cell(editor, dfm: int, chamber: int, column: int, text: str) -> None:
    editor._dfm_widgets[dfm]._chamber_table.item(chamber - 1, column).setText(text)


def _hedonic(editor):
    editor.type_combo.setCurrentIndex(editor.type_combo.findData("Hedonic"))


def _sex(editor, word):
    editor.sex_buttons[word].setChecked(True)


TYPED = {
    "a level that is not declared": (
        TWO, {"dfms": [{"id": 1, "chambers": {1: "a, q"}}]},
        lambda e: (_cell(e, 0, 1, 1, "a"), _cell(e, 0, 1, 2, "q"))),
    "a chamber short of a level": (
        TWO, {"dfms": [{"id": 1, "chambers": {2: "b"}}]},
        lambda e: _cell(e, 0, 2, 1, "b")),
    "a chamber group split": (
        {"global": {"experiment_type": "ProgressiveRatio", "well_names": {"A": "S", "B": "Y"}},
         "dfms": [{"id": 1, "paired_chambers": [1, 3, 5]}]},
        {"dfms": [{"id": 1, "chambers": {5: "Exp", 6: "Ctrl"}}]},
        lambda e: (_cell(e, 0, 5, 1, "Exp"), _cell(e, 0, 6, 1, "Ctrl"))),
    "the wells Hedonic requires": (
        {}, {"global": {"experiment_type": "Hedonic"}}, _hedonic),
    "one sex beside a Sex factor": (
        {"global": {"experimental_design_factors": {"Sex": ["F", "M"]}}},
        {"about": {"sex": "male"}}, lambda e: _sex(e, "male")),
    "a long title": ({}, {"about": {"title": "y" * 61}},
                     lambda e: e.title_edit.setText("y" * 61)),
}


@pytest.mark.parametrize("name", list(TYPED))
def test_what_the_description_types_is_judged_as_the_editor_judges_it(
        app, tmp_path, said, name):
    config, description, typing = TYPED[name]
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    expected = _typed_in_editor(folder, typing)
    assert expected
    answer = _set(folder, description)
    assert _messages(answer) == expected


@pytest.mark.parametrize("text, editor_says", [
    ("- a\n- b\n", "{config} is not a YAML mapping."),
    ("a: [\n", "Could not read {config}:"),
])
def test_a_config_the_editor_cannot_open_is_refused_in_its_words(
        app, tmp_path, said, text, editor_says):
    folder = _recording(tmp_path / "rec", ids=(1,), config=text)
    ExperimentEditor(initial_path=folder, person=PERSON).close()
    config = folder / "flic_config.yaml"
    assert said[0].startswith(editor_says.format(config=config))
    answer = _set(folder, {})
    assert not answer["ok"]
    assert " ".join(_messages(answer, "error")[0].split()) == " ".join(said[0].split())
    assert config.read_text(encoding="utf-8") == text


def test_a_member_file_naming_nothing_is_refused_in_the_editors_words(app, tmp_path, said):
    folder = tmp_path / "member"
    _write(folder / "flic_member.yaml", {"config": "../nowhere/flic_config.yaml"})
    ExperimentEditor(initial_path=folder, person=PERSON).close()
    answer = _set(folder, {})
    assert " ".join(_messages(answer, "error")[0].split()) == " ".join(said[0].split())


def test_a_member_whose_config_is_in_another_folder_is_refused(app, tmp_path):
    recording = _recording(tmp_path / "runs" / "run1", ids=(1,), config={"dfms": [{"id": 1}]})
    member = tmp_path / "Proj" / "m1"
    _write(member / "flic_member.yaml", {"config": str(recording / "flic_config.yaml")})
    before = (recording / "flic_config.yaml").read_bytes()
    for commit in (False, True):
        answer = _set(member, {"about": {"title": "x"}}, commit=commit)
        assert not answer["ok"]
        (message,) = _messages(answer, "error")
        assert "flic_member.yaml" in message and str(recording) in message
        assert "The Experiment Editor would save into that other folder's config" in message
    assert (recording / "flic_config.yaml").read_bytes() == before
    ## describe show reads it, as the Editor shows it.
    assert describe.show(member, PERSON)["config"] == str(recording / "flic_config.yaml")


# ---------------------------------------------------------------------------
# Start from another recording
# ---------------------------------------------------------------------------

EARLIER = {"about": ABOUT, "global": FULL["global"],
           "dfms": [{"id": 1, "params": {"pi_direction": "right"},
                     "chambers": {1: "Ctrl", 2: "Exp"}},
                    {"id": 2, "chambers": {1: "Exp"}}]}


def test_starting_from_another_recording_writes_what_the_editor_writes(app, tmp_path, said):
    earlier = _recording(tmp_path / "rep1", config=EARLIER)
    by_editor = _recording(tmp_path / "rep2-editor", config={"about": {"title": "Mine"}})
    by_job = _recording(tmp_path / "rep2-job", config={"about": {"title": "Mine"}})
    editor = ExperimentEditor(initial_path=by_editor, person=PERSON)
    try:
        assert editor.start_from(earlier)
        assert editor.write(by_editor / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    (asked,) = [line for line in said if line.startswith("Replace what")]
    dry = _set(by_job, {}, start_from=earlier)
    assert dry["ok"], dry["problems"]
    assert dry["result"]["replaced"] == ["Title: Mine → Hedonic, replicate 1",
                                         "Experimenter: ada → scott"]
    assert all(f"  • {line}\n" in asked for line in dry["result"]["replaced"])
    answer = _set(by_job, {}, start_from=earlier, commit=True)
    assert (by_job / "flic_config.yaml").read_bytes() == \
        (by_editor / "flic_config.yaml").read_bytes()
    ## The description is typed after it.
    answer = _set(by_job, {"about": {"title": "Replicate 2"}},
                  start_from=earlier / "flic_config.yaml", commit=True)
    assert answer["ok"]
    assert yaml.safe_load((by_job / "flic_config.yaml").read_text())["about"]["title"] \
        == "Replicate 2"


@pytest.mark.parametrize("case", ["missing", "own", "not a config", "a type unknown here"])
def test_starting_from_is_refused_or_warned_in_the_editors_words(app, tmp_path, said, case):
    folder = _recording(tmp_path / "rec", ids=(1,), config={"about": {"title": "x"}})
    source = {
        "missing": tmp_path / "nowhere" / "flic_config.yaml",
        "own": folder,
        "not a config": _write(tmp_path / "bad" / "flic_config.yaml", "- 1\n"),
        "a type unknown here": _write(tmp_path / "other" / "flic_config.yaml",
                                      {"global": {"experiment_type": "NoSuchType"},
                                       "about": {"series": "s"}}),
    }[case]
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        said.clear()
        editor.start_from(source)
    finally:
        editor.close()
    answer = _set(folder, {}, start_from=source)
    level = "warning" if case == "a type unknown here" else "error"
    assert _messages(answer, level) == [said[0]]
    assert answer["ok"] is (level == "warning")


# ---------------------------------------------------------------------------
# Sex is female, male or mixed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("stated, written", [
    ("female", ["female"]), ("male", ["male"]), ("mixed", ["mixed"]), (["Male"], ["male"]),
    (["female", "male"], ["mixed"]), (None, None), ([], None),
])
def test_sex_is_one_word(app, tmp_path, said, stated, written):
    folder = _recording(tmp_path / "rec", ids=(1,), config={"about": {"sex": ["female"]}})
    answer = _set(folder, {"about": {"sex": stated}}, commit=True)
    assert answer["ok"] and not _messages(answer, "warning"), answer["problems"]
    saved = yaml.safe_load((folder / "flic_config.yaml").read_text())
    assert saved["about"].get("sex") == written
    _editor_keeps_it(folder / "flic_config.yaml")


@pytest.mark.parametrize("stated", ["hermaphrodite", ["female", "virgin"], {"f": 1}])
def test_a_sex_that_is_not_female_male_or_mixed_is_refused(app, tmp_path, stated):
    folder = _recording(tmp_path / "rec", ids=(1,), config={"about": {"sex": ["female"]}})
    answer = _set(folder, {"about": {"sex": stated}})
    assert not answer["ok"]
    assert [p["where"] for p in answer["problems"]] == ["about.sex"]


# ---------------------------------------------------------------------------
# DFM numbers: 99 is the Environmental Monitor, and a number the Editor
# cannot hold is said, never changed quietly
# ---------------------------------------------------------------------------

def test_dfm_99_is_refused_as_the_environmental_monitor(app, tmp_path, said):
    from pyflic.base.utils import ENVIRONMENTAL_MONITOR_MESSAGE

    folder = _recording(tmp_path / "rec", ids=(1, 2, 99))
    before = sorted(p.name for p in folder.iterdir())
    answer = _set(folder, {"dfms": [{"id": 99, "chambers": {1: "Ctrl", 2: "Exp"}}]},
                  commit=True)
    assert not answer["ok"] and answer["wrote"] == []
    assert [(p["where"], p["level"]) for p in answer["problems"]] == [("dfms[0]", "error")]
    assert answer["problems"][0]["message"].startswith(ENVIRONMENTAL_MONITOR_MESSAGE)
    assert sorted(p.name for p in folder.iterdir()) == before


def test_a_config_describing_dfm_99_is_refused_as_the_editor_warns(app, tmp_path, said):
    from pyflic.base.utils import ENVIRONMENTAL_MONITOR_MESSAGE

    config = {"dfms": [{"id": 1, "chambers": {1: "a"}}, {"id": 99, "chambers": {1: "a"}}]}
    folder = _recording(tmp_path / "rec", ids=(1, 99), config=config)
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        expected = editor.problems()
    finally:
        editor.close()
    assert len(expected) == 1 and expected[0].startswith(ENVIRONMENTAL_MONITOR_MESSAGE)
    ## Not "the data holds no DFM 99": its files are there, and the loader refuses it.
    shown = describe.show(folder, PERSON)
    assert [(p["where"], p["level"], p["message"]) for p in shown["problems"]] == [
        ("dfms[1].id", "error", expected[0])]
    assert shown["problems"][0]["fix"]
    answer = _set(folder, {}, commit=True)
    assert not answer["ok"] and _messages(answer) == expected


@pytest.mark.parametrize("given, kept", [(0, 1), (150, 99)])
def test_a_dfm_the_editor_cannot_number_is_refused_not_renumbered(
        app, tmp_path, said, given, kept):
    config = {"dfms": [{"id": given, "chambers": {1: "a"}}, {"id": 2, "chambers": {1: "a"}}]}
    folder = _recording(tmp_path / "rec", ids=(given, 2), config=config)
    path = folder / "flic_config.yaml"
    before = path.read_bytes()
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        expected = editor.problems()
    finally:
        editor.close()
    said_of_it = [p for p in expected if p.startswith(f"DFM {given} ")]
    assert said_of_it and f"DFM {kept}" in said_of_it[0]
    answer = _set(folder, {"about": {"title": "T"}}, commit=True)
    assert not answer["ok"] and answer["wrote"] == []
    assert _messages(answer) == expected
    assert ("dfms[0].id", "error") in [(p["where"], p["level"]) for p in answer["problems"]]
    assert path.read_bytes() == before


@pytest.mark.parametrize("given, kept", [(0, 1), (150, 99)])
def test_the_editors_tab_names_the_number_its_box_holds(app, tmp_path, said, given, kept):
    """The tab and its box agree on the number Save would write, and Save
    still says that the number read cannot be kept."""
    config = {"dfms": [{"id": given, "chambers": {1: "a"}}, {"id": 2, "chambers": {1: "a"}}]}
    folder = _recording(tmp_path / "rec", ids=(given, 2), config=config)
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        assert [editor.dfm_tabs.tabText(i) for i in range(editor.dfm_tabs.count())] \
            == [f"DFM {w._id_spin.value()}" for w in editor._dfm_widgets] \
            == [f"DFM {kept}", "DFM 2"]
        assert [p for p in editor.problems() if p.startswith(f"DFM {given} cannot be kept")]
    finally:
        editor.close()


@pytest.mark.parametrize("dfm_id", [0, 100, -1])
def test_a_description_naming_a_dfm_outside_1_to_98_is_refused(app, tmp_path, dfm_id):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _set(folder, {"dfms": [{"id": dfm_id, "chambers": {1: "a"}}]})
    assert not answer["ok"]
    assert _messages(answer, "error") == [f"A DFM's id is a number from 1 to 98, not {dfm_id}."]


def test_add_dfm_never_adds_dfm_99(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(98,), config={"dfms": [{"id": 98}]})
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        assert editor._next_dfm() == 1
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# Progressive Ratio: chamber groups left to a Program.txt that gives none
# ---------------------------------------------------------------------------

PR_TYPE = {"experiment_type": "ProgressiveRatio", "well_names": {"A": "s", "B": "w"}}


def test_a_pr_dfm_added_with_no_groups_and_no_program_is_refused(app, tmp_path, said):
    """The loader refuses a Progressive Ratio DFM with neither paired_chambers
    nor chamber_groups when Program.txt gives it no groups."""
    folder = _recording(tmp_path / "rec", ids=(1,), config={"dfms": []})
    path = folder / "flic_config.yaml"
    before = path.read_bytes()
    answer = _set(folder, {"global": PR_TYPE, "dfms": [{"id": 1, "chambers": SIX}]},
                  commit=True)
    assert not answer["ok"] and answer["wrote"] == []
    errors = [p for p in answer["problems"] if p["level"] == "error"]
    assert [p["where"] for p in errors] == ["dfms[0].paired_chambers"]
    assert "Program.txt" in errors[0]["message"] and errors[0]["fix"]
    assert path.read_bytes() == before
    ## Stating the groups is enough.
    answer = _set(folder, {"global": PR_TYPE,
                           "dfms": [{"id": 1, "paired_chambers": [1, 3, 5], "chambers": SIX}]},
                  commit=True)
    assert answer["ok"], answer["problems"]
    from pyflic.base.yaml_lint import lint_flic_config

    assert [i for i in lint_flic_config(path) if i.level == "error"] == []


def test_a_pr_dfm_whose_program_gives_its_groups_is_written(app, tmp_path, said):
    from opto_fixtures import pr_program

    folder = _recording(tmp_path / "rec", ids=(1,), config={"dfms": []})
    (folder / "data" / "Program.txt").write_text(pr_program({1: (1, 4, 5)}), encoding="utf-8")
    answer = _set(folder, {"global": PR_TYPE, "dfms": [{"id": 1, "chambers": SIX}]},
                  commit=True)
    assert answer["ok"], answer["problems"]
    saved = yaml.safe_load((folder / "flic_config.yaml").read_text(encoding="utf-8"))
    assert "paired_chambers" not in saved["dfms"][0]


def test_the_editor_warns_of_pr_groups_left_to_a_program_that_gives_none(app, tmp_path, said):
    config = {"global": PR_TYPE, "dfms": [{"id": 1, "paired_chambers": [1, 3, 5]},
                                          {"id": 2, "chambers": {1: "Ctrl"}}]}
    folder = _recording(tmp_path / "rec", ids=(1, 2), config=config)
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        expected = editor.problems()
    finally:
        editor.close()
    assert len(expected) == 1 and expected[0].startswith("DFM 2:")
    shown = describe.show(folder, PERSON)
    assert [(p["where"], p["level"], p["message"]) for p in shown["problems"]] == [
        ("dfms[1].paired_chambers", "error", expected[0])]


# ---------------------------------------------------------------------------
# What pyFLIC fills in is listed in defaults, never passed off as stated
# ---------------------------------------------------------------------------

SEXED = {"global": {"experimental_design_factors": {"Treatment": ["Ctrl", "Exp"],
                                                    "Sex": ["Male", "Female"]}},
         "dfms": [{"id": 1, "chambers": {1: "Ctrl, Male", 2: "Exp, Female"}}]}


def test_mixed_for_a_sex_factor_is_listed_in_defaults(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,), config=SEXED)
    answer = _set(folder, {"about": {"title": "X"}})
    assert answer["ok"], answer["problems"]
    assert "about.sex" in answer["result"]["changed"]
    assert {"where": "about.sex", "value": ["mixed"],
            "from": "pyFLIC's, since the design has a Sex factor and the recording names no "
                    "sex: a recording that holds more than one sex is mixed"} \
        in answer["result"]["defaults"]
    assert "about.sex" in [d["where"] for d in describe.show(folder, PERSON)["defaults"]]
    ## Stated, or in the file, it is not pyFLIC's.
    stated = _set(folder, {"about": {"title": "X", "sex": "mixed"}})
    assert "about.sex" not in [d["where"] for d in stated["result"]["defaults"]]
    _write(folder / "flic_config.yaml", {**SEXED, "about": {"sex": ["mixed"]}})
    filed = _set(folder, {"about": {"title": "X"}})
    assert "about.sex" not in [d["where"] for d in filed["result"]["defaults"]]


def test_the_editors_paired_chambers_for_a_new_pr_dfm_are_listed_in_defaults(
        app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1, 2))
    answer = _set(folder, {"global": PR_TYPE,
                           "dfms": [{"id": 1, "paired_chambers": [2, 3, 6], "chambers": SIX}]})
    assert answer["ok"], answer["problems"]
    written = {d["id"]: d for d in answer["result"]["description"]["dfms"]}
    assert written[2]["paired_chambers"] == [1, 3, 5]
    defaults = [d for d in answer["result"]["defaults"] if d["where"].startswith("dfms")]
    assert defaults == [{
        "where": "dfms[1].paired_chambers", "value": [1, 3, 5],
        "from": "the Experiment Editor's default for a DFM the recording did not describe, "
                "since neither the recording nor the description says which chamber of "
                "each group is paired"}]
    ## Once the file says so, it is the file's.
    _set(folder, {"global": PR_TYPE,
                  "dfms": [{"id": 1, "paired_chambers": [2, 3, 6], "chambers": SIX}]},
         commit=True)
    again = _set(folder, {"about": {"title": "X"}})
    assert not [d for d in again["result"]["defaults"] if d["where"].startswith("dfms")]



# ---------------------------------------------------------------------------
# A factor's levels written as text are the levels the factor table shows
# ---------------------------------------------------------------------------

def test_levels_stated_as_text_are_not_said_to_be_written_otherwise(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _set(folder, {"global": {"experimental_design_factors": {"G": "Ctrl, Exp"}}})
    assert answer["ok"] and answer["problems"] == [], answer["problems"]
    assert answer["result"]["description"]["global"]["experimental_design_factors"] == {
        "G": ["Ctrl", "Exp"]}


def test_a_member_stating_its_projects_levels_as_text_is_not_refused(app, tmp_path, said):
    root = tmp_path / "Proj"
    design = {"experiment_type": "Hedonic", "well_names": {"A": "S5", "B": "S5Y5"},
              "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": design}})
    folder = _recording(root / "rep1")
    answer = _set(folder, {"global": {"experimental_design_factors": {
        "Genotype": "Ctrl, Exp"}}})
    assert answer["ok"], answer["problems"]


# ---------------------------------------------------------------------------
# What describe show gives, describe set takes back as it is
# ---------------------------------------------------------------------------

def _corpus():
    from test_description_editor import CONFIGS

    return CONFIGS


@pytest.mark.parametrize("name", list(_corpus()))
def test_shows_description_is_taken_back_as_an_empty_one_is(app, tmp_path, said, name):
    """Fed back to describe set, the description show gives changes nothing
    and is refused for nothing: the answer is the one an empty description
    gets.  (Before 2026-12-05 a single-well DFM's side, a sex such as
    [female, virgin] and a factor's kind such as strain were refused.)"""
    folder = tmp_path / "rec"
    _write(folder / "flic_config.yaml", _corpus()[name])
    shown = json.loads(json.dumps(describe.show(folder, PERSON)["description"]))
    plain = _set(folder, {})
    again = _set(folder, shown, json_text=True)
    if not plain["ok"]:
        assert not again["ok"]
        return
    assert again["ok"], again["problems"]
    ## Show's description states every chamber as it is written; {} states
    ## none, and is told of each one the write changes.
    assert _messages(again) == [m for m in _messages(plain)
                                if "does not state this chamber" not in m]
    assert again["result"]["diff"] == plain["result"]["diff"]


@pytest.mark.parametrize("side", ["left", "right", "up"])
def test_a_side_stated_for_a_single_well_dfm_is_not_written_with_a_warning(
        app, tmp_path, side):
    """A side means nothing for one well: as project init and create do,
    describe set leaves it out and says so, rather than refusing the rest."""
    config = {"global": {"chamber_layout": "single_well",
                         "experimental_design_factors": {"G": ["a"]}},
              "dfms": [{"id": 1, "params": {"pi_direction": "right"}, "chambers": {1: "a"}}]}
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    plain = _set(folder, {})
    answer = _set(folder, {"about": {"title": "T"},
                           "dfms": [{"id": 1, "params": {"pi_direction": side}}]})
    assert answer["ok"], answer["problems"]
    said = [p for p in answer["problems"] if p["where"] == "dfms[0].params.pi_direction"]
    if side == "right":                     # as the file has it: nothing to say
        assert said == []
    else:
        (warning,) = said
        assert warning["level"] == "warning" and "two wells" in warning["message"]
        assert "not written" in warning["message"]
    assert "about.title" in answer["result"]["changed"]
    assert not [c for c in answer["result"]["changed"] if c.startswith("dfms")]
    assert _set(folder, {"about": {"title": "T"}})["result"]["diff"] \
        == answer["result"]["diff"] != plain["result"]["diff"]


@pytest.mark.parametrize("description, where", [
    ({"about": {"sex": ["female", "virgin"]}}, "about.sex"),
    ({"about": {"factors": {"G": {"kind": "breed"}}}}, "about.factors.G.kind"),
])
def test_a_value_the_editor_cannot_take_is_still_refused_when_it_changes(
        app, tmp_path, description, where):
    config = {"about": {"sex": ["female", "unmated"], "factors": {"G": {"kind": "strain"}}},
              "global": {"chamber_layout": "single_well",
                         "experimental_design_factors": {"G": ["a"]}},
              "dfms": [{"id": 1, "params": {"pi_direction": "right"}, "chambers": {1: "a"}}]}
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    answer = _set(folder, description)
    assert not answer["ok"]
    assert [p["where"] for p in answer["problems"] if p["level"] == "error"] == [where]


def test_a_dfm_kept_by_start_from_loses_its_side_on_one_well(app, tmp_path, said):
    """Started from a single-well recording with the same factors, a DFM the
    other does not map keeps its chambers, and has no side: single-well
    chambers have none.  describe show's description of the result is taken
    back by describe set."""
    from test_description_editor import _same

    mine = {"global": {"experimental_design_factors": {"G": ["Ctrl", "Exp"], "S": ["M", "F"]},
                       "well_names": {"A": "x", "B": "y"}},
            "dfms": [{"id": 1, "params": {"pi_direction": "right"},
                      "chambers": {1: "Ctrl, M", 2: "Exp, F"}},
                     {"id": 2, "chambers": {1: "Exp, M", 2: "Ctrl, F", 3: "Exp, F"}}]}
    theirs = {"global": {"chamber_layout": "single_well",
                         "experimental_design_factors": {"S": ["M", "F"], "G": ["Ctrl", "Exp"]}},
              "dfms": [{"id": 1, "chambers": {1: "M, Exp", 9: "F, Ctrl"}}]}
    other = _write(tmp_path / "there" / "flic_config.yaml", theirs)
    folder = _recording(tmp_path / "here", ids=(1, 2), config=mine)
    editor = ExperimentEditor(initial_path=folder, person=PERSON)
    try:
        assert editor.start_from(other)
        form = describe.Form(person=PERSON).open(folder)
        form.start_from(other)
        _same(editor, form)
        for config in (editor.collect(), form.collect()):
            [dfm2] = [d for d in config["dfms"] if d["id"] == 2]
            assert "params" not in dfm2
            assert dfm2["chambers"] == {1: "M, Exp", 2: "F, Ctrl", 3: "F, Exp"}
    finally:
        editor.close()
    answer = _set(folder, {}, start_from=other, commit=True)
    assert answer["ok"], answer["problems"]
    shown = json.loads(json.dumps(describe.show(folder, PERSON)["description"]))
    again = _set(folder, shown, json_text=True)
    assert again["ok"] and again["result"]["diff"] == "", again["problems"]


# ---------------------------------------------------------------------------
# What the description stated is checked where it is written
# ---------------------------------------------------------------------------

def test_a_dfm_added_below_one_typed_before_it_is_checked_in_its_own_place(
        app, tmp_path, said):
    config = {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}, {"id": 5, "chambers": {1: "Ctrl"}}]}
    folder = _recording(tmp_path / "rec", ids=(1, 3, 5), config=config)
    answer = _set(folder, {"dfms": [{"id": 5, "chambers": {1: "Exp", 2: "Exp", 3: "Ctrl"}},
                                    {"id": 3, "chambers": {1: "Ctrl"}}]})
    assert answer["ok"] and answer["problems"] == [], answer["problems"]
    written = answer["result"]["description"]["dfms"]
    assert [d["id"] for d in written] == [1, 3, 5]
    assert written[2]["chambers"] == {1: "Exp", 2: "Exp", 3: "Ctrl"}
    ## A problem with DFM 5 names the place DFM 5 is written in.
    answer = _set(folder, {"dfms": [{"id": 5, "chambers": {9: "Exp"}},
                                    {"id": 3, "chambers": {1: "Ctrl"}}]})
    assert [p["where"] for p in answer["problems"]] == ["dfms[2].chambers.9"]


@pytest.mark.parametrize("factor, levels, meaning", [
    ("Dose", ["0", "0.5"], "0.5"),
    ("Dose.mM", ["0", "1"], "1"),
])
def test_a_level_or_factor_with_a_dot_is_checked_where_it_is_written(
        app, tmp_path, factor, levels, meaning):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _set(folder, {
        "about": {"factors": {factor: {"kind": "treatment",
                                       "levels": {meaning: "half a millimolar"}}}},
        "global": {"experimental_design_factors": {factor: levels}}})
    assert answer["ok"] and answer["problems"] == [], answer["problems"]
    about = answer["result"]["description"]["about"]["factors"][factor]
    assert about == {"kind": "treatment", "levels": {meaning: "half a millimolar"}}


# ---------------------------------------------------------------------------
# A chamber the description does not state, but the write changes, is said
# ---------------------------------------------------------------------------

SMALL = {"global": {"well_names": {"A": "S5", "B": "S5Y5"},
                    "experimental_design_factors": {"TreatmentNew": ["Ctrl", "Exp"],
                                                    "Sex": ["Male", "Female"]}},
         "dfms": [{"id": i, "params": {"pi_direction": "left"},
                   "chambers": {1: "Ctrl, Male", 2: "Ctrl, Male", 3: "Exp, Male"}}
                  for i in (1, 2)]}


def _unsaid(answer: dict) -> list[str]:
    return [p["where"] for p in answer["problems"]
            if p["level"] == "warning" and "does not state" in p["message"]]


def test_chambers_a_factor_change_rewrites_are_said(app, tmp_path, said):
    """The description drops the Sex factor and states no chamber: every
    chamber loses its Sex level, and each is said."""
    folder = _recording(tmp_path / "rec", ids=(1, 2), config=SMALL)
    answer = _set(folder, {"global": {"experimental_design_factors": {
        "TreatmentNew": ["Ctrl", "Exp"]}}}, commit=True)
    assert answer["ok"], answer["problems"]
    assert _unsaid(answer) == [f"dfms[{d}].chambers.{c}" for d in (0, 1) for c in (1, 2, 3)]
    (first,) = [p for p in answer["problems"] if p["where"] == "dfms[0].chambers.1"]
    assert first["message"] == (
        "DFM 1 chamber 1: 'Ctrl, Male' is written 'Ctrl', though the description does not "
        "state this chamber: the design's factors changed.")
    assert first["fix"] == "State DFM 1's chambers in the description, as they should be written."
    saved = yaml.safe_load((folder / "flic_config.yaml").read_text(encoding="utf-8"))
    assert saved["dfms"][0]["chambers"] == {1: "Ctrl", 2: "Ctrl", 3: "Exp"}


def test_chambers_the_table_cleans_are_said(app, tmp_path, said):
    config = {"dfms": [{"id": 1, "chambers": {1: "0.5 mM", 2: "Ctrl-1", 3: "Exp (high)",
                                              4: "Ctrl"}}]}
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    answer = _set(folder, {"about": {"title": "T"}})
    assert answer["ok"]
    assert _unsaid(answer) == ["dfms[0].chambers.1", "dfms[0].chambers.2", "dfms[0].chambers.3"]
    (first,) = [p for p in answer["problems"] if p["where"] == "dfms[0].chambers.1"]
    assert first["message"] == (
        "DFM 1 chamber 1: '0.5 mM' is written '05_mM', though the description does not "
        "state this chamber: the chamber table writes a treatment that is not a declared "
        "level in letters, digits and _ only.")


def test_dropping_a_factor_keeps_each_chamber_its_other_levels_by_name(app, tmp_path, said):
    config = {"global": {"experimental_design_factors": {"G": ["a", "b"], "D": ["x", "y"]}},
              "dfms": [{"id": 1, "chambers": {1: "a, x", 2: "b, y"}}]}
    folder = _recording(tmp_path / "rec", ids=(1,), config=config)
    answer = _set(folder, {"global": {"experimental_design_factors": {"D": ["x", "y"]}}})
    assert answer["ok"], answer["problems"]
    assert answer["result"]["description"]["dfms"][0]["chambers"] == {1: "x", 2: "y"}
    assert _unsaid(answer) == ["dfms[0].chambers.1", "dfms[0].chambers.2"]
    ## The same factors in another order: each level under its factor, and
    ## nothing said, since no chamber's levels change.
    answer = _set(folder, {"global": {"experimental_design_factors": {
        "D": ["x", "y"], "G": ["a", "b"]}}})
    assert answer["ok"] and answer["problems"] == [], answer["problems"]
    assert answer["result"]["description"]["dfms"][0]["chambers"] == {1: "x, a", 2: "y, b"}


def test_chambers_the_description_or_start_from_states_are_not_said(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1, 2), config=SMALL)
    answer = _set(folder, {"global": {"experimental_design_factors": {
        "TreatmentNew": ["Ctrl", "Exp"]}},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}, {"id": 2, "chambers": {1: "Exp"}}]})
    assert answer["ok"] and _unsaid(answer) == [], answer["problems"]
    earlier = _recording(tmp_path / "earlier", ids=(1, 2), config={
        "global": {"experimental_design_factors": {"TreatmentNew": ["Ctrl", "Exp"]}},
        "dfms": [{"id": 1, "chambers": {1: "Exp"}}, {"id": 2, "chambers": {2: "Ctrl"}}]})
    answer = _set(folder, {}, start_from=earlier)
    assert answer["ok"] and _unsaid(answer) == [], answer["problems"]


# ---------------------------------------------------------------------------
# --if-unchanged binds a commit to its dry run
# ---------------------------------------------------------------------------

def _commit_with(folder: Path, description, basis: str, **kwargs) -> dict:
    return _set(folder, description, commit=True, if_unchanged=basis, **kwargs)


def _stale(answer: dict) -> bool:
    return not answer["ok"] and answer["wrote"] == [] and any(
        "changed since the dry run" in m for m in _messages(answer, "error"))


def test_a_lab_type_changed_in_the_library_after_the_dry_run_writes_nothing(
        app, tmp_path, monkeypatch):
    from pyflic.base.experiment_types import library
    from pyflic.base.experiment_types.definition import parse_definition

    monkeypatch.setenv(library.ENV_LIBRARY, str(tmp_path / "library"))

    def save(layout: str) -> None:
        definition, problems = parse_definition(
            {"name": "GenoPanel", "chamber_layout": layout, "factors": ["Genotype"]})
        assert problems == []
        library.save_to_library(definition)

    save("two_well")
    folder = _recording(tmp_path / "rec", ids=(1,))
    description = {"global": {"experiment_type": "GenoPanel",
                              "well_names": {"A": "Sucrose", "B": "Yeast"},
                              "experimental_design_factors": {"Genotype": ["a", "b"]}},
                   "dfms": [{"id": 1, "chambers": {1: "a", 2: "b"}}]}
    dry = _set(folder, description)
    assert dry["ok"], dry["problems"]
    save("single_well")
    assert _stale(_commit_with(folder, description, dry["basis"]))
    assert not (folder / "flic_config.yaml").exists()
    assert not (folder / "experiment_type.yaml").exists()


def test_the_start_from_recordings_project_changed_after_the_dry_run_writes_nothing(
        app, tmp_path):
    root = tmp_path / "Proj"
    design = {"experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]},
              "well_names": {"A": "S5", "B": "S5Y5"}}
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": design}})
    earlier = _recording(root / "rep1", ids=(1,),
                         config={"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    folder = _recording(tmp_path / "rec", ids=(1,))
    dry = _set(folder, {}, start_from=earlier)
    assert dry["ok"], dry["problems"]
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": {
        **design, "experimental_design_factors": {"Genotype": ["Ctrl", "Mut"]}}}})
    assert _stale(_commit_with(folder, {}, dry["basis"], start_from=earlier))
    assert not (folder / "flic_config.yaml").exists()


def test_another_description_or_person_than_the_dry_runs_writes_nothing(app, tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,))
    dry = _set(folder, {"about": {"title": "Shown"}})
    assert _stale(_commit_with(folder, {"about": {"title": "Not shown"}}, dry["basis"]))
    assert _stale(describe.set_description(
        folder, yaml.safe_dump({"about": {"title": "Shown"}}), person="someone-else",
        commit=True, if_unchanged=dry["basis"]))
    assert not (folder / "flic_config.yaml").exists()
    ## The same description, as JSON this time, is the dry run's.
    answer = _commit_with(folder, {"about": {"title": "Shown"}}, dry["basis"], json_text=True)
    assert answer["ok"] and answer["wrote"] == [str(folder / "flic_config.yaml")]


def test_the_basis_binds_what_is_stated_even_where_it_would_write_the_same(app, tmp_path):
    folder = _recording(tmp_path / "rec", ids=(1,), config={
        "about": {"title": "Kept", "experimenter": "ann"}, "dfms": [{"id": 1}]})
    dry = _set(folder, {})
    assert dry["ok"], dry["problems"]
    files, stated = dry["basis"].split("+")
    assert files.startswith("v1:") and len(stated) == 32
    before = (folder / "flic_config.yaml").read_bytes()
    ## Each writes what the dry run would, but is not what it was given.
    again = _set(folder, {"about": {"title": "Kept"}})
    assert again["result"]["diff"] == dry["result"]["diff"]
    assert again["basis"] != dry["basis"]
    assert _stale(_commit_with(folder, {"about": {"title": "Kept"}}, dry["basis"]))
    assert _stale(describe.set_description(folder, "", person="someone-else", commit=True,
                                           if_unchanged=dry["basis"]))
    assert (folder / "flic_config.yaml").read_bytes() == before
    answer = describe.set_description(folder, "", person=PERSON, commit=True,
                                      if_unchanged=dry["basis"])
    assert answer["ok"], answer["problems"]


# ---------------------------------------------------------------------------
# A config that is a link is written through, as the Editor writes it
# ---------------------------------------------------------------------------

symlinks = pytest.mark.skipif(os.name == "nt", reason="a link needs privileges on Windows")


@symlinks
def test_a_linked_config_in_the_recording_is_written_through_its_link(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,))
    kept = _write(folder / "configs" / "v1.yaml", {"dfms": [{"id": 1}]})
    link = folder / "flic_config.yaml"
    link.symlink_to(os.path.relpath(kept, folder))
    dry = _set(folder, {"about": {"title": "T"}})
    assert dry["ok"], dry["problems"]
    assert dry["would_write"] == [str(kept.resolve())]          # where it really is
    answer = _set(folder, {"about": {"title": "T"}}, commit=True,
                  if_unchanged=dry["basis"])
    assert answer["ok"], answer["problems"]
    assert answer["wrote"] == [str(kept.resolve())]
    assert link.is_symlink() and link.resolve() == kept.resolve()
    assert yaml.safe_load(kept.read_text(encoding="utf-8"))["about"]["title"] == "T"
    assert sorted(p.name for p in kept.parent.iterdir()) == ["v1.yaml"]
    assert sorted(p.name for p in folder.iterdir()) == ["configs", "data", "flic_config.yaml"]
    ## The Editor writes through it too.
    _editor_keeps_it(link)
    assert link.is_symlink()


@symlinks
def test_a_config_linked_from_outside_the_recording_is_refused(tmp_path):
    shared = _write(tmp_path / "shared" / "flic_config.yaml", {"dfms": [{"id": 1}]})
    before = shared.read_bytes()
    folder = _recording(tmp_path / "rec", ids=(1,))
    link = folder / "flic_config.yaml"
    link.symlink_to(os.path.relpath(shared, folder))
    for commit in (False, True):
        answer = _set(folder, {"about": {"title": "T"}}, commit=commit)
        assert not answer["ok"] and answer["wrote"] == []
        (error,) = [p for p in answer["problems"] if p["level"] == "error"]
        assert error["where"] == "flic_config.yaml"
        assert "shortcut (symlink)" in error["message"]
        assert str(shared.resolve()) in error["message"] and error["fix"]
    assert link.is_symlink() and shared.read_bytes() == before


@symlinks
def test_write_atomically_writes_through_a_link_and_keeps_its_mode(tmp_path):
    target = tmp_path / "shared" / "a.yaml"
    target.parent.mkdir()
    target.write_text("old\n", encoding="utf-8")
    os.chmod(target, 0o640)
    link = tmp_path / "a.yaml"
    link.symlink_to(target)
    describe.write_atomically(link, "new\n")
    assert link.is_symlink() and target.read_text(encoding="utf-8") == "new\n"
    assert os.stat(target).st_mode & 0o777 == 0o640
    assert sorted(p.name for p in target.parent.iterdir()) == ["a.yaml"]


# ---------------------------------------------------------------------------
# The genotype (the Lab Hub's docs/GENOTYPE_PLAN.md): one lab genotype, a name,
# or mixed, which a Genotype factor of two or more levels makes it
# ---------------------------------------------------------------------------

GENOTYPED = {"global": {"experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}},
             "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}


def test_a_genotype_is_asked_for_when_none_is_said(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,))
    questions = {q["where"]: q["question"] for q in describe.show(folder, PERSON)["missing"]}
    assert "lab's list of genotypes" in questions["about.genotype"]
    answer = _set(folder, {"about": {"genotype": "GEN-0012"}}, commit=True)
    assert answer["ok"], answer["problems"]
    written = yaml.safe_load((folder / "flic_config.yaml").read_text(encoding="utf-8"))
    assert written["about"]["genotype"] == "GEN-0012"
    assert "about.genotype" not in [q["where"] for q in describe.show(folder, PERSON)["missing"]]
    _editor_keeps_it(folder / "flic_config.yaml")


def test_a_genotype_that_is_not_one_value_is_refused(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,))
    answer = _set(folder, {"about": {"genotype": ["GEN-0001", "GEN-0002"]}})
    assert not answer["ok"]
    assert "about.genotype" in [p["where"] for p in answer["problems"]]


def test_mixed_for_a_genotype_factor_is_listed_in_defaults(app, tmp_path, said):
    folder = _recording(tmp_path / "rec", ids=(1,), config=GENOTYPED)
    answer = _set(folder, {"about": {"title": "X"}}, commit=True)
    assert answer["ok"], answer["problems"]
    assert {"where": "about.genotype", "value": "mixed",
            "from": "pyFLIC's, since the design has a Genotype factor and the recording "
                    "names no genotype: a recording that holds more than one genotype is "
                    "mixed"} in answer["result"]["defaults"]
    _editor_keeps_it(folder / "flic_config.yaml")
    ## Stated, it is not pyFLIC's; one genotype beside the factor is a warning.
    stated = _set(folder, {"about": {"genotype": "GEN-0012"}})
    assert "about.genotype" not in [d["where"] for d in stated["result"]["defaults"]]
    assert any("about.genotype is GEN-0012" in m for m in _messages(stated, "warning"))
