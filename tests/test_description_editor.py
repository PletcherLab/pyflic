"""The description without a window is the Experiment Editor's form.

:mod:`pyflic.base.description` writes afresh what the Experiment Editor's
widgets do (a chamber cell cleaned as it is set, a parameter held by its
box, a side given to a two-well DFM that states none).  These tests pin the
two together: each config is opened in the Editor and in the form, and both
must save the same config and show the same problems; each Start from
another recording must ask the same question and fill in the same.

Headless: the Editor is driven directly, every question answered Yes.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base import description  # noqa: E402
from pyflic.base.describe import as_written  # noqa: E402
from pyflic.base.experiment_editor import ExperimentEditor  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def said(monkeypatch) -> list[str]:
    """What the Editor says or asks, every question answered Yes."""
    out: list[str] = []

    def record(*args, **_kwargs):
        out.append(" ".join(str(a) for a in args if isinstance(a, str)))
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


def _dump(config: dict) -> str:
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


# ---------------------------------------------------------------------------
# The corpus: configs as people and programs have written them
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
        "Gone": {"kind": "other", "levels": {"a": "never declared"}},
    },
    "x_lab": {"a": 1},
}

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
              "note": "lid cracked", "chambers": {1: "Ctrl", 2: "Exp"}}],
    "scripts": [{"name": "mine", "steps": [{"action": "load"}]}],
}

SIX = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Exp", 6: "Exp"}

CONFIGS: dict[str, object] = {
    "full": {**FULL, "about": ABOUT},
    "no factors, odd params": {"dfms": [{
        "id": 1, "optogenetics": "yes",
        "params": {"Feeding Threshold": 20.6, "foo": 3, "pi_direction": "Right",
                   "samples_per_second": 0, "correct_for_dual_feeding": "no"},
        "chambers": {1: "Ctrl food", 2: "a-b", "3": "x,y", 4: " padded "}, "note": "n"}]},
    "one factor": {"global": {"experimental_design_factors": {"G": ["a", "b", "c-d"]}},
                   "dfms": [{"id": 2, "chambers": {1: "a", 2: "zz top", 3: "a, b",
                                                   4: "c-d", 5: None}}]},
    "two factors": {"global": {"experimental_design_factors": {"G": ["a", "b"], "D": "x, y"}},
                    "dfms": {3: {"chambers": {1: "a, x", 2: "a", 3: ["b", "y"],
                                              4: "b, q", 5: ", y"}}}},
    "single well": {"global": {"chamber_layout": "single_well", "params": {"chamber_size": 1}},
                    "dfms": [{"id": 1, "params": {"pi_direction": "right"},
                              "chambers": {7: "T", 12: "U"}},
                             {"id": 2, "chambers": {1: "T"}}]},
    "legacy type and size": {"global": {"experiment_type": "single_well",
                                        "params": {"chamber_size": 1, "feeding_minimum": 9}},
                             "DFMs": [{"ID": 5, "Chambers": [{"index": 1, "treatment": "A"},
                                                             {"index": 2, "levels": "B"}]}]},
    "chamber_size only": {"global": {"params": {"chamber_size": 1}},
                          "dfms": [{"id": 1, "chambers": {9: "x"}}]},
    "empty params": {"global": {"params": {}, "parameters": {}, "chamber_layout": "two-well"},
                     "dfms": [{"id": 1, "params": {}, "chambers": {}}]},
    "global side": {"global": {"params": {"pi_direction": "right", "pi_multiplier": 1}},
                    "dfms": [{"id": 1}, {"id": 2, "params": {"pi_multiplier": -1}},
                             {"id": 3, "params": {"pi_direction": "left"}}]},
    "progressive ratio": {"global": {"experiment_type": "ProgressiveRatio",
                                     "well_names": {"A": "Sucrose", "B": "Yeast"}},
                          "dfms": {1: {"paired_chambers": [1, 4, 5], "chambers": SIX},
                                   2: {"chamber_groups": "single", "chambers": SIX},
                                   3: {"chambers": {1: "Ctrl", 2: "Exp"}},
                                   4: {"paired_chambers": [2, 3], "chambers": SIX}}},
    "type needs wells": {"global": {"experiment_type": "Hedonic"},
                         "dfms": [{"id": 1, "chambers": {1: "x"}}]},
    "unknown type": {"global": {"experiment_type": "NoSuchType", "chamber_layout": "two_well"},
                     "dfms": []},
    "two DFMs one id": {"dfms": [{"id": 1, "chambers": {1: "a"}},
                                 {"id": 1, "chambers": {2: "b"}}]},
    "ids out of range": {"dfms": [{"id": 0}, {"id": 150}]},
    "opto values": {"optogenetics": "auto",
                    "dfms": [{"id": 1, "optogenetics": "auto"},
                             {"id": 2, "optogenetics": "sometimes"},
                             {"id": 3, "optogenetics": False},
                             {"id": 4, "optogenetics": "on"}]},
    "sex factor, no sex": {"global": {"experimental_design_factors": {"Sex": ["F", "M"]}},
                           "about": {"title": "x"}, "dfms": []},
    "sex factor, female": {"global": {"experimental_design_factors": {"Sex": ["F", "M"]}},
                           "about": {"sex": "female"}, "dfms": []},
    "sex kind": {"global": {"experimental_design_factors": {"Who": ["F", "M"]}},
                 "about": {"sex": ["male"], "factors": {"Who": {"kind": "sex"}}}, "dfms": []},
    "sex words": {"about": {"sex": ["Female", "male", "virgin"]}},
    "sex mixed spelt": {"about": {"sex": "MIXED"}},
    "about not a mapping": {"about": "a recording", "dfms": [{"id": 1}]},
    "about empty": {"about": {}, "global": {"constants": {"x": 1}}},
    "long title": {"about": {"title": "x" * 80, "sex": ["hermaphrodite"],
                             "protocol": "FLIC v2", "organism": "",
                             "factors": {"G": {"kind": "strain", "levels": {"a": 7}}}},
                   "global": {"experimental_design_factors": {"G": ["a", 2, True]}}},
    "factor levels as text": {"global": {"experimental_design_factors": {
        "G": "a,  b ,,c", " Padded ": ["x"], "": ["y"], "N": None}}},
    "meanings": {"about": {"factors": {"G": {"levels": {"a": {"definition": "the a"},
                                                        "b": "the b", "z": "not declared"}}}},
                 "global": {"experimental_design_factors": {"G": ["a", "b"]}}},
    "empty file": "",
    "only comments": "# nothing yet\n",
    "keys around": {"scripts": [1], "global": {"well_names": {"A": "S"}},
                    "zeta": 1, "dfms": [{"id": 2}], "alpha": {"b": 2}},
    "no dfms key": {"global": {"experiment_type": "Hedonic",
                               "well_names": {"A": "a", "B": "b"}}},
    "well names, single well": {"global": {"chamber_layout": "single_well",
                                           "well_names": {"A": "a", "B": "b"}}},
    "multiline": {"about": {"title": "two\nlines", "notes": "one\n\ntwo\n",
                            "purpose": "  spaced  "}},
    "booleans": {"about": {"title": True, "organism": False, "series": 12}},
    "global a list": "global: [a, b]\ndfms: [{id: 1}]\n",
    "dfms text": "dfms: hello\n",
    "dfms with junk": "dfms: [1, x, {id: z}, {id: 2, chambers: 5}]\n",
    "a DFM's params a list": "dfms: [{id: 1, params: [1]}]\n",
    "factors a list": "global: {experimental_design_factors: [a, b]}\nabout: {factors: [1]}\n",
    "levels a mapping": "global: {experimental_design_factors: {G: {a: 1}}}\n",
    "well names a list": "global: {well_names: [a]}\n",
    "type a number": "global: {experiment_type: 5}\n",
    "global params a list": "global: {params: [1]}\n",
    "optogenetics a list": "dfms: [{id: 1, optogenetics: [1]}]\n",
    "sex a mapping": "about: {sex: {a: 1}}\n",
    "protocol a list": "about: {protocol: [1]}\n",
    "id true": "dfms: [{id: true}]\n",
}

#: Configs the Editor stops on as it opens them, which the form refuses.
UNOPENABLE = {
    "chambers a list of numbers": "dfms: [{id: 1, chambers: [1, 2]}]\n",
    "a chamber not numbered": "dfms: [{id: 1, chambers: {a: x}}]\n",
    "a parameter not a number": "dfms: [{id: 1, params: {feeding_threshold: abc}}]\n",
    "paired_chambers text": "global: {experiment_type: ProgressiveRatio}\n"
                            "dfms: [{id: 1, paired_chambers: x}]\n",
}


def _place(tmp_path: Path, payload) -> Path:
    return _write(tmp_path / "rec" / "flic_config.yaml", payload)


def _both(path: Path, person: str | None = "ada"):
    editor = ExperimentEditor(initial_path=path, person=person)
    form = description.Form(person=person).open(path)
    return editor, form


def _same(editor: ExperimentEditor, form: description.Form) -> None:
    assert _dump(form.collect()) == _dump(editor.collect())
    assert form.problems() == editor.problems()
    assert [m.id for m in form.dfms] == [w._id_spin.value() for w in editor._dfm_widgets]
    for chamber_map, widget in zip(form.dfms, editor._dfm_widgets):
        assert chamber_map.pi_direction() == widget.pi_direction()
        assert chamber_map.side_stated() == widget.side_stated()


@pytest.mark.parametrize("name", list(CONFIGS))
def test_each_config_opens_as_the_editor_opens_it(app, tmp_path, said, name):
    path = _place(tmp_path, CONFIGS[name])
    editor, form = _both(path)
    try:
        _same(editor, form)
    finally:
        editor.close()


@pytest.mark.parametrize("name", list(CONFIGS))
def test_opened_for_nobody_too(app, tmp_path, said, name):
    path = _place(tmp_path, CONFIGS[name])
    editor, form = _both(path, person=None)
    try:
        _same(editor, form)
    finally:
        editor.close()


@pytest.mark.parametrize("name", ["full", "progressive ratio", "two factors", "meanings"])
def test_what_the_editor_saves_opens_the_same_again(app, tmp_path, said, name):
    path = _place(tmp_path, CONFIGS[name])
    editor = ExperimentEditor(initial_path=path, person="ada")
    try:
        assert editor.write(path, confirm=False)
    finally:
        editor.close()
    editor, form = _both(path)
    try:
        _same(editor, form)
        ## As the editor writes it: UTF-8, with this system's line ends.
        assert as_written(description.config_text(form.collect())) == path.read_bytes()
    finally:
        editor.close()


def test_a_new_recording_gets_a_tab_per_dfm_in_its_data(app, tmp_path, said):
    folder = tmp_path / "new"
    for dfm_id in (3, 1):
        _dfm_csv(folder / "data", dfm_id)
    editor, form = _both(folder)
    try:
        _same(editor, form)
        assert [m.id for m in form.dfms] == [1, 3]
    finally:
        editor.close()


def test_a_new_recording_with_its_files_loose(app, tmp_path, said):
    folder = tmp_path / "loose"
    _dfm_csv(folder, 2)
    editor, form = _both(folder)
    try:
        _same(editor, form)
    finally:
        editor.close()


def test_a_flic_config_yml_is_opened_as_the_editor_opens_it(app, tmp_path, said):
    folder = tmp_path / "yml"
    _write(folder / "flic_config.yml", {"dfms": [{"id": 1, "chambers": {1: "a"}}]})
    editor, form = _both(folder)
    try:
        _same(editor, form)
        assert form.path == folder / "flic_config.yml"
    finally:
        editor.close()


@pytest.mark.parametrize("name", list(UNOPENABLE))
def test_a_config_the_editor_stops_on_is_refused_with_a_sentence(app, tmp_path, said, name):
    path = _place(tmp_path, UNOPENABLE[name])
    with pytest.raises((TypeError, ValueError, KeyError)):
        ExperimentEditor(initial_path=path, person="ada")
    with pytest.raises(description.DescriptionError) as err:
        description.Form(person="ada").open(path)
    assert str(err.value).endswith(".") and "Experiment Editor cannot open" in str(err.value)


# ---------------------------------------------------------------------------
# Inside a Project
# ---------------------------------------------------------------------------

DESIGN = {"experiment_type": "Hedonic", "params": {"feeding_threshold": 20,
                                                   "pi_direction": "right"},
          "well_names": {"A": "S5", "B": "S5Y5"},
          "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}


def _member(tmp_path: Path, config) -> Path:
    root = tmp_path / "Proj"
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": DESIGN}})
    _dfm_csv(root / "rep1" / "data", 1)
    return _write(root / "rep1" / "flic_config.yaml", config)


@pytest.mark.parametrize("config", [
    {"dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Mut"}}]},
    {"global": {"experiment_type": "Hedonic", "well_names": {"A": "S5", "B": "Yeast"}},
     "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]},
    {"about": {"sex": "male", "factors": {"Genotype": {"kind": "sex"}}},
     "global": {"constants": {"a": 1}}, "dfms": [{"id": 1}, {"id": 2}]},
], ids=["plain", "conflicting", "sex kind"])
def test_a_member_opens_as_the_editor_opens_it(app, tmp_path, said, config):
    path = _member(tmp_path, config)
    editor, form = _both(path)
    try:
        _same(editor, form)
        assert form.design is not None
    finally:
        editor.close()


def test_a_new_member_opens_as_the_editor_opens_it(app, tmp_path, said):
    root = tmp_path / "Proj"
    _write(root / "project.yaml", {"name": "Proj", "design": {"global": DESIGN}})
    _dfm_csv(root / "rep2" / "data", 4)
    editor, form = _both(root / "rep2")
    try:
        _same(editor, form)
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# What the Editor refuses to open
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["- a\n- b\n", "a: [\n", "just words\n"])
def test_a_config_the_editor_cannot_open_is_refused_in_its_words(app, tmp_path, said, text):
    path = _place(tmp_path, text)
    editor = ExperimentEditor(initial_path=path, person="ada")
    editor.close()
    assert len(said) == 1
    with pytest.raises(description.DescriptionError) as err:
        description.Form(person="ada").open(path)
    assert str(err.value).split(":")[0] == said[0].split(":")[0].replace(
        "FLIC Experiment Editor ", "")


def test_a_member_file_naming_no_config_is_refused_in_the_editors_words(app, tmp_path, said):
    folder = tmp_path / "member"
    _write(folder / "flic_member.yaml", {"config": "../nowhere/flic_config.yaml"})
    editor = ExperimentEditor(initial_path=folder, person="ada")
    editor.close()
    assert len(said) == 1
    with pytest.raises(description.DescriptionError) as err:
        description.Form(person="ada").open(folder)
    assert " ".join(str(err.value).split()) in " ".join(said[0].split())


# ---------------------------------------------------------------------------
# Start from another recording (ADR-0027, ADR-0028)
# ---------------------------------------------------------------------------

EARLIER = {
    "about": ABOUT,
    "global": FULL["global"],
    "dfms": [{"id": 1, "optogenetics": False, "params": {"pi_direction": "right"},
              "note": "lid cracked", "chambers": {1: "Ctrl", 2: "Exp"}},
             {"id": 2, "chambers": {1: "Exp"}},
             {"id": 3, "chambers": {3: "Ctrl", 4: "Exp"}}],
}

PR = {"global": {"experiment_type": "ProgressiveRatio",
                 "well_names": {"A": "Sucrose", "B": "Yeast"}},
      "dfms": {1: {"params": {"pi_direction": "left"},
                   "paired_chambers": [1, 4, 5], "chambers": SIX},
               2: {"chamber_groups": "single", "chambers": SIX},
               3: {"chambers": SIX}}}

STARTS = {
    "new from full": (None, EARLIER, (1, 3)),
    "described from full": ({"about": {"title": "Mine", "experimenter": "bo",
                                       "sex": "male", "notes": "n"},
                             "global": {"experiment_type": "Hedonic",
                                        "well_names": {"A": "x", "B": "y"},
                                        "experimental_design_factors": {"G": ["a"]}},
                             "dfms": [{"id": 1, "params": {"pi_direction": "left"},
                                       "chambers": {1: "a"}},
                                      {"id": 4, "chambers": {2: "a"}}]},
                            EARLIER, (1, 4)),
    "same factors, no design taken": ({"global": {"experimental_design_factors":
                                                  {"Genotype": ["Ctrl", "Exp"]}},
                                       "dfms": [{"id": 1, "chambers": {1: "Exp"}}]},
                                      {**EARLIER, "global": {"experiment_type": "Nope",
                                                             "experimental_design_factors":
                                                             {"Genotype": ["Ctrl", "Exp"]}}},
                                      (1,)),
    "progressive ratio": (None, PR, (1, 2, 3)),
    "single well from two": ({"global": {"chamber_layout": "single_well"},
                              "dfms": [{"id": 1, "chambers": {8: "z"}}]},
                             {"dfms": [{"id": 1, "params": {"pi_direction": "right"}}]},
                             (1,)),
    "global side only": (None, {"global": {"params": {"pi_direction": "right"}},
                                "dfms": [{"id": 1}, {"id": 2, "params": {"pi_multiplier": 1}}]},
                         (1, 2)),
    "two factors, a DFM it does not map": (
        {"global": {"experimental_design_factors": {"G": ["a", "b"], "D": ["x", "y"]}},
         "dfms": [{"id": 1, "chambers": {1: "a, x"}}, {"id": 4, "chambers": {1: "b, y"}}]},
        {"global": {"experiment_type": "Hedonic", "well_names": {"A": "s", "B": "t"},
                    "experimental_design_factors": {"G": ["a", "b"], "D": ["x", "y"]}},
         "dfms": [{"id": 1, "chambers": {2: "b, x"}}]},
        (1, 4)),
    "two factors in the other order, a DFM it does not map": (
        {"global": {"experimental_design_factors": {"G": ["a", "b"], "D": ["x", "y"]}},
         "dfms": [{"id": 1, "chambers": {1: "a, x"}}, {"id": 4, "chambers": {1: "b, y"}}]},
        {"global": {"experiment_type": "Hedonic", "well_names": {"A": "s", "B": "t"},
                    "experimental_design_factors": {"D": ["x", "y"], "G": ["a", "b"]}},
         "dfms": [{"id": 1, "chambers": {2: "x, b"}}]},
        (1, 4)),
    "factor levels written as text": (
        {"global": {"experimental_design_factors": {"G": ["Ctrl", "Exp"]},
                    "well_names": {"A": "x", "B": "y"}},
         "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}},
                  {"id": 2, "chambers": {1: "Exp", 2: "Ctrl", 3: "Exp"}}]},
        {"global": {"experimental_design_factors": {"G": "Ctrl, Exp"},
                    "well_names": {"A": "x", "B": "y"}},
         "dfms": [{"id": 1, "chambers": {1: "Exp", 2: "Exp"}}]},
        (1, 2)),
    "about only": ({"about": {"title": "Here", "sex": "female"}},
                   {"about": {"title": "There", "sex": ["female", "male"],
                              "run": "R-x", "x_new": 3}},
                   ()),
}


@pytest.mark.parametrize("name", list(STARTS))
def test_starting_from_another_recording_does_what_the_editor_does(app, tmp_path, said, name):
    mine, theirs, data = STARTS[name]
    folder = tmp_path / "here"
    for dfm_id in data:
        _dfm_csv(folder / "data", dfm_id)
    if mine is not None:
        _write(folder / "flic_config.yaml", mine)
    other = _write(tmp_path / "there" / "flic_config.yaml", theirs)
    editor, form = _both(folder)
    try:
        said.clear()
        assert editor.start_from(other)
        answer = form.start_from(other)
        assert answer["refused"] == ""
        asked = [line for line in said if line.startswith("Replace what")]
        if answer["replaced"]:
            assert len(asked) == 1
            for line in answer["replaced"]:
                assert f"  • {line}\n" in asked[0]
            assert asked[0].count("  • ") == len(answer["replaced"])
        else:
            assert not asked
        warned = [line for line in said if not line.startswith("Replace what")]
        assert [w.replace("FLIC Experiment Editor ", "") for w in warned] == answer["warnings"]
        _same(editor, form)
        assert form.raw == editor._loaded_raw
    finally:
        editor.close()


@pytest.mark.parametrize("name", ["two factors, a DFM it does not map",
                                  "two factors in the other order, a DFM it does not map"])
def test_a_dfm_the_other_recording_does_not_map_keeps_its_levels(app, tmp_path, said, name):
    """DFM 4 is this recording's alone: taking the other's design, whose
    factors are the same, leaves each of its chambers with both levels, in
    the factors' new order.  (Before 2026-12-03 the design was loaded a factor
    at a time, and a chamber kept only its first factor's level.)"""
    mine, theirs, data = STARTS[name]
    folder = tmp_path / "here"
    for dfm_id in data:
        _dfm_csv(folder / "data", dfm_id)
    _write(folder / "flic_config.yaml", mine)
    other = _write(tmp_path / "there" / "flic_config.yaml", theirs)
    editor, form = _both(folder)
    try:
        assert editor.start_from(other)
        form.start_from(other)
        order = list(theirs["global"]["experimental_design_factors"])
        expected = "b, y" if order == ["G", "D"] else "y, b"
        for config in (editor.collect(), form.collect()):
            assert list(config["global"]["experimental_design_factors"]) == order
            [dfm4] = [d for d in config["dfms"] if d["id"] == 4]
            assert dfm4["chambers"] == {1: expected}
        assert not [p for p in form.problems() if "no level" in p or "is not a level" in p]
        _same(editor, form)
    finally:
        editor.close()


def test_starting_from_a_member_takes_its_projects_design(app, tmp_path, said):
    other = _member(tmp_path, {"about": {"title": "rep1"},
                               "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    folder = tmp_path / "here"
    _dfm_csv(folder / "data", 1)
    editor, form = _both(folder)
    try:
        assert editor.start_from(other.parent)
        assert form.start_from(other.parent)["took"]
        _same(editor, form)
    finally:
        editor.close()


def test_a_member_starting_from_another_keeps_the_projects_design(app, tmp_path, said):
    path = _member(tmp_path, {"dfms": [{"id": 1}]})
    other = _write(tmp_path / "there" / "flic_config.yaml", EARLIER)
    editor, form = _both(path)
    try:
        assert editor.start_from(other)
        form.start_from(other)
        _same(editor, form)
    finally:
        editor.close()


@pytest.mark.parametrize("case", ["missing", "own", "not a config", "folder without one"])
def test_starting_from_nothing_usable_is_refused_in_the_editors_words(app, tmp_path, said, case):
    path = _place(tmp_path, {"about": {"title": "x"}})
    source = {"missing": tmp_path / "nowhere" / "flic_config.yaml",
              "own": path,
              "not a config": _write(tmp_path / "bad" / "flic_config.yaml", "- 1\n"),
              "folder without one": tmp_path}[case]
    editor, form = _both(path)
    try:
        said.clear()
        assert editor.start_from(source) is False
        answer = form.start_from(source)
        assert len(said) == 1
        assert said[0].endswith(answer["refused"])
        _same(editor, form)
    finally:
        editor.close()


# ---------------------------------------------------------------------------
# The box ranges, which the form holds as numbers
# ---------------------------------------------------------------------------

def test_the_parameter_ranges_are_the_config_editors_boxes(app):
    from PyQt6.QtWidgets import QSpinBox

    from pyflic.base.config_editor import _make_param_widget

    for key, (low, high) in description.PARAM_RANGES.items():
        box = _make_param_widget(key, 1)
        assert isinstance(box, QSpinBox)
        assert (box.minimum(), box.maximum()) == (low, high), key
    numbers = {k for k in description._PARAM_ORDER
               if k not in ("pi_direction", "correct_for_dual_feeding")}
    assert set(description.PARAM_RANGES) == numbers


def test_the_moved_helpers_are_still_importable_from_the_editors():
    from pyflic.base import config_editor, experiment_editor

    for name in ("_PARAM_DEFAULTS", "_PARAM_ORDER", "_form_params", "_MANAGED_DFM_KEYS",
                 "_same_path", "_sanitize_treatment", "_LAYOUT_LABELS", "_layout_chamber_size",
                 "_normalise_layout", "_opto_index", "PR_GROUPS_PAIRED", "PR_GROUPS_SINGLE",
                 "PR_GROUPS_PROGRAM"):
        assert getattr(config_editor, name) is getattr(description, name), name
    for name in ("CONFIG_NAME", "DEFAULT_ORGANISM", "MIXED_SEX", "SEX_OPTIONS", "_DESIGN_KEYS",
                 "_DFM_KEYS", "_parse_config", "_dfms_over", "dfm_nodes", "_ABOUT_LABELS",
                 "_states", "_stated_side", "_folder_config", "_member_problem",
                 "_states_design", "_declared", "_about_taken", "_short", "_protocol_text",
                 "_factors_text", "_chamber_text"):
        assert getattr(experiment_editor, name) is getattr(description, name), name
    assert experiment_editor.ExperimentEditor.read_sex(["female", "male"]) == ("mixed", [])


def test_factor_levels_written_as_text_are_the_factors_the_table_shows(app, tmp_path, said):
    """The other recording writes ``G: "Ctrl, Exp"``, which the factor table
    reads as two levels, as this recording's ``G: [Ctrl, Exp]``.  The factors
    do not change: DFM 2, which it does not map, keeps its chambers, and the
    question names no change of design.  (Before 2026-12-05 the text was
    compared as one level, and DFM 2 was cleared.)"""
    mine, theirs, data = STARTS["factor levels written as text"]
    folder = tmp_path / "here"
    for dfm_id in data:
        _dfm_csv(folder / "data", dfm_id)
    _write(folder / "flic_config.yaml", mine)
    other = _write(tmp_path / "there" / "flic_config.yaml", theirs)
    editor, form = _both(folder)
    try:
        assert editor.start_from(other)
        answer = form.start_from(other)
        assert not [line for line in answer["replaced"]
                    if line.startswith("Design factors") or "cleared" in line]
        for config in (editor.collect(), form.collect()):
            [dfm2] = [d for d in config["dfms"] if d["id"] == 2]
            assert dfm2["chambers"] == {1: "Exp", 2: "Ctrl", 3: "Exp"}
        _same(editor, form)
    finally:
        editor.close()


def test_declared_reads_levels_as_the_factor_table_does():
    assert description._declared({"experimental_design_factors": {
        "G": "Ctrl, Exp", "D": ["a", "b, c", " "], "N": None, " ": ["x"], "One": 2}}) == {
        "G": ["Ctrl", "Exp"], "D": ["a", "b", "c"], "N": [], "One": ["2"]}


# ---------------------------------------------------------------------------
# A factor renamed, removed or reordered: each chamber keeps its levels by name
# ---------------------------------------------------------------------------

TWO_FACTORS = {
    "global": {"experimental_design_factors": {"Genotype": ["Ctrl", "Exp"],
                                               "Sex": ["Male", "Female"]}},
    "dfms": [{"id": 1, "chambers": {1: "Ctrl, Male", 2: "Exp, Female"}}]}


def _rows(table) -> list[list[str]]:
    return [[table.item(r, c).text() for c in (0, 2)] for r in range(table.rowCount())]


def _edit_factors(editor, form, rows: list[list[str]], edit) -> None:
    """Make *edit* in the Editor's factor table, and leave the Form's rows as
    the table's, answered as the Editor answers it (_on_factors_changed)."""
    edit(editor.factor_table)
    form._factor_rows = [[name, "", levels] for name, levels in _rows(editor.factor_table.table)]
    form._on_factors_changed()


def _remove_genotype(table) -> None:
    table.table.setCurrentCell(0, 0)
    table._remove_row()


def _rename_genotype(table) -> None:
    table.table.item(0, 0).setText("Strain")


def _swap_by_renaming(table) -> None:
    ## The two rows' names and levels swapped before the table answers: the
    ## factors reordered in one change.
    table.table.blockSignals(True)
    table.table.item(0, 0).setText("Sex")
    table.table.item(0, 2).setText("Male, Female")
    table.table.item(1, 0).setText("Genotype")
    table.table.item(1, 2).setText("Ctrl, Exp")
    table.table.blockSignals(False)
    table.changed.emit()


@pytest.mark.parametrize("edit, chambers", [
    (_remove_genotype, {1: "Male", 2: "Female"}),
    (_rename_genotype, {1: "Ctrl, Male", 2: "Exp, Female"}),
    (_swap_by_renaming, {1: "Male, Ctrl", 2: "Female, Exp"}),
])
def test_a_factor_edited_in_the_table_keeps_each_chambers_levels_by_name(
        app, tmp_path, said, edit, chambers):
    """(Before 2026-12-05 the chamber table kept its cells by column: with
    Genotype removed, each chamber's Genotype level was read as its Sex.)"""
    path = _place(tmp_path, TWO_FACTORS)
    editor, form = _both(path)
    try:
        _edit_factors(editor, form, _rows(editor.factor_table.table), edit)
        for config in (editor.collect(), form.collect()):
            assert config["dfms"][0]["chambers"] == chambers
        _same(editor, form)
    finally:
        editor.close()
