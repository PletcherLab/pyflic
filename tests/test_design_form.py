"""The Project design dialog without a window (``pyflic.base.design_form``).

``pyflic project init`` and ``project create`` write the ``project.yaml``
the Project design dialog's Save writes, by the dialog's own rules: the
dialog opened by **Initialize existing directory…** on a folder, prefilled
from its members, then saved without an edit.  :class:`DesignForm` is that
dialog's model with no widget in it (**To unify**: it mirrors
``ProjectDesignDialog`` and its ``SlicesWidget``).  These tests hold the two
to the same answer, and the model to importing no Qt.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from pyflic.base import project as project_mod
from pyflic.base.design_form import DesignError, design_form

_REPO = Path(__file__).resolve().parents[1]

#: Designs as a member's global: holds them, across the dialog's fields.
DESIGNS = {
    "none": None,
    "two_well": {"transform_licks": False, "well_names": {"A": "sucrose", "B": "yeast"},
                 "params": {"feeding_threshold": 20, "pi_direction": "left"},
                 "constants": {"min_untransformed_licks_cutoff": 20.0},
                 "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"],
                                                 "Sex": ["Male", "Female"]},
                 "control_level": "Ctrl"},
    "progressive_ratio": {"experiment_type": "ProgressiveRatio",
                          "well_names": {"A": "sucrose", "B": "water"},
                          "params": {"feeding_threshold": 30}},
    "single_well_slices": {"chamber_layout": "single_well", "facet_cutoffs": [10, 70],
                           "facet_labels": ["a", "b", "c"],
                           "constants": {"max_events_cutoff": None, "hand_written": 3},
                           "slices": {"early": {"start": 0, "end": 10},
                                      "late": {"start": 10, "end": "end"}}},
    "hedonic_opto_off": {"experiment_type": "Hedonic", "optogenetics": False,
                         "transform_licks": False, "omit": {"qc": ["raw_signal"]},
                         "well_names": {"A": "s", "B": "y"}, "also_exclude": "dead",
                         "exclusion_group": "general"},
}


@pytest.fixture
def told(monkeypatch) -> list[str]:
    """What the dialog's message boxes said, instead of a modal box; and No
    to its offer to write the design into the members."""
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QMessageBox

    said: list[str] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind,
                            lambda *args, **_kw: said.append(str(args[2])))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *_a, **_kw: QMessageBox.StandardButton.No)
    return said


def _folder(root: Path, design: dict | None, *, members: int = 1) -> Path:
    root.mkdir(parents=True)
    for n in range(1, members + 1):
        member = root / f"m{n}"
        member.mkdir()
        config: dict = {"dfms": [{"id": n}]}
        if design is not None:
            config = {"global": design, **config}
        (member / "flic_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return root


def _dialog(folder: Path):
    from pyflic.base.design_editor import ProjectDesignDialog

    return ProjectDesignDialog(None, start_dir=str(folder), initialize_existing=True)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_the_model_builds_the_design_the_dialog_builds(tmp_path, told, name):
    folder = _folder(tmp_path / "study", DESIGNS[name])
    dialog = _dialog(folder)
    try:
        wanted = dialog._build_design()
    finally:
        dialog.deleteLater()
    built, problems = design_form(project_mod.design_from_members(folder),
                                  str(folder)).build_design()
    assert problems == []
    assert built == wanted
    assert told == []


def test_the_model_widens_the_levels_as_the_dialog_does(tmp_path, told):
    folder = _folder(tmp_path / "study", None)
    for name, level in (("m1", "Ctrl"), ("m2", "Exp")):
        (folder / name).mkdir(exist_ok=True)
        (folder / name / "flic_config.yaml").write_text(yaml.safe_dump(
            {"global": {"experimental_design_factors": {"Genotype": [level]}},
             "dfms": [{"id": 1}]}))
    dialog = _dialog(folder)
    try:
        wanted = dialog._build_design()
    finally:
        dialog.deleteLater()
    built, _ = design_form(project_mod.design_from_members(folder), str(folder)).build_design()
    assert built == wanted
    assert built["global"]["experimental_design_factors"] == {"Genotype": ["Ctrl", "Exp"]}


@pytest.mark.parametrize("design, said", [
    ({"facet_cutoffs": "ten"}, "Facet cutoffs must be numbers, comma-separated."),
    ({"facet_cutoffs": [10], "facet_labels": ["a", "b", "c"]},
     "1 cutoff(s) create 2 phases — give 2 names or none."),
])
def test_the_model_refuses_with_the_dialogs_words(tmp_path, told, design, said):
    folder = _folder(tmp_path / "study", design)
    dialog = _dialog(folder)
    try:
        assert dialog._build_design() is None
    finally:
        dialog.deleteLater()
    assert told == [said]
    built, problems = design_form(project_mod.design_from_members(folder),
                                  str(folder)).build_design()
    assert built is None and problems == [said]


def test_a_design_the_type_refuses_is_said_under_the_dialogs_heading(tmp_path, told):
    design = {"experiment_type": "Hedonic", "well_names": {"A": "sucrose"}}
    folder = _folder(tmp_path / "study", design)
    dialog = _dialog(folder)
    try:
        assert dialog._build_design() is None
    finally:
        dialog.deleteLater()
    assert len(told) == 1 and told[0].startswith("This design is not valid:")
    built, problems = design_form(project_mod.design_from_members(folder),
                                  str(folder)).build_design()
    assert built is None and problems
    for problem in problems:
        assert problem.startswith("This design is not valid: ")
        assert problem[len("This design is not valid: "):] in told[0]


def test_a_value_the_dialog_cannot_show_stops_the_model_in_words():
    with pytest.raises(DesignError, match="facet_cutoffs"):
        design_form({"facet_cutoffs": 7}, None)


def test_the_moved_helpers_are_still_importable_from_the_windows():
    pytest.importorskip("PyQt6")
    from pyflic.base import config_editor, design_editor, design_form as model

    for name in ("_number_text", "_group_list", "_group_text", "_slice_entries",
                 "_slice_constant_text", "_slice_constant", "_SliceKept", "_fmt_number",
                 "_number_or_text", "_switch_value", "_SLICE_COLUMNS"):
        assert getattr(config_editor, name) is getattr(model, name), name
    for name in ("_CONSTANT_ROWS", "_EVERY_LAYOUT_KEYS", "_MANAGED_KEYS", "_OPTO_KEYS",
                 "_PR_KEYS", "_PR_NUMBER_ROWS", "_PR_SWITCH_ROWS", "_PR_BREAK_ROWS",
                 "_number", "_truthy"):
        assert getattr(design_editor, name) is getattr(model, name), name


def test_the_model_and_the_project_jobs_import_no_qt():
    code = ("import sys; import pyflic.base.design_form, pyflic.base.project_jobs, "
            "pyflic.base.run_jobs; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('PyQt6', 'PySide6', 'qtpy')"
            " or m in ('pyflic.base.hub', 'pyflic.base.design_editor', "
            "'pyflic.base.config_editor')]; print(bad); sys.exit(1 if bad else 0)")
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("QT_QPA_PLATFORM", None)
    done = subprocess.run([sys.executable, "-c", code], cwd=_REPO, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


#: The params only a two-well chamber has: which well is A, and the
#: dual-feeding correction.
TWO_WELL_PARAMS = ("pi_direction", "correct_for_dual_feeding")


@pytest.mark.parametrize("design", [
    {"chamber_layout": "single_well"},
    {"chamber_layout": "single_well",
     "params": {"pi_direction": "right", "correct_for_dual_feeding": True,
                "feeding_threshold": 30}},
])
def test_a_single_well_design_has_no_two_well_params(tmp_path, told, design):
    folder = _folder(tmp_path / "study", design)
    dialog = _dialog(folder)
    try:
        wanted = dialog._build_design()
    finally:
        dialog.deleteLater()
    built, problems = design_form(project_mod.design_from_members(folder),
                                  str(folder)).build_design()
    assert problems == [] and built == wanted
    params = built["global"]["params"]
    assert not set(TWO_WELL_PARAMS) & set(params)
    assert params["feeding_threshold"] == design.get("params", {}).get("feeding_threshold", 20)


def test_a_single_well_design_without_them_loads_with_the_single_well_defaults(tmp_path):
    import pandas as pd

    from pyflic.base.yaml_config import load_experiment_yaml

    folder = tmp_path / "rec"
    (folder / "data").mkdir(parents=True)
    n = 200
    columns = {"Sample": list(range(1, n + 1)), "Seconds": [i / 5.0 for i in range(n)]}
    columns.update({f"W{w}": [0] * n for w in range(1, 13)})
    pd.DataFrame(columns).to_csv(folder / "data" / "DFM1_0.csv", index=False)
    built, problems = design_form({"chamber_layout": "single_well"}, None).build_design()
    assert problems == []
    (folder / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": built["global"], "dfms": [{"id": 1}]}, sort_keys=False))
    params = load_experiment_yaml(folder, parallel=False, use_disk_cache=False).dfms[1].params
    assert params.chamber_size == 1
    assert (params.pi_direction, params.correct_for_dual_feeding) == ("left", False)


def test_a_two_well_design_keeps_its_two_well_params(tmp_path, told):
    folder = _folder(tmp_path / "study", {"params": {"pi_direction": "right"}})
    built, problems = design_form(project_mod.design_from_members(folder),
                                  str(folder)).build_design()
    assert problems == []
    params = built["global"]["params"]
    assert params["pi_direction"] == "right" and params["correct_for_dual_feeding"] is True
