"""``pyflic project init`` and ``pyflic project create``: a Project as a Job.

``project init`` is **Initialize existing directory…**: the same
``project.yaml``, byte for byte, as the Project design dialog's Save writes
for the folder, and with ``--write-design-copy`` the same members as its
**Write the design into the members**.  ``project create`` makes a new folder
whose members read recordings where they are through a ``flic_member.yaml``
(ADR-0031) and writes nothing beside a recording.  Both are dry runs unless
``--commit``, and keep the rules of ``tests/test_jobs.py``.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from labkit.testing import can_symlink

from pyflic.base import layout
from pyflic.base import project as project_mod
from pyflic.base.project_jobs import project_create, project_init

_REPO = Path(__file__).resolve().parents[1]
DESIGN = {"transform_licks": False, "well_names": {"A": "sucrose", "B": "yeast"},
          "params": {"feeding_threshold": 20},
          "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}


def _recording(folder: Path, design: dict | None = None, *, dfm: int = 1) -> Path:
    """A described, filed recording: its config, and one DFM file in data/."""
    (folder / "data").mkdir(parents=True)
    (folder / "data" / f"DFM{dfm}_0.csv").write_text("Sample,W1\n1,0\n")
    config: dict = {"global": dict(design if design is not None else DESIGN),
                    "dfms": [{"id": dfm, "chambers": {1: "Ctrl", 2: "Exp"}}]}
    (folder / "flic_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return folder


def _study(root: Path) -> Path:
    """A folder of two recordings, ``rep1`` and ``rep2``, about to be a Project."""
    _recording(root / "rep1", {**DESIGN, "experimental_design_factors": {"Genotype": ["Ctrl"]}})
    _recording(root / "rep2", {**DESIGN, "experimental_design_factors": {"Genotype": ["Exp"]}})
    return root


def _tree(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _errors(answer: dict) -> list[str]:
    return [p["message"] for p in answer["problems"] if p["level"] == "error"]


@pytest.fixture
def told(monkeypatch) -> dict:
    """The dialog's message boxes, answered without a window."""
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QMessageBox

    state = {"said": [], "yes": False}
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind,
                            lambda *args, **_kw: state["said"].append(str(args[2])))
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: (
        QMessageBox.StandardButton.Yes if state["yes"] else QMessageBox.StandardButton.No))
    return state


def _saved_by_the_dialog(folder: Path) -> None:
    from pyflic.base.design_editor import ProjectDesignDialog

    dialog = ProjectDesignDialog(None, start_dir=str(folder), initialize_existing=True)
    try:
        dialog._save()
        assert dialog.saved_dir == str(folder)
    finally:
        dialog.deleteLater()


@pytest.fixture
def read_only():
    """Make folders read-only for a test, and writable again after it."""
    made: list[Path] = []

    def make(folder: Path) -> Path:
        for path in [folder, *folder.rglob("*")]:
            path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        made.append(folder)
        return folder

    yield make
    for folder in made:
        for path in [folder, *folder.rglob("*")]:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)


# --------------------------------------------------------------------------- project init


def test_the_dry_run_writes_nothing_and_shows_the_design(tmp_path):
    folder = _study(tmp_path / "study")
    before = _tree(folder)
    answer = project_init(folder)
    assert _tree(folder) == before
    assert answer["ok"] and answer["dry_run"] and answer["cannot_write"] is None
    assert answer["basis"].startswith("v1:")
    assert answer["would_write"] == [str(folder / "project.yaml")]
    result = answer["result"]
    assert result["name"] == "study" and result["design_read_from"] == "rep1"
    assert result["design"]["global"]["experimental_design_factors"] == {
        "Genotype": ["Ctrl", "Exp"]}
    assert [m["name"] for m in result["members"]] == ["rep1", "rep2"]
    assert {m["state"] for m in result["members"]} == {"write"}
    ## The dialog's question, as a warning: they state settings the design owns.
    assert any("do not carry this design's description" in p["message"]
               for p in answer["problems"])


def test_the_commit_writes_the_project_file_the_dialogs_save_writes(tmp_path, told):
    by_dialog = _study(tmp_path / "a" / "study")
    by_job = _study(tmp_path / "b" / "study")
    _saved_by_the_dialog(by_dialog)
    answer = project_init(by_job, commit=True)
    assert answer["ok"], answer["problems"]
    assert answer["wrote"] == [str(by_job / "project.yaml")]
    assert _tree(by_job) == _tree(by_dialog)


def test_write_design_copy_writes_the_members_as_the_dialogs_yes_does(tmp_path, told):
    told["yes"] = True
    by_dialog = _study(tmp_path / "a" / "study")
    by_job = _study(tmp_path / "b" / "study")
    _saved_by_the_dialog(by_dialog)
    dry = project_init(by_job, write_design_copy=True)
    assert dry["would_write"] == [str(by_job / p) for p in
                                  ("project.yaml", "rep1/flic_config.yaml",
                                   "rep2/flic_config.yaml")]
    answer = project_init(by_job, write_design_copy=True, commit=True,
                          if_unchanged=dry["basis"])
    assert answer["ok"], answer["problems"]
    assert answer["result"]["design_copy"]["written_into"] == ["rep1", "rep2"]
    assert _tree(by_job) == _tree(by_dialog)
    ## And the Project loads, as the Hub opens it after the dialog.
    assert project_mod.Project(by_job).member_names == ["rep1", "rep2"]


def test_the_experiment_factor_is_on_unless_the_design_states_false(tmp_path):
    """The dialog's Treat each experiment as a factor, ticked unless stated
    otherwise: at the top of project.yaml, and in the answer."""
    folder = _study(tmp_path / "study")
    answer = project_init(folder)
    assert answer["result"]["experiment_factor"] is True
    answer = project_init(folder, "experiment_factor: false\n", commit=True)
    assert answer["ok"], _errors(answer)
    assert answer["result"]["experiment_factor"] is False
    written = yaml.safe_load((folder / "project.yaml").read_text())
    assert list(written)[:2] == ["name", "experiment_factor"]
    assert written["experiment_factor"] is False


def test_an_experiment_factor_neither_true_nor_false_is_refused_in_words(tmp_path):
    folder = _study(tmp_path / "study")
    answer = project_init(folder, "experiment_factor: maybe\n")
    assert not answer["ok"]
    assert "experiment_factor must be true or false" in " ".join(_errors(answer))


def test_a_stated_design_replaces_what_was_read_and_null_clears(tmp_path):
    folder = _study(tmp_path / "study")
    text = yaml.safe_dump({"notes": "A dose series.",
                           "design": {"global": {"well_names": {"A": "water", "B": "yeast"},
                                                 "transform_licks": None}}})
    answer = project_init(folder, text)
    assert answer["ok"], answer["problems"]
    design = answer["result"]["design"]["global"]
    assert design["well_names"] == {"A": "water", "B": "yeast"}
    ## Cleared, the dialog's own default stands, as on a design that states none.
    assert design["transform_licks"] is True
    assert answer["result"]["notes"] == "A dose series."


@pytest.mark.parametrize("text, said", [
    ("name: other\n", "does not take"),
    ("colour: red\n", "has no place for"),
    ("design: {members: []}\n", "only global:"),
    ("design: {global: {facet_cutoffs: ten}}\n", "Facet cutoffs must be numbers"),
    ("[1, 2]\n", "a mapping"),
])
def test_a_design_it_cannot_write_is_refused_in_words(tmp_path, text, said):
    folder = _study(tmp_path / "study")
    answer = project_init(folder, text, commit=True)
    assert not answer["ok"] and said in " ".join(_errors(answer))
    assert not (folder / "project.yaml").exists()


@pytest.mark.parametrize("stated, where", [
    ({"chamber_layout": "single_wel"}, "design.global.chamber_layout"),
    ({"params": {"feeding_threshold": -3}}, "design.global.params.feeding_threshold"),
    ({"params": {"samples_per_seconds": 7}}, "design.global.params.samples_per_seconds"),
    ({"params": {"pi_direction": "up"}}, "design.global.params.pi_direction"),
    ({"params": 5}, "design.global.params"),
    ({"transform_licks": "no"}, "design.global.transform_licks"),
    ({"control_level": "Ctrl"}, "design.global.control_level"),
    ({"experiment_type": "Hedonik"}, "design.global.experiment_type"),
])
def test_a_stated_value_the_dialog_would_write_otherwise_is_refused(tmp_path, stated, where):
    folder = _study(tmp_path / "study")
    text = yaml.safe_dump({"design": {"global": stated}})
    for answer in (project_init(folder, text, commit=True),
                   project_create(tmp_path / "mine", [str(folder / "rep1")], text,
                                  commit=True)):
        found = [p for p in answer["problems"] if p["where"] == where]
        assert not answer["ok"] and found and found[0]["level"] == "error", answer["problems"]
    assert not (folder / "project.yaml").exists() and not (tmp_path / "mine").exists()
    if "experiment_type" in stated:
        assert "Hedonik" in found[0]["message"] and "Known types" in found[0]["message"]


def test_a_stated_value_written_as_the_dialog_spells_it_is_no_problem(tmp_path):
    folder = _study(tmp_path / "study")
    dry = project_init(folder)
    ## The design the dry run showed, given back whole, is written as it is.
    again = project_init(folder, yaml.safe_dump({"design": dry["result"]["design"]}))
    assert again["ok"] and again["result"]["design"] == dry["result"]["design"]
    assert again["problems"] == dry["problems"]
    ## Other spellings the loader reads, and numbers as the dialog keeps them.
    text = yaml.safe_dump({"design": {"global": {
        "params": {"link_gap": 4, "pi_direction": "Right", "feeding_threshold": 20.0},
        "facet_cutoffs": [10.0, 70.0], "slices": {"early": {"start": 0, "end": 10}},
        "constants": {"min_untransformed_licks_cutoff": None}}}})
    answer = project_init(folder, text)
    assert answer["ok"], answer["problems"]
    assert not [p for p in answer["problems"] if (p["where"] or "").startswith("design")]
    written = answer["result"]["design"]["global"]
    assert written["params"]["feeding_event_link_gap"] == 4
    assert written["params"]["pi_direction"] == "right"


def test_two_well_params_stated_for_a_single_well_design_are_left_out_with_a_warning(tmp_path):
    ## As a design copied from a single-well Project the dialog saved before
    ## 2026-12-05 states them: they mean nothing for one well.
    single = {**DESIGN, "chamber_layout": "single_well"}
    folder = tmp_path / "study"
    _recording(folder / "rep1", single)
    text = yaml.safe_dump({"design": {"global": {
        "chamber_layout": "single_well",
        "params": {"pi_direction": "left", "correct_for_dual_feeding": True,
                   "feeding_threshold": 25}}}})
    for answer in (project_init(folder, text),
                   project_create(tmp_path / "mine", [str(folder / "rep1")], text)):
        assert answer["ok"], answer["problems"]
        said = {p["where"]: p for p in answer["problems"]
                if (p["where"] or "").startswith("design.global.params")}
        assert set(said) == {"design.global.params.pi_direction",
                             "design.global.params.correct_for_dual_feeding"}
        assert all(p["level"] == "warning" and "two wells" in p["message"]
                   and "not written" in p["message"] for p in said.values())
        params = answer["result"]["design"]["global"]["params"]
        assert "pi_direction" not in params and "correct_for_dual_feeding" not in params
        assert params["feeding_threshold"] == 25
    ## On a two-well layout they are written, and a side the dialog cannot
    ## hold is still refused.
    two = _study(tmp_path / "two")
    answer = project_init(two, yaml.safe_dump({"design": {"global": {
        "params": {"pi_direction": "up"}}}}))
    assert not answer["ok"]


def test_it_refuses_a_project_a_recording_and_a_missing_folder(tmp_path):
    folder = _study(tmp_path / "study")
    answer = project_init(folder / "rep1")
    assert not answer["ok"]
    assert f"Initialize the folder that holds it, '{folder}'" in _errors(answer)[0]
    assert "is not a folder on disk" in _errors(project_init(tmp_path / "none"))[0]
    project_init(folder, commit=True)
    assert "it is a Project already" in _errors(project_init(folder))[0]


def test_a_folder_that_is_not_a_member_is_said(tmp_path):
    folder = _study(tmp_path / "study")
    (folder / "notes").mkdir()
    answer = project_init(folder)
    assert answer["result"]["not_members"] == ["notes"]
    assert any(p["where"] == "notes" for p in answer["problems"])


def test_a_commit_after_a_change_writes_nothing(tmp_path):
    folder = _study(tmp_path / "study")
    basis = project_init(folder)["basis"]
    (folder / "rep2" / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": DESIGN, "dfms": [{"id": 1, "chambers": {1: "Exp"}}]}))
    answer = project_init(folder, commit=True, if_unchanged=basis)
    assert not answer["ok"] and "has changed since the dry run" in _errors(answer)[0]
    assert not (folder / "project.yaml").exists()


def test_the_basis_binds_what_the_command_states_too(tmp_path):
    folder = _study(tmp_path / "study")
    dry = project_init(folder, "notes: First.\n")
    for text, copy in (("notes: First.\n", True), ("notes: Second.\n", False), ("", False)):
        answer = project_init(folder, text, write_design_copy=copy, commit=True,
                              if_unchanged=dry["basis"])
        assert not answer["ok"] and "has changed since the dry run" in _errors(answer)[0]
        assert answer["wrote"] == [] and not (folder / "project.yaml").exists()
    ## The same values, written as JSON, are the same statement.
    answer = project_init(folder, '{"notes": "First."}', commit=True, if_unchanged=dry["basis"])
    assert answer["ok"], answer["problems"]
    _recording(tmp_path / "filed" / "runA")
    runs = [str(tmp_path / "filed" / "runA")]
    dry = project_create(tmp_path / "mine", runs, "name: One\n")
    answer = project_create(tmp_path / "mine", runs, "name: Two\n", commit=True,
                            if_unchanged=dry["basis"])
    assert not answer["ok"] and not (tmp_path / "mine").exists()


def test_on_a_folder_it_cannot_change_the_dry_run_answers_the_same(needs_chmod, tmp_path,
                                                                   read_only):
    folder = _study(tmp_path / "study")
    writable = project_init(folder)
    read_only(folder)
    locked = project_init(folder)
    assert locked["cannot_write"] and "cannot change" in locked["cannot_write"]
    assert {**locked, "cannot_write": None} == writable
    answer = project_init(folder, commit=True)
    assert not answer["ok"] and not (folder / "project.yaml").exists()


def _linked_study(root: Path) -> tuple[Path, Path]:
    """A folder whose two members are shortcuts (symlinks) to recordings in
    another folder."""
    store = root / "store"
    _recording(store / "runA", {**DESIGN, "experimental_design_factors": {"Genotype": ["Ctrl"]}})
    _recording(store / "runB", {**DESIGN, "experimental_design_factors": {"Genotype": ["Exp"]}})
    folder = root / "PS"
    folder.mkdir()
    (folder / "rep1").symlink_to(store / "runA", target_is_directory=True)
    (folder / "rep2").symlink_to(store / "runB", target_is_directory=True)
    return folder, store


def test_a_member_linked_from_outside_is_never_written_through(needs_symlinks, tmp_path):
    folder, store = _linked_study(tmp_path)
    before = _tree(store)
    dry = project_init(folder, write_design_copy=True)
    assert not dry["ok"]
    said = " ".join(_errors(dry))
    assert "rep1 is a shortcut (symlink)" in said and str(store / "runA") in said
    answer = project_init(folder, write_design_copy=True, commit=True)
    assert not answer["ok"] and answer["wrote"] == []
    assert _tree(store) == before and not (folder / "project.yaml").exists()
    ## Without the design's copy nothing is written there: it is said, and done.
    dry = project_init(folder)
    assert dry["ok"], dry["problems"]
    assert dry["would_write"] == [str(folder / "project.yaml")]
    assert any(p["where"] == "rep1" and "shortcut (symlink)" in p["message"]
               for p in dry["problems"] if p["level"] == "warning")
    assert project_init(folder, commit=True, if_unchanged=dry["basis"])["ok"]
    assert _tree(store) == before


def test_would_write_and_wrote_name_each_file_where_it_lands(tmp_path):
    real = _study(tmp_path / "real" / "study")
    ## Reached through a link where this account can make one; by its own name
    ## elsewhere, where what is written must be named just the same.
    link = tmp_path / ("link" if can_symlink() else "real")
    if can_symlink():
        link.symlink_to(tmp_path / "real", target_is_directory=True)
    dry = project_init(link / "study", write_design_copy=True)
    assert dry["would_write"] == [str(real / p) for p in
                                  ("project.yaml", "rep1/flic_config.yaml",
                                   "rep2/flic_config.yaml")]
    answer = project_init(link / "study", write_design_copy=True, commit=True,
                          if_unchanged=dry["basis"])
    assert answer["ok"] and answer["wrote"] == dry["would_write"], answer["problems"]
    _recording(tmp_path / "filed" / "runA")
    dry = project_create(link / "mine", [str(tmp_path / "filed" / "runA")])
    assert dry["would_write"] == [str(tmp_path / "real" / "mine" / "runA" / "flic_member.yaml"),
                                  str(tmp_path / "real" / "mine" / "project.yaml")]
    answer = project_create(link / "mine", [str(tmp_path / "filed" / "runA")], commit=True,
                            if_unchanged=dry["basis"])
    assert answer["ok"] and answer["wrote"] == dry["would_write"], answer["problems"]


def test_a_config_that_is_a_shortcut_outside_is_not_written_through(needs_symlinks, tmp_path):
    folder = _study(tmp_path / "study")
    elsewhere = tmp_path / "elsewhere.yaml"
    config = folder / "rep1" / "flic_config.yaml"
    elsewhere.write_bytes(config.read_bytes())
    config.unlink()
    config.symlink_to(elsewhere)
    before = elsewhere.read_bytes()
    answer = project_init(folder, write_design_copy=True, commit=True)
    assert not answer["ok"] and str(elsewhere) in " ".join(_errors(answer))
    assert elsewhere.read_bytes() == before and not (folder / "project.yaml").exists()


# --------------------------------------------------------------------------- project create


def test_create_makes_members_that_read_the_recordings_where_they_are(tmp_path, read_only):
    filed = tmp_path / "filed"
    _recording(filed / "runA", {**DESIGN, "experimental_design_factors": {"Genotype": ["Ctrl"]}})
    _recording(filed / "runB", {**DESIGN, "experimental_design_factors": {"Genotype": ["Exp"]}},
               dfm=2)
    read_only(filed)
    before = _tree(filed)
    mine = tmp_path / "mine"
    dry = project_create(mine, [str(filed / "runB"), str(filed / "runA" / "flic_config.yaml")])
    assert dry["ok"] and dry["dry_run"] and dry["cannot_write"] is None, dry["problems"]
    assert not mine.exists()
    assert dry["would_write"] == [str(mine / "runA" / "flic_member.yaml"),
                                  str(mine / "runB" / "flic_member.yaml"),
                                  str(mine / "project.yaml")]
    assert dry["result"]["design"]["global"]["experimental_design_factors"] == {
        "Genotype": ["Ctrl", "Exp"]}
    answer = project_create(mine, [str(filed / "runB"), str(filed / "runA")], commit=True,
                            if_unchanged=dry["basis"])
    assert answer["ok"], answer["problems"]
    assert answer["wrote"] == dry["would_write"]
    assert _tree(filed) == before
    member = yaml.safe_load((mine / "runA" / "flic_member.yaml").read_text(encoding="utf-8"))
    ## Relative to the member's folder, with /, so the Project opens on every
    ## computer wherever the shared folder is mounted.
    assert member == {"config": "../../filed/runA/flic_config.yaml",
                      "data_folder": "../../filed/runA/data"}
    assert (mine / "runA" / "flic_member.yaml").read_text(
        encoding="utf-8").startswith("# A pyFLIC member")
    found = layout.config_location(mine / "runA")
    assert found.referenced and not found.problem
    assert layout.data_location(mine / "runA").path == str(filed / "runA" / "data")
    project = project_mod.Project(mine)
    assert project.member_names == ["runA", "runB"] and project.name == "mine"


def test_create_refuses_a_project_name_windows_cannot_make(tmp_path):
    """The name goes into the Project's tables and report (Scott, 2026-12-12):
    the one stated, or a new folder's."""
    _recording(tmp_path / "filed" / "runA", dict(DESIGN))
    run = [str(tmp_path / "filed" / "runA")]
    answer = project_create(tmp_path / "mine", run, "name: 'drug: trial'\n")
    assert not answer["ok"]
    assert _errors(answer)[0].startswith("The Project cannot be named 'drug: trial': ")
    answer = project_create(tmp_path / "trial.", run)
    assert not answer["ok"] and "ends in a dot" in _errors(answer)[0]
    assert project_create(tmp_path / "mine", run, "name: drug trial\n")["ok"]


def test_create_never_makes_a_folder_of_another_name_than_the_one_given(tmp_path):
    """Windows drops the dots and spaces a name ends in without a word: with a
    name stated for the Project, ``trial.`` was made as ``trial``."""
    _recording(tmp_path / "filed" / "runA", dict(DESIGN))
    run = [str(tmp_path / "filed" / "runA")]
    for name in ("trial.", "trial "):
        answer = project_create(tmp_path / name, run, "name: drug trial\n", commit=True)
        if answer["ok"]:                       # macOS and Linux make it as given
            assert name in os.listdir(tmp_path)
        else:
            assert _errors(answer)[0].startswith(
                f"The Project's folder cannot be named '{name}': it ends in a dot or a space")
            assert answer["wrote"] == []
        assert "trial" not in os.listdir(tmp_path)


def test_a_created_project_opens_where_the_shared_folder_is_mounted_elsewhere(tmp_path):
    """The Project and its recordings, moved together (another computer, the
    share mounted elsewhere), still open: nothing names where they were."""
    import shutil

    _recording(tmp_path / "share" / "filed" / "runA", dict(DESIGN))
    answer = project_create(tmp_path / "share" / "mine",
                            [str(tmp_path / "share" / "filed" / "runA")], commit=True)
    assert answer["ok"], answer["problems"]
    moved = tmp_path / "elsewhere" / "share"
    shutil.move(str(tmp_path / "share"), str(moved))
    assert project_mod.Project(moved / "mine").member_names == ["runA"]
    assert layout.data_location(moved / "mine" / "runA").path == str(
        moved / "filed" / "runA" / "data")


def test_a_recording_no_relative_path_reaches_is_named_whole(tmp_path, monkeypatch):
    """On Windows a recording on another drive has no path relative to the
    member: it is named whole, as before."""
    from pyflic.base import project_jobs

    def other_drive(*_args):
        raise ValueError("path is on mount 'Z:', start on mount 'C:'")

    monkeypatch.setattr(project_jobs.os.path, "relpath", other_drive)
    config = tmp_path / "filed" / "runA" / "flic_config.yaml"
    assert project_jobs.member_path(config, tmp_path / "mine" / "runA") == str(config)


def _geno_panel():
    """A lab Experiment Type, as the Experiment Type Editor saves one."""
    from pyflic.base.experiment_types.definition import parse_definition

    definition, problems = parse_definition({
        "name": "GenoPanel", "chamber_layout": "two_well", "required_wells": ["A", "B"],
        "factors": ["Genotype"], "control": {"treatment": "Genotype"}})
    assert not problems, problems
    return definition


TYPED = {**DESIGN, "experiment_type": "GenoPanel", "control_level": "Ctrl"}


def test_create_carries_a_lab_type_kept_beside_the_recordings(tmp_path):
    """The lab library here lacks the type; its copy beside the filed runs,
    as describe set writes it, is what the Project takes."""
    from pyflic.base.experiment_types import library

    filed = tmp_path / "filed"
    for name in ("runA", "runB"):
        _recording(filed / name, TYPED)
        library.write_copy(_geno_panel(), filed / name)
    before = _tree(filed)
    mine = tmp_path / "mine"
    runs = [str(filed / "runA"), str(filed / "runB")]
    dry = project_create(mine, runs)
    assert dry["ok"], dry["problems"]
    assert dry["result"]["experiment_type"] == "GenoPanel"
    assert dry["result"]["design"]["global"]["experiment_type"] == "GenoPanel"
    assert str(mine / "experiment_type.yaml") in dry["would_write"]
    assert not [p for p in dry["problems"] if "differently" in p["message"]]
    answer = project_create(mine, runs, commit=True, if_unchanged=dry["basis"])
    assert answer["ok"] and answer["wrote"] == dry["would_write"], answer["problems"]
    assert not [p for p in answer["problems"] if "does not load" in p["message"]]
    assert library.read_copy(mine).name == "GenoPanel"
    assert project_mod.Project(mine).member_names == ["runA", "runB"]
    assert _tree(filed) == before


def test_init_carries_a_lab_type_kept_beside_its_members(tmp_path):
    from pyflic.base.experiment_types import library

    folder = tmp_path / "study"
    for name in ("rep1", "rep2"):
        _recording(folder / name, TYPED)
        library.write_copy(_geno_panel(), folder / name)
    dry = project_init(folder)
    assert dry["ok"], dry["problems"]
    assert dry["result"]["experiment_type"] == "GenoPanel"
    assert str(folder / "experiment_type.yaml") in dry["would_write"]
    assert {m["state"] for m in dry["result"]["members"]} == {"write"}
    answer = project_init(folder, write_design_copy=True, commit=True)
    assert answer["ok"], answer["problems"]
    assert not [p for p in answer["problems"] if "does not load" in p["message"]]
    assert answer["result"]["design_copy"]["written_into"] == ["rep1", "rep2"]
    assert project_mod.Project(folder).member_names == ["rep1", "rep2"]


def test_the_dialog_carries_a_lab_type_kept_beside_its_members_as_the_job_does(
        tmp_path, told):
    """**Initialize existing directory…** finds the type where `project
    init` finds it, beside the members, and writes what the Job writes."""
    from pyflic.base.experiment_types import library

    told["yes"] = True
    by_dialog, by_job = (tmp_path / side / "study" for side in ("a", "b"))
    for folder in (by_dialog, by_job):
        for name in ("rep1", "rep2"):
            _recording(folder / name, TYPED)
            library.write_copy(_geno_panel(), folder / name)
    _saved_by_the_dialog(by_dialog)
    answer = project_init(by_job, write_design_copy=True, commit=True)
    assert answer["ok"], answer["problems"]
    written = yaml.safe_load((by_dialog / "project.yaml").read_text())
    assert written["design"]["global"]["experiment_type"] == "GenoPanel"
    assert library.read_copy(by_dialog).name == "GenoPanel"
    assert not told["said"], told["said"]
    assert _tree(by_dialog) == _tree(by_job)


def test_the_dialog_says_when_the_members_type_is_found_nowhere(tmp_path, told):
    """No copy and no library type: the dialog says so, and Save writes
    nothing until the type is found or a person chooses one."""
    from pyflic.base.design_editor import ProjectDesignDialog
    from pyflic.base.experiment_types import library

    folder = tmp_path / "study"
    _recording(folder / "rep1", TYPED)
    dialog = ProjectDesignDialog(None, start_dir=str(folder), initialize_existing=True)
    try:
        note = dialog.type_missing_label
        assert not note.isHidden() and "GenoPanel" in note.text()
        dialog._save()
        assert dialog.saved_dir is None and not (folder / "project.yaml").exists()
        assert told["said"] and "GenoPanel" in told["said"][-1]
        assert "Custom" in told["said"][-1]
        ## The Experiment Type Editor saves it to the library: it is found.
        library.save_to_library(_geno_panel())
        dialog._reload_types("GenoPanel")
        assert note.isHidden() and dialog.type_combo.currentData() == "GenoPanel"
        dialog._save()
        assert dialog.saved_dir == str(folder)
    finally:
        dialog.deleteLater()
    written = yaml.safe_load((folder / "project.yaml").read_text())
    assert written["design"]["global"]["experiment_type"] == "GenoPanel"


def test_project_design_says_when_a_projects_type_is_found_nowhere(tmp_path, told):
    """**Project design…** on a Project whose type is lost: not Custom,
    silently."""
    from pyflic.base.design_editor import ProjectDesignDialog

    folder = tmp_path / "study"
    _recording(folder / "rep1", TYPED)
    (folder / "project.yaml").write_text(yaml.safe_dump(
        {"name": "study", "design": {"global": TYPED}}, sort_keys=False))
    before = _tree(folder)
    dialog = ProjectDesignDialog(None, start_dir=str(folder))
    try:
        assert "GenoPanel" in dialog.type_missing_label.text()
        dialog._save()
        assert dialog.saved_dir is None
    finally:
        dialog.deleteLater()
    assert _tree(folder) == before


def test_the_dialog_saves_a_type_a_person_chooses_over_one_found_nowhere(tmp_path, told):
    from pyflic.base.design_editor import ProjectDesignDialog

    folder = tmp_path / "study"
    _recording(folder / "rep1", TYPED)
    dialog = ProjectDesignDialog(None, start_dir=str(folder), initialize_existing=True)
    try:
        combo = dialog.type_combo
        combo.setCurrentIndex(combo.findData("Custom"))
        combo.activated.emit(combo.currentIndex())     # a person's choice
        assert dialog.type_missing_label.isHidden()
        dialog._save()
        assert dialog.saved_dir == str(folder)
    finally:
        dialog.deleteLater()
    written = yaml.safe_load((folder / "project.yaml").read_text())
    assert written["design"]["global"].get("experiment_type") in (None, "Custom")


def test_a_type_pyflic_cannot_find_is_refused(tmp_path):
    filed = tmp_path / "filed"
    _recording(filed / "runA", TYPED)
    for answer in (project_create(tmp_path / "mine", [str(filed / "runA")], commit=True),
                   project_init(filed, commit=True)):
        found = [p for p in answer["problems"] if p["where"] == "design.global.experiment_type"]
        assert not answer["ok"] and found and found[0]["level"] == "error", answer["problems"]
        assert "GenoPanel" in found[0]["message"]
    assert not (tmp_path / "mine").exists() and not (filed / "project.yaml").exists()


def test_create_takes_a_name_and_notes(tmp_path):
    _recording(tmp_path / "filed" / "runA")
    answer = project_create(tmp_path / "mine", [str(tmp_path / "filed" / "runA")],
                            "name: Sucrose panel\nnotes: Two runs.\n", commit=True)
    assert answer["ok"], answer["problems"]
    written = yaml.safe_load((tmp_path / "mine" / "project.yaml").read_text())
    assert written["name"] == "Sucrose panel" and written["notes"] == "Two runs."


def test_create_refuses_what_it_cannot_make(tmp_path):
    filed = tmp_path / "filed"
    _recording(filed / "runA")
    _recording(tmp_path / "elsewhere" / "runA")
    (tmp_path / "undescribed" / "data").mkdir(parents=True)
    _recording(tmp_path / "nodata")
    for csv in (tmp_path / "nodata" / "data").iterdir():
        csv.unlink()
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "notes.txt").write_text("mine")
    cases = [
        (tmp_path / "busy", [filed / "runA"], "already holds files"),
        (tmp_path / "mine", [filed / "runA", tmp_path / "elsewhere" / "runA"],
         "both named runA"),
        (tmp_path / "mine", [tmp_path / "undescribed"], "holds no flic_config.yaml"),
        (tmp_path / "mine", [tmp_path / "nodata"], "has no DFM data"),
        (filed / "runA" / "analysis_here", [filed / "runA"], "hold one another"),
        (tmp_path / "mine", [], "Name at least one recording"),
    ]
    for target, recordings, said in cases:
        answer = project_create(target, [str(r) for r in recordings], commit=True)
        assert not answer["ok"] and said in " ".join(_errors(answer)), (said, answer)
    assert not (tmp_path / "mine").exists() and not (filed / "runA" / "analysis_here").exists()


def test_create_refuses_a_member_name_the_project_keeps_for_its_own(tmp_path):
    odd = tmp_path / "odd"
    _recording(odd / "aaa")
    for name in ("project.yaml", "Analysis", "PLOT_SPECS.yaml"):
        _recording(odd / name)
        answer = project_create(tmp_path / "mine", [str(odd / "aaa"), str(odd / name)],
                                commit=True)
        assert not answer["ok"] and name in " ".join(_errors(answer)), answer["problems"]
        assert not (tmp_path / "mine").exists()
    ## Two names one drive may take for one (Windows', or a Mac's).
    _recording(tmp_path / "a" / "RunA")
    _recording(tmp_path / "b" / "runa")
    answer = project_create(tmp_path / "mine", [str(tmp_path / "a" / "RunA"),
                                                str(tmp_path / "b" / "runa")], commit=True)
    assert not answer["ok"] and "only in case" in " ".join(_errors(answer))
    assert not (tmp_path / "mine").exists()


def test_a_commit_that_fails_part_way_says_what_it_wrote(tmp_path, monkeypatch):
    import errno

    from pyflic.base import project_jobs

    writes = project_jobs.write_atomically

    def failing(path, text):
        if Path(path).name == "project.yaml":
            raise OSError(errno.EACCES, "Permission denied", str(path))
        return writes(path, text)

    monkeypatch.setattr(project_jobs, "write_atomically", failing)
    _recording(tmp_path / "filed" / "runA")
    mine = tmp_path / "mine"
    answer = project_create(mine, [str(tmp_path / "filed" / "runA")], commit=True)
    assert not answer["ok"]
    assert answer["wrote"] == [str(mine / "runA" / "flic_member.yaml")]
    assert str(mine / "project.yaml") in _errors(answer)[0]
    assert "Permission denied" in _errors(answer)[0]
    ## project init, stopped writing the design into its second member.
    adopt = project_mod.adopt_design

    def stops_at_rep2(folder, names=None):
        if names == ["rep2"]:
            raise OSError(errno.EACCES, "Permission denied", str(folder / "rep2"))
        return adopt(folder, names)

    monkeypatch.setattr(project_mod, "adopt_design", stops_at_rep2)
    monkeypatch.setattr(project_jobs, "write_atomically", writes)
    study = _study(tmp_path / "study")
    answer = project_init(study, write_design_copy=True, commit=True)
    assert not answer["ok"]
    assert answer["wrote"] == [str(study / "project.yaml"), str(study / "rep1" / "flic_config.yaml")]
    assert answer["result"]["design_copy"]["written_into"] == ["rep1"]
    monkeypatch.setattr(project_jobs, "write_atomically", failing)
    ## And through the command line, whose answer used to drop what was written.
    from pyflic.base import jobs

    answer = jobs._run("project create", None, str(tmp_path / "mine2"),
                       {"--recording": [str(tmp_path / "filed" / "runA")], "--commit": True})
    assert answer["wrote"] == [str(tmp_path / "mine2" / "runA" / "flic_member.yaml")]


# --------------------------------------------------------------------------- the command line


def _run(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("LABHUB_PERSON", None)
    return subprocess.run([sys.executable, "-m", "pyflic", *args], cwd=_REPO, env=env,
                          input=stdin, capture_output=True, text=True, timeout=300)


def test_the_commands_answer_in_json_and_exit_as_the_standard_says(tmp_path):
    folder = _study(tmp_path / "study")
    done = _run("project", "init", str(folder), "--design=-", "--person", "scott",
                stdin="notes: From stdin.\n")
    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["result"]["notes"] == "From stdin." and answer["result"]["person"] == "scott"
    assert list(answer)[:4] == ["ok", "dry_run", "cannot_write", "basis"]
    assert answer["app"]["name"] == "pyFLIC"
    done = _run("project", "create", str(tmp_path / "mine"))
    assert done.returncode == 2 and "--recording" in done.stderr.splitlines()[-1]
    done = _run("project", "init", str(folder / "rep1"))
    assert done.returncode == 1 and done.stderr.splitlines()[-1].endswith(".")
    done = _run("project", "create", str(tmp_path / "mine"),
                f"--recording={folder / 'rep1'}", "--recording", str(folder / "rep2"))
    assert done.returncode == 0, done.stderr
    assert [m["name"] for m in json.loads(done.stdout)["result"]["members"]] == ["rep1",
                                                                                 "rep2"]


@pytest.mark.parametrize("args, first", [
    (("project", "--help"), "usage: pyflic project init"),
    (("project", "init", "--help"), "usage: pyflic project init"),
    (("project", "create", "--help"), "usage: pyflic project create"),
])
def test_each_command_says_what_it_does(args, first):
    done = _run(*args)
    assert done.returncode == 0 and done.stdout.startswith(first)
    if args[-2] != "project":
        for part in ("What it is for:", "What it needs:", "What it writes:",
                     "--commit", "LABHUB_PERSON"):
            assert part in done.stdout, part
