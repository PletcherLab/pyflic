"""Filing one recording folder: into data/ here, or into a new folder beside it.

Qt-free.  Every folder is made in pytest's temporary folder.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from pyflic.base import layout
from pyflic.base import recording_folder as rf

#: What LabData counts as the recording, as derived from its code (read-only,
#: /home/scott/GithubLocal/labdata_project, 2026-11-28):
#:
#: * unmoved, ``labdata/adapters/flic.py`` ``instrument_files``: the files at
#:   the folder's top matching ``dfm_files``' rule ``DFM<id>_<part>.csv``
#:   (any case), and ``Program.txt``, ``Messages.csv`` and ``Baselines.csv``;
#: * moved, ``labdata/adapters/pyflic.py`` ``_raw_files``: with no DFM file
#:   at the top, every file under ``data/`` (``files_under(run_folder,
#:   "data")``), and ``labdata/newrun/fromfolder.py`` copies each into the
#:   run's ``data/`` either way.
#:
#: So data/ must end up holding exactly these, and nothing else LabData would
#: then count.  ``DFM_4.csv`` is the loader's older spelling, which LabData's
#: rule does not name: it goes into data/ because the loader reads it only
#: from there.  ``Dfm5_0.csv`` is LabData's (any case) though the loader's
#: exact rule does not read it: it goes into data/ so that LabData still files
#: it.  ``DFM99_0.csv`` is the Environmental Monitor's, a recording file to
#: both.
LABDATA_RECORDING = ["DFM1_0.csv", "DFM1_1.csv", "DFM2_0.csv", "DFM99_0.csv", "Dfm5_0.csv",
                     "Program.txt", "Messages.csv", "Baselines.csv"]
LOADER_ONLY = ["DFM_4.csv"]
IN_DATA = sorted(LABDATA_RECORDING + LOADER_ONLY)

#: Stay at the folder's top (a new folder's top).
AT_TOP = ["experiment_type.yaml", "flic_config.yaml", "remove_chambers.csv", "sidecar.yml"]
#: Into extra_files/, as filing a member puts them.
EXTRA = ["ExpDesign.csv", "notes.txt"]

CONFIG = {"dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _loose(folder: Path, names=("DFM1_0.csv", "DFM2_0.csv", "Program.txt",
                                "Messages.csv", "Baselines.csv"), *, config=True) -> Path:
    """A recording folder as PyMCU writes it, with its config saved beside."""
    for name in names:
        _write(folder / name, f"{name}\n")
    if config:
        _write(folder / "flic_config.yaml", yaml.safe_dump(CONFIG))
    return folder


def _everything(folder: Path) -> Path:
    for name in LABDATA_RECORDING + LOADER_ONLY + EXTRA:
        _write(folder / name, f"{name}\n")
    _write(folder / "flic_config.yaml", yaml.safe_dump(CONFIG))
    _write(folder / "experiment_type.yaml", "name: Mine\n")
    _write(folder / "remove_chambers.csv", "group,dfm_id,chamber,note\n")
    _write(folder / "sidecar.yml", "x: 1\n")
    _write(folder / ".DS_Store")
    _write(folder / "~$book.xlsx")
    _write(folder / "qc" / "report.txt")
    return folder


def _names(folder: Path) -> list[str]:
    return sorted(os.listdir(folder))


# ---------------------------------------------------------------------------
# When it is offered
# ---------------------------------------------------------------------------

def test_a_loose_recording_with_no_data_folder_is_offered(tmp_path):
    folder = _loose(tmp_path / "FLICMCU_11_16_2026_09_30")
    assert rf.why_not(folder) == ""
    assert rf.offered(folder)
    ## Before a description is saved too: the Experiment Editor shows it then.
    bare = _loose(tmp_path / "bare", config=False)
    assert rf.offered(bare)


def test_an_empty_data_folder_counts_as_none(tmp_path):
    folder = _loose(tmp_path / "rec")
    (folder / "data").mkdir()
    assert rf.offered(folder)


@pytest.mark.parametrize("make, why", [
    (lambda f: _write(f / "data" / "DFM1_0.csv"), "already has a data folder"),
    (lambda f: _write(f / "data" / "notes.txt"), "already has a data folder"),
    (lambda f: _write(f / "data"), "a file named data"),
])
def test_a_data_folder_in_use_is_not_offered(tmp_path, make, why):
    folder = _loose(tmp_path / "rec")
    make(folder)
    assert why in rf.why_not(folder)
    assert not rf.offered(folder)


def test_a_filed_recording_or_none_is_not_offered(tmp_path):
    filed = tmp_path / "filed"
    _write(filed / "data" / "DFM1_0.csv")
    _write(filed / "flic_config.yaml", yaml.safe_dump(CONFIG))
    assert not rf.offered(filed)
    ## The Environmental Monitor alone is no recording to file.
    monitor = _loose(tmp_path / "monitor", names=("DFM99_0.csv", "Program.txt"))
    assert not rf.offered(monitor)
    assert not rf.offered(tmp_path / "missing")


def test_a_recording_read_from_elsewhere_is_never_offered(tmp_path):
    named = _loose(tmp_path / "named")
    _write(named / "flic_config.yaml", yaml.safe_dump({**CONFIG, "data_folder": "../run/data"}))
    assert "somewhere else" in rf.why_not(named)
    member = _loose(tmp_path / "member", config=False)
    _write(member / "flic_member.yaml", "config: ../run/flic_config.yaml\n")
    assert not rf.offered(member)


def test_a_folder_that_is_a_shortcut_is_not_offered(needs_symlinks, tmp_path):
    real = _loose(tmp_path / "real")
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    assert "shortcut" in rf.why_not(link)


# ---------------------------------------------------------------------------
# What moves where
# ---------------------------------------------------------------------------

def test_data_holds_exactly_what_labdata_counts_as_the_recording(tmp_path):
    folder = _everything(tmp_path / "rec")
    stamps = {}
    for i, name in enumerate(IN_DATA + EXTRA):
        os.utime(folder / name, (1_700_000_000 + i, 1_700_000_000 + i))
        stamps[name] = (folder / name).stat().st_mtime
    outcome = rf.file_here(folder)
    assert outcome.ok, outcome.describe()
    assert _names(folder / "data") == IN_DATA
    assert _names(folder / "extra_files") == EXTRA
    assert _names(folder) == sorted(
        AT_TOP + [".DS_Store", "~$book.xlsx", "qc", "data", "extra_files"])
    for name in IN_DATA:                        # name, content and time kept
        moved = folder / "data" / name
        assert moved.read_text() == f"{name}\n"
        assert moved.stat().st_mtime == stamps[name]
    ## pyFLIC can now load it, by its own classifier's account.
    assert layout.classify(folder).status == layout.OK


def test_baselines_csv_goes_into_data(tmp_path):
    from pyflic.base.paradigm_state import find_baselines_file

    folder = _loose(tmp_path / "rec")
    rf.file_here(folder)
    assert find_baselines_file(folder / "data") == folder / "data" / "Baselines.csv"
    assert not (folder / "extra_files").exists()


def test_a_member_filed_by_the_project_files_baselines_into_data_too(tmp_path):
    """plan_filing, the Project's filing, already sends Baselines.csv to
    data/: its one difference from this list is a DFM file not spelled in
    the loader's exact case, which it parks in extra_files/."""
    folder = _everything(tmp_path / "member")
    plan = layout.plan_filing(folder)
    into = {os.path.basename(s): os.path.basename(os.path.dirname(d)) for s, d in plan.moves}
    assert into["Baselines.csv"] == "data"
    assert sorted(n for n, where in into.items() if where == "data") == sorted(
        set(IN_DATA) - {"Dfm5_0.csv"})
    assert into["Dfm5_0.csv"] == "extra_files"


@pytest.mark.parametrize("name", [
    "Thumbs.db", "desktop.ini",
    pytest.param("Icon\r", marks=pytest.mark.skipif(
        os.name == "nt", reason="Windows allows no line break in a file's name"))])
def test_a_file_the_file_manager_keeps_for_the_folder_stays(tmp_path, name):
    """Windows Explorer holds Thumbs.db open while it shows the folder, on the
    lab's share too: moving it into extra_files/ failed, and the move stopped
    there.  It, desktop.ini and a Mac's folder icon stay where they are, as a
    hidden file does, in both fillings."""
    folder = _loose(tmp_path / "rec")
    _write(folder / name)
    plan = rf.plan(folder)
    assert name not in [move.name for move in plan.moves]
    assert (name, "a file the computer keeps for the folder") in plan.left
    assert name not in [os.path.basename(s) for s, _d in layout.plan_filing(folder).moves]
    assert rf.file_here(folder).ok and (folder / name).is_file()


def test_with_nothing_chosen_nothing_changes(tmp_path):
    folder = _everything(tmp_path / "rec")
    before = sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))
    assert rf.offered(folder)
    rf.plan(folder)
    rf.plan(folder, "rec2")
    assert sorted(str(p.relative_to(folder)) for p in folder.rglob("*")) == before
    assert not (tmp_path / "rec2").exists()


def test_nothing_is_overwritten(tmp_path):
    folder = _loose(tmp_path / "rec")
    _write(folder / "notes.txt", "new")
    _write(folder / "extra_files" / "notes.txt", "old")
    outcome = rf.file_here(folder)
    assert outcome.ok
    assert (folder / "extra_files" / "notes.txt").read_text() == "old"
    assert (folder / "notes.txt").read_text() == "new"
    assert "notes.txt (extra_files/notes.txt is there already)" in outcome.describe()


def test_a_recording_file_that_is_a_shortcut_moves_nothing(needs_symlinks, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "DFM2_0.csv")
    folder = _loose(tmp_path / "rec", names=("DFM1_0.csv", "Program.txt"))
    (folder / "DFM2_0.csv").symlink_to(elsewhere / "DFM2_0.csv")
    outcome = rf.file_here(folder)
    assert not outcome.ok and not outcome.moved
    assert "DFM2_0.csv is a shortcut" in outcome.describe()
    assert not (folder / "data").exists()
    assert (folder / "DFM1_0.csv").is_file()


def test_a_shortcut_that_is_not_part_of_the_recording_is_left_unfollowed(needs_symlinks,
                                                                         tmp_path):
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "notes.txt", "theirs")
    folder = _loose(tmp_path / "rec")
    (folder / "notes.txt").symlink_to(elsewhere / "notes.txt")
    outcome = rf.file_here(folder)
    assert outcome.ok
    assert (folder / "notes.txt").is_symlink()
    assert (elsewhere / "notes.txt").read_text() == "theirs"


# ---------------------------------------------------------------------------
# Into a new folder
# ---------------------------------------------------------------------------

def test_into_a_new_folder_beside_it(tmp_path):
    folder = _everything(tmp_path / "FLICMCU_11_16_2026_09_30")
    outcome = rf.file_into_new_folder(folder, "2026-11-16 PR sucrose rep1")
    new = tmp_path / "2026-11-16 PR sucrose rep1"
    assert outcome.ok, outcome.describe()
    assert outcome.folder == str(new)
    assert _names(new / "data") == IN_DATA
    assert _names(new / "extra_files") == EXTRA
    assert _names(new) == sorted(AT_TOP + ["data", "extra_files"])
    ## What is never moved keeps the old folder, which is kept and says so.
    assert _names(folder) == [".DS_Store", "qc", "~$book.xlsx"]
    assert not outcome.removed_old
    assert f"The recording is now in {new}." in outcome.describe()
    assert "still holds .DS_Store, qc, ~$book.xlsx, so it was kept" in outcome.describe()
    assert layout.classify(new).status == layout.OK


def test_an_old_folder_left_empty_is_removed(tmp_path):
    folder = _loose(tmp_path / "rec")
    (folder / "data").mkdir()                  # an empty data/ goes along
    outcome = rf.file_into_new_folder(folder, "rec-described")
    assert outcome.ok and outcome.removed_old
    assert not folder.exists()
    assert _names(tmp_path / "rec-described") == ["data", "flic_config.yaml"]
    assert "was left empty and was removed" in outcome.describe()


def test_a_name_that_is_taken_is_refused(tmp_path):
    folder = _loose(tmp_path / "rec")
    (tmp_path / "taken").mkdir()
    ## The default, the folder's own name, is taken by definition.
    assert rf.name_problem(folder, "rec").startswith("“rec” is this folder's own name.")
    assert "named “taken”" in rf.name_problem(folder, "taken")
    outcome = rf.file_into_new_folder(folder, "taken")
    assert not outcome.ok and not outcome.moved
    assert outcome.describe().startswith("Nothing was moved: There is already")
    assert _names(tmp_path / "taken") == []
    assert (folder / "DFM1_0.csv").is_file()


@pytest.mark.parametrize("name", ["", "  ", " rec2", "a/b", "a\\b", "what?", "..", "rec2.",
                                  "CON", "nul.data", "Com1"])
def test_a_name_that_cannot_be_a_folder_is_refused(tmp_path, name):
    folder = _loose(tmp_path / "rec")
    assert rf.name_problem(folder, name)
    assert not rf.file_into_new_folder(folder, name).moved
    assert _names(tmp_path) == ["rec"]


# ---------------------------------------------------------------------------
# A move that fails part-way
# ---------------------------------------------------------------------------

def _failing_at(monkeypatch, name: str) -> None:
    real = os.rename

    def rename(source, destination):
        if os.path.basename(source) == name:
            raise PermissionError(13, "Permission denied")
        real(source, destination)

    monkeypatch.setattr(rf.os, "rename", rename)


def test_a_failed_move_stops_and_says_what_moved_and_what_did_not(tmp_path, monkeypatch):
    folder = _loose(tmp_path / "rec", names=("DFM1_0.csv", "DFM2_0.csv", "DFM3_0.csv",
                                             "Program.txt"))
    _failing_at(monkeypatch, "DFM2_0.csv")
    outcome = rf.file_here(folder)
    assert not outcome.ok
    assert [m.name for m in outcome.moved] == ["DFM1_0.csv"]
    assert [m.name for m in outcome.not_moved] == ["DFM2_0.csv", "DFM3_0.csv", "Program.txt"]
    assert _names(folder / "data") == ["DFM1_0.csv"]
    for name in ("DFM2_0.csv", "DFM3_0.csv", "Program.txt", "flic_config.yaml"):
        assert (folder / name).is_file()           # left exactly where it was
    text = outcome.describe()
    assert text.startswith("The move stopped at DFM2_0.csv: Permission denied")
    ## Said as the system writes a path.
    assert f"Moved: DFM1_0.csv → {os.path.join('rec', 'data', 'DFM1_0.csv')}." in text
    assert (f"Not moved, still where they were in {folder}: DFM2_0.csv, DFM3_0.csv, "
            "Program.txt.") in text
    assert "Nothing was deleted." in text
    assert outcome.folder == str(folder)


def test_a_failed_move_into_a_new_folder_keeps_the_old_one(tmp_path, monkeypatch):
    folder = _loose(tmp_path / "rec", names=("DFM1_0.csv", "Program.txt"))
    _failing_at(monkeypatch, "Program.txt")
    outcome = rf.file_into_new_folder(folder, "rec2")
    assert not outcome.ok and not outcome.removed_old
    assert _names(tmp_path / "rec2" / "data") == ["DFM1_0.csv"]
    assert _names(folder) == ["Program.txt", "flic_config.yaml"]
    assert outcome.folder == str(folder)
    assert "Not moved, still where they were in" in outcome.describe()


def test_a_new_folder_that_cannot_be_made_moves_nothing(tmp_path, monkeypatch):
    folder = _loose(tmp_path / "rec")

    def refuse(_path, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(rf.os, "mkdir", refuse)
    outcome = rf.file_into_new_folder(folder, "rec2")
    assert not outcome.moved
    assert outcome.describe().startswith(
        f"The move stopped at making the new folder {tmp_path / 'rec2'}: Permission denied")
    assert "Nothing was moved." in outcome.describe()
