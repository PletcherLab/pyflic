"""The offer to move a loose recording into data/, in the Experiment Editor
and the Analysis Hub.

Headless.  Every recording is made in pytest's temporary folder.  The
Experiment Editor offers it in a bar that blocks nothing; the Hub asks when
it is asked to load such a folder.  Nothing moves until a choice is made.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox  # noqa: E402

from pyflic.base import experiment_editor as editor_mod  # noqa: E402
from pyflic.base import filing_offer  # noqa: E402
from pyflic.base import layout  # noqa: E402
from pyflic.base import recording_folder as rf  # noqa: E402
from pyflic.base.experiment_editor import ExperimentEditor  # noqa: E402
from pyflic.base.hub import AnalysisHubWindow  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
PARAMS = {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
          "tasting_maximum": 4, "feeding_event_link_gap": 2, "samples_per_second": 5,
          "correct_for_dual_feeding": False}
CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def told(monkeypatch) -> list[str]:
    """What the message boxes said, instead of a modal box."""
    said: list[str] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind,
                            staticmethod(lambda *args, **_kw: said.append(str(args[2]))
                                         or QMessageBox.StandardButton.Ok))
    return said


def _csv(folder: Path, dfm_id: int = 1, minutes: float = 5.0) -> None:
    """Five samples a second with a feeding bout on every well every minute."""
    n = int(minutes * 60 * 5)
    rng = np.random.default_rng(dfm_id)
    cols: dict[str, object] = {"Sample": np.arange(1, n + 1), "Seconds": np.arange(n) / 5.0}
    for w in range(1, 13):
        sig = rng.normal(0.0, 0.3, size=n)
        for k in range(int(minutes)):
            start = 300 * k + 40 + (w * 7) % 30
            sig[start:start + 8] += 10.0
        cols[f"W{w}"] = np.round(sig, 3)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(folder / f"DFM{dfm_id}_0.csv", index=False)


def _as_pymcu_wrote_it(folder: Path, *, config: bool = True) -> Path:
    """A recording folder with its files loose at the top, and (with
    *config*) the description the Experiment Editor saves beside them."""
    _csv(folder, 1)
    (folder / "Program.txt").write_text((FIXTURES / "Program_v4.txt").read_text())
    (folder / "Messages.csv").write_text("DFM,Date,Time\n")
    (folder / "Baselines.csv").write_text("DFM,Set\n")
    if config:
        (folder / "flic_config.yaml").write_text(yaml.safe_dump(
            {"global": {"transform_licks": False, "params": dict(PARAMS)},
             "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}, sort_keys=False))
    return folder


def _in_data(folder: Path) -> list[str]:
    return sorted(os.listdir(folder / "data"))


RECORDING = ["Baselines.csv", "DFM1_0.csv", "Messages.csv", "Program.txt"]


# ---------------------------------------------------------------------------
# The Experiment Editor: a notice bar
# ---------------------------------------------------------------------------

def _shown(editor: ExperimentEditor) -> bool:
    return not editor.filing_notice.isHidden()


def test_the_notice_shows_only_for_a_loose_recording_without_data(app, tmp_path, told):
    loose = _as_pymcu_wrote_it(tmp_path / "FLICMCU_11_16_2026_09_30", config=False)
    filed = tmp_path / "filed"
    _csv(filed / "data", 1)
    empty = tmp_path / "empty"
    empty.mkdir()
    partly = _as_pymcu_wrote_it(tmp_path / "partly")
    _csv(partly / "data", 2)

    editor = ExperimentEditor(loose)
    try:
        assert _shown(editor)
        text = editor.filing_notice.label.text()
        assert "FLICMCU_11_16_2026_09_30" in text
        assert "pyFLIC reads a recording only from a folder named data" in text
        assert [b.text() for b in (editor.filing_notice.move_button,
                                   editor.filing_notice.new_button,
                                   editor.filing_notice.not_now_button)] == [
            "Move them into data", "Into a new folder…", "Not now"]
        ## The form is filled as it always was: nothing waits on the bar.
        assert [w._id_spin.value() for w in editor._dfm_widgets] == [1]
        for folder in (filed, empty, partly):
            editor.open_path(folder)
            assert not _shown(editor), folder
        editor.open_path(loose)
        assert _shown(editor)
    finally:
        editor.close()
    ## A config opened directly offers for its folder.
    described = _as_pymcu_wrote_it(tmp_path / "described")
    editor = ExperimentEditor(described / "flic_config.yaml")
    try:
        assert _shown(editor)
    finally:
        editor.close()
    assert not (loose / "data").exists()               # nothing moved by itself
    assert told == []


def test_move_them_into_data_moves_the_recording_here(app, tmp_path, told):
    folder = _as_pymcu_wrote_it(tmp_path / "rec", config=False)
    editor = ExperimentEditor(folder)
    try:
        editor.title_edit.setText("Progressive ratio, sucrose")
        editor.filing_notice.move_button.click()
        assert _in_data(folder) == RECORDING
        assert not _shown(editor)
        assert editor.title_edit.text() == "Progressive ratio, sucrose"
        assert editor._current_path == folder / "flic_config.yaml"
        assert editor.data_label.text().startswith("The data has DFM 1.")
        assert editor.started_label.text().startswith("Started 2026-10-12")
        message = editor.statusBar().currentMessage()
        assert message.startswith(f"Moved 4 files into data, in {folder}:")
        assert "Save the description now (File → Save)" in message
        editor.write(folder / "flic_config.yaml", confirm=False)
    finally:
        editor.close()
    assert (folder / "flic_config.yaml").is_file()
    assert layout.classify(folder).status == layout.OK
    assert told == []


def test_into_a_new_folder_carries_on_there(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "FLICMCU_11_16_2026_09_30")
    asked: list[Path] = []
    monkeypatch.setattr(editor_mod, "ask_new_folder_name",
                        lambda _parent, where: asked.append(where) or "rep1")
    editor = ExperimentEditor(folder, person="scott")
    try:
        editor.title_edit.setText("Replicate 1")      # typed, not yet saved
        editor.filing_notice.new_button.click()
        new = tmp_path / "rep1"
        assert asked == [folder]
        assert _in_data(new) == RECORDING
        assert not folder.exists()                     # left empty, so removed
        assert editor._current_path == new / "flic_config.yaml"
        assert str(new) in editor.windowTitle() and "scott" in editor.windowTitle()
        assert editor.statusBar().currentMessage().startswith(
            f"The recording is now in {new}.")
        assert editor.title_edit.text() == "Replicate 1"
        assert not _shown(editor)
        ## The file read moved with it, so a save is not taken for a change
        ## made on disk by another program.
        assert editor._read_path == new / "flic_config.yaml"
        monkeypatch.setattr(editor, "_ask_changed_on_disk",
                            lambda *_a: pytest.fail("asked about a change on disk"))
        assert editor.write(editor._current_path, confirm=False)
    finally:
        editor.close()
    saved = yaml.safe_load((new / "flic_config.yaml").read_text())
    assert saved["about"]["title"] == "Replicate 1"
    assert saved["dfms"][0]["chambers"][1] == "Ctrl"
    assert told == []


def test_a_new_folder_cancelled_or_not_now_changes_nothing(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "rec")
    before = sorted(os.listdir(folder))
    monkeypatch.setattr(editor_mod, "ask_new_folder_name", lambda *_a: None)
    editor = ExperimentEditor(folder)
    try:
        editor.filing_notice.new_button.click()
        assert sorted(os.listdir(folder)) == before
        assert _shown(editor)
        editor.filing_notice.not_now_button.click()
        assert not _shown(editor)
        assert sorted(os.listdir(folder)) == before
        assert sorted(os.listdir(tmp_path)) == ["rec"]
    finally:
        editor.close()


def test_the_new_folders_name_is_refused_while_it_is_taken(app, tmp_path):
    folder = _as_pymcu_wrote_it(tmp_path / "FLICMCU_11_16_2026_09_30")
    (tmp_path / "taken").mkdir()
    dialog = filing_offer.NewFolderDialog(folder)
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    try:
        ## It starts as the folder's own name, which is taken by definition.
        assert dialog.name_edit.text() == "FLICMCU_11_16_2026_09_30"
        assert not ok.isEnabled()
        assert dialog.problem_label.text().startswith(
            "“FLICMCU_11_16_2026_09_30” is this folder's own name.")
        dialog.name_edit.setText("taken")
        assert not ok.isEnabled()
        assert "There is already a folder or file named “taken”" in dialog.problem_label.text()
        dialog.accept()
        assert dialog.result() != dialog.DialogCode.Accepted
        dialog.name_edit.setText("FLICMCU_11_16_2026_09_30 PR sucrose rep1")
        assert ok.isEnabled() and dialog.problem_label.text() == ""
    finally:
        dialog.close()


def test_a_move_that_fails_part_way_is_reported_in_the_editor(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "rec")
    real = os.rename

    def rename(source, destination):
        if os.path.basename(source) == "Messages.csv":
            raise PermissionError(13, "Permission denied")
        real(source, destination)

    monkeypatch.setattr(rf.os, "rename", rename)
    editor = ExperimentEditor(folder)
    try:
        editor.filing_notice.move_button.click()
        assert not _shown(editor)
    finally:
        editor.close()
    ## The DFM files move first, then Program.txt, Messages.csv, Baselines.csv.
    assert _in_data(folder) == ["DFM1_0.csv", "Program.txt"]
    assert {"Messages.csv", "Baselines.csv", "flic_config.yaml"} <= set(os.listdir(folder))
    assert len(told) == 1
    assert told[0].startswith("The move stopped at Messages.csv: Permission denied")
    data = os.path.join("rec", "data")          # said as the system writes a path
    assert (f"Moved: DFM1_0.csv → {os.path.join(data, 'DFM1_0.csv')}, "
            f"Program.txt → {os.path.join(data, 'Program.txt')}.") in told[0]
    assert (f"Not moved, still where they were in {folder}: Messages.csv, "
            "Baselines.csv.") in told[0]


# ---------------------------------------------------------------------------
# The Analysis Hub: a question, then the load
# ---------------------------------------------------------------------------

def _finish(hub) -> None:
    """Wait for the worker, then deliver the result it queued."""
    worker = hub._worker
    assert worker is not None and worker.wait(120000)
    for _ in range(20):
        QApplication.processEvents()


def _answer(monkeypatch, choice: str, name: str | None = None) -> list[str]:
    asked: list[str] = []
    monkeypatch.setattr(AnalysisHubWindow, "_ask_filing",
                        lambda self, path: asked.append(path) or choice)
    monkeypatch.setattr(AnalysisHubWindow, "_ask_new_folder_name",
                        lambda self, path: name)
    return asked


def test_the_hub_offers_and_loads_the_recording_once_moved(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "alone")
    asked = _answer(monkeypatch, filing_offer.HERE)
    hub = AnalysisHubWindow(target=str(folder))
    try:
        assert asked == [str(folder)]
        assert _in_data(folder) == RECORDING
        assert f"[file] Moved 4 files into data, in {folder}" in hub.log.toPlainText()
        _finish(hub)
        assert hub.experiment is not None
        assert Path(hub.experiment.experiment_dir) == folder
        assert hub.experiment_name == "alone"
    finally:
        hub.close()
    assert told == []


def test_the_hub_loads_from_the_new_folder(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "FLICMCU_11_16_2026_09_30")
    _answer(monkeypatch, filing_offer.NEW, "rep1")
    hub = AnalysisHubWindow(target=str(folder))
    new = tmp_path / "rep1"
    try:
        assert _in_data(new) == RECORDING
        assert not folder.exists()
        assert f"[file] The recording is now in {new}." in hub.log.toPlainText()
        _finish(hub)
        assert Path(hub.experiment.experiment_dir) == new
        assert hub.experiment_name == "rep1"
    finally:
        hub.close()


@pytest.mark.parametrize("choice, name", [(filing_offer.NOTHING, None),
                                          (filing_offer.NEW, None)])
def test_not_now_in_the_hub_moves_nothing_and_loads_nothing(app, tmp_path, told, monkeypatch,
                                                           choice, name):
    folder = _as_pymcu_wrote_it(tmp_path / "alone")
    before = sorted(os.listdir(folder))
    _answer(monkeypatch, choice, name)
    hub = AnalysisHubWindow(target=str(folder))
    try:
        assert hub._worker is None and hub.experiment is None
        assert sorted(os.listdir(folder)) == before
        assert sorted(os.listdir(tmp_path)) == ["alone"]
        assert "Nothing was moved and nothing was loaded." in hub.log.toPlainText()
    finally:
        hub.close()


def test_a_failed_move_in_the_hub_loads_nothing(app, tmp_path, told, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "alone")
    real = os.rename

    def rename(source, destination):
        if os.path.basename(source) == "Program.txt":
            raise PermissionError(13, "Permission denied")
        real(source, destination)

    monkeypatch.setattr(rf.os, "rename", rename)
    _answer(monkeypatch, filing_offer.HERE)
    hub = AnalysisHubWindow(target=str(folder))
    try:
        assert hub._worker is None and hub.experiment is None
    finally:
        hub.close()
    assert len(told) == 1 and told[0].startswith("The move stopped at Program.txt")
    assert "Not moved, still where they were in" in told[0]


def test_a_filed_recording_loads_without_a_question(app, tmp_path, told, monkeypatch):
    folder = tmp_path / "filed"
    _as_pymcu_wrote_it(folder)
    rf.file_here(folder)
    asked = _answer(monkeypatch, filing_offer.NOTHING)
    hub = AnalysisHubWindow(target=str(folder))
    try:
        assert asked == []
        _finish(hub)
        assert hub.experiment is not None
    finally:
        hub.close()


def test_the_hubs_question_has_the_three_choices(app, tmp_path, monkeypatch):
    folder = _as_pymcu_wrote_it(tmp_path / "alone")
    box, buttons = filing_offer.filing_question(None, folder)
    assert {choice: b.text() for choice, b in buttons.items()} == {
        filing_offer.HERE: "Move them into data",
        filing_offer.NEW: "Into a new folder…",
        filing_offer.NOTHING: "Not now"}
    assert "pyFLIC reads a recording only from a folder named data" in box.text()
    box.close()
    for wanted, choice in (("Into a new folder…", filing_offer.NEW),
                           ("Not now", filing_offer.NOTHING),
                           ("Move them into data", filing_offer.HERE)):
        monkeypatch.setattr(
            QMessageBox, "exec",
            lambda self, w=wanted: next(b for b in self.buttons() if b.text() == w).click())
        assert filing_offer.ask_filing(None, folder) == choice
    assert not (folder / "data").exists()
