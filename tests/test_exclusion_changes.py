"""A run uses remove_chambers.csv as it stands, and keeps its reasons (ADR-0033).

Exclusions are applied when a member is loaded.  The Hub handed its loaded
member to the QC Viewer, the viewer saved new exclusions to the file, and Run
analysis on the member loaded before the save applied the old list: the
results and the report's "Chambers left out of the results" both named
chambers the file no longer listed.  The viewer's save also erased every note
in the group, and its Auto Filter replaced the hand ticks with its own.

Headless, on a small synthetic recording.
"""

from __future__ import annotations

import contextlib
import csv
import io
import os
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication  # noqa: E402

from pyflic.base import exclusions as excl  # noqa: E402
from pyflic.base import qc_viewer  # noqa: E402
from pyflic.base import selections as sel  # noqa: E402
from pyflic.base.hub import AnalysisHubWindow  # noqa: E402
from pyflic.base.pdf_report import _exclusion_frame  # noqa: E402
from pyflic.base.project import Project  # noqa: E402
from pyflic.base.yaml_config import load_experiment_yaml  # noqa: E402

PARAMS = {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
          "tasting_maximum": 4, "feeding_event_link_gap": 2, "samples_per_second": 5,
          "correct_for_dual_feeding": False}
CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}
GLOBAL = {"transform_licks": False, "params": dict(PARAMS), "exclusion_group": "general"}


def _write_csv(directory: Path, *, minutes: float = 10.0) -> None:
    """Five samples a second with a feeding bout on every well every minute."""
    n = int(minutes * 60 * 5)
    rng = np.random.default_rng(1)
    cols: dict[str, object] = {"Sample": np.arange(1, n + 1), "Seconds": np.arange(n) / 5.0}
    for w in range(1, 13):
        sig = rng.normal(0.0, 0.3, size=n)
        for k in range(int(minutes)):
            start = 300 * k + 40 + (w * 7) % 30
            sig[start:start + 8] += 10.0 + rng.normal(0, 0.5, size=8)
        cols[f"W{w}"] = np.round(sig, 3)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(directory / "DFM1_0.csv", index=False)


def _standalone(root: Path) -> Path:
    _write_csv(root / "data")
    (root / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": dict(GLOBAL), "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]},
        sort_keys=False))
    return root


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "project.yaml").write_text(yaml.safe_dump(
        {"name": "proj", "design": {"global": dict(GLOBAL)}}, sort_keys=False))
    _write_csv(root / "run1" / "data")
    (root / "run1" / "flic_config.yaml").write_text(yaml.safe_dump(
        {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}, sort_keys=False))
    return root


def _write_rows(directory: Path, rows) -> None:
    """remove_chambers.csv with *rows* of ``(group, dfm, chamber, note)``."""
    with (directory / "remove_chambers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "dfm_id", "chamber", "note"])
        writer.writerows(rows)


def _rows(directory: Path) -> list[tuple[str, int, int, str]]:
    with (directory / "remove_chambers.csv").open(newline="", encoding="utf-8") as f:
        return [(r["group"], int(r["dfm_id"]), int(r["chamber"]), r["note"])
                for r in csv.DictReader(f)]


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _load(root: Path, **kwargs):
    return _quiet(load_experiment_yaml, root, parallel=False, use_disk_cache=False,
                  **kwargs)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------------------
# The file: a save keeps the reasons of the chambers it keeps
# ---------------------------------------------------------------------------

def test_a_save_keeps_the_notes_of_the_chambers_it_keeps(tmp_path):
    _write_rows(tmp_path, [("general", 2, 12, "fly died"),
                           ("general", 3, 4, "drifting baseline"),
                           ("general", 3, 7, "drifting baseline"),
                           ("other", 3, 4, "its own reason")])
    ## A save with no notes (the QC Viewer's): chamber 7 dropped, 9 added.
    excl.write_exclusions(tmp_path, "general", {2: [12], 3: [4, 9]})
    assert _rows(tmp_path) == [("other", 3, 4, "its own reason"),
                               ("general", 2, 12, "fly died"),
                               ("general", 3, 4, "drifting baseline"),
                               ("general", 3, 9, "")]
    ## A note given wins, a blank one included; the others are kept.
    excl.write_exclusions(tmp_path, "general", {2: [12], 3: [4, 9]},
                          {(2, 12): "", (3, 9): "noisy"})
    assert _rows(tmp_path)[1:] == [("general", 2, 12, ""),
                                   ("general", 3, 4, "drifting baseline"),
                                   ("general", 3, 9, "noisy")]


def test_read_applied_merges_the_groups_and_takes_the_first_note(tmp_path):
    _write_rows(tmp_path, [("general", 1, 2, ""), ("general", 1, 3, "fly died"),
                           ("dead", 1, 2, "stuck in food"), ("dead", 1, 3, "later"),
                           ("unused", 1, 6, "not applied")])
    chambers, notes = excl.read_applied(tmp_path, ["general", "dead"])
    assert chambers == {1: [2, 3]}
    assert notes == {(1, 2): "stuck in food", (1, 3): "fly died"}


# ---------------------------------------------------------------------------
# The experiment: what its load read, and whether the file has moved since
# ---------------------------------------------------------------------------

def test_a_load_records_what_it_read_and_each_excluded_treatment(tmp_path):
    root = _standalone(tmp_path / "alone")
    _write_rows(root, [("general", 1, 2, "fly died"), ("general", 1, 3, "")])
    exp = _load(root)
    assert exp.excluded_chambers == {1: [2, 3]}
    assert exp.exclusions_read == {1: [2, 3]}
    assert exp.exclusion_notes == {(1, 2): "fly died"}
    assert exp.excluded_treatments == {(1, 2): "Ctrl", (1, 3): "Exp"}
    assert exp.exclusions_changed() is None


def test_a_changed_file_is_named_and_the_experiment_loaded_again(tmp_path):
    root = _standalone(tmp_path / "alone")
    _write_rows(root, [("general", 1, 2, "fly died"), ("general", 1, 3, "")])
    exp = _load(root)

    ## Only a note changed: the same chambers, so the same experiment, with
    ## the note re-read for the report.
    _write_rows(root, [("general", 1, 2, "fly died in food"), ("general", 1, 3, "")])
    same, changed = _quiet(exp.with_exclusions_as_saved)
    assert same is exp and changed is None
    assert exp.exclusion_notes == {(1, 2): "fly died in food"}

    ## A chamber let back in and one added; another DFM's row is not this
    ## experiment's and changes nothing.
    _write_rows(root, [("general", 1, 2, "fly died"), ("general", 1, 5, "noisy"),
                       ("general", 9, 1, "")])
    assert exp.exclusions_changed() == (
        "now excluded: DFM 1 chamber 5; no longer excluded: DFM 1 chamber 3")
    fresh, changed = _quiet(exp.with_exclusions_as_saved)
    assert fresh is not exp
    assert changed == exp.exclusions_changed()
    assert fresh.excluded_chambers == {1: [2, 5]}
    assert fresh.exclusion_notes == {(1, 2): "fly died", (1, 5): "noisy"}
    assert {tc.chamber_index for t in fresh.design.treatments.values()
            for tc in t.chambers} == {1, 3, 4, 6}
    assert fresh.exclusions_changed() is None


def test_a_load_that_applied_no_group_is_never_reloaded(tmp_path):
    root = _standalone(tmp_path / "alone")
    _write_rows(root, [("general", 1, 2, "")])
    exp = _load(root, exclusion_group=None)
    assert exp.exclusions_read is None
    _write_rows(root, [("general", 1, 4, "")])
    assert exp.exclusions_changed() is None
    assert _quiet(exp.with_exclusions_as_saved) == (exp, None)


# ---------------------------------------------------------------------------
# The Hub: a run on the loaded member uses the file as it stands
# ---------------------------------------------------------------------------

def _finish(hub) -> None:
    worker = hub._worker
    assert worker is not None and worker.wait(120000)
    for _ in range(20):
        QApplication.processEvents()


def test_the_hub_runs_on_the_member_as_its_file_stands(app, tmp_path):
    root = _project(tmp_path)
    member = root / "run1"
    _write_rows(member, [("general", 1, 2, "fly died"), ("general", 1, 3, "")])
    hub = AnalysisHubWindow(target=str(root))
    try:
        hub._project_row_activated(hub.project_table.item(0, 0))
        _finish(hub)
        loaded = hub.experiment
        assert loaded.excluded_chambers == {1: [2, 3]}

        seen: list[dict] = []

        def fake_run(exp, script, context=None):
            seen.append(dict(exp.excluded_chambers))
            return []

        with mock.patch("pyflic.base.script_editor.runner.run_experiment_script",
                        fake_run):
            ## Nothing changed: the loaded member runs as it is.
            hub._run_selection(sel.ANALYSES)
            _finish(hub)
            assert seen == [{1: [2, 3]}] and hub.experiment is loaded
            assert "[exclusions]" not in hub.log.toPlainText()

            ## The file changed under it (a QC Viewer save): loaded again,
            ## said in the log, and the Hub keeps the new one.
            _write_rows(member, [("general", 1, 2, "fly died"), ("general", 1, 5, "")])
            hub._run_selection(sel.ANALYSES)
            _finish(hub)
            assert seen[-1] == {1: [2, 5]}
            assert hub.experiment is not loaded
            assert hub.experiment.excluded_chambers == {1: [2, 5]}
            assert ("remove_chambers.csv has changed since it was loaded (now "
                    "excluded: DFM 1 chamber 5; no longer excluded: DFM 1 chamber 3)"
                    ) in hub.log.toPlainText()
    finally:
        hub.close()


# ---------------------------------------------------------------------------
# The QC Viewer: Auto Filter adds to the hand ticks, a save keeps the notes
# ---------------------------------------------------------------------------

def test_auto_filter_adds_to_the_hand_ticks_and_a_save_keeps_their_notes(
        app, tmp_path, monkeypatch):
    root = _standalone(tmp_path / "alone")
    _write_rows(root, [("general", 1, 2, "fly died")])
    exp = _load(root, exclusion_group=None)
    win = qc_viewer.MainWindow(root, experiment=exp)
    try:
        assert win._excluded_chambers_by_dfm() == {1: [2]}

        def auto(found):
            frame = pd.DataFrame([{"DFM": 1, "Chamber": c, "Treatment": "Exp",
                                   "Reason": "too few licks"} for c in found])
            monkeypatch.setattr(type(exp), "auto_remove_chambers",
                                lambda self, *a, **k: frame)

        ## The cutoffs pass every chamber: the hand tick stays.
        auto([])
        win._on_auto_filter()
        assert win._excluded_chambers_by_dfm() == {1: [2]}
        assert "already ticked stay ticked" in win.statusBar().currentMessage()

        ## They remove chamber 4: added beside it, not in its place.
        auto([4])
        win._on_auto_filter()
        assert win._excluded_chambers_by_dfm() == {1: [2, 4]}
        assert win.statusBar().currentMessage().startswith(
            "Auto filter: 1 chamber(s) marked excluded.")

        win._save_exclusions_to_file()
        assert _rows(root) == [("general", 1, 2, "fly died"), ("general", 1, 4, "")]
    finally:
        win.close()


# ---------------------------------------------------------------------------
# The reports: the reason is the row's note, beside the chamber's treatment
# ---------------------------------------------------------------------------

def test_the_member_report_names_each_hand_exclusions_reason_and_treatment(tmp_path):
    root = _standalone(tmp_path / "alone")
    _write_rows(root, [("general", 1, 2, "fly died"), ("general", 1, 3, "")])
    frame = _exclusion_frame(_load(root))
    assert frame[["DFM", "Chamber", "Treatment", "Source", "Reason"]].values.tolist() == [
        [1, 2, "Ctrl", "by hand", "fly died (remove_chambers.csv, group 'general')"],
        [1, 3, "Exp", "by hand", "remove_chambers.csv, group 'general'"],
    ]


def test_the_project_report_names_each_hand_exclusions_reason(tmp_path):
    root = _project(tmp_path)
    _write_rows(root / "run1", [("general", 1, 3, ""), ("general", 1, 2, "fly died")])
    table = Project(root).aggregated_exclusions()
    assert table[["DFM", "Chamber", "Source", "Note"]].values.tolist() == [
        [1, 2, "manual", "fly died (group 'general')"],
        [1, 3, "manual", "group 'general'"],
    ]
