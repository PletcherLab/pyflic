"""The Hub's members table: right-click a member for Edit…, All settings…,
QC viewer… and Open folder.  Headless, on tiny synthetic recordings."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import matplotlib

matplotlib.use("Agg")

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication, QMenu

from pyflic.base import qc_viewer
from pyflic.base.hub import AnalysisHubWindow

CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}


def _recording(folder: Path) -> None:
    n = 600
    rng = np.random.default_rng(1)
    cols: dict[str, object] = {
        "Sample": np.arange(1, n + 1),
        "Seconds": np.arange(n) / 5.0,
    }
    for w in range(1, 13):
        cols[f"W{w}"] = np.round(rng.normal(0.0, 0.3, size=n), 3)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(folder / "data" / "DFM1_0.csv", index=False)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def hub(app, tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "project.yaml").write_text(
        yaml.safe_dump(
            {"name": "proj", "design": {"global": {"exclusion_group": "general"}}}
        )
    )
    for name in ("alpha", "beta"):
        _recording(root / name)
        (root / name / "flic_config.yaml").write_text(
            yaml.safe_dump(
                {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]}, sort_keys=False
            )
        )
    ## A recording with no config: a blocked row that is not a Member.
    _recording(root / "gamma")
    window = AnalysisHubWindow(target=str(root))
    assert window.project is not None
    yield window
    window.close()


def _row(hub, name: str) -> int:
    table = hub.project_table
    return next(r for r in range(table.rowCount()) if table.item(r, 0).text() == name)


def _right_click(hub, monkeypatch, name: str, choose: str | None = None):
    """Right-click *name*'s row; returns the menu's (text, enabled) list.
    *choose* names the item the user clicks, if any."""
    table = hub.project_table
    point = table.visualItemRect(table.item(_row(hub, name), 0)).center()
    seen: list[tuple[str, bool]] = []

    def fake_exec(menu, *_args):
        seen.extend((a.text(), a.isEnabled()) for a in menu.actions())
        return next((a for a in menu.actions() if a.text() == choose), None)

    monkeypatch.setattr(QMenu, "exec", fake_exec)
    hub._project_table_menu(point)
    return seen


def test_the_menu_has_four_items_in_order(hub, monkeypatch):
    items = _right_click(hub, monkeypatch, "alpha")
    assert items == [
        ("Edit…", True),
        ("All settings…", True),
        ("QC viewer…", True),
        ("Open folder", True),
    ]


def test_empty_space_shows_no_menu(hub, monkeypatch):
    called = []
    monkeypatch.setattr(QMenu, "exec", lambda *a: called.append(a))
    hub._project_table_menu(QPoint(5, hub.project_table.viewport().height() - 2))
    assert called == []


def test_edit_opens_the_experiment_editor_on_that_row(hub, monkeypatch):
    """Its About, design and chamber map: the Member configs dialog's Edit…,
    and what Create member's Edit config… opens."""
    opened, settings = [], []
    monkeypatch.setattr(hub, "_open_experiment_editor_on", opened.append)
    monkeypatch.setattr(hub, "_open_config_editor_on", settings.append)
    ## beta is neither selected nor loaded.
    _right_click(hub, monkeypatch, "beta", choose="Edit…")
    assert [Path(p) for p in opened] == [
        Path(hub.project.member_dir("beta")) / "flic_config.yaml"
    ]
    assert settings == []


def test_all_settings_opens_the_config_editor_on_that_row(hub, monkeypatch):
    opened, about = [], []
    monkeypatch.setattr(hub, "_open_config_editor_on", opened.append)
    monkeypatch.setattr(hub, "_open_experiment_editor_on", about.append)
    _right_click(hub, monkeypatch, "beta", choose="All settings…")
    assert [Path(p) for p in opened] == [
        Path(hub.project.member_dir("beta")) / "flic_config.yaml"
    ]
    assert about == []


def test_open_folder_opens_the_rows_folder(hub, monkeypatch):
    opened = []
    monkeypatch.setattr(hub, "_open_externally", lambda p: opened.append(p) or True)
    _right_click(hub, monkeypatch, "beta", choose="Open folder")
    assert opened == [Path(hub.project.member_dir("beta"))]


def test_qc_viewer_for_a_member_that_is_not_loaded_opens_on_its_folder(
    hub, monkeypatch
):
    shown = []
    monkeypatch.setattr(qc_viewer.MainWindow, "show", lambda self: shown.append(self))
    loaded = object()
    hub.experiment, hub.experiment_name = loaded, "alpha"
    _right_click(hub, monkeypatch, "beta", choose="QC viewer…")
    try:
        assert shown == [hub._qc]
        assert hub._qc._experiment_dir == Path(hub.project.member_dir("beta"))
        assert hub._qc._exp is None
        assert hub.experiment is loaded and hub.experiment_name == "alpha"
    finally:
        hub._qc.close()


def test_qc_viewer_for_the_loaded_member_hands_it_over(hub, monkeypatch):
    called = []
    monkeypatch.setattr(hub, "_open_qc_viewer", lambda: called.append(1))
    hub.experiment, hub.experiment_name = object(), "alpha"
    _right_click(hub, monkeypatch, "alpha", choose="QC viewer…")
    assert called == [1]


def test_a_blocked_row_disables_the_qc_viewer_and_a_missing_config(hub, monkeypatch):
    items = dict(_right_click(hub, monkeypatch, "gamma"))
    assert items == {"Edit…": False, "All settings…": False, "QC viewer…": False,
                     "Open folder": True}
