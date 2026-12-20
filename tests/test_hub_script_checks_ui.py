"""The Hub checks a script before Run starts it (the Lab Hub's batch plan,
decision 3; pyFLIC's D14 and D16, the window's half).

A script with a mistake is refused in a box naming each problem, and nothing
starts: before, a mistyped step ran as "[Skip] Unknown action" and the run
read as a success.  The Script Editor's number boxes keep to each
parameter's range.

Headless, on a small synthetic recording.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base.hub import AnalysisHubWindow  # noqa: E402
from pyflic.base.project import create_project_file  # noqa: E402

CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}
GLOBAL = {"chamber_layout": "two_well", "transform_licks": False,
          "params": {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
                     "tasting_maximum": 4, "feeding_event_link_gap": 2,
                     "samples_per_second": 5, "correct_for_dual_feeding": False}}
MEMBER_SCRIPTS = [{"name": "typo", "steps": [{"action": "load"},
                                             {"action": "basic_analysys"}]},
                  {"name": "fine", "steps": [{"action": "feeding_csv"}]}]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    """Every message box answers at once and is recorded as (kind, title, text)."""
    seen: list[tuple[str, str, str]] = []

    def answering(kind, reply):
        def call(_parent, title, text, *args, **kwargs):
            seen.append((kind, str(title), str(text)))
            return reply
        return staticmethod(call)

    for kind in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, kind, answering(kind, QMessageBox.StandardButton.Ok))
    monkeypatch.setattr(QMessageBox, "question",
                        answering("question", QMessageBox.StandardButton.Discard))
    return seen


def _write_csv(directory: Path, *, minutes: float = 2.0) -> None:
    n = int(minutes * 60 * 5)
    rng = np.random.default_rng(1)
    cols: dict[str, object] = {"Sample": np.arange(1, n + 1), "Seconds": np.arange(n) / 5.0}
    for w in range(1, 13):
        cols[f"W{w}"] = np.round(rng.normal(0.0, 0.3, size=n), 3)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_csv(directory / "DFM1_0.csv", index=False)


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@pytest.fixture
def hub(app, tmp_path, boxes):
    root = tmp_path / "proj"
    _write_csv(root / "run1" / "data")
    (root / "run1" / "flic_config.yaml").write_text(yaml.safe_dump(
        {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}], "scripts": MEMBER_SCRIPTS},
        sort_keys=False), encoding="utf-8")
    create_project_file(str(root), name="proj", design={"global": dict(GLOBAL)})
    payload = yaml.safe_load((root / "project.yaml").read_text(encoding="utf-8"))
    payload["scripts"].append({"name": "nightly", "steps": [
        {"action": "run_all_analyses", "report": True}]})
    (root / "project.yaml").write_text(yaml.safe_dump(payload, sort_keys=False),
                                       encoding="utf-8")
    window = AnalysisHubWindow(target=str(root))
    yield window
    window.close()


def _pick(combo, name: str) -> None:
    index = combo.findText(name)
    assert index >= 0, [combo.itemText(i) for i in range(combo.count())]
    combo.setCurrentIndex(index)


def test_run_refuses_an_experiment_script_with_a_mistake_before_it_starts(
        hub, boxes, monkeypatch):
    hub.experiment = _quiet(hub.project.load_member, "run1")
    hub.experiment_name = "run1"
    hub.refresh()
    started: list[str] = []
    monkeypatch.setattr(hub, "_start_on_member", lambda _run, label, *_a, **_kw:
                        started.append(label))
    _pick(hub.experiment_script, "typo")
    hub._run_experiment_script()
    assert started == []
    warned = [text for kind, _title, text in boxes if kind == "warning"]
    assert len(warned) == 1 and "'typo'" in warned[0] and "basic_analysys" in warned[0]

    boxes.clear()
    _pick(hub.experiment_script, "fine")
    hub._run_experiment_script()
    assert started == ["Experiment Script 'fine'"] and boxes == []


def test_run_refuses_a_project_script_with_a_mistake_before_it_starts(
        hub, boxes, monkeypatch):
    started: list[str] = []
    monkeypatch.setattr(hub, "_start", lambda _task, label, *_a, **_kw:
                        started.append(label))
    _pick(hub.project_script, "nightly")
    hub._run_project_script()
    assert started == []
    warned = [text for kind, _title, text in boxes if kind == "warning"]
    assert len(warned) == 1 and "'nightly'" in warned[0] and "report" in warned[0]

    boxes.clear()
    _pick(hub.project_script, "batch")
    hub._run_project_script()
    assert started == ["Project Script 'batch'"] and boxes == []


def test_the_editors_number_boxes_keep_to_each_parameters_range(app, tmp_path):
    """A box from -1,000,000 to 1,000,000 let the editor write binsize: 0.0."""
    from pyflic.base.script_editor.actions import get_action
    from pyflic.base.script_editor.window import ScriptEditorWindow

    config = tmp_path / "flic_config.yaml"
    config.write_text(yaml.safe_dump({"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}],
                                      "scripts": [{"name": "s", "steps": [
                                          {"action": "bootstrap"}]}]}), encoding="utf-8")
    window = ScriptEditorWindow(str(config))
    try:
        inspector = window._inspector
        boxes = {}
        for action in ("bootstrap", "binned_csv", "plot_moving_window"):
            act = get_action(action)
            for p in act.params:
                if p.type in ("int", "float"):
                    widget, _get, _set = inspector._build_field(p, {})
                    boxes[(action, p.key)] = (widget.minimum(), widget.maximum())
        assert boxes[("bootstrap", "n_boot")][0] == 1
        assert boxes[("bootstrap", "ci")] == pytest.approx((0.01, 0.999))
        assert boxes[("bootstrap", "seed")][0] == 0
        assert boxes[("binned_csv", "binsize")] == (0.5, 600.0)
        assert boxes[("plot_moving_window", "window")][0] == 0.5
    finally:
        window._dirty = False
        window.close()


def test_the_inspector_lists_what_the_step_card_lists(app, tmp_path):
    """The form and the card agree: everything a run refuses, in both."""
    from pyflic.base.script_editor.actions import validation_issues
    from pyflic.base.script_editor.window import ScriptEditorWindow

    steps = [{"action": "binned_csv", "bin_size": 5},
             {"action": "plot_binned", "metric": "Licks", "mode": "sum"},
             {"action": "bootstrap", "n_boot": 0}]
    config = tmp_path / "flic_config.yaml"
    config.write_text(yaml.safe_dump({"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}],
                                      "scripts": [{"name": "s", "steps": steps}]}),
                      encoding="utf-8")
    window = ScriptEditorWindow(str(config))
    try:
        inspector = window._inspector
        for step in steps:
            inspector.show_step(dict(step))
            issues = validation_issues(step, experiment_type=inspector._experiment_type)
            assert issues, step
            shown = inspector._val_lbl.text()
            assert not inspector._val_lbl.isHidden()
            for issue in issues:
                assert issue in shown, (issue, shown)
    finally:
        window._dirty = False
        window.close()
