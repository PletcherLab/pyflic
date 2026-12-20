"""The Hub and the Script Editor: what Run runs after a save, one editor per
file, a member that reads its recording's config, and the batch narrative.

The Lab Hub's batch plan (BS-A2), pyFLIC's audit D2, D10, D13 and D21:
- after Save to config the Hub ran the script as it was before;
- a second click on Edit scripts… destroyed the first editor and its unsaved work;
- the Script Editor opened empty on a member that reads its recording's own
  config, and could not save;
- "AI narrative of the batch" had nothing to read after the default script,
  and nothing said so.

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

from PyQt6 import sip  # noqa: E402
from PyQt6.QtWidgets import QApplication, QInputDialog, QMessageBox  # noqa: E402

from pyflic.base.hub import AnalysisHubWindow  # noqa: E402
from pyflic.base.project import create_project_file  # noqa: E402
from pyflic.base.project_jobs import member_text  # noqa: E402

PARAMS = {"feeding_threshold": 5, "feeding_minimum": 5, "tasting_minimum": 1,
          "tasting_maximum": 4, "feeding_event_link_gap": 2, "samples_per_second": 5,
          "correct_for_dual_feeding": False}
CHAMBERS = {1: "Ctrl", 2: "Ctrl", 3: "Exp", 4: "Exp", 5: "Ctrl", 6: "Exp"}
GLOBAL = {"chamber_layout": "two_well", "transform_licks": False, "params": dict(PARAMS)}
HELP = Path(__file__).resolve().parents[1] / "pyflic" / "help" / "content"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    """Every message box answers at once and is recorded as (kind, title, text);
    a question about unsaved work is answered Discard."""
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


def _write_csv(directory: Path, *, minutes: float = 4.0) -> None:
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


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


MEMBER_SCRIPTS = [{"name": "quick", "steps": [{"action": "run_qc"},
                                              {"action": "feeding_csv"}]}]


def _project(tmp_path: Path) -> Path:
    """A Project with the seeded ``batch`` script and one member, ``run1``,
    whose config holds an Experiment Script."""
    root = tmp_path / "proj"
    _write_csv(root / "run1" / "data")
    (root / "run1" / "flic_config.yaml").write_text(yaml.safe_dump(
        {"dfms": [{"id": 1, "chambers": dict(CHAMBERS)}], "scripts": MEMBER_SCRIPTS},
        sort_keys=False), encoding="utf-8")
    create_project_file(str(root), name="proj", design={"global": dict(GLOBAL)})
    return root


def _load(hub, name: str) -> None:
    """Load a member as the Hub's double-click does, without the worker."""
    hub.experiment = _quiet(hub.project.load_member, name)
    hub.experiment_name = name
    hub.refresh()


def _close(hub) -> None:
    for editor in list(getattr(hub, "_script_editors", {}).values()):
        with contextlib.suppress(RuntimeError):
            editor._dirty = False
    hub.close()


@pytest.fixture
def hub(app, tmp_path, boxes):
    window = AnalysisHubWindow(target=str(_project(tmp_path)))
    yield window
    _close(window)


def _menu(combo) -> list[str]:
    return [combo.itemText(i) for i in range(combo.count())]


def _keep_last_step(editor) -> None:
    canvas = editor._canvas
    while canvas._list.count() > 1:
        canvas._delete_item(canvas._list.item(canvas._list.count() - 1))


# ---------------------------------------------------------------------------
# D2: after Save to config, the Hub runs what was saved
# ---------------------------------------------------------------------------

def test_run_script_runs_the_project_script_as_saved(hub, monkeypatch):
    project_file = Path(hub.project.project_directory) / "project.yaml"
    assert [s["action"] for s in hub.project.find_script("batch")["steps"]] == [
        "run_all_analyses", "build_combined_analysis", "project_report",
        "render_publication_figures"]
    hub._open_project_script_editor()
    editor = hub._script_editor
    _keep_last_step(editor)
    editor._save_to_disk()
    assert [s["action"] for s in _yaml(project_file)["scripts"][0]["steps"]] == [
        "run_all_analyses"]

    ran: list[dict] = []
    monkeypatch.setattr("pyflic.base.script_editor.project_runner.run_project_script",
                        lambda project, script, **_kw: ran.append(script))
    monkeypatch.setattr(hub, "_start", lambda task, *_a, **_kw: task())
    hub.project_script.setCurrentIndex(hub.project_script.findText("batch"))
    hub._run_project_script()
    assert [[s["action"] for s in script["steps"]] for script in ran] == [["run_all_analyses"]]


def test_a_project_script_saved_in_the_editor_is_in_the_menu(hub, monkeypatch):
    hub._open_project_script_editor()
    editor = hub._script_editor
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *_a, **_kw: ("nightly", True)))
    editor._on_new_script()
    editor._on_palette_action("project_report")
    editor._save_to_disk()
    assert "nightly" in _menu(hub.project_script)
    assert hub.project.find_script("nightly")["steps"] == [{"action": "project_report",
                                                             "ai_summary": False}]


def test_the_loaded_members_scripts_follow_the_save(hub):
    _load(hub, "run1")
    loaded = hub.experiment
    assert "quick" in _menu(hub.experiment_script)
    hub._open_script_editor()
    editor = hub._script_editor
    _keep_last_step(editor)
    editor._save_to_disk()

    ## The member stays loaded, and Run runs the script as saved.
    assert hub.experiment is loaded
    assert hub._find_experiment_script("quick")["steps"] == [{"action": "run_qc"}]
    ## A Project Script's run_in_experiments reads the Project's copy of the
    ## member's config: that follows the save too.
    held = [s for s in hub.project.configs["run1"]["scripts"] if s["name"] == "quick"]
    assert [s["steps"] for s in held] == [[{"action": "run_qc"}]]


def test_the_menu_keeps_the_script_that_was_picked(hub, monkeypatch):
    hub._open_project_script_editor()
    editor = hub._script_editor
    monkeypatch.setattr(QInputDialog, "getText",
                        staticmethod(lambda *_a, **_kw: ("nightly", True)))
    editor._on_new_script()
    editor._on_palette_action("project_report")
    editor._save_to_disk()
    hub.project_script.setCurrentIndex(hub.project_script.findText("nightly"))
    editor._on_palette_action("validate_design")
    editor._save_to_disk()
    assert hub.project_script.currentText() == "nightly"


# ---------------------------------------------------------------------------
# D10: one editor per file; a second click brings it forward
# ---------------------------------------------------------------------------

def test_a_second_click_brings_the_open_editor_forward(app, hub, boxes):
    hub._open_project_script_editor()
    first = hub._script_editor
    first._on_palette_action("validate_design")
    assert first._dirty
    hub._open_project_script_editor()
    app.processEvents()
    assert hub._script_editor is first
    assert not sip.isdeleted(first) and first.isVisible() and first._dirty
    assert boxes == []


def test_a_members_editor_and_the_projects_are_two_windows(app, hub):
    _load(hub, "run1")
    hub._open_project_script_editor()
    project_editor = hub._script_editor
    hub._open_script_editor()
    member_editor = hub._script_editor
    assert member_editor is not project_editor
    assert member_editor._config_path.name == "flic_config.yaml"
    assert not sip.isdeleted(project_editor) and project_editor.isVisible()


def test_a_closed_editor_is_opened_afresh(app, hub):
    hub._open_project_script_editor()
    first = hub._script_editor
    first.close()
    app.processEvents()
    hub._open_project_script_editor()
    assert hub._script_editor is not first
    assert hub._script_editor.isVisible()


def test_closing_the_hub_asks_about_an_editors_unsaved_work(app, tmp_path, monkeypatch):
    asked: list[str] = []
    answer = {"value": QMessageBox.StandardButton.Cancel}

    def question(_parent, title, _text, *_a, **_kw):
        asked.append(str(title))
        return answer["value"]

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    hub = AnalysisHubWindow(target=str(_project(tmp_path)))
    closed = False
    try:
        hub._open_project_script_editor()
        editor = hub._script_editor
        editor._on_palette_action("validate_design")

        assert hub.close() is False
        assert asked == ["Unsaved changes"]
        assert not sip.isdeleted(editor) and editor.isVisible() and editor._dirty

        answer["value"] = QMessageBox.StandardButton.Discard
        closed = hub.close()
        assert closed is True
    finally:
        if not closed:
            _close(hub)


# ---------------------------------------------------------------------------
# D13: a member that reads its recording's own config
# ---------------------------------------------------------------------------

def test_a_member_reading_its_recordings_config_says_where_its_scripts_go(
        app, tmp_path, boxes):
    recording = tmp_path / "filed" / "run1"
    _write_csv(recording / "data")
    (recording / "flic_config.yaml").write_text(yaml.safe_dump(
        {"global": dict(GLOBAL), "dfms": [{"id": 1, "chambers": dict(CHAMBERS)}]},
        sort_keys=False), encoding="utf-8")
    before = (recording / "flic_config.yaml").read_bytes()
    root = tmp_path / "proj"
    member = root / "M1"
    member.mkdir(parents=True)
    (member / "flic_member.yaml").write_text(
        member_text(recording / "flic_config.yaml", recording / "data", member),
        encoding="utf-8")
    create_project_file(str(root), name="proj")

    hub = AnalysisHubWindow(target=str(root))
    try:
        _load(hub, "M1")
        hub._open_script_editor()
        assert getattr(hub, "_script_editor", None) is None
        assert [kind for kind, _title, _text in boxes] == ["information"]
        text = boxes[0][2]
        assert "experiment_scripts:" in text and str(recording / "flic_config.yaml") in text
        assert not (member / "flic_config.yaml").exists()
        assert (recording / "flic_config.yaml").read_bytes() == before
    finally:
        _close(hub)


# ---------------------------------------------------------------------------
# D21: the batch narrative says what it needs
# ---------------------------------------------------------------------------

def test_beside_the_batch_narrative_box_it_says_what_the_box_needs(hub):
    hint = hub.batch_narrative_hint
    assert not hint.isHidden()
    assert "generate_ai_narrative" in hint.text()
    assert "batch" in hint.text()


def _section(page: str, heading: str) -> str:
    text = (HELP / page).read_text(encoding="utf-8")
    start = text.index(heading)
    end = text.find("\n## ", start + len(heading))
    return text[start:end if end >= 0 else None]


def test_the_help_says_the_default_batch_script_leaves_the_narrative_nothing():
    section = _section("scripts-batch.md", "## AI narrative of the batch")
    assert "`batch` script" in section
    assert "generate_ai_narrative" in section and "build_combined_analysis" in section


# ---------------------------------------------------------------------------
# D20: skip_analyzed runs a stale member again, and the help says so
# ---------------------------------------------------------------------------

def test_the_help_says_skip_analyzed_runs_a_stale_member_again():
    row = next(line for line in _section("scripts-actions.md", "## Project actions")
               .splitlines() if line.startswith("| `run_all_analyses`"))
    assert "stale or not" not in row
    assert "re-run needed" in row
