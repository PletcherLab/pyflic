"""The Script Editor keeps what it is given, and says what it does.

The Lab Hub's batch plan (BS-A2), pyFLIC's audit D9, D17, D22 and D26 to D28:
- the inspector rebuilt a step from the fields it shows, and lost the rest;
- a dimmed palette tile looked exactly like the others;
- the canvas's Name field took a name in use, or none;
- the save wrote the file in place;
- "inherit from UI / script" was said of settings that inherit from neither;
- unused imports.

Headless: the tests drive the panes and the window directly.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base.script_editor.actions import EXPERIMENT_REGISTRY, capabilities_for  # noqa: E402
from pyflic.base.script_editor.inspector import Inspector  # noqa: E402
from pyflic.base.script_editor.palette import Palette  # noqa: E402
from pyflic.base.script_editor.project_actions import PROJECT_REGISTRY  # noqa: E402

TWO = capabilities_for({"chamber_layout": "two_well"})
EDITOR = Path(__file__).resolve().parents[1] / "pyflic" / "base" / "script_editor"
HELP = Path(__file__).resolve().parents[1] / "pyflic" / "help" / "content"


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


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


def _inspector(capabilities=TWO) -> tuple[Inspector, list[dict]]:
    inspector = Inspector()
    inspector.set_experiment_type(capabilities)
    edited: list[dict] = []
    inspector.stepEdited.connect(edited.append)
    return inspector, edited


def _touch_the_slice(inspector: Inspector) -> None:
    """Edit a field unrelated to the ones a test watches: the Slice's
    inherit box, off and on again."""
    box = inspector._widgets["slice"]["inherit"]
    box.setChecked(False)
    box.setChecked(True)


def _window(path: Path, payload: dict):
    from pyflic.base.script_editor.window import ScriptEditorWindow

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return ScriptEditorWindow(path)


def _close(window) -> None:
    window._dirty = False
    window.close()


# ---------------------------------------------------------------------------
# D9: an edit changes what was edited, and keeps the rest
# ---------------------------------------------------------------------------

def test_an_edit_keeps_the_keys_the_form_does_not_show(app):
    inspector, edited = _inspector()
    inspector.show_step({"action": "remove_chambers", "group": "g1",
                         "slice": "early", "note": "keep me"})
    inspector._widgets["group"]["widget"].setText("g2")
    assert edited[-1] == {"action": "remove_chambers", "group": "g2",
                          "slice": "early", "note": "keep me"}


@pytest.mark.parametrize("capabilities, step", [
    ## The runner draws MeanTimeBtw on a two-well recording; the menu does
    ## not list it.
    (TWO, {"action": "plot_binned", "metric": "MeanTimeBtw", "mode": "mean_ab",
           "binsize": 10.0}),
    ## The type unresolved: the single-well menu, which has no PI.
    (None, {"action": "plot_dot", "metric": "PI", "mode": "total"}),
    ## A mode that is not one of the choices.
    (TWO, {"action": "plot_binned", "metric": "Licks", "mode": "sum"}),
    ## A number the spin box cannot show.
    (TWO, {"action": "bootstrap", "metric": "PI", "n_boot": "lots"}),
], ids=["metric-not-in-menu", "type-unresolved", "mode-not-a-choice", "not-a-number"])
def test_a_value_the_field_cannot_show_is_kept(app, capabilities, step):
    inspector, edited = _inspector(capabilities)
    inspector.show_step(dict(step))
    _touch_the_slice(inspector)
    assert edited[-1] == step


def test_a_metric_the_menu_does_not_list_is_shown_as_it_is(app):
    inspector, _edited = _inspector()
    inspector.show_step({"action": "plot_binned", "metric": "MeanTimeBtw"})
    assert inspector._widgets["metric"]["get"]() == "MeanTimeBtw"
    assert "MeanTimeBtw" in inspector._widgets["metric"]["widget"].currentText()


def test_choosing_a_metric_leaves_the_mode_to_the_metric(app):
    """The mode is written only when it is chosen: a default worked out when
    the form was built must not be pinned into the file."""
    inspector, edited = _inspector()
    inspector.show_step({"action": "plot_binned", "metric": "Licks"})
    assert inspector._widgets["mode"]["get"]() is None
    metric = inspector._widgets["metric"]["widget"]
    metric.setCurrentIndex(metric.findData("MedDuration"))
    assert edited[-1] == {"action": "plot_binned", "metric": "MedDuration"}

    mode = inspector._widgets["mode"]["widget"]
    mode.setCurrentIndex(mode.findData("A"))
    assert edited[-1] == {"action": "plot_binned", "metric": "MedDuration", "mode": "A"}
    ## And back to the metric's own.
    mode.setCurrentIndex(0)
    assert edited[-1] == {"action": "plot_binned", "metric": "MedDuration"}


def test_the_editor_saves_what_it_did_not_show(app, tmp_path):
    step = {"action": "plot_binned", "metric": "MeanTimeBtw", "mode": "sum",
            "note": "hand-written"}
    window = _window(tmp_path / "exp" / "flic_config.yaml",
                     {"global": {"chamber_layout": "two_well"},
                      "scripts": [{"name": "one", "steps": [dict(step)]}]})
    try:
        window._canvas._list.setCurrentRow(0)
        window._inspector._widgets["binsize"]["inherit"].setChecked(False)
        window._inspector._widgets["binsize"]["widget"].setValue(10.0)
        window._save_to_disk()
        saved = yaml.safe_load((tmp_path / "exp" / "flic_config.yaml").read_text(
            encoding="utf-8"))
        assert saved["scripts"][0]["steps"] == [{**step, "binsize": 10.0}]
    finally:
        _close(window)


# ---------------------------------------------------------------------------
# D17: a dimmed tile looks dimmed
# ---------------------------------------------------------------------------

def test_a_dimmed_tile_looks_dimmed_and_comes_back(app):
    palette = Palette()
    palette.resize(320, 900)
    palette.show()
    try:
        app.processEvents()
        tile = next(t for t, a in palette._tiles if a.action == "plot_hedonic")
        plain = tile.grab().toImage()

        palette.set_experiment_type(TWO)             # no Hedonic module: dimmed
        app.processEvents()
        assert tile.grab().toImage() != plain
        assert "Hedonic" in tile.toolTip()
        assert tile.isEnabled()                      # still added on a click
        sheet = tile.styleSheet()
        for _ in range(3):
            palette.set_experiment_type(TWO)
        assert tile.styleSheet() == sheet            # nothing piles up

        palette.set_experiment_type(capabilities_for({"experiment_type": "Hedonic"}))
        app.processEvents()
        assert tile.grab().toImage() == plain
        assert "⚠" not in tile.toolTip()
    finally:
        palette.close()


# ---------------------------------------------------------------------------
# D22: two scripts cannot share a name, and a script must have one
# ---------------------------------------------------------------------------

TWO_SCRIPTS = {"global": {"chamber_layout": "two_well"},
               "scripts": [{"name": "one", "steps": [{"action": "run_qc"}]},
                           {"name": "two", "steps": [{"action": "run_analysis"}]}]}


def test_the_name_field_refuses_a_name_in_use_or_none(app, tmp_path, boxes):
    path = tmp_path / "exp" / "flic_config.yaml"
    window = _window(path, TWO_SCRIPTS)
    try:
        before = path.read_bytes()
        window._cmb_script.setCurrentIndex(1)
        problem = window._canvas._name_problem

        window._canvas._name_edit.setText("one")
        assert not problem.isHidden() and "one" in problem.text()
        window._save_to_disk()
        assert path.read_bytes() == before
        assert [kind for kind, _title, _text in boxes] == ["warning"]
        assert "one" in boxes[-1][2]
        assert window._dirty

        window._canvas._name_edit.setText("")
        assert not problem.isHidden()
        window._save_to_disk()
        assert path.read_bytes() == before
        assert len(boxes) == 2

        window._canvas._name_edit.setText("three")
        assert problem.isHidden()
        window._save_to_disk()
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert [s["name"] for s in saved["scripts"]] == ["one", "three"]
        assert len(boxes) == 2
    finally:
        _close(window)


# ---------------------------------------------------------------------------
# D27: a save that fails leaves the file as it was
# ---------------------------------------------------------------------------

def test_a_save_that_fails_leaves_the_file_whole(app, tmp_path, boxes, monkeypatch):
    path = tmp_path / "exp" / "flic_config.yaml"
    window = _window(path, TWO_SCRIPTS)
    try:
        before = path.read_bytes()
        window._on_palette_action("feeding_csv")

        def full_disk(_fd):
            raise OSError(28, "No space left on device")

        real_fsync = os.fsync
        monkeypatch.setattr(os, "fsync", full_disk)
        window._save_to_disk()
        assert path.read_bytes() == before
        assert [kind for kind, _title, _text in boxes] == ["critical"]
        assert window._dirty
        assert sorted(p.name for p in path.parent.iterdir()) == ["flic_config.yaml"]

        monkeypatch.setattr(os, "fsync", real_fsync)
        window._save_to_disk()
        saved = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert [s["action"] for s in saved["scripts"][0]["steps"]] == ["run_qc", "feeding_csv"]
        assert sorted(p.name for p in path.parent.iterdir()) == ["flic_config.yaml"]
    finally:
        _close(window)


# ---------------------------------------------------------------------------
# D28: each inherit box says where its value comes from
# ---------------------------------------------------------------------------

def _inherit_boxes(registry, capabilities=TWO) -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    inspector = Inspector(registry=registry)
    inspector.set_experiment_type(capabilities)
    for action in registry.actions:
        inspector.show_step({"action": action.action})
        for key, entry in inspector._widgets.items():
            if entry["inherit"] is not None:
                found[(action.action, key)] = entry["inherit"].text()
    return found


def test_each_inherit_box_says_where_its_value_comes_from(app):
    boxes = _inherit_boxes(EXPERIMENT_REGISTRY)
    boxes.update(_inherit_boxes(PROJECT_REGISTRY, capabilities=None))
    assert boxes, "no inherit box at all"
    assert "inherit from UI / script" not in boxes.values()
    for (action, key), text in boxes.items():
        if key == "binsize":
            ## Never from the script: from the Hub's box, else 30 minutes.
            assert "Bin size" in text and "script" not in text, (action, text)
        elif key == "slice":
            assert "script" in text, (action, text)
        else:
            ## load's parallel inherits from nothing: it changes nothing.
            assert "script" not in text and "UI" not in text, (action, key, text)


def test_the_help_names_each_inherit_box_as_it_reads(app):
    help_text = (HELP / "scripts-editor.md").read_text(encoding="utf-8")
    texts = set(_inherit_boxes(EXPERIMENT_REGISTRY).values())
    assert texts
    for text in texts:
        assert f"**{text}**" in help_text, text
    assert "inherit from UI / script" not in help_text


# ---------------------------------------------------------------------------
# D26: no unused imports in the editor's panes
# ---------------------------------------------------------------------------

def _unused_imports(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines()
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            ## An import for its side effect says so.
            if "noqa: F401" in lines[node.lineno - 1]:
                continue
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported[name] = node.lineno
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    return sorted(f"{name} (line {line})" for name, line in imported.items()
                  if name not in used)


@pytest.mark.parametrize("module", ["window", "inspector", "canvas", "palette", "preview"])
def test_the_editor_panes_import_only_what_they_use(module):
    assert _unused_imports(EDITOR / f"{module}.py") == []
