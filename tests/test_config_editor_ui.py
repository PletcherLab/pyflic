"""The Config Editor's write contract and its two destructive-edit guards.

Headless: every test drives the widgets directly.  The point is what reaches
disk and what the editor refuses to do quietly — a typed config that writes no
``chamber_size`` (ADR-0007/ADR-0011), a partial factor row that is never
compacted into a wrong one, and a shrink that says what it is about to throw
away.  Not pixels.

The editor gained tabs and lost its "Number of DFMs" spinner in the same
change; the tests address the widgets, not the layout, so a further rearrange
does not break them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QLineEdit,
    QStyleOptionViewItem,
    QTableWidgetItem,
)

from pyflic.base.config_editor import FLICConfigEditor  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def editor(app, tmp_path):
    """An editor with nothing to auto-load — a blank Custom Experiment."""
    win = FLICConfigEditor(initial_path=tmp_path)
    yield win
    win.close()


def _open(app, tmp_path, cfg: dict) -> FLICConfigEditor:
    """An editor with *cfg* written to disk and auto-loaded."""
    (tmp_path / "flic_config.yaml").write_text(
        yaml.dump(cfg, sort_keys=False), encoding="utf-8")
    return FLICConfigEditor(initial_path=tmp_path)


def _select_type(win: FLICConfigEditor, name: str) -> None:
    win._experiment_type_combo.setCurrentIndex(
        win._experiment_type_combo.findData(name))


def _select_layout(win: FLICConfigEditor, layout: str) -> None:
    win._chamber_layout_combo.setCurrentIndex(
        win._chamber_layout_combo.findData(layout))


def _allow_discard(win: FLICConfigEditor, allow: bool) -> list:
    """Answer the discard dialog without showing it; record what it asked."""
    asked: list = []

    def _fake(action, items):
        asked.append((action, list(items)))
        return allow

    win._confirm_discard = _fake
    return asked


# ---------------------------------------------------------------------------
# The type menu
# ---------------------------------------------------------------------------

def test_type_menu_offers_the_registry_and_not_the_retired_layouts(editor):
    """``two_well`` and ``single_well`` stopped being types (ADR-0007).

    They were still in this menu long after the loader started rejecting them,
    so the editor wrote configs its own linter reported.
    """
    names = {editor._experiment_type_combo.itemData(i)
             for i in range(editor._experiment_type_combo.count())}
    assert names == {"Custom", "Hedonic", "ProgressiveRatio", "Simple12Well"}
    assert "two_well" not in names and "single_well" not in names


def test_custom_experiment_is_named_not_spelled_auto(editor):
    """A config with no ``experiment_type`` IS a Custom Experiment, not a
    request for the editor to guess one."""
    labels = [editor._experiment_type_combo.itemText(i)
              for i in range(editor._experiment_type_combo.count())]
    assert "Custom Experiment" in labels
    assert not any(label.startswith("(auto") for label in labels)


# ---------------------------------------------------------------------------
# The write contract (ADR-0007 / ADR-0011)
# ---------------------------------------------------------------------------

def test_custom_experiment_writes_the_layout_and_no_chamber_size(editor):
    _select_type(editor, "Custom")
    _select_layout(editor, "single_well")
    global_cfg = editor._collect_yaml()["global"]

    assert global_cfg["chamber_layout"] == "single_well"
    assert "chamber_size" not in global_cfg["params"]
    assert "experiment_type" not in global_cfg


def test_typed_config_writes_neither_layout_nor_chamber_size(editor):
    _select_type(editor, "Hedonic")
    global_cfg = editor._collect_yaml()["global"]

    assert global_cfg["experiment_type"] == "Hedonic"
    assert "chamber_layout" not in global_cfg
    assert "chamber_size" not in global_cfg["params"]


def test_what_the_editor_writes_is_what_the_type_accepts(editor):
    """The editor validates with the loader's own function, so a config it
    considers clean cannot be one the loader rejects."""
    _select_type(editor, "Hedonic")
    editor._well_a_edit.setText("Sucrose")
    editor._well_b_edit.setText("Yeast")

    assert editor._current_type().validate(editor._collect_yaml()["global"]) == []


def test_a_hedonic_config_without_well_names_is_reported(editor):
    _select_type(editor, "Hedonic")
    experiment, _ = editor._problems()

    assert any("well_names" in p for p in experiment)
    assert "⚠" in editor._tabs.tabText(0)

    editor._well_a_edit.setText("Sucrose")
    editor._well_b_edit.setText("Yeast")
    assert editor._problems()[0] == []
    assert "⚠" not in editor._tabs.tabText(0)


# ---------------------------------------------------------------------------
# Thresholds inherit rather than materialise
# ---------------------------------------------------------------------------

def test_blank_thresholds_inherit_and_are_not_written(editor):
    """Checked + blank means "use the type's", not "no filtering".  Writing the
    number out would freeze this config against today's defaults."""
    _select_type(editor, "Hedonic")

    assert editor._min_raw_licks_check.isChecked()
    assert editor._max_events_check.isChecked()
    assert "20" in editor._min_raw_licks_edit.placeholderText()
    assert "150000" in editor._max_events_edit.placeholderText()
    assert "constants" not in editor._collect_yaml()["global"]


def test_a_typed_threshold_is_written_as_an_override(editor):
    _select_type(editor, "Hedonic")
    editor._min_raw_licks_check.setChecked(True)
    editor._min_raw_licks_edit.setText("35")

    constants = editor._collect_yaml()["global"]["constants"]
    assert constants == {"min_untransformed_licks_cutoff": 35.0}


def test_unchecked_threshold_writes_null_to_disable(editor):
    """Unchecked overrides the type default with YAML null (filter off)."""
    _select_type(editor, "Hedonic")
    editor._max_events_check.setChecked(False)

    constants = editor._collect_yaml()["global"]["constants"]
    assert constants["max_events_cutoff"] is None
    assert "min_untransformed_licks_cutoff" not in constants


def test_loaded_null_threshold_opens_unchecked(app, tmp_path):
    win = _open(app, tmp_path, {
        "global": {
            "experiment_type": "Hedonic",
            "constants": {"max_med_duration_cutoff": None},
        },
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}],
    })
    try:
        assert not win._max_dur_check.isChecked()
        assert not win._max_dur_edit.isEnabled()
        assert win._min_raw_licks_check.isChecked()
        constants = win._collect_yaml()["global"]["constants"]
        assert constants["max_med_duration_cutoff"] is None
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Reading what earlier versions wrote
# ---------------------------------------------------------------------------

def test_a_pre_adr0007_config_still_opens_and_migrates_on_save(app, tmp_path):
    """``experiment_type: two_well`` is a Custom Experiment with that layout.

    The read path stays forgiving where the write path is strict — otherwise
    the only way to migrate a config would be to retype it.
    """
    win = _open(app, tmp_path, {
        "global": {"experiment_type": "two_well",
                   "params": {"chamber_size": 2, "feeding_threshold": 25}},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}],
    })
    try:
        assert win._experiment_type_combo.currentData() == "Custom"
        assert win._chamber_layout() == "two_well"
        assert win._global_params.get_values()["feeding_threshold"] == 25

        global_cfg = win._collect_yaml()["global"]
        assert global_cfg["chamber_layout"] == "two_well"
        assert "experiment_type" not in global_cfg
        assert "chamber_size" not in global_cfg["params"]
    finally:
        win.close()


def test_a_legacy_chamber_size_alone_still_sizes_the_chamber_tables(app, tmp_path):
    win = _open(app, tmp_path, {
        "global": {"params": {"chamber_size": 1}},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl", 12: "Exp"}}],
    })
    try:
        assert win._chamber_layout() == "single_well"
        assert win._dfm_widgets[0]._chamber_table.rowCount() == 12
        assert win._collect_yaml()["dfms"][0]["chambers"] == {1: "Ctrl", 12: "Exp"}
    finally:
        win.close()


def test_keys_the_editor_knows_nothing_about_survive_a_save(app, tmp_path):
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well"},
        "scripts": {"analyze": ["load", "plot_licks"]},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}],
    })
    try:
        assert win._collect_yaml()["scripts"] == {"analyze": ["load", "plot_licks"]}
    finally:
        win.close()


def test_global_and_dfm_keys_the_editor_has_no_field_for_survive_a_save(app, tmp_path):
    """facet_cutoffs, facet_labels, a single-well design's well_names and a
    DFM's own well_names have no field here: a save rebuilt from the widgets
    used to drop every one of them."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "single_well",
                   "facet_cutoffs": [10, 70],
                   "facet_labels": ["Acclimation", "Experiment", "Cooldown"],
                   "well_names": {1: "sucrose", 2: "yeast"},
                   "note": "kept"},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"},
                  "well_names": {1: "left"}, "lid": "B7"},
                 {"id": 2, "chambers": {1: "Exp"}}],
    })
    try:
        out = win._collect_yaml()
        g = out["global"]
        assert g["facet_cutoffs"] == [10, 70]
        assert g["facet_labels"] == ["Acclimation", "Experiment", "Cooldown"]
        assert g["well_names"] == {1: "sucrose", 2: "yeast"}
        assert g["note"] == "kept"
        assert out["dfms"][0]["well_names"] == {1: "left"}
        assert out["dfms"][0]["lid"] == "B7"
        assert "well_names" not in out["dfms"][1]
    finally:
        win.close()


def test_a_cleared_field_is_not_put_back_from_the_file(app, tmp_path):
    """A key the editor manages is written from its field or, cleared, not at
    all: keeping what the file said would undo the clear."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well", "well_names": {"A": "S5", "B": "Y5"},
                   "exclusion_group": "main", "facet_cutoffs": [10]},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}, "optogenetics": True}],
    })
    try:
        win._well_a_edit.clear()
        win._well_b_edit.clear()
        win._exclusion_group_edit.clear()
        win._dfm_widgets[0]._opto_combo.setCurrentIndex(0)          # inherit
        out = win._collect_yaml()
        assert "well_names" not in out["global"]
        assert "exclusion_group" not in out["global"]
        assert out["global"]["facet_cutoffs"] == [10]
        assert "optogenetics" not in out["dfms"][0]
    finally:
        win.close()


def test_opening_another_file_forgets_the_last_files_dfm_keys(app, tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    win = _open(app, first, {"global": {"chamber_layout": "two_well"},
                             "dfms": [{"id": 1, "chambers": {1: "Ctrl"},
                                       "well_names": {1: "left"}}]})
    try:
        win._load_config({"global": {"chamber_layout": "two_well"}, "dfms": []})
        assert "well_names" not in win._collect_yaml()["dfms"][0]
    finally:
        win.close()


def test_the_wheel_never_changes_a_choice_on_a_scrolling_page(app, tmp_path):
    """Both tabs scroll: a wheel over a combo or a spin box scrolls the page
    instead of quietly changing the Experiment Type, a DFM id or a
    parameter."""
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtWidgets import QAbstractSpinBox, QScrollArea

    win = _open(app, tmp_path, {"global": {"chamber_layout": "two_well"},
                                "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    try:
        hosted = [w for area in win.findChildren(QScrollArea)
                  for w in area.widget().findChildren((QComboBox, QAbstractSpinBox))]
        assert win._experiment_type_combo in hosted and win._dfm_widgets[0]._id_spin in hosted
        for widget in hosted:
            before = widget.currentIndex() if isinstance(widget, QComboBox) \
                else widget.value()
            for step in (-120, 120):
                event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0),
                                    QPoint(0, step), Qt.MouseButton.NoButton,
                                    Qt.KeyboardModifier.NoModifier,
                                    Qt.ScrollPhase.NoScrollPhase, False)
                QApplication.sendEvent(widget, event)
            after = widget.currentIndex() if isinstance(widget, QComboBox) \
                else widget.value()
            assert after == before, widget
    finally:
        win.close()


def test_a_factor_round_trip_keeps_the_declaration_order(app, tmp_path):
    """Assignments are positional, so a reordered declaration is a rewritten
    design, not a cosmetic difference."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "paired": ["Paired", "Unpaired"],
                       "genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {1: "Paired, Chrim", 2: "Unpaired, WCS"}}],
    })
    try:
        out = win._collect_yaml()["global"]
        assert list(out["experimental_design_factors"]) == ["paired", "genotype"]
        assert win._collect_yaml()["dfms"][0]["chambers"] == {
            1: "Paired, Chrim", 2: "Unpaired, WCS"}
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Partial factor rows
# ---------------------------------------------------------------------------

def test_a_partial_factor_row_is_reported_and_never_compacted(app, tmp_path):
    """The old join-the-non-empty rule turned ``(blank, Chrim)`` into
    ``"Chrim"``, which reads back as ``paired=Chrim``: the experimental design
    silently rewritten."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "paired": ["Paired", "Unpaired"],
                       "genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {1: "Paired, Chrim"}}],
    })
    try:
        table = win._dfm_widgets[0]._chamber_table
        table.setItem(2, 2, QTableWidgetItem("Chrim"))   # chamber 3, genotype only

        _, dfm_problems = win._problems()
        assert dfm_problems == ["DFM 1 chamber 3: no level for paired"]
        assert "⚠" in win._tabs.tabText(1)

        chambers = win._collect_yaml()["dfms"][0]["chambers"]
        assert 3 not in chambers
        assert chambers == {1: "Paired, Chrim"}
    finally:
        win.close()


def test_a_level_the_factor_does_not_declare_is_reported(app, tmp_path):
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {"genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {}}],
    })
    try:
        win._dfm_widgets[0]._chamber_table.setItem(0, 1, QTableWidgetItem("Nonsense"))
        _, dfm_problems = win._problems()
        assert dfm_problems == [
            "DFM 1 chamber 1: 'Nonsense' is not a level of 'genotype'"]
    finally:
        win.close()


def test_a_configless_directory_preloads_the_dfms_its_data_names(app, tmp_path):
    """Opening the editor on a recording with no config yet — the initialize
    case — preloads one DFM tab per id found in data/, instead of a blank
    editor whose ids have to be retyped from the filenames."""
    (tmp_path / "data").mkdir()
    for name in ("DFM3_0.csv", "DFM3_1.csv", "DFM7_0.csv"):
        (tmp_path / "data" / name).write_text("x")
    win = FLICConfigEditor(initial_path=tmp_path)
    try:
        assert [w._id_spin.value() for w in win._dfm_widgets] == [3, 7]
        ## Save lands in the directory the DFMs came from.
        assert win._current_path == tmp_path / "flic_config.yaml"
    finally:
        win.close()


def test_loose_recordings_at_the_root_preload_too(app, tmp_path):
    """A recording not yet filed into data/ still names its DFMs."""
    (tmp_path / "DFM2_0.csv").write_text("x")
    win = FLICConfigEditor(initial_path=tmp_path)
    try:
        assert [w._id_spin.value() for w in win._dfm_widgets] == [2]
    finally:
        win.close()


def test_a_config_listing_no_dfms_preloads_them_from_the_data(app, tmp_path):
    """A scaffolded-but-empty config beside real data must not open as a
    lone default DFM 1 — the data already says which DFMs exist."""
    (tmp_path / "data").mkdir()
    for name in ("DFM4_0.csv", "DFM6_0.csv"):
        (tmp_path / "data" / name).write_text("x")
    (tmp_path / "flic_config.yaml").write_text("dfms: []\n")
    win = FLICConfigEditor(initial_path=tmp_path)
    try:
        assert [w._id_spin.value() for w in win._dfm_widgets] == [4, 6]
        ## Saving writes the entries themselves, chambers still unassigned —
        ## the initial yaml names every DFM the data holds.
        out = win._collect_yaml()
        assert [d["id"] for d in out["dfms"]] == [4, 6]
    finally:
        win.close()


def test_an_empty_directory_still_opens_a_blank_editor(app, tmp_path):
    win = FLICConfigEditor(initial_path=tmp_path)
    try:
        assert len(win._dfm_widgets) == 1
        assert win._current_path is None
    finally:
        win.close()


def _save_as_default(win, monkeypatch) -> str:
    """Where Save As would start; the dialog is answered with Cancel."""
    from pyflic.base import config_editor

    asked: list[str] = []

    def _fake(_parent, _title, default, _filter):
        asked.append(default)
        return "", ""

    monkeypatch.setattr(config_editor.QFileDialog, "getSaveFileName", _fake)
    win._save_as()
    return asked[0]


def test_started_without_a_folder_it_opens_the_working_directorys_config(
        app, tmp_path, monkeypatch):
    """`pyflic config` run inside an Experiment Directory edits its config."""
    (tmp_path / "flic_config.yaml").write_text(
        yaml.dump({"global": {"chamber_layout": "two_well"},
                   "dfms": [{"id": 1, "chambers": {}}]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    win = FLICConfigEditor()
    try:
        assert win._current_path == tmp_path / "flic_config.yaml"
    finally:
        win.close()


def test_started_without_a_folder_elsewhere_it_names_no_file(app, tmp_path, monkeypatch):
    """Anywhere else nothing is loaded, and Save asks where to write."""
    monkeypatch.chdir(tmp_path)
    win = FLICConfigEditor()
    try:
        assert win._current_path is None
        assert len(win._dfm_widgets) == 1
    finally:
        win.close()


def test_a_path_that_does_not_exist_never_opens_the_working_directorys_config(
        app, tmp_path, monkeypatch):
    """A mistyped or new file name used to fall back to the working
    directory's config, which Save then overwrote."""
    (tmp_path / "flic_config.yaml").write_text("dfms: []\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    named = tmp_path / "elsewhere" / "new_config.yaml"
    win = FLICConfigEditor(initial_path=named)
    try:
        assert win._current_path is None
        assert _save_as_default(win, monkeypatch) == str(named)
        assert (tmp_path / "flic_config.yaml").read_text(encoding="utf-8") == "dfms: []\n"
    finally:
        win.close()


def test_save_as_starts_in_the_folder_the_editor_was_opened_on(app, tmp_path, monkeypatch):
    folder = tmp_path / "recording"
    folder.mkdir()
    monkeypatch.chdir(tmp_path)
    win = FLICConfigEditor(initial_path=folder)
    try:
        assert _save_as_default(win, monkeypatch) == str(folder / "flic_config.yaml")
    finally:
        win.close()


def test_the_pyflic_folder_is_not_an_experiment_directory():
    """The example config lives in examples/, so `pyflic config`, the Hub
    and batch discovery run from the pyflic folder find no config there."""
    from pyflic.base.project import is_experiment_dir

    root = Path(__file__).resolve().parents[1]
    assert not is_experiment_dir(root)
    assert (root / "examples" / "flic_config.yaml").is_file()


def test_a_factor_column_edits_through_a_dropdown_of_its_levels(app, tmp_path):
    """Typed levels invited typos and undeclared values; the cell editor is a
    combo of exactly what the factor declares, plus a blank to clear."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "paired": ["Paired", "Unpaired"],
                       "genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {}}],
    })
    try:
        table = win._dfm_widgets[0]._chamber_table
        delegate = table.itemDelegate()
        option = QStyleOptionViewItem()
        for column, levels in ((1, ["Paired", "Unpaired"]),
                               (2, ["Chrim", "WCS"])):
            index = table.model().index(0, column)
            editor = delegate.createEditor(table, option, index)
            assert isinstance(editor, QComboBox)
            assert [editor.itemText(i) for i in range(editor.count())] \
                == [""] + levels
            editor.setCurrentText(levels[0])
            delegate.setModelData(editor, table.model(), index)
        assert win._collect_yaml()["dfms"][0]["chambers"][1] == "Paired, Chrim"
        assert win._problems()[1] == []
    finally:
        win.close()


def test_a_single_click_offers_the_levels_as_a_menu(app, tmp_path):
    """The click path is a QMenu, not the delegate's combo popup: popping a
    combo's list mid-click raced the mouse release, which dismissed it — a
    sporadic dead dropdown, worst under Wayland."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {}}],
    })
    try:
        widget = win._dfm_widgets[0]
        menu = widget._level_menu(0, 1)
        assert [a.text() for a in menu.actions()] == \
            ["(clear)", "Chrim", "WCS"]
        menu.actions()[1].trigger()   # what exec()'s return path does
        widget._chamber_table.item(0, 1).setText(menu.actions()[1].data())
        assert win._collect_yaml()["dfms"][0]["chambers"][1] == "Chrim"
        ## The current pick is marked, and clearing is always offered.
        menu2 = widget._level_menu(0, 1)
        assert [a.isChecked() for a in menu2.actions()] == \
            [False, True, False]
        ## An undeclared saved value appears rather than being rewritten.
        widget._chamber_table.item(1, 1).setText("Mystery")
        menu3 = widget._level_menu(1, 1)
        assert [a.text() for a in menu3.actions()] == \
            ["(clear)", "Chrim", "WCS", "Mystery"]
        ## The chamber column and factor-less tables get no menu.
        assert widget._level_menu(0, 0) is None
    finally:
        win.close()


def test_an_undeclared_level_from_disk_is_offered_not_rewritten(app, tmp_path):
    """Opening the dropdown on a cell whose saved level the design no longer
    declares must not silently replace it — it is offered, and validation
    reports it."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {"genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {1: "Mystery"}}],
    })
    try:
        table = win._dfm_widgets[0]._chamber_table
        editor = table.itemDelegate().createEditor(
            table, QStyleOptionViewItem(), table.model().index(0, 1))
        assert "Mystery" in [editor.itemText(i) for i in range(editor.count())]
        assert win._problems()[1] == [
            "DFM 1 chamber 1: 'Mystery' is not a level of 'genotype'"]
    finally:
        win.close()


def test_without_factors_the_treatment_column_stays_free_text(app, tmp_path):
    """With no factors declared there is nothing to pick from."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well"},
        "dfms": [{"id": 1, "chambers": {}}],
    })
    try:
        table = win._dfm_widgets[0]._chamber_table
        editor = table.itemDelegate().createEditor(
            table, QStyleOptionViewItem(), table.model().index(0, 1))
        assert isinstance(editor, QLineEdit)
    finally:
        win.close()


def test_a_declared_level_is_not_mangled_by_the_sanitizer(app, tmp_path):
    """The sanitizer exists for typed text; a level the design declares is
    written as declared, hyphens and all — otherwise the dropdown offers a
    value that turns invalid the moment it lands."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "line": ["UAS-x1", "w1118"]}},
        "dfms": [{"id": 1, "chambers": {}}],
    })
    try:
        table = win._dfm_widgets[0]._chamber_table
        table.setItem(0, 1, QTableWidgetItem("UAS-x1"))
        assert table.item(0, 1).text() == "UAS-x1"
        assert win._problems()[1] == []
        assert win._collect_yaml()["dfms"][0]["chambers"][1] == "UAS-x1"
    finally:
        win.close()


def test_a_wholly_blank_row_omits_its_chamber_without_complaint(app, tmp_path):
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "two_well",
                   "experimental_design_factors": {
                       "paired": ["Paired", "Unpaired"],
                       "genotype": ["Chrim", "WCS"]}},
        "dfms": [{"id": 1, "chambers": {1: "Paired, Chrim"}}],
    })
    try:
        assert win._problems()[1] == []
        assert win._collect_yaml()["dfms"][0]["chambers"] == {1: "Paired, Chrim"}
    finally:
        win.close()


# ---------------------------------------------------------------------------
# The destructive-edit guard
# ---------------------------------------------------------------------------

def test_shrinking_an_empty_plate_asks_nothing(editor):
    """Building a fresh config must never be interrupted — there is nothing
    to lose until a cell holds something."""
    asked = _allow_discard(editor, False)
    _select_layout(editor, "single_well")
    _select_layout(editor, "two_well")

    assert asked == []
    assert editor._chamber_layout() == "two_well"


def test_shrinking_over_an_assignment_asks_and_can_be_declined(editor):
    asked = _allow_discard(editor, False)
    _select_layout(editor, "single_well")
    editor._dfm_widgets[0]._chamber_table.setItem(8, 1, QTableWidgetItem("Sucrose"))

    _select_layout(editor, "two_well")

    assert asked and asked[-1][1] == ["DFM 1 chamber 9: Sucrose"]
    assert editor._chamber_layout() == "single_well"
    assert editor._chamber_layout_combo.currentData() == "single_well"


def test_accepting_the_discard_actually_shrinks(editor):
    _allow_discard(editor, False)
    _select_layout(editor, "single_well")
    editor._dfm_widgets[0]._chamber_table.setItem(8, 1, QTableWidgetItem("Sucrose"))

    _allow_discard(editor, True)
    _select_layout(editor, "two_well")

    assert editor._chamber_layout() == "two_well"
    assert editor._dfm_widgets[0]._chamber_table.rowCount() == 6


def test_declining_the_layout_change_undoes_the_type_change_too(editor):
    """Anything else leaves a Hedonic experiment on a single-well plate."""
    _allow_discard(editor, False)
    _select_layout(editor, "single_well")
    editor._dfm_widgets[0]._chamber_table.setItem(10, 1, QTableWidgetItem("Yeast"))

    _select_type(editor, "Hedonic")

    assert editor._experiment_type_combo.currentData() == "Custom"
    assert editor._chamber_layout() == "single_well"


# ---------------------------------------------------------------------------
# The Experiment Type owns the Chamber Layout
# ---------------------------------------------------------------------------

def test_a_typed_experiment_shows_its_layout_but_refuses_to_let_you_change_it(editor):
    """Shown rather than hidden: the layout is what decides whether the other
    tab has six chambers or twelve."""
    _select_type(editor, "Hedonic")

    assert editor._chamber_layout() == "two_well"
    assert not editor._chamber_layout_combo.isEnabled()
    assert "Hedonic Feeding" in editor._layout_hint.text()

    _select_type(editor, "Custom")
    assert editor._chamber_layout_combo.isEnabled()
    assert not editor._layout_hint.isVisible()


def test_the_layout_drives_the_chamber_count_on_every_dfm(editor):
    editor._add_dfm()
    _select_layout(editor, "single_well")
    assert all(w._chamber_table.rowCount() == 12 for w in editor._dfm_widgets)

    _select_layout(editor, "two_well")
    assert all(w._chamber_table.rowCount() == 6 for w in editor._dfm_widgets)


# ---------------------------------------------------------------------------
# Adding and removing DFMs
# ---------------------------------------------------------------------------

def test_remove_takes_the_selected_dfm_not_the_last_one(editor):
    """The count spinner this replaced always dropped the trailing tab, which
    with freely-editable ids was rarely the DFM anybody meant."""
    editor._add_dfm()
    editor._add_dfm()
    assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 2, 3]

    editor._dfm_tabs.setCurrentIndex(1)
    editor._remove_dfm()

    assert [w._id_spin.value() for w in editor._dfm_widgets] == [1, 3]
    assert [editor._dfm_tabs.tabText(i) for i in range(editor._dfm_tabs.count())] \
        == ["DFM 1", "DFM 3"]


def test_removing_a_dfm_with_assignments_asks_first(editor):
    editor._add_dfm()
    editor._dfm_tabs.setCurrentIndex(1)
    editor._dfm_widgets[1]._chamber_table.setItem(0, 1, QTableWidgetItem("Ctrl"))

    asked = _allow_discard(editor, False)
    editor._remove_dfm()

    assert asked[-1][0] == "Removing DFM 2"
    assert asked[-1][1] == ["chamber 1: Ctrl"]
    assert len(editor._dfm_widgets) == 2


def test_an_experiment_keeps_at_least_one_dfm(editor):
    assert not editor._btn_remove_dfm.isEnabled()
    editor._remove_dfm()
    assert len(editor._dfm_widgets) == 1

    editor._add_dfm()
    assert editor._btn_remove_dfm.isEnabled()


# ---------------------------------------------------------------------------
# A Member of a Project
# ---------------------------------------------------------------------------

def _project_with_member(tmp_path, design: dict, member_cfg: dict) -> Path:
    (tmp_path / "project.yaml").write_text(
        yaml.dump({"design": {"global": design}}, sort_keys=False), encoding="utf-8")
    member = tmp_path / "memberA"
    (member / "data").mkdir(parents=True)
    (member / "data" / "DFM1_1.csv").write_text("x", encoding="utf-8")
    (member / "flic_config.yaml").write_text(
        yaml.dump(member_cfg, sort_keys=False), encoding="utf-8")
    return member


def test_a_member_shows_the_design_and_refuses_to_edit_it(app, tmp_path):
    """A Member that states anything different from its Design fails to load
    (ADR-0005), so the editor shows what is in force and locks it."""
    member = _project_with_member(
        tmp_path,
        {"experiment_type": "Hedonic",
         "well_names": {"A": "Sucrose", "B": "Yeast"},
         "params": {"feeding_threshold": 22}},
        {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}], "scripts": {"analyze": ["load"]}})
    win = FLICConfigEditor(initial_path=member)
    try:
        assert win._experiment_type_combo.currentData() == "Hedonic"
        assert win._chamber_layout() == "two_well"
        assert win._global_params.get_values()["feeding_threshold"] == 22
        assert not win._experiment_type_combo.isEnabled()
        assert not win._chamber_layout_combo.isEnabled()

        out = win._collect_yaml()
        ## The Design Copy only (ADR-0025): the detection params stay the design's.
        assert out["global"] == {"experiment_type": "Hedonic",
                                 "well_names": {"A": "Sucrose", "B": "Yeast"}}
        assert out["scripts"] == {"analyze": ["load"]}
    finally:
        win.close()


def test_a_custom_design_still_locks_the_layout_for_its_members(app, tmp_path):
    """The Design's claim survives the Experiment Type having none of its own —
    the two authorities compose rather than one clearing the other."""
    member = _project_with_member(
        tmp_path,
        {"chamber_layout": "single_well"},
        {"dfms": [{"id": 1, "chambers": {1: "Ctrl"}}]})
    win = FLICConfigEditor(initial_path=member)
    try:
        assert win._chamber_layout() == "single_well"
        assert not win._chamber_layout_combo.isEnabled()
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Shell
# ---------------------------------------------------------------------------

def _rendered(label: str) -> str:
    """A tab label as Qt draws it — a doubled ampersand is one on screen."""
    return label.replace("&&", "&")


def test_the_editor_opens_on_the_experiment_tab(editor):
    """Type decides layout decides chamber count — reading order follows the
    dependency order."""
    assert editor._tabs.count() == 2
    assert _rendered(editor._tabs.tabText(0)).startswith("Experiment")
    assert _rendered(editor._tabs.tabText(1)).startswith("DFMs & Chambers")
    assert editor._tabs.currentIndex() == 0


def test_the_dfm_tab_label_escapes_its_ampersand(editor):
    """Qt reads a lone '&' as a mnemonic marker and swallows it, which drew
    the tab as "DFMs_Chambers"."""
    assert "&&" in editor._tabs.tabText(1)
    assert _rendered(editor._tabs.tabText(1)) == "DFMs & Chambers"


def test_new_returns_to_a_blank_custom_experiment(editor):
    _select_type(editor, "Hedonic")
    editor._well_a_edit.setText("Sucrose")
    editor._add_dfm()

    editor._new()

    assert editor._experiment_type_combo.currentData() == "Custom"
    assert editor._chamber_layout() == "two_well"
    assert editor._well_a_edit.text() == ""
    assert len(editor._dfm_widgets) == 1
    assert editor._tabs.currentIndex() == 0


# ---------------------------------------------------------------------------
# Progressive Ratio: paired chambers per chamber group
# ---------------------------------------------------------------------------

def test_progressive_ratio_shows_paired_pickers_and_writes_them(editor):
    _select_type(editor, "ProgressiveRatio")
    w = editor._dfm_widgets[0]
    assert not w._pr_card.isHidden()
    w.set_paired_chambers([2, 3, 6])
    assert w.get_dict()["paired_chambers"] == [2, 3, 6]

    _select_type(editor, "Hedonic")
    assert w._pr_card.isHidden()
    assert "paired_chambers" not in w.get_dict()


def test_progressive_ratio_reports_a_split_chamber_group(editor):
    from PyQt6.QtWidgets import QTableWidgetItem

    _select_type(editor, "ProgressiveRatio")
    w = editor._dfm_widgets[0]
    w._chamber_table.setItem(0, 1, QTableWidgetItem("Ctrl"))
    w._chamber_table.setItem(1, 1, QTableWidgetItem("Exp"))
    problems = w.chamber_problems()
    assert any("chambers 1 and 2" in p for p in problems)
    w._chamber_table.setItem(1, 1, QTableWidgetItem("Ctrl"))
    assert not any("chambers 1 and 2" in p for p in w.chamber_problems())


def test_progressive_ratio_paired_chambers_round_trip(app, tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from pr_fixtures import pr_config

    cfg = pr_config([{"id": 4, "pi_direction": "right", "paired_chambers": [2, 3, 6],
                      "chambers": {1: "A", 2: "A", 3: "B", 4: "B", 5: "A", 6: "A"}}])
    win = _open(app, tmp_path, cfg)
    try:
        w = win._dfm_widgets[0]
        assert not w._pr_card.isHidden()
        assert w.paired_chambers() == [2, 3, 6]
        out = win._collect_yaml()
        assert out["dfms"][0]["paired_chambers"] == [2, 3, 6]
        assert out["dfms"][0]["params"]["pi_direction"] == "right"
    finally:
        win.close()


# ---------------------------------------------------------------------------
# Progressive Ratio: the type's own constants (light QC, breaking point)
# ---------------------------------------------------------------------------

def _pr_cfg(constants: dict | None = None) -> dict:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from pr_fixtures import pr_config

    return pr_config([{"id": 1, "pi_direction": "left", "paired_chambers": [1, 3, 5],
                       "chambers": {1: "A", 2: "A", 3: "B", 4: "B", 5: "A", 6: "A"}}],
                     constants=constants)


def test_progressive_ratio_constants_show_for_that_type_only(editor):
    _select_type(editor, "ProgressiveRatio")
    form, w = editor._exp_form, editor._pr_constant_widgets
    assert form.isRowVisible(editor._pr_header_row)
    assert set(w) == {"require_training_complete", "exclude_failed_pr_groups",
                      "pr_lick_free_run", "pr_trend_min_events", "pr_trend_min_rho",
                      "pr_resting_level_rise", "pr_resting_level_ratio",
                      "pr_break_gap_min", "pr_test_window_min", "pr_simulated_yoked_bp"}
    assert w["pr_simulated_yoked_bp"].itemText(0) == "default: off"
    ## The type's defaults are placeholders, never values (ADR-0011).
    assert "120" in w["pr_break_gap_min"].placeholderText()
    assert "no cap" in w["pr_test_window_min"].placeholderText()
    assert w["exclude_failed_pr_groups"].itemText(0) == "default: exclude the group"
    assert "pr_break_gap_min" in w["pr_break_gap_min"].toolTip()
    assert "constants" not in editor._collect_yaml()["global"]

    _select_type(editor, "Hedonic")
    assert not form.isRowVisible(editor._pr_header_row)
    assert not form.isRowVisible(editor._pr_constant_rows["pr_break_gap_min"])


def test_progressive_ratio_constants_are_written_only_when_set(editor):
    _select_type(editor, "ProgressiveRatio")
    w = editor._pr_constant_widgets
    w["pr_break_gap_min"].setText("90")
    w["pr_trend_min_rho"].setText("0.25")
    w["exclude_failed_pr_groups"].setCurrentIndex(2)          # keep the group
    assert editor._collect_yaml()["global"]["constants"] == {
        "exclude_failed_pr_groups": False, "pr_trend_min_rho": 0.25,
        "pr_break_gap_min": 90}
    ## Another type drops them: they mean nothing to a Hedonic experiment.
    _select_type(editor, "Hedonic")
    assert "constants" not in editor._collect_yaml()["global"]


def test_a_bad_progressive_ratio_value_is_reported_not_dropped(editor):
    _select_type(editor, "ProgressiveRatio")
    editor._pr_constant_widgets["pr_break_gap_min"].setText("soon")
    editor._pr_constant_widgets["pr_trend_min_rho"].setText("2")
    assert editor._collect_yaml()["global"]["constants"]["pr_break_gap_min"] == "soon"
    experiment, _dfms = editor._problems()
    assert any("pr_break_gap_min" in p and "number" in p for p in experiment)
    assert any("pr_trend_min_rho" in p and "at most 1" in p for p in experiment)


def test_progressive_ratio_constants_round_trip(app, tmp_path):
    win = _open(app, tmp_path, _pr_cfg({"pr_break_gap_min": 180,
                                        "pr_test_window_min": 600,
                                        "require_training_complete": False,
                                        "my_own_note": 3}))
    try:
        w = win._pr_constant_widgets
        assert w["pr_break_gap_min"].text() == "180"
        assert w["pr_test_window_min"].text() == "600"
        assert w["require_training_complete"].currentData() is False
        assert w["exclude_failed_pr_groups"].currentData() is None
        assert w["pr_lick_free_run"].text() == ""
        assert win._collect_yaml()["global"]["constants"] == {
            "require_training_complete": False, "pr_break_gap_min": 180,
            "pr_test_window_min": 600, "my_own_note": 3}
        ## A cleared row goes back to the type's default: its key leaves.
        w["pr_test_window_min"].clear()
        assert "pr_test_window_min" not in win._collect_yaml()["global"]["constants"]
    finally:
        win.close()


def test_a_member_shows_the_designs_progressive_ratio_constants_locked(app, tmp_path):
    member = _project_with_member(
        tmp_path,
        {"experiment_type": "ProgressiveRatio",
         "well_names": {"A": "Sucrose", "B": "Yeast"},
         "constants": {"pr_break_gap_min": 240, "exclude_failed_pr_groups": False}},
        {"dfms": [{"id": 1, "paired_chambers": [1, 3, 5],
                   "chambers": {1: "Ctrl", 2: "Ctrl"}}]})
    win = FLICConfigEditor(initial_path=member)
    try:
        w = win._pr_constant_widgets
        assert w["pr_break_gap_min"].text() == "240"
        assert w["exclude_failed_pr_groups"].currentData() is False
        assert not w["pr_break_gap_min"].isEnabled()
        assert "Project design" in w["pr_break_gap_min"].toolTip()
        assert win._collect_yaml()["global"] == {
            "experiment_type": "ProgressiveRatio",
            "well_names": {"A": "Sucrose", "B": "Yeast"}}
    finally:
        win.close()


def test_new_clears_the_progressive_ratio_constants(app, tmp_path):
    win = _open(app, tmp_path, _pr_cfg({"pr_break_gap_min": 180,
                                        "require_training_complete": False}))
    try:
        win._new()
        w = win._pr_constant_widgets
        assert w["pr_break_gap_min"].text() == ""
        assert w["require_training_complete"].currentData() is None
    finally:
        win.close()


# ---------------------------------------------------------------------------
# about: is not this editor's, and may be rewritten while it is open (ADR-0026)
# ---------------------------------------------------------------------------
#
# A catalogue that files the recording rewrites about: to match its record.
# The Config Editor does not edit the section, so a save writes back the one
# on disk at that moment, not the one it read when the file was opened.

AS_TYPED = {"title": "Replicate 1", "experimenter": "scott",
            "factors": {"Genotype": {"kind": "genotype", "levels": {"Ctrl": "w1118"}}}}
AS_FILED = {"run": "R-20261121-scott-01", "title": "Replicate 1", "experimenter": "scott",
            "factors": {"Genotype": {"kind": "genotype", "levels": {
                "Ctrl": {"definition": "w1118", "term": "GEN-0012",
                         "label": "w1118", "role": "reference"}}}},
            "x_lab": {"a": 1}}
RECORDING = {
    "about": AS_TYPED,
    "global": {"chamber_layout": "two_well", "params": {"feeding_threshold": 20},
               "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}},
    "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}],
    "scripts": [{"name": "mine", "steps": [{"action": "load"}]}],
}


def _on_disk(path: Path, about) -> None:
    """Another program rewrites the file's about: (``None``: removes it)."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config.pop("about", None)
    if about is not None:
        config = {"about": about, **config}
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _save(win: FLICConfigEditor, monkeypatch) -> None:
    """File → Save, with its boxes answered."""
    from pyflic.base import config_editor

    monkeypatch.setattr(config_editor.QMessageBox, "information",
                        staticmethod(lambda *a, **k: None))
    win._confirm_save_with_problems = lambda _problems: True
    win._save()


def _saved(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_a_save_writes_the_about_now_on_disk_not_the_one_it_loaded(
        app, tmp_path, monkeypatch):
    win = _open(app, tmp_path, RECORDING)
    path = tmp_path / "flic_config.yaml"
    try:
        _on_disk(path, AS_FILED)
        win._well_a_edit.setText("Sucrose")
        assert win._collect_yaml()["about"] == AS_FILED
        _save(win, monkeypatch)
    finally:
        win.close()
    saved = _saved(path)
    assert saved["about"] == AS_FILED
    assert list(saved["about"]) == list(AS_FILED)            # as it was, its order too
    assert saved["global"]["well_names"] == {"A": "Sucrose"}  # and the edit was saved
    assert saved["scripts"] == RECORDING["scripts"]


def test_a_members_save_writes_the_about_now_on_disk_too(app, tmp_path, monkeypatch):
    from pyflic.base import project as project_mod

    design = {"experiment_type": "Hedonic", "params": {"feeding_threshold": 20},
              "well_names": {"A": "S5", "B": "S5Y5"},
              "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}}
    root = tmp_path / "Proj"
    (root / "rep1").mkdir(parents=True)
    (root / "project.yaml").write_text(
        yaml.safe_dump({"name": "Proj", "design": {"global": design}}), encoding="utf-8")
    path = root / "rep1" / "flic_config.yaml"
    path.write_text(yaml.safe_dump({"about": AS_TYPED, "dfms": RECORDING["dfms"]},
                                   sort_keys=False), encoding="utf-8")
    win = FLICConfigEditor(initial_path=path)
    try:
        assert win._design
        _on_disk(path, AS_FILED)
        _save(win, monkeypatch)
    finally:
        win.close()
    saved = _saved(path)
    assert saved["about"] == AS_FILED
    assert saved["global"] == project_mod.design_copy(design)
    assert saved["dfms"] == RECORDING["dfms"]


def test_an_about_added_on_disk_is_written_and_one_removed_is_not_put_back(
        app, tmp_path, monkeypatch):
    plain = {k: v for k, v in RECORDING.items() if k != "about"}
    win = _open(app, tmp_path, {"data_folder": "../elsewhere/data", **plain})
    path = tmp_path / "flic_config.yaml"
    try:
        _on_disk(path, AS_FILED)                 # filed while the editor was open
        _save(win, monkeypatch)
        saved = _saved(path)
        assert saved["about"] == AS_FILED
        assert list(saved)[:2] == ["data_folder", "about"]

        _on_disk(path, None)                     # and its section taken away again
        _save(win, monkeypatch)
        assert "about" not in _saved(path)
    finally:
        win.close()


def test_a_file_that_vanished_or_no_longer_parses_keeps_the_about_it_loaded(
        app, tmp_path, monkeypatch):
    win = _open(app, tmp_path, RECORDING)
    path = tmp_path / "flic_config.yaml"
    try:
        path.unlink()
        _save(win, monkeypatch)
        assert _saved(path)["about"] == AS_TYPED
        path.write_text("about: [not closed", encoding="utf-8")
        _save(win, monkeypatch)
        assert _saved(path)["about"] == AS_TYPED
        path.write_text("- a list\n- not a config\n", encoding="utf-8")
        _save(win, monkeypatch)
        assert _saved(path)["about"] == AS_TYPED
    finally:
        win.close()


def test_save_as_into_another_folder_does_not_take_run_along(app, tmp_path, monkeypatch):
    from pyflic.base import config_editor

    win = _open(app, tmp_path, {**RECORDING, "about": AS_FILED})
    path = tmp_path / "flic_config.yaml"
    other = tmp_path / "rep2" / "flic_config.yaml"
    other.parent.mkdir()
    beside = tmp_path / "flic_config_copy.yaml"
    try:
        monkeypatch.setattr(config_editor.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(beside), "")))
        monkeypatch.setattr(config_editor.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        win._confirm_save_with_problems = lambda _problems: True
        win._save_as()
        assert _saved(beside)["about"] == AS_FILED           # the same recording's
    finally:
        win.close()

    win = FLICConfigEditor(initial_path=path)
    try:
        monkeypatch.setattr(config_editor.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(other), "")))
        win._confirm_save_with_problems = lambda _problems: True
        win._save_as()
    finally:
        win.close()
    assert _saved(other)["about"] == {k: v for k, v in AS_FILED.items() if k != "run"}
    assert _saved(path)["about"] == AS_FILED                 # the one it was read from


def test_a_save_keeps_what_others_wrote_since_the_file_was_opened(app, tmp_path):
    """The Script Editor writes scripts: and a Hub tick writes the Selection
    (global.omit) while this editor may have the file open; neither has a
    field here, and a save wrote back the copy read when the file was opened,
    undoing both.  It now writes what the file holds at the save."""
    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "single_well", "omit": {"items": ["old"]}},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}],
        "scripts": [{"name": "mine", "steps": []}],
        "lab_note": "as opened"})
    try:
        path = tmp_path / "flic_config.yaml"
        disk = yaml.safe_load(path.read_text(encoding="utf-8"))
        disk["scripts"].append({"name": "added elsewhere", "steps": []})
        disk["global"]["omit"] = {"items": ["ticked in the hub"]}
        del disk["lab_note"]
        path.write_text(yaml.safe_dump(disk, sort_keys=False), encoding="utf-8")
        saved = win._collect_yaml()
        assert [s["name"] for s in saved["scripts"]] == ["mine", "added elsewhere"]
        assert saved["global"]["omit"] == {"items": ["ticked in the hub"]}
        assert "lab_note" not in saved
    finally:
        win.close()


def test_global_settings_spelt_as_the_loader_reads_them_are_kept(app, tmp_path):
    """A global ``pi_multiplier: -1`` is well A on the right and ``link_gap: 9``
    the link gap, as the loader reads them; the form showed its defaults and
    a save wrote ``pi_direction: left`` and a link gap of 5."""
    from pyflic.base.config_editor import FLICConfigEditor

    path = tmp_path / "flic_config.yaml"
    path.write_text(yaml.safe_dump({
        "global": {"params": {"pi_multiplier": -1, "link_gap": 9}},
        "dfms": [{"id": 1, "chambers": {1: "A", 2: "B"}}],
    }, sort_keys=False), encoding="utf-8")
    win = FLICConfigEditor(initial_path=path)
    try:
        values = win._global_params.get_values()
        assert values["pi_direction"] == "right"
        assert values["feeding_event_link_gap"] == 9
    finally:
        win.close()


def test_after_save_as_a_save_keeps_what_others_wrote_to_the_new_file(app, tmp_path,
                                                                      monkeypatch):
    """Save As wrote the copy; the Script Editor then added a script to it.
    The next Save re-read only the file first opened, so it wrote the
    scripts read at opening and the new script was gone."""
    from pyflic.base import config_editor

    win = _open(app, tmp_path, {
        "global": {"chamber_layout": "single_well"},
        "dfms": [{"id": 1, "chambers": {1: "Ctrl"}}],
        "scripts": [{"name": "mine", "steps": []}]})
    copy = tmp_path / "copy" / "flic_config.yaml"
    copy.parent.mkdir()
    try:
        monkeypatch.setattr(config_editor.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(copy), "")))
        monkeypatch.setattr(config_editor.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        win._confirm_save_with_problems = lambda _problems: True
        win._save_as()
        disk = yaml.safe_load(copy.read_text(encoding="utf-8"))
        disk["scripts"].append({"name": "added elsewhere", "steps": []})
        copy.write_text(yaml.safe_dump(disk, sort_keys=False), encoding="utf-8")
        win._save()
    finally:
        win.close()
    saved = yaml.safe_load(copy.read_text(encoding="utf-8"))
    assert [s["name"] for s in saved["scripts"]] == ["mine", "added elsewhere"]


def test_a_conflicting_members_global_is_written_as_the_file_now_holds_it(app, tmp_path):
    """This editor writes a Member whose description conflicts with its
    Design as it found it; put right elsewhere meanwhile (the Experiment
    Editor writing the Design Copy), a save here undid the correction."""
    design = {"experiment_type": "Hedonic", "well_names": {"A": "S5", "B": "S5Y5"}}
    root = tmp_path / "Proj"
    root.mkdir()
    (root / "project.yaml").write_text(
        yaml.safe_dump({"name": "Proj", "design": {"global": design}}), encoding="utf-8")
    member = root / "m"
    member.mkdir()
    path = member / "flic_config.yaml"
    clash = {"experiment_type": "Hedonic", "well_names": {"A": "Water", "B": "S5Y5"}}
    path.write_text(yaml.safe_dump({"global": clash, "dfms": [{"id": 1}]}, sort_keys=False),
                    encoding="utf-8")
    win = FLICConfigEditor(initial_path=member)
    try:
        path.write_text(yaml.safe_dump({"global": design, "dfms": [{"id": 1}]},
                                       sort_keys=False), encoding="utf-8")
        saved = win._collect_yaml()
    finally:
        win.close()
    assert saved["global"] == design


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="folder permissions are POSIX's, and do not stop root")
def test_a_folder_that_can_be_listed_but_not_entered_opens_nothing_and_says_so(app, tmp_path):
    """On Python 3.13 ``Path.exists()`` raises inside such a folder, and the
    editor raised out of its constructor: ``pyflic config <folder>`` did not
    open at all."""
    folder = tmp_path / "locked"
    folder.mkdir()
    (folder / "flic_config.yaml").write_text("dfms: []\n", encoding="utf-8")
    folder.chmod(0o644)
    try:
        win = FLICConfigEditor(initial_path=folder)
        try:
            assert win._current_path is None
            assert "Nothing loaded" in win.statusBar().currentMessage()
        finally:
            win.close()
    finally:
        folder.chmod(0o755)


# ---------------------------------------------------------------------------
# A save writes what the file had, and what the person changed
# ---------------------------------------------------------------------------
#
# LabData takes a config's digest by value: the settings PyYAML reads, without
# about: (its Part 13, item 6).  A save with no edit that adds a default, or
# writes 20 back as 20.0, makes a done analysis's config look changed.  So a
# save writes each key the file had, in its order, with its value, and adds
# only what the person changed.

#: A recording's config as LabData's test store files one: a shipped type,
#: some settings stated and not others, nulls, and global: in its own order.
FILED = {
    "about": {"run": "R-20261202-rachel-01", "title": "Standard example",
              "experimenter": "rachel"},
    "global": {
        "experiment_type": "Simple12Well",
        "experimental_design_factors": {"Treatment": ["Fed", "Starved"]},
        "transform_licks": False,
        "params": {"baseline_window_minutes": 3, "feeding_threshold": 20,
                   "feeding_minimum": 10, "tasting_minimum": 5, "tasting_maximum": 20,
                   "feeding_minevents": 1, "tasting_minevents": 1,
                   "samples_per_second": 5, "feeding_event_link_gap": 5},
        "constants": {"min_untransformed_licks_cutoff": None, "max_ceiling_minutes": None},
        "exclusion_group": "general",
        "optogenetics": False,
    },
    "dfms": [{"id": 1, "chambers": {c: ("Fed" if c % 2 else "Starved")
                                    for c in range(1, 13)}}],
}

#: A two-well Custom Experiment written by hand: neither pi_direction nor
#: correct_for_dual_feeding under global:, a whole-number cutoff, a default
#: stated anyway (transform_licks: true), each DFM's side, a DFM with its keys
#: in another order, and scripts: after dfms:.
BY_HAND = {
    "global": {
        "chamber_layout": "two_well",
        "transform_licks": True,
        "well_names": {"A": "S5", "B": "S5Y5"},
        "params": {"feeding_threshold": 20, "feeding_minimum": 10},
        "constants": {"min_untransformed_licks_cutoff": 20},
        "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]},
    },
    "dfms": [{"id": 1, "params": {"pi_direction": "left"},
              "chambers": {1: "Ctrl", 2: "Exp", 3: "Ctrl"}},
             {"id": 2, "chambers": {1: "Exp", 2: "Ctrl"},
              "params": {"pi_direction": "right"}}],
    "scripts": [{"name": "mine", "steps": []}],
}


def _as_text(cfg: dict) -> str:
    """*cfg* as PyYAML writes it: equal only with every key in its order, and
    every value of its type (20 is not 20.0)."""
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


@pytest.mark.parametrize("cfg", [FILED, BY_HAND], ids=["filed", "by_hand"])
def test_a_save_with_no_edit_writes_the_file_as_it_was(app, tmp_path, monkeypatch, cfg):
    """Saved with no edit, a config that states no pi_direction or
    correct_for_dual_feeding gained both, and global: was reordered."""
    win = _open(app, tmp_path, cfg)
    path = tmp_path / "flic_config.yaml"
    before = _saved(path)
    try:
        _save(win, monkeypatch)
    finally:
        win.close()
    saved = _saved(path)
    assert saved == before
    assert list(saved["global"]) == list(before["global"])
    assert list(saved) == list(before)
    assert _as_text(saved) == _as_text(before)


@pytest.mark.parametrize("cfg", [FILED, BY_HAND], ids=["filed", "by_hand"])
def test_a_save_writes_the_one_setting_changed_and_nothing_else(
        app, tmp_path, monkeypatch, cfg):
    import copy

    win = _open(app, tmp_path, cfg)
    path = tmp_path / "flic_config.yaml"
    try:
        win._global_params._input_widgets["feeding_threshold"].setValue(25)
        _save(win, monkeypatch)
    finally:
        win.close()
    wanted = copy.deepcopy(cfg)
    wanted["global"]["params"]["feeding_threshold"] = 25
    assert _as_text(_saved(path)) == _as_text(wanted)


def test_a_setting_the_file_left_out_is_written_once_the_person_sets_it(
        app, tmp_path, monkeypatch):
    import copy

    win = _open(app, tmp_path, BY_HAND)
    path = tmp_path / "flic_config.yaml"
    try:
        _set = win._global_params._input_widgets["pi_direction"]
        _set.setCurrentText("right")
        _save(win, monkeypatch)
    finally:
        win.close()
    wanted = copy.deepcopy(BY_HAND)
    wanted["global"]["params"]["pi_direction"] = "right"
    assert _as_text(_saved(path)) == _as_text(wanted)


def test_a_setting_spelt_another_way_stays_as_written_until_it_is_changed(
        app, tmp_path, monkeypatch):
    """The loader reads ``link_gap`` as the link gap and ``pi_multiplier: -1``
    as well A on the right; the form shows them under its own names.  A save
    keeps the file's spelling, and a changed value replaces it in its place."""
    cfg = {"global": {"chamber_layout": "two_well",
                      "params": {"pi_multiplier": -1, "link_gap": 9, "feeding_threshold": 20}},
           "dfms": [{"id": 1, "chambers": {1: "A", 2: "B"},
                     "params": {"pi_multiplier": 1}}]}
    win = _open(app, tmp_path, cfg)
    path = tmp_path / "flic_config.yaml"
    try:
        _save(win, monkeypatch)
        assert _as_text(_saved(path)) == _as_text(cfg)

        win._global_params._input_widgets["feeding_event_link_gap"].setValue(7)
        _save(win, monkeypatch)
    finally:
        win.close()
    saved = _saved(path)
    assert list(saved["global"]["params"].items()) == [
        ("pi_multiplier", -1), ("feeding_event_link_gap", 7), ("feeding_threshold", 20)]
    assert saved["dfms"] == cfg["dfms"]


def test_a_custom_experiment_that_states_no_layout_is_given_one(app, tmp_path, monkeypatch):
    """The one key a save adds unasked, on purpose (ADR-0007, ADR-0011): a
    Custom Experiment states its Chamber Layout, since one well or two
    reinterprets the whole plate.  Nothing else is added."""
    cfg = {"global": {"params": {"feeding_threshold": 20}},
           "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}
    win = _open(app, tmp_path, cfg)
    path = tmp_path / "flic_config.yaml"
    try:
        _save(win, monkeypatch)
    finally:
        win.close()
    saved = _saved(path)
    assert saved["global"] == {"chamber_layout": "two_well",
                               "params": {"feeding_threshold": 20}}
    assert saved["dfms"] == cfg["dfms"]


def test_a_changed_chamber_is_the_only_change_to_its_dfm(app, tmp_path, monkeypatch):
    import copy

    win = _open(app, tmp_path, BY_HAND)
    path = tmp_path / "flic_config.yaml"
    try:
        win._dfm_widgets[1]._chamber_table.item(1, 1).setText("Exp")
        _save(win, monkeypatch)
    finally:
        win.close()
    wanted = copy.deepcopy(BY_HAND)
    wanted["dfms"][1]["chambers"][2] = "Exp"
    assert _as_text(_saved(path)) == _as_text(wanted)


# ---------------------------------------------------------------------------
# Older spellings of a DFM entry are written as LabData reads them
# ---------------------------------------------------------------------------
#
# pyFLIC's loader still takes a DFM's chambers under ``Chambers:`` or as a
# list of ``{index, treatment}`` or ``{index, levels}``, and its number under
# ``ID:``.  LabData reads only ``id:`` and a ``chambers:`` mapping of chamber
# to levels (its SOURCE_FORMATS), so a save writes those: a migration, like
# ``experiment_type: two_well``'s.

def _legacy(entry: dict) -> dict:
    return {"global": {"chamber_layout": "two_well",
                       "experimental_design_factors": {"Genotype": ["Ctrl", "Exp"]}},
            "dfms": [entry, {"id": 2, "chambers": {1: "Exp", 2: "Ctrl"}}],
            "scripts": [{"name": "mine", "steps": []}]}


@pytest.mark.parametrize("written,saved", [
    ({"id": 1, "Chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"},
     {"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"}),
    ({"id": 1, "chambers": [{"index": 1, "treatment": "Ctrl"},
                            {"index": 2, "treatment": "Exp"}], "note": "kept"},
     {"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"}),
    ({"id": 1, "chambers": [{"index": 1, "levels": "Ctrl"},
                            {"index": 2, "levels": "Exp"}], "note": "kept"},
     {"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"}),
    ({"ID": 5, "chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"},
     {"id": 5, "chambers": {1: "Ctrl", 2: "Exp"}, "note": "kept"}),
], ids=["Chambers", "index_treatment", "index_levels", "ID"])
def test_an_older_dfm_spelling_is_saved_as_labdata_reads_it(
        app, tmp_path, monkeypatch, written, saved):
    win = _open(app, tmp_path, _legacy(written))
    path = tmp_path / "flic_config.yaml"
    try:
        _save(win, monkeypatch)
    finally:
        win.close()
    assert _as_text(_saved(path)) == _as_text(_legacy(saved))


def test_an_edit_to_a_chamber_under_Chambers_writes_chambers(app, tmp_path, monkeypatch):
    win = _open(app, tmp_path, _legacy({"id": 1, "Chambers": {1: "Ctrl", 2: "Exp"},
                                        "note": "kept"}))
    path = tmp_path / "flic_config.yaml"
    try:
        win._dfm_widgets[0]._chamber_table.item(1, 1).setText("Ctrl")
        _save(win, monkeypatch)
    finally:
        win.close()
    assert _as_text(_saved(path)) == _as_text(
        _legacy({"id": 1, "chambers": {1: "Ctrl", 2: "Ctrl"}, "note": "kept"}))


# ---------------------------------------------------------------------------
# The Script Editor follows the config after Save As (the Lab Hub's
# APP_FAULTS_PLAN, decision 11)
# ---------------------------------------------------------------------------

_SCRIPTED = {"global": {"experiment_type": "Hedonic"},
             "dfms": [{"id": 1, "chambers": {1: "Ctrl", 2: "Exp"}}]}


def _save_as(win, monkeypatch, target: Path) -> None:
    from pyflic.base import config_editor

    monkeypatch.setattr(config_editor.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    monkeypatch.setattr(config_editor.QMessageBox, "information",
                        staticmethod(lambda *a, **k: None))
    win._confirm_save_with_problems = lambda _problems: True
    win._save_as()
    assert target.is_file()


def test_the_script_editor_follows_the_config_after_save_as(app, tmp_path, monkeypatch):
    first = tmp_path / "a"
    first.mkdir()
    win = _open(app, first, _SCRIPTED)
    windows = []
    try:
        win._open_script_editor()
        old = win._script_editor_window
        windows.append(old)
        assert old._config_path == (first / "flic_config.yaml").resolve()
        target = tmp_path / "b" / "flic_config.yaml"
        target.parent.mkdir()
        _save_as(win, monkeypatch, target)
        win._open_script_editor()
        new = win._script_editor_window
        windows.append(new)
        assert new._config_path == target.resolve()
        ## Pressed again on the same file, the same window comes forward.
        win._open_script_editor()
        assert win._script_editor_window is new
    finally:
        for w in windows:
            try:
                w._dirty = False
                w.close()
            except RuntimeError:
                pass
        win.close()


def test_an_old_script_editor_with_unsaved_work_is_kept_when_its_close_is_cancelled(
        app, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    first = tmp_path / "a"
    first.mkdir()
    win = _open(app, first, _SCRIPTED)
    old = None
    try:
        win._open_script_editor()
        old = win._script_editor_window
        old._set_dirty(True)
        _save_as(win, monkeypatch, tmp_path / "b.yaml")
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel))
        win._open_script_editor()
        ## Its unsaved work is not thrown away: it stays, on its own file.
        assert win._script_editor_window is old
        assert old._config_path == (first / "flic_config.yaml").resolve()
    finally:
        if old is not None:
            old._dirty = False
            old.close()
        win.close()
