"""Script Editor main window.

Opened by the Hub (**Open Script Editor** on the Scripts panel, a member's
``flic_config.yaml``; **Edit scripts…** on the Project panel, the Project's
``project.yaml``) and by the Config Editor (File → Script Editor…).  The
window is a non-modal ``QMainWindow`` parented to the window that opened it,
so it stacks naturally without blocking, and that window keeps one editor
per file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ... import APP_NAME
from .. import ui  # noqa: F401 - pyFLIC's choices for the UI kit
from labkit.ui.icons import apply_app_identity, icon
from labkit.ui.theme import Category, apply_saved_theme, resolved_mode, toggle_theme
from labkit.io_utils import atomic_write_text
from labkit.ui.widgets import ActionButton, TopBar
from .canvas import Canvas
from .inspector import Inspector
from .palette import Palette
from .preview import Preview


def named_scripts(raw: Any, key: str = "scripts") -> list[dict[str, Any]]:
    """The scripts under *key* in a file's parsed YAML *raw*, as the editor
    and the Hub read them: each a mapping with a name.  Anything else is
    passed over, as a Project's load passes it over."""
    if not isinstance(raw, dict):
        return []
    entries = raw.get(key) or []
    if not isinstance(entries, list):
        return []
    return [dict(s) for s in entries if isinstance(s, dict) and s.get("name")]


class ScriptEditorWindow(QMainWindow):
    """Visual script editor.

    State model:

    * :pyattr:`_scripts`  — list of script dicts, kept in sync with the
      canvas for the active script.
    * :pyattr:`_active_idx` — index into ``_scripts``; ``-1`` means no
      script selected (empty dropdown).
    * :pyattr:`_dirty`    — True when the in-memory state differs from the
      last thing loaded/saved to disk.
    """

    scriptsSaved = pyqtSignal(Path)

    def __init__(self, config_path: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config_path = Path(config_path).expanduser().resolve()
        self.setWindowTitle(f"{APP_NAME} — Script Editor — {self._config_path.name}")
        self.resize(1400, 860)
        self._scripts: list[dict[str, Any]] = []
        self._active_idx: int = -1
        self._dirty: bool = False
        self._experiment_type: str | None = None
        #: A ``project.yaml`` holds Project Scripts, whose actions are the
        #: project registry's; the levels never mix (ADR-0005).
        from ..project import PROJECT_FILENAME

        self._is_project = self._config_path.name == PROJECT_FILENAME
        if self._is_project:
            from .project_actions import PROJECT_REGISTRY as registry
        else:
            from .actions import EXPERIMENT_REGISTRY as registry
        self._registry = registry

        # ── Build UI ────────────────────────────────────────────────────
        self._build_ui()

        # ── Initial load ────────────────────────────────────────────────
        self._load_from_disk()

    # ==================================================================
    # UI construction
    # ==================================================================

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top bar
        self._top_bar = TopBar("Script Editor")
        self._top_bar.add_right(self._build_script_switcher())
        self._btn_theme = QToolButton()
        self._btn_theme.setIcon(icon("theme_dark" if resolved_mode() == "light" else "theme_light"))
        self._btn_theme.setIconSize(QSize(18, 18))
        self._btn_theme.setAutoRaise(True)
        self._btn_theme.setToolTip("Toggle light / dark theme")
        self._btn_theme.clicked.connect(self._toggle_theme)
        self._install_help_button()
        self._top_bar.add_right(self._btn_theme)
        outer.addWidget(self._top_bar)

        self._install_help_shortcut()

        # Subtitle bar (file path + dirty indicator)
        sub = QFrame()
        sub.setStyleSheet(
            "background: palette(alternate-base); "
            "border-bottom: 1px solid palette(mid);"
        )
        sub_lay = QHBoxLayout(sub)
        sub_lay.setContentsMargins(16, 4, 16, 4)
        self._path_lbl = QLabel(f"File: <code>{self._config_path}</code>")
        self._path_lbl.setTextFormat(Qt.TextFormat.RichText)
        sub_lay.addWidget(self._path_lbl)
        sub_lay.addStretch(1)
        self._dirty_lbl = QLabel("")
        self._dirty_lbl.setStyleSheet("color: #f59e0b; font-weight: 600;")
        sub_lay.addWidget(self._dirty_lbl)
        outer.addWidget(sub)

        # Main three-pane splitter
        self._palette = Palette(registry=self._registry)
        self._canvas = Canvas(registry=self._registry)
        self._inspector = Inspector(registry=self._registry)

        self._install_pane_help(self._palette, self._canvas, self._inspector)

        self._palette.actionRequested.connect(self._on_palette_action)
        self._canvas.stepSelected.connect(self._on_step_selected)
        self._canvas.stepsChanged.connect(self._on_canvas_changed)
        self._inspector.stepEdited.connect(self._on_inspector_edited)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(4)
        split.addWidget(self._palette)
        split.addWidget(self._canvas)
        split.addWidget(self._inspector)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 5)
        split.setStretchFactor(2, 3)
        outer.addWidget(split, 1)

        # Preview + save bar
        bottom = QFrame()
        bot_lay = QVBoxLayout(bottom)
        bot_lay.setContentsMargins(12, 8, 12, 10)
        bot_lay.setSpacing(6)

        self._preview = Preview()
        self._preview.showFullToggled.connect(lambda _v: self._refresh_preview())
        self._install_pane_help(self._preview)
        bot_lay.addWidget(self._preview)

        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        warn = QLabel("Comments and formatting in your YAML file are not preserved on save.")
        warn.setStyleSheet("color: palette(mid); font-size: 9pt;")
        action_row.addWidget(warn)
        action_row.addStretch(1)

        self._btn_reload = ActionButton("Reload from disk", category=Category.TOOLS,
                                        icon_name="open")
        self._btn_reload.clicked.connect(self._reload_from_disk)
        action_row.addWidget(self._btn_reload)

        self._btn_save = ActionButton("Save to config", category=Category.LOAD,
                                      icon_name="save", primary=True)
        self._btn_save.clicked.connect(self._save_to_disk)
        action_row.addWidget(self._btn_save)
        bot_lay.addLayout(action_row)

        outer.addWidget(bottom)

    def _build_script_switcher(self) -> QWidget:
        host = QWidget()
        lay = QHBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        lay.addWidget(QLabel("Script:"))
        self._cmb_script = QComboBox()
        self._cmb_script.setMinimumWidth(200)
        self._cmb_script.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self._cmb_script.currentIndexChanged.connect(self._on_script_switched)
        lay.addWidget(self._cmb_script)

        self._btn_new = QToolButton()
        self._btn_new.setIcon(icon("new", category=Category.LOAD))
        self._btn_new.setToolTip("New script")
        self._btn_new.setAutoRaise(True)
        self._btn_new.clicked.connect(self._on_new_script)
        lay.addWidget(self._btn_new)

        self._btn_rename = QToolButton()
        self._btn_rename.setIcon(icon("save_as", category=Category.TOOLS))
        self._btn_rename.setToolTip("Rename current script")
        self._btn_rename.setAutoRaise(True)
        self._btn_rename.clicked.connect(self._on_rename_script)
        lay.addWidget(self._btn_rename)

        self._btn_delete = QToolButton()
        self._btn_delete.setIcon(icon("clear", category=Category.QC))
        self._btn_delete.setToolTip("Delete current script")
        self._btn_delete.setAutoRaise(True)
        self._btn_delete.clicked.connect(self._on_delete_script)
        lay.addWidget(self._btn_delete)

        return host

    # ==================================================================
    # Disk I/O
    # ==================================================================

    def _load_from_disk(self) -> None:
        """Read ``self._config_path`` and populate ``self._scripts``."""
        try:
            raw = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "Read error",
                f"Failed to read YAML file:\n{self._config_path}\n\n{exc}",
            )
            raw = {}

        if not isinstance(raw, dict):
            raw = {}

        self._scripts = named_scripts(raw)

        # Pull experiment_type so the palette / inspector can surface warnings.
        # A Member normally states no global: at all and inherits the
        # Project Design's (ADR-0005), so fall back to that.  A Project
        # Script's actions run on any Project: nothing is dimmed.
        self._experiment_type = None if self._is_project else self._capabilities(raw)
        self._palette.set_experiment_type(self._experiment_type)
        self._canvas.set_experiment_type(self._experiment_type)
        self._inspector.set_experiment_type(self._experiment_type)

        self._rebuild_switcher(preferred_idx=0 if self._scripts else -1)
        self._set_dirty(False)

    def _capabilities(self, raw: dict):
        """What the experiment of this ``flic_config.yaml`` answers to
        (:func:`~.actions.capabilities_for`), its ``global:`` over, for a
        Member, the Project design's."""
        g = raw.get("global") or {}
        g = dict(g) if isinstance(g, dict) else {}
        if not g.get("experiment_type") and not g.get("chamber_layout"):
            try:
                from ..project import design_for_member
                design, _name = design_for_member(self._config_path.parent)
                g = {**dict(design or {}), **g}
            except Exception:  # noqa: BLE001
                pass
        from .actions import capabilities_for
        return capabilities_for(g, self._config_path.parent)

    def _reload_from_disk(self) -> None:
        if self._dirty:
            ans = QMessageBox.question(
                self, "Discard changes?",
                "You have unsaved changes that will be discarded.\n\nReload anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._load_from_disk()

    def _save_to_disk(self) -> None:
        # Capture the current script back into self._scripts.
        self._commit_canvas_to_model()

        ## Every script must have a name of its own: a Run, a Project
        ## Script and a Batch Run find a script by its name, and only the
        ## first of two could ever run (D22).
        problems = self._name_problems()
        if problems:
            QMessageBox.warning(
                self, "Cannot save",
                "Nothing was saved.\n\n" + "\n".join(problems)
                + "\n\nGive each script a name of its own in the Name field, "
                  "then save again.",
            )
            return

        # Read the full file, replace `scripts`, write back.
        try:
            raw = yaml.safe_load(self._config_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "Read error",
                f"Failed to re-read YAML before save:\n{self._config_path}\n\n{exc}",
            )
            return
        if not isinstance(raw, dict):
            raw = {}

        clean_scripts = [self._clean_script(s) for s in self._scripts]
        if clean_scripts:
            raw["scripts"] = clean_scripts
        elif "scripts" in raw:
            del raw["scripts"]

        text = yaml.dump(raw, default_flow_style=False, allow_unicode=True,
                         sort_keys=False)
        try:
            ## A new copy beside the file, then a rename: a save that fails
            ## part-way leaves the file as it was (D27).
            atomic_write_text(self._config_path, lambda handle: handle.write(text))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "Write error",
                f"Failed to write YAML:\n{self._config_path}\n\n{exc}",
            )
            return

        self._set_dirty(False)
        self.scriptsSaved.emit(self._config_path)
        self.statusBar().showMessage(
            f"Saved {len(clean_scripts)} script(s) to {self._config_path.name}", 4000
        )

    @staticmethod
    def _clean_script(script: dict[str, Any]) -> dict[str, Any]:
        """Return a cleaned copy of *script* suitable for YAML dump.

        * Drops empty / None fields (so the yaml stays tidy).
        * Ensures ``steps`` is a list of dicts (drops empty steps).
        * Preserves keys the editor does not understand — the seeded batch
          script's ``notes:``, or anything hand-written — a save must not be
          the event that deletes them.
        """
        out: dict[str, Any] = {}
        name = script.get("name", "")
        if isinstance(name, str) and name.strip():
            out["name"] = name.strip()
        else:
            out["name"] = "(unnamed)"
        for key, value in script.items():
            if key in ("name", "steps") or value in (None, "", [], {}):
                continue
            out[key] = value
        steps_raw = script.get("steps") or []
        out["steps"] = [
            ScriptEditorWindow._clean_step(s) for s in steps_raw
            if isinstance(s, dict) and s.get("action")
        ]
        return out

    @staticmethod
    def _clean_step(step: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"action": step["action"]}
        for k, v in step.items():
            if k == "action":
                continue
            if v is None or v == "":
                continue
            if isinstance(v, list) and not v:
                continue
            out[k] = v
        return out

    # ==================================================================
    # Script switcher & CRUD
    # ==================================================================

    def _rebuild_switcher(self, *, preferred_idx: int) -> None:
        self._cmb_script.blockSignals(True)
        self._cmb_script.clear()
        for s in self._scripts:
            self._cmb_script.addItem(_shown_name(s.get("name")))
        if preferred_idx < 0 or preferred_idx >= len(self._scripts):
            self._active_idx = -1
            self._canvas.load_script(None)
            self._inspector.clear()
        else:
            self._cmb_script.setCurrentIndex(preferred_idx)
            self._active_idx = preferred_idx
            self._canvas.load_script(self._scripts[preferred_idx])
        self._cmb_script.blockSignals(False)
        self._refresh_name_problem()
        self._refresh_preview()

    def _on_script_switched(self, idx: int) -> None:
        # Persist the current canvas state into the model before switching.
        self._commit_canvas_to_model()
        self._active_idx = idx
        if idx < 0:
            self._canvas.load_script(None)
            self._inspector.clear()
        else:
            self._canvas.load_script(self._scripts[idx])
        self._refresh_name_problem()
        self._refresh_preview()

    def _on_new_script(self) -> None:
        name, ok = QInputDialog.getText(
            self, "New script", "Script name:", text="untitled"
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if any(s.get("name") == name for s in self._scripts):
            QMessageBox.warning(self, "Duplicate name",
                                f"A script named {name!r} already exists.")
            return
        self._commit_canvas_to_model()
        self._scripts.append({"name": name, "steps": []})
        self._rebuild_switcher(preferred_idx=len(self._scripts) - 1)
        self._set_dirty(True)

    def _on_rename_script(self) -> None:
        if self._active_idx < 0:
            return
        current = self._scripts[self._active_idx].get("name", "")
        name, ok = QInputDialog.getText(
            self, "Rename script", "New name:", text=str(current)
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name == current:
            return
        if any(i != self._active_idx and s.get("name") == name
               for i, s in enumerate(self._scripts)):
            QMessageBox.warning(self, "Duplicate name",
                                f"A script named {name!r} already exists.")
            return
        self._commit_canvas_to_model()
        self._scripts[self._active_idx]["name"] = name
        self._rebuild_switcher(preferred_idx=self._active_idx)
        self._set_dirty(True)

    def _on_delete_script(self) -> None:
        if self._active_idx < 0:
            return
        name = self._scripts[self._active_idx].get("name", "")
        ans = QMessageBox.question(
            self, "Delete script?",
            f"Delete script {name!r}? This cannot be undone until you "
            f"click Reload from disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        del self._scripts[self._active_idx]
        new_idx = min(self._active_idx, len(self._scripts) - 1)
        self._rebuild_switcher(preferred_idx=new_idx)
        self._set_dirty(True)

    # ==================================================================
    # Canvas / palette / inspector wiring
    # ==================================================================

    def _on_palette_action(self, action_name: str) -> None:
        if self._active_idx < 0:
            # User hit an action tile before creating a script → create one.
            self._on_new_script()
            if self._active_idx < 0:
                return
        self._canvas.append_step(action_name)

    def _on_step_selected(self, row: int) -> None:
        if row < 0:
            self._inspector.clear()
        else:
            self._inspector.show_step(self._canvas.selected_step())

    def _on_canvas_changed(self) -> None:
        # Canvas is authoritative for the active script; sync into model.
        self._commit_canvas_to_model()
        # Re-sync the combobox label if the name changed.
        if self._active_idx >= 0:
            new_name = _shown_name(self._scripts[self._active_idx].get("name"))
            current_item_text = self._cmb_script.itemText(self._active_idx)
            if new_name != current_item_text:
                self._cmb_script.blockSignals(True)
                self._cmb_script.setItemText(self._active_idx, new_name)
                self._cmb_script.blockSignals(False)
        self._refresh_name_problem()
        self._set_dirty(True)
        self._refresh_preview()

    def _on_inspector_edited(self, step: dict[str, Any]) -> None:
        self._canvas.update_selected_step(step)

    def _commit_canvas_to_model(self) -> None:
        if self._active_idx < 0:
            return
        ## Merge, don't replace: the canvas edits only name and steps, and a
        ## script may carry keys it never showed — the seeded batch script's
        ## notes:, or anything hand-written — which a replace would silently
        ## delete on the next save.
        merged = dict(self._scripts[self._active_idx])
        merged.update(self._canvas.current_script())
        self._scripts[self._active_idx] = merged

    # ==================================================================
    # Names
    # ==================================================================

    def _name_problem(self, index: int) -> str:
        """What is wrong with the name of script *index*, or ``""``."""
        name = str(self._scripts[index].get("name") or "").strip()
        if not name:
            return "A script has no name."
        if any(i != index and str(s.get("name") or "").strip() == name
               for i, s in enumerate(self._scripts)):
            return (f"Two scripts are named {name!r}: only the first of them "
                    f"could ever run.")
        return ""

    def _name_problems(self) -> list[str]:
        problems: list[str] = []
        for index in range(len(self._scripts)):
            problem = self._name_problem(index)
            if problem and problem not in problems:
                problems.append(problem)
        return problems

    def _refresh_name_problem(self) -> None:
        """The Name field says what is wrong with the active script's name."""
        self._canvas.set_name_problem(
            self._name_problem(self._active_idx) if self._active_idx >= 0 else "")

    # ==================================================================
    # Dirty-state + preview
    # ==================================================================

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self._dirty_lbl.setText("● unsaved changes" if dirty else "")
        self._btn_save.setEnabled(dirty)

    def _refresh_preview(self) -> None:
        if self._preview.is_show_full():
            self._preview.set_scripts_block(
                [self._clean_script(s) for s in self._scripts]
            )
        else:
            if self._active_idx < 0:
                self._preview.set_script({"name": "(no script)", "steps": []})
            else:
                self._preview.set_script(
                    self._clean_script(self._canvas.current_script())
                )

    # ==================================================================
    # Theme toggle
    # ==================================================================

    def _toggle_theme(self) -> None:
        toggle_theme(button=self._btn_theme)

    # ==================================================================
    # Help
    # ==================================================================

    def _install_help_button(self) -> None:
        """Add the top-bar ``?``.  Silently skipped if help is unavailable."""
        try:
            from labkit.help import open_help
        except Exception:  # noqa: BLE001 - help is optional, the editor is not
            return
        from labkit.ui.icons import help_color

        btn = QToolButton()
        btn.setIcon(icon("help", color=help_color()))
        btn.setIconSize(QSize(22, 22))
        btn.setAutoRaise(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip("Help for the script editor  (F1)")
        btn.clicked.connect(lambda: open_help("scripts-editor"))
        self._top_bar.add_right(btn)

    #: Each pane's help: its section of the editor's topic.
    _PANE_HELP: dict[type, tuple[str, str]] = {
        Palette: ("scripts-editor#the-palette",
                  "The palette: adding a step, and why a tile is dimmed"),
        Canvas: ("scripts-editor#the-canvas",
                 "The canvas: a script's steps, in order"),
        Inspector: ("scripts-editor#the-inspector",
                    "The inspector: a step's parameters, and inheriting them"),
        Preview: ("scripts-editor#the-yaml-preview",
                  "The YAML preview: what Save to config writes"),
    }

    def _install_pane_help(self, *panes) -> None:
        """A ``?`` beside each pane's title, opening that pane's section.
        Silently skipped if help is unavailable."""
        try:
            from labkit.help import HelpButton
        except Exception:  # noqa: BLE001 - help is optional, the editor is not
            return
        for pane in panes:
            ref, tooltip = self._PANE_HELP[type(pane)]
            pane.add_title_widget(HelpButton(ref, pane, tooltip=tooltip))

    def _install_help_shortcut(self) -> None:
        try:
            from labkit.help import install_help_shortcut
        except Exception:  # noqa: BLE001
            return
        install_help_shortcut(self, "scripts-editor")

    # ==================================================================
    # Close handling
    # ==================================================================

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._dirty:
            ans = QMessageBox.question(
                self, "Unsaved changes",
                "You have unsaved script changes. Save before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Save:
                self._save_to_disk()
                if self._dirty:
                    event.ignore()
                    return
            elif ans == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
        super().closeEvent(event)


def _shown_name(name: Any) -> str:
    """A script's name as the switcher lists it."""
    text = str(name or "").strip()
    return text or "(no name)"


def launch(config_path: str | Path) -> None:
    """Stand-alone launcher for development.

    Usually the Hub or the Config Editor instantiates
    :class:`ScriptEditorWindow` directly; this entry point makes it easy to
    smoke-test in isolation.
    """
    import sys

    from labkit.gui_env import run_event_loop

    app = QApplication.instance() or QApplication(sys.argv)
    apply_app_identity(app)
    apply_saved_theme(app)
    win = ScriptEditorWindow(Path(config_path))
    win.show()
    raise SystemExit(run_event_loop(app))
