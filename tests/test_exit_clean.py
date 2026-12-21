"""Every entry point that runs an event loop deletes its windows before Python ends.

Closing a window hides it and does not delete it, so the windows lived until the
QApplication went, and PyQt's teardown then crashed now and then (exit code 139 after
the event loop had returned 0; the Lab Hub's ``docs/EXIT_CRASH_PLAN.md``). pyLabKit's
``labkit.gui_env.run_event_loop`` runs the loop and deletes them first; every entry
point runs its loop through it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pyflic

PACKAGE = Path(pyflic.__file__).resolve().parent

#: The modules with an entry point that runs an event loop (``main``, or
#: ``pyflic help``'s window in ``__main__``).
ENTRY_POINTS = (
    "__main__.py",
    "base/hub.py",
    "base/experiment_editor.py",
    "base/config_editor.py",
    "base/type_editor.py",
    "base/plot_editor.py",
    "base/qc_viewer.py",
    "base/script_editor/window.py",
)

#: ``app.exec()`` on the application: a dialog's ``exec()`` is not an event loop's end.
_APP_EXEC = re.compile(r"\bapp\.exec_?\(\)")
_MAKES_APP = re.compile(r"\bQApplication\(")
_IMPORTS_IT = re.compile(r"from labkit\.gui_env import [^\n]*\brun_event_loop\b")


def _source(relative: str) -> str:
    return (PACKAGE / relative).read_text(encoding="utf-8")


def test_each_entry_point_runs_its_event_loop_through_run_event_loop():
    for relative in ENTRY_POINTS:
        text = _source(relative)
        assert _IMPORTS_IT.search(text), relative
        assert "raise SystemExit(run_event_loop(app))" in text, relative
        assert not _APP_EXEC.search(text), f"{relative} still calls app.exec()"


def test_no_module_makes_an_application_without_run_event_loop():
    """A new entry point is caught too: whatever makes a QApplication is listed above."""
    makers = sorted(
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if _MAKES_APP.search(path.read_text(encoding="utf-8"))
    )
    assert makers == sorted(ENTRY_POINTS)
    for path in PACKAGE.rglob("*.py"):
        assert not _APP_EXEC.search(path.read_text(encoding="utf-8")), path
