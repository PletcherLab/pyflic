"""An error escaping a button's handler is logged, and the window carries on.

PyQt6 aborts the process when an exception escapes a slot while
``sys.excepthook`` is the default, so one unexpected error in a handler took
every open window with it.  The hook is pyLabKit's
(``labkit.ui.excepthook.install_excepthook``, whose own tests cover an error
raised off the GUI thread and a window already gone); every pyFLIC window's
entry point installs it, with pyFLIC's words (``pyflic.base.ui.error_line``).
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from labkit.ui.excepthook import install_excepthook  # noqa: E402

from pyflic.base.ui import error_line, error_report, status_bar_errors  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _hook_put_back(monkeypatch):
    """Whatever hook a test installs is gone after it."""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)


def _raise_through_the_hook(message: str) -> None:
    try:
        raise RuntimeError(message)
    except RuntimeError:
        sys.excepthook(*sys.exc_info())


def test_an_error_goes_to_the_windows_status_bar_and_to_stderr(app, capfd):
    window = QMainWindow()
    install_excepthook(status_bar_errors(window), owner=window, message=error_line)
    _raise_through_the_hook("boom in a slot")
    assert window.statusBar().currentMessage() == (
        "Unexpected error, and the action was abandoned: RuntimeError: boom in a slot")
    assert "RuntimeError: boom in a slot" in capfd.readouterr().err


def test_the_hub_says_it_in_its_output_and_errors_tabs(app):
    from pyflic.base.hub import AnalysisHubWindow

    hub = AnalysisHubWindow()
    try:
        install_excepthook(hub._log_issue, owner=hub, message=error_report)
        _raise_through_the_hook("boom in the hub")
        for tab in (hub.errors, hub.log):
            text = tab.toPlainText()
            assert ("Unexpected error, and the action was abandoned: "
                    "RuntimeError: boom in the hub") in text
            assert "Traceback" in text
    finally:
        hub.close()


@pytest.mark.parametrize("module, function", [
    ("pyflic.base.hub", "main"),
    ("pyflic.base.config_editor", "launch"),
    ("pyflic.base.experiment_editor", "launch"),
    ("pyflic.base.qc_viewer", "main"),
    ("pyflic.base.plot_editor", "main"),
    ("pyflic.base.type_editor", "main"),
    ("pyflic.__main__", "_launch_help"),
])
def test_every_window_entry_point_installs_the_hook(module, function):
    source = inspect.getsource(getattr(importlib.import_module(module), function))
    assert "install_excepthook(" in source, f"{module}.{function} installs no hook"
