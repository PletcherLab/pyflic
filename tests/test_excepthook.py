"""An error escaping a button's handler is logged, and the window carries on.

PyQt6 aborts the process when an exception escapes a slot while
``sys.excepthook`` is the default, so one unexpected error in a handler took
every open window with it.  ``install_excepthook`` is carried from
pySurvAnalysis's and pyEggAnalysis's (MIRRORED.md), and every pyFLIC window's
entry point installs it.
"""

from __future__ import annotations

import importlib
import inspect
import os
import sys
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from pyflic.base.gui_env import install_excepthook  # noqa: E402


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
    install_excepthook(window)
    _raise_through_the_hook("boom in a slot")
    assert "boom in a slot" in window.statusBar().currentMessage()
    assert "RuntimeError: boom in a slot" in capfd.readouterr().err


def test_an_error_raised_off_the_gui_thread_reaches_the_window_on_it(app):
    window = QMainWindow()
    install_excepthook(window)
    thread = threading.Thread(target=_raise_through_the_hook, args=("boom off the thread",))
    thread.start()
    thread.join(5)
    for _ in range(10):
        app.processEvents()
    assert "boom off the thread" in window.statusBar().currentMessage()


def test_the_hub_says_it_in_its_output_and_errors_tabs(app):
    from pyflic.base.hub import AnalysisHubWindow

    hub = AnalysisHubWindow()
    try:
        install_excepthook(hub, report=hub._log_issue)
        _raise_through_the_hook("boom in the hub")
        assert "boom in the hub" in hub.errors.toPlainText()
        assert "boom in the hub" in hub.log.toPlainText()
    finally:
        hub.close()


def test_a_window_already_gone_costs_nothing(app, capfd):
    from PyQt6 import sip

    window = QMainWindow()
    install_excepthook(window)
    sip.delete(window)
    _raise_through_the_hook("boom after the window")
    assert "boom after the window" in capfd.readouterr().err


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
