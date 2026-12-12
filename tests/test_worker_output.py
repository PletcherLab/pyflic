"""Closing the Hub mid-task asks, then waits for the task.

The worker is pyLabKit's (``labkit.worker.TaskWorker``): its own tests cover
that a task's thread, and only that thread, reaches its log, and that
``shutdown_worker`` waits for a running thread.  What is the Hub's is here: it
asks before it waits, a close can be called off, a task's result reaches the
Hub, and a wait that runs out leaves the Hub open with the task's result still
on its way to it.
"""

from __future__ import annotations

import os
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base import hub as hub_mod  # noqa: E402
from pyflic.base.hub import AnalysisHubWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_a_tasks_result_reaches_the_hub_and_its_prints_the_log(app):
    hub = AnalysisHubWindow()
    got: list = []
    result = {"loaded": object()}

    def task():
        print("task line")
        return result

    try:
        assert hub._start(task, "A task", got.append)
        assert hub._worker.wait(5000)
        for _ in range(10):
            app.processEvents()
        assert got == [result] and got[0] is result
        assert "task line" in hub.log.toPlainText()
    finally:
        hub.close()


def test_a_failed_tasks_box_says_why(app, monkeypatch):
    """The box shows the worker's first line, "<task> failed: <reason>", not the
    traceback's last line."""
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical",
                        lambda _parent, _title, text, *a, **k: shown.append(text))
    hub = AnalysisHubWindow()

    def task():
        raise ValueError("the design names no treatment")

    try:
        assert hub._start(task, "Build combined analysis")
        assert hub._worker.wait(5000)
        for _ in range(10):
            app.processEvents()
        assert shown == ["Build combined analysis failed: the design names no treatment"]
        assert "Traceback" in hub.log.toPlainText()
    finally:
        hub.close()


def _hub_running_a_task(app, release: threading.Event) -> AnalysisHubWindow:
    hub = AnalysisHubWindow()
    hub.show()
    assert hub._start(lambda: release.wait(10), "A long task")
    assert hub._worker is not None and hub._worker.isRunning()
    return hub


def test_closing_the_hub_mid_task_waits_for_it_when_asked_to(app, monkeypatch):
    asked: list[str] = []

    def answer(_parent, _title, text, *_args, **_kwargs):
        asked.append(text)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "question", staticmethod(answer))
    release = threading.Event()
    hub = _hub_running_a_task(app, release)
    worker = hub._worker
    threading.Timer(0.2, release.set).start()
    hub.close()
    assert asked and "A long task" in asked[0]
    assert not worker.isRunning()
    assert not hub.isVisible()


def test_closing_the_hub_mid_task_can_be_called_off(app, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *_a, **_k: QMessageBox.StandardButton.Cancel))
    release = threading.Event()
    hub = _hub_running_a_task(app, release)
    try:
        hub.close()
        assert hub.isVisible()
        assert hub._worker.isRunning()
    finally:
        release.set()
        assert hub._worker.wait(5000)
        for _ in range(10):
            app.processEvents()
        hub.close()


def test_a_wait_that_runs_out_leaves_the_hub_open_and_its_result_on_the_way(
        app, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *_a, **_k: QMessageBox.StandardButton.Ok))
    warned: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda _parent, _title, text, *_a, **_k: warned.append(text)))
    real = hub_mod.shutdown_worker
    monkeypatch.setattr(hub_mod, "shutdown_worker",
                        lambda worker, **kwargs: real(worker, timeout_ms=10, **kwargs))
    release = threading.Event()
    hub = _hub_running_a_task(app, release)
    try:
        hub.close()
        assert hub.isVisible() and warned and "A long task" in warned[0]
        assert not hub._worker.signalsBlocked()
    finally:
        release.set()
        assert hub._worker.wait(5000)
        for _ in range(10):
            app.processEvents()
        hub.close()
