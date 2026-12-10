"""The Hub's task worker captures its own thread's output, and only that.

The worker used to swap ``sys.stdout`` and ``sys.stderr`` for the whole
process while a task ran, so whatever the GUI thread printed meanwhile went
into the task's log.  ``route_output`` routes per thread instead, and closing
the Hub waits for a running task rather than destroying its thread (Qt aborts
the process on that).  Both are carried from PyTrackingAnalysis's
``apps/common.py`` (MIRRORED.md).
"""

from __future__ import annotations

import io
import os
import sys
import threading

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base.hub import AnalysisHubWindow, Worker, route_output, shutdown_worker  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_route_output_takes_only_its_own_threads_prints(capsys):
    before_out, before_err = sys.stdout, sys.stderr
    sink = io.StringIO()
    routed, release = threading.Event(), threading.Event()

    def task() -> None:
        with route_output(sink):
            print("from the task")
            print("task warning", file=sys.stderr)
            routed.set()
            release.wait(5)

    thread = threading.Thread(target=task)
    thread.start()
    assert routed.wait(5)
    print("from the main thread")
    release.set()
    thread.join(5)

    assert "from the task" in sink.getvalue()
    assert "task warning" in sink.getvalue()
    assert "from the main thread" not in sink.getvalue()
    captured = capsys.readouterr()
    assert "from the main thread" in captured.out
    assert "from the task" not in captured.out
    ## And the streams are put back once the last route closes.
    assert sys.stdout is before_out and sys.stderr is before_err


def test_the_hubs_worker_streams_its_task_and_not_the_gui_thread(app, capsys):
    lines: list[str] = []
    started, release = threading.Event(), threading.Event()

    def task():
        print("task line")
        started.set()
        release.wait(5)
        return None

    worker = Worker(task)
    worker.line.connect(lines.append)
    worker.start()
    assert started.wait(5)
    print("gui line")
    release.set()
    assert worker.wait(5000)
    for _ in range(10):
        app.processEvents()

    text = "".join(lines)
    assert "task line" in text
    assert "gui line" not in text
    assert "gui line" in capsys.readouterr().out


def test_shutdown_worker_waits_for_a_running_task(app):
    release = threading.Event()
    worker = Worker(lambda: release.wait(5))
    worker.start()
    assert worker.isRunning()
    threading.Timer(0.2, release.set).start()
    assert shutdown_worker(worker, timeout_ms=5000)
    assert not worker.isRunning()
    assert shutdown_worker(None)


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
