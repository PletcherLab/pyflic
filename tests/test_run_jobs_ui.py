"""``pyflic run-qc`` and ``pyflic run-analysis`` write what the Hub writes.

Each Job is held to the Analysis Hub's own button on a twin of the same
recording: Run QC, Run analysis (with the Bin size box), and on a Project
Analyze all members then Build combined analysis.  The same files, and the
same tables byte for byte.  The acceptance on a copy of
``test_experiment_small`` is marked slow.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from pyflic.base.hub import AnalysisHubWindow  # noqa: E402
from pyflic.base.run_jobs import report_job, run_analysis_job, run_qc_job  # noqa: E402

from test_run_jobs import (  # noqa: E402
    _small,
    assert_same_outputs,
    outputs,
    project,
    quiet,
    standalone,
)


@pytest.fixture
def told(monkeypatch) -> list[str]:
    said: list[str] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind,
                            lambda *args, **_kw: said.append(str(args[2])))
    return said


def _finish(hub) -> None:
    """Wait for the worker, then deliver the result it queued."""
    worker = hub._worker
    assert worker is not None and worker.wait(600000)
    for _ in range(20):
        QApplication.processEvents()


def _opened(folder: Path) -> AnalysisHubWindow:
    """The Hub on a recording, loaded as its Load leaves it."""
    hub = AnalysisHubWindow(target=str(folder))
    _finish(hub)
    assert hub.experiment is not None
    return hub


def _clicked(hub, button) -> None:
    button.click()
    _finish(hub)


def test_run_qc_writes_what_the_hubs_run_qc_writes(tmp_path, told):
    by_hub = standalone(tmp_path / "a" / "rec")
    by_job = standalone(tmp_path / "b" / "rec")
    hub = _opened(by_hub)
    try:
        _clicked(hub, hub.run_qc_btn)
    finally:
        hub.close()
    answer = quiet(run_qc_job, by_job)
    assert answer["ok"], answer["problems"]
    assert_same_outputs(outputs(by_job), outputs(by_hub))
    assert told == []


def test_run_analysis_writes_what_the_hubs_run_analysis_writes(tmp_path, told):
    by_hub = standalone(tmp_path / "a" / "rec")
    by_job = standalone(tmp_path / "b" / "rec")
    hub = _opened(by_hub)
    try:
        hub.spin_binsize.setValue(10.0)
        _clicked(hub, hub.run_analysis_btn)
    finally:
        hub.close()
    answer = quiet(run_analysis_job, by_job, 10.0, binsize_given=True)
    assert answer["ok"], answer["problems"]
    assert_same_outputs(outputs(by_job), outputs(by_hub))
    assert told == []


def test_on_a_member_each_job_writes_what_the_hub_writes_on_it_loaded(tmp_path, told):
    by_hub = project(tmp_path / "a" / "proj")
    by_job = project(tmp_path / "b" / "proj")
    hub = AnalysisHubWindow(target=str(by_hub))
    try:
        assert hub._load_member("long")
        _finish(hub)
        assert hub.experiment_name == "long"
        _clicked(hub, hub.run_qc_btn)
        _clicked(hub, hub.run_analysis_btn)
    finally:
        hub.close()
    for job in (run_qc_job, run_analysis_job):
        answer = quiet(job, by_job / "long")
        assert answer["ok"] and answer["result"]["kind"] == "member", answer["problems"]
    assert_same_outputs(outputs(by_job), outputs(by_hub))
    assert told == []


def test_on_a_project_run_analysis_is_analyze_all_then_combine(tmp_path, told):
    by_hub = project(tmp_path / "a" / "proj")
    by_job = project(tmp_path / "b" / "proj")
    hub = AnalysisHubWindow(target=str(by_hub))
    try:
        hub._run_all_members()
        _finish(hub)
        hub._build_combined()
        _finish(hub)
    finally:
        hub.close()
    answer = quiet(run_analysis_job, by_job)
    assert answer["ok"], answer["problems"]
    assert_same_outputs(outputs(by_job), outputs(by_hub))
    assert told == []


@pytest.mark.slow
def test_on_test_experiment_small_the_jobs_write_what_the_main_window_writes(tmp_path, told):
    by_hub = _small(tmp_path / "a")
    by_job = _small(tmp_path / "b")
    hub = _opened(by_hub)
    try:
        _clicked(hub, hub.run_qc_btn)
        _clicked(hub, hub.run_analysis_btn)
    finally:
        hub.close()
    for job in (run_qc_job, run_analysis_job):
        answer = quiet(job, by_job)
        assert answer["ok"], answer["problems"]
    assert_same_outputs(outputs(by_job), outputs(by_hub))
    answer = quiet(report_job, by_job)
    assert answer["ok"] and Path(answer["result"]["pdf"]).is_file(), answer["problems"]
