# ruff: noqa: F811
"""The Hub shows a report as a tab beside its PDF: the experiment report, the
Project report, and View reports.  Headless, on small synthetic recordings."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import matplotlib

matplotlib.use("Agg")

from PyQt6.QtWidgets import QApplication

from labkit.ui.zoom import ZoomableMarkdownView
from tests.test_hub_slices_ui import (  # noqa: F401
    _finish,
    _hub,
    _loaded,
    _project,
    _quiet,
    app,
    hubs,
    ran_project,
    told,
)


def _tabs(hub) -> list[str]:
    return [hub.dock.tabText(i) for i in range(hub.dock.count())]


@pytest.fixture
def project_root(tmp_path, ran_project):
    import shutil

    root = tmp_path / "proj"
    shutil.copytree(ran_project, root)
    return root


def test_the_output_log_stays_the_first_tab(hubs, project_root):
    hub = hubs(project_root)
    assert hub.dock.tabText(0) == "Output" and hub.dock.widget(0) is hub.log


def test_create_report_opens_the_project_report_as_a_tab(hubs, project_root):
    hub = hubs(project_root)
    hub._project_report()
    _finish(hub)
    assert (project_root / "proj_report.pdf").is_file()
    assert (project_root / "proj_report.md").is_file()
    assert "proj report" in _tabs(hub)
    view = hub.dock.widget(_tabs(hub).index("proj report"))
    assert isinstance(view, ZoomableMarkdownView)
    assert "Members" in view._browser.toPlainText()


def test_a_second_run_replaces_the_tab(hubs, project_root):
    hub = hubs(project_root)
    for _ in range(2):
        hub._project_report()
        _finish(hub)
    assert _tabs(hub).count("proj report") == 1


def test_run_analysis_opens_the_experiment_report_as_a_tab(hubs, project_root):
    hub = hubs(project_root)
    _loaded(hub, "long")
    hub._run_selection("analyses")
    _finish(hub)
    member = project_root / "long"
    mds = list(member.rglob("experiment_report.md"))
    assert mds and mds[0].with_suffix(".pdf").is_file()
    assert "long report" in _tabs(hub)
    ## Nothing is written in the recording's data folder.
    assert not list((member / "data").glob("*.md"))


def test_view_reports_opens_the_markdown_tabs_and_says_when_one_is_missing(
        hubs, project_root, monkeypatch):
    hub = hubs(project_root)
    hub._project_report()
    _finish(hub)
    hub.dock.clear_figures()
    assert _tabs(hub) == ["Output", "Errors"]
    ## A member report from before pyFLIC wrote Markdown: a PDF, no .md.
    old = Path(hub.project.member_report_path("long"))
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"%PDF-1.4\n")
    opened: list[Path] = []
    monkeypatch.setattr(hub, "_open_externally", lambda p: opened.append(p) or True)
    hub._view_reports()
    assert "proj report" in _tabs(hub)
    assert "long report" not in _tabs(hub)
    assert old in opened
    assert "No Markdown copy of experiment_report.pdf" in hub.log.toPlainText()


def test_a_missing_markdown_opens_nothing(hubs, project_root):
    hub = hubs(project_root)
    before = _tabs(hub)
    assert hub.open_report(project_root / "nope_report.md") is False
    assert _tabs(hub) == before
    assert "No Markdown copy" in hub.log.toPlainText()


def test_a_report_written_off_the_gui_thread_is_shown_on_it(hubs, project_root):
    """The writer announces from the worker; the tab is made on the GUI thread."""
    import threading

    from pyflic.base import report_markdown as rm

    hub = hubs(project_root)
    md = project_root / "x_report.md"
    md.write_text("# Hello\n\ntext\n", encoding="utf-8")
    seen: list[threading.Thread] = []
    orig = hub.open_report
    hub.open_report = lambda p: seen.append(threading.current_thread()) or orig(p)
    t = threading.Thread(target=lambda: [cb(md) for cb in list(rm._listeners)])
    t.start()
    t.join()
    for _ in range(20):
        QApplication.processEvents()
    assert seen == [threading.main_thread()]
    assert "x report" in _tabs(hub)


def test_a_closed_hub_stops_listening(hubs, project_root):
    from pyflic.base import report_markdown as rm

    hub = hubs(project_root)
    assert hub._report_listener in rm._listeners
    hub.close()
    assert hub._report_listener not in rm._listeners


def test_create_report_puts_a_saved_narrative_into_the_project_report(hubs, project_root):
    """The Lab Hub's APP_FAULTS_PLAN, decision 8: the narrative a Project
    has saved goes into its report while the file exists."""
    from pyflic.base.ai import narrative_path
    from pyflic.base.project import Project

    proj = Project(str(project_root))
    _quiet(proj.build_combined_analysis)
    marker = "A saved narrative the Hub's report must carry: marker 9031."
    Path(narrative_path(proj)).write_text(marker + "\n", encoding="utf-8")
    hub = hubs(project_root)
    hub._project_report()
    _finish(hub)
    text = (project_root / "proj_report.md").read_text(encoding="utf-8")
    assert marker in text and "AI summary" in text
