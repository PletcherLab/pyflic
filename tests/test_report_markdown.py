"""A report as Markdown: the renderer, and both writers writing it beside the PDF."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from matplotlib.figure import Figure

from pyflic.base import report_layout as rl
from pyflic.base import report_markdown as rm
from pyflic.base.yaml_config import load_experiment_yaml


def _fig() -> Figure:
    fig = Figure(figsize=(3, 2))
    fig.add_subplot().plot([1, 2, 3])
    return fig


def _nothing():
    raise rl.NothingToDraw("No feeding event was detected.")


class _Odd:
    """A block type the renderer has never heard of."""


def _doc() -> rl.ReportDocument:
    doc = rl.ReportDocument("Experiment report", "my member", generated="2026-01-01 00:00",
                            version="1.2.3")
    frame = pd.DataFrame({"Treatment": ["Ctrl|a", "Exp"], "Licks": [10.0, 2.5],
                          "Analysed": ["yes", "NO"]})
    doc.add(
        rl.Cover("Experiment report", "my member", ["Two-well · 2026-01-01"]),
        rl.Heading("Quality control"),
        rl.Heading("Detail", level=2),
        rl.Paragraph("Plain text."),
        rl.Paragraph("Slanted.", italic=True),
        rl.Bullets(["one", "two"]),
        rl.KeyValues([("Type", "FLIC"), ("Layout", "two-well")]),
        rl.Callout("Look at this.", tone="warning", title="Careful"),
        rl.Table(frame, caption="Members", formats={"Licks": "{:.1f}"}),
        rl.PageBreak(), rl.Spacer(), rl.Contents(),
        rl.Plot(_fig, title="Time course", caption="Licks by bin."),
        rl.PlotRow([rl.Plot(_fig(), title="A"), rl.Plot(_nothing, title="B")]),
        rl.Plot(lambda: (_ for _ in ()).throw(RuntimeError("boom")), title="Broken"),
        _Odd(),
    )
    return doc


def test_every_block_type_is_written(tmp_path: Path):
    md = rm.write_markdown(_doc(), tmp_path / "report.md")
    text = md.read_text(encoding="utf-8")
    assert "# my member" in text and "Two-well · 2026-01-01" in text
    assert "\n## Quality control\n" in text and "\n### Detail\n" in text
    assert "Plain text." in text and "*Slanted.*" in text
    assert "- one\n- two" in text
    assert "| Type | FLIC |" in text.replace("|  | Value |", "") or "| Type | FLIC |" in text
    assert "> [warning] **Careful** Look at this." in text
    ## A table: caption, header, alignment row, cells formatted, pipes escaped.
    assert "**Members**" in text
    assert "| Treatment | Licks | Analysed |" in text
    assert "| --- | ---: | --- |" in text
    assert "| Ctrl\\|a | 10.0 | yes |" in text
    assert "Generated 2026-01-01 00:00 by" in text


def test_figures_are_png_files_beside_the_markdown_with_relative_links(tmp_path: Path):
    out = tmp_path / "sub" / "report.md"
    rm.write_markdown(_doc(), out)
    text = out.read_text(encoding="utf-8")
    folder = out.parent / "report_figures"
    pngs = sorted(p.name for p in folder.iterdir())
    assert pngs == ["figure_001.png", "figure_002.png"]
    assert "![Time course](report_figures/figure_001.png)" in text
    assert "![A](report_figures/figure_002.png)" in text
    assert "*Licks by bin.*" in text
    for name in pngs:
        assert (folder / name).read_bytes().startswith(b"\x89PNG")
    assert str(tmp_path) not in text


def test_the_figures_a_copy_links_are_the_ones_written_for_it(tmp_path: Path):
    """The folder is not emptied first: a figure an earlier, longer report
    left there is not one of this copy's."""
    out = tmp_path / "report.md"
    folder = tmp_path / "report_figures"
    folder.mkdir()
    (folder / "figure_003.png").write_bytes(b"left by an earlier report")
    rm.write_markdown(_doc(), out)
    assert rm.linked_figures(out) == [folder / "figure_001.png", folder / "figure_002.png"]
    assert rm.linked_figures(tmp_path / "never_written.md") == []


def test_a_figure_with_nothing_to_draw_or_that_fails_is_a_note_not_an_error(tmp_path: Path):
    text = rm.write_markdown(_doc(), tmp_path / "r.md").read_text(encoding="utf-8")
    assert "*No feeding event was detected.*" in text
    assert "*This figure could not be drawn: boom*" in text


def test_an_unknown_block_is_a_plain_line_naming_it(tmp_path: Path):
    text = rm.write_markdown(_doc(), tmp_path / "r.md").read_text(encoding="utf-8")
    assert "a _Odd block is not shown in this Markdown copy" in text


def test_the_markdown_is_deterministic(tmp_path: Path):
    a = rm.write_markdown(_doc(), tmp_path / "a" / "r.md").read_text(encoding="utf-8")
    b = rm.write_markdown(_doc(), tmp_path / "b" / "r.md").read_text(encoding="utf-8")
    assert a == b


def test_save_with_markdown_writes_both_and_announces_the_markdown(tmp_path: Path):
    heard: list[Path] = []
    rm.add_listener(heard.append)
    try:
        pdf = rm.save_with_markdown(_doc(), tmp_path / "x.pdf")
    finally:
        rm.remove_listener(heard.append)
    assert pdf.is_file() and (tmp_path / "x.md").is_file()
    assert heard == [tmp_path / "x.md"]


def test_the_markdown_is_written_when_the_pdf_fails(tmp_path: Path, monkeypatch):
    doc = _doc()

    def broken(path):
        raise OSError("disk full")

    monkeypatch.setattr(doc, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        rm.save_with_markdown(doc, tmp_path / "x.pdf")
    assert (tmp_path / "x.md").is_file()


def test_a_markdown_failure_does_not_fail_the_pdf(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rm, "write_markdown",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no")))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        pdf = rm.save_with_markdown(_doc(), tmp_path / "x.pdf")
    assert pdf.is_file() and "could not write the Markdown copy" in out.getvalue()


# ---- the two writers ----------------------------------------------------

def test_the_experiment_writer_writes_pdf_and_markdown(tmp_path: Path):
    from pyflic.base.pdf_report import write_experiment_report
    from tests.test_analytics import _write_synthetic_csv, _write_yaml

    proj = tmp_path / "member"
    _write_yaml(proj)
    _write_synthetic_csv(proj, dfm_id=1)
    exp = load_experiment_yaml(proj, parallel=False)
    out = tmp_path / "out" / "experiment_report.pdf"
    pdf = write_experiment_report(exp, out, metrics=("Licks",), include_comparison=False)
    md = out.with_suffix(".md")
    assert pdf.is_file() and md.is_file()
    text = md.read_text(encoding="utf-8")
    assert "## Quality control" in text and "## Results" in text
    assert not list((proj / "data").glob("*.md")) if (proj / "data").is_dir() else True


def test_the_project_writer_writes_pdf_and_markdown(tmp_path: Path):
    from pyflic.base.project import Project
    from pyflic.base.project_report import write_project_report
    from tests.test_hub_slices_ui import _project

    root = _project(tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        project = Project(root)
        project.run_all(make_reports=False)
        pdf = write_project_report(project, log=lambda *_a, **_k: None)
    md = Path(pdf).with_suffix(".md")
    assert Path(pdf).is_file() and md.is_file()
    assert "## Members" in md.read_text(encoding="utf-8")
