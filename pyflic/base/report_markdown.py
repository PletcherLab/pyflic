"""A report as Markdown: the same blocks the PDF is laid out from.

``write_markdown(doc, path)`` walks a :class:`~pyflic.base.report_layout.ReportDocument`
and writes ``path`` (a ``.md``) with its figures as PNGs in a folder beside it,
``<stem>_figures/``, linked by relative paths, so the Hub can show the report
as a tab and a person can open the folder anywhere.

Modelled on pySurvAnalysis's ``report_pkg/backends/markdown_backend.py`` (the
walk-the-blocks approach); the block types are pyflic's own, so the code is
not a copy.

Never fails the report: a block this module does not know is written as a
plain line naming it, and a figure that cannot be drawn is written as a note.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from . import report_layout as rl


def markdown_path(pdf_path: str | Path) -> Path:
    """``<same stem>.md`` beside *pdf_path*."""
    return Path(pdf_path).with_suffix(".md")


def _cell(text: Any) -> str:
    """One table cell: a pipe or a line break would break the row."""
    return str(text).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _text(text: Any) -> str:
    return str(text).strip()


def _table(block: rl.Table) -> list[str]:
    frame = block.frame
    if frame is None or len(frame.columns) == 0:
        return []
    shown = frame if block.max_rows is None else frame.head(block.max_rows)
    columns = [str(c) for c in shown.columns]
    numeric = [pd.api.types.is_numeric_dtype(shown[c])
               and not pd.api.types.is_bool_dtype(shown[c]) for c in shown.columns]
    lines: list[str] = []
    if block.caption:
        lines += [f"**{_text(block.caption)}**", ""]
    lines.append("| " + " | ".join(_cell(c) for c in columns) + " |")
    lines.append("|" + "|".join(" ---: " if n else " --- " for n in numeric) + "|")
    for row in shown.itertuples(index=False, name=None):
        cells = [rl.fmt_value(v, block.formats.get(col)) for col, v in zip(columns, row)]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    if block.max_rows is not None and len(frame) > block.max_rows:
        lines += ["", f"*{len(frame) - block.max_rows} more row(s) not shown.*"]
    return lines


class _Writer:
    def __init__(self, doc: rl.ReportDocument, path: Path) -> None:
        self.doc = doc
        self.path = path
        self.folder_name = f"{path.stem}_figures"
        self.figures = 0
        self.out: list[str] = []

    def block(self, lines: list[str]) -> None:
        if lines:
            self.out += lines + [""]

    def figure(self, plot: rl.Plot) -> list[str]:
        lines: list[str] = []
        if plot.title:
            lines += [f"**{_text(plot.title)}**", ""]
        try:
            image, _w, _h = rl.render_plot(
                plot.plot, plot.width or rl.CONTENT_W, plot.height,
                drop_title=bool(plot.title))
        except rl.NothingToDraw as note:
            return lines + [f"*{_text(note)}*"]
        except Exception as exc:  # noqa: BLE001 - one figure, not the report
            return lines + [f"*This figure could not be drawn: {_text(exc)}*"]
        from PIL import Image

        self.figures += 1
        name = f"figure_{self.figures:03d}.png"
        folder = self.path.parent / self.folder_name
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / name)
        alt = _text(plot.title or plot.caption or f"Figure {self.figures}")
        alt = re.sub(r"[\[\]\n]", " ", alt)
        lines.append(f"![{alt}]({self.folder_name}/{name})")
        if plot.caption:
            lines += ["", f"*{_text(plot.caption)}*"]
        return lines

    def add(self, block: Any) -> None:
        if isinstance(block, rl.Cover):
            self.block([f"*{_text(block.kind)}*"])
            self.block([f"# {_text(block.subject)}"])
            self.block([f"{_text(line)}  " for line in block.lines])
        elif isinstance(block, rl.Heading):
            level = 2 if block.level <= 1 else 3
            self.block([f"{'#' * level} {_text(block.text)}"])
        elif isinstance(block, rl.Paragraph):
            text = _text(block.text)
            self.block([f"*{text}*" if block.italic and text else text])
        elif isinstance(block, rl.Bullets):
            self.block([f"- {_text(item)}" for item in block.items])
        elif isinstance(block, rl.KeyValues):
            frame = pd.DataFrame(list(block.rows), columns=["", "Value"])
            self.block(_table(rl.Table(frame)))
        elif isinstance(block, rl.Callout):
            title = f"**{_text(block.title)}** " if block.title else ""
            tone = f"[{block.tone}] " if block.tone not in ("info", "neutral") else ""
            body = f"{tone}{title}{_text(block.text)}".splitlines() or [""]
            self.block([f"> {line}" for line in body])
        elif isinstance(block, rl.Table):
            self.block(_table(block))
        elif isinstance(block, rl.Plot):
            self.block(self.figure(block))
        elif isinstance(block, rl.PlotRow):
            for plot in block.plots:
                self.block(self.figure(plot))
        elif isinstance(block, (rl.PageBreak, rl.Spacer, rl.Contents)):
            return
        else:
            self.block([f"*(a {type(block).__name__} block is not shown in this "
                        + "Markdown copy; the PDF has it)*"])

    def render(self) -> str:
        for block in self.doc.blocks:
            try:
                self.add(block)
            except Exception as exc:  # noqa: BLE001 - never fail the report
                self.block([f"*(a {type(block).__name__} block could not be "
                            + f"written: {_text(exc)})*"])
        footer = f"*Generated {self.doc.generated} by {rl.APP_NAME} {self.doc.version}.*"
        return "\n".join(self.out + [footer]).rstrip() + "\n"


def write_markdown(doc: rl.ReportDocument, path: str | Path) -> Path:
    """Write *doc* as Markdown at *path*, its figures in ``<stem>_figures/``
    beside it, and return *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with doc._rc():
        text = _Writer(doc, path).render()
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def linked_figures(md_path: str | Path) -> list[Path]:
    """The figures the Markdown copy at *md_path* links, in its order: the
    PNGs :func:`write_markdown` wrote for it in ``<stem>_figures/``.  The
    folder is never emptied, so a figure an earlier, longer report left there
    is not one of them.  Empty when the copy cannot be read."""
    md = Path(md_path)
    folder = f"{md.stem}_figures"
    try:
        text = md.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    names = re.findall(r"\]\(" + re.escape(folder) + r"/(figure_\d+\.png)\)", text)
    return [md.parent / folder / name for name in dict.fromkeys(names)]


# ---------------------------------------------------------------------------
# Beside the PDF, and the Hub's listener
# ---------------------------------------------------------------------------

_listeners: list = []


def add_listener(callback) -> None:
    """Call *callback(md_path)* whenever a report's Markdown is written.  It
    runs on the writing thread, so a Qt listener only emits a signal."""
    if callback not in _listeners:
        _listeners.append(callback)


def remove_listener(callback) -> None:
    if callback in _listeners:
        _listeners.remove(callback)


def save_with_markdown(doc: rl.ReportDocument, pdf_path: str | Path) -> Path:
    """Write *doc* as a PDF at *pdf_path* and as ``<same stem>.md`` beside it,
    from the same document.  If the PDF fails, the Markdown is still written
    and the PDF's error is raised; a failure of the Markdown only prints a
    line and never takes the PDF down with it."""
    try:
        return doc.save(pdf_path)
    finally:
        md = markdown_path(pdf_path)
        try:
            write_markdown(doc, md)
        except Exception as exc:  # noqa: BLE001
            print(f"[report] could not write the Markdown copy {md}: {exc}")
        else:
            for callback in _listeners:
                try:
                    callback(md)
                except Exception:  # noqa: BLE001 - a dead listener, not a failed report
                    remove_listener(callback)
