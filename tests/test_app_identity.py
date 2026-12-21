"""What a person reads and sees pyFLIC as: its name and its badge.

The name, the glyph and the colour are stated once (``pyflic.APP_NAME``,
``APP_GLYPH``, ``APP_COLOR``).  The badge is drawn from them
(``labkit.ui.icons``), and every program that opens a window carries it as
its window and taskbar icon.  It is drawn nowhere inside a window: the title bar
already shows it.  The Pletcher Lab's Lab Hub draws the same badge on this app's
card from ``labapp.toml``, so that file must say what the constants say.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
import tomllib
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")

import pyflic  # noqa: E402
import pyflic.base  # noqa: E402,F401  (matplotlib before Qt: see its docstring)
from PyQt6.QtGui import QColor, QIcon  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from labkit import appinfo  # noqa: E402
from labkit.ui import icons  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def identified(app):
    """The application as a program leaves it once it has said who it is."""
    before = app.windowIcon()
    icons.apply_app_identity(app)
    yield app
    app.setWindowIcon(before)


# --------------------------------------------------------------------------- the name


def test_the_signature_is_stated_once_and_is_the_labs():
    assert pyflic.APP_NAME == "pyFLIC"
    assert pyflic.APP_GLYPH == "fa5s.utensils"
    assert pyflic.APP_COLOR == "#7c3aed"
    ## pyLabKit, which draws the badge, is told the same three, not a copy.
    info = appinfo.current()
    assert (info.name, info.glyph, info.color) == (
        pyflic.APP_NAME, pyflic.APP_GLYPH, pyflic.APP_COLOR)
    assert (info.package, info.config_folder, info.object_prefix) == (
        "pyflic", "pyflic", "Pyflic")


def test_the_app_manifest_says_what_the_constants_say():
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    assert manifest["app"]["name"] == pyflic.APP_NAME
    assert manifest["app"]["icon"] == pyflic.APP_GLYPH
    assert manifest["app"]["colour"] == pyflic.APP_COLOR
    assert manifest["windows"]["main"]["title"] == pyflic.APP_NAME


def test_every_command_the_manifest_names_is_installed_and_its_names_stay():
    """The Lab Hub starts each Window and asks each Lookup by the command the
    manifest names, which ``uv sync`` must install; and it relies on the
    Windows ``main`` and ``experiment`` and the Lookup ``version`` by name
    (``docs/LAB_HUB_INTEGRATION.md``, rule 1).  A placeholder stands inside one
    argument with its option, so the whole argument drops when there is
    nothing to hand over."""
    manifest = tomllib.loads((_REPO / "labapp.toml").read_text(encoding="utf-8"))
    scripts = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    installed = {**scripts["project"].get("scripts", {}),
                 **scripts["project"].get("gui-scripts", {})}
    assert {"main", "experiment"} <= set(manifest["windows"])
    assert "version" in manifest["lookups"]
    commands = [(w["start"], {}) for w in manifest["windows"].values()]
    commands += [(item.get("ask") or item["run"], item.get("values", {}))
                 for kind in ("lookups", "jobs") for item in manifest.get(kind, {}).values()]
    for command, values in commands:
        assert command[0] in installed, command
        for arg in command[1:]:
            for placeholder in re.findall(r"\{(\w+)\}", arg):
                ## A Handover item, or a value the command declares (format 2).
                assert placeholder in ("person", "folder", "store", *values), command
                assert arg == f"{{{placeholder}}}" or arg.startswith("--"), command


def test_asking_the_name_loads_neither_qt_nor_the_analysis_stack():
    """``pyflic version --json`` states the name, and must stay quick to ask."""
    import subprocess

    done = subprocess.run(
        [sys.executable, "-c",
         "import sys, pyflic; print(pyflic.APP_NAME); "
         "print(sorted(m for m in ('PyQt6', 'matplotlib', 'pandas', 'qtawesome') "
         "if m in sys.modules))"],
        capture_output=True, text=True, check=True, cwd=_REPO)
    assert done.stdout.split() == ["pyFLIC", "[]"]


# --------------------------------------------------------------------------- the badge


def _whitish(colour: QColor) -> bool:
    return colour.alpha() == 255 and min(colour.red(), colour.green(), colour.blue()) >= 200


@pytest.mark.parametrize("size", [16, 256])
def test_the_badge_is_the_glyph_in_white_on_a_rounded_square_of_the_colour(app, size):
    badge = icons.render_app_badge(size)
    assert (badge.width(), badge.height()) == (size, size)
    image = badge.toImage()
    ## The corners are rounded away: nothing is painted there.
    for x in (0, size - 1):
        for y in (0, size - 1):
            assert image.pixelColor(x, y).alpha() == 0, (x, y)
    ## Just inside the top edge, at mid-width, is the square itself.
    assert image.pixelColor(size // 2, 1) == QColor(pyflic.APP_COLOR)
    ## The glyph is white, inside the middle 58% of the side.  At 16 px it is nine
    ## pixels across and smoothed, so its lightest pixels are near white, not white.
    low, high = round(size * 0.21), round(size * 0.79)
    middle = [image.pixelColor(x, y) for x in range(low, high) for y in range(low, high)]
    assert sum(_whitish(c) for c in middle) >= 3
    if size >= 64:
        assert QColor("#ffffff") in middle
    ## ... and nowhere else.
    outside = [image.pixelColor(x, y) for x in range(size) for y in range(size)
               if not (low - 1 <= x <= high and low - 1 <= y <= high)]
    assert not any(_whitish(c) for c in outside)


def test_the_app_icon_holds_the_badge_at_every_size(app):
    icon = icons.app_icon()
    assert not icon.isNull()
    assert [s.width() for s in icon.availableSizes()] == [16, 24, 32, 48, 64, 128, 256]
    assert icons.APP_ICON_SIZES == (16, 24, 32, 48, 64, 128, 256)


def test_saying_who_the_app_is_gives_every_window_the_badge(identified):
    assert not identified.windowIcon().isNull()
    assert [s.width() for s in identified.windowIcon().availableSizes()] == list(
        icons.APP_ICON_SIZES)


# --------------------------------------------------------------------------- the Hub


def test_the_hub_window_carries_the_badge_as_its_icon(identified):
    from pyflic.base.hub import AnalysisHubWindow

    opened = AnalysisHubWindow()
    try:
        assert not opened.windowIcon().isNull()
        assert opened.windowIcon().cacheKey() == identified.windowIcon().cacheKey()
    finally:
        opened.close()


def test_the_hubs_ribbon_is_its_tiles_and_its_readout_and_nothing_else(app):
    """The badge is the window's icon and is not drawn in the ribbon as well: the
    lab owner had it taken out (2026-11-28), since the title bar already shows it."""
    from pyflic.base import hub

    opened = hub.AnalysisHubWindow()
    try:
        strip = opened._strip
        held = [strip.itemAt(i).widget() for i in range(strip.count())]
        assert held == [opened.tiles[key] for key, *_ in hub.TILE_SPECS] + [opened.readout]
    finally:
        opened.close()


def test_the_hub_program_says_who_it_is_before_it_opens_its_window(app, monkeypatch):
    """``pyflic hub`` as it is started: the window it opens has the icon and the name."""
    from pyflic.base import hub

    opened: list[hub.AnalysisHubWindow] = []

    class Recorded(hub.AnalysisHubWindow):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

        def show(self):  # the test looks at the window; nobody else has to
            pass

    monkeypatch.setattr(hub, "AnalysisHubWindow", Recorded)
    monkeypatch.setattr(hub, "sanitize_input_method_environment", lambda: None)
    monkeypatch.setattr(hub, "apply_saved_theme", lambda *args, **kwargs: None)
    monkeypatch.setattr(QApplication, "exec", lambda *args: 0)
    # The window is looked at after the loop, so it is not deleted as it ends.
    monkeypatch.setattr(hub, "run_event_loop", lambda app: app.exec())
    monkeypatch.setattr(sys, "argv", ["pyflic-hub"])
    monkeypatch.delenv("LABHUB_PERSON", raising=False)
    icon_before, name_before = app.windowIcon(), app.applicationName()
    app.setWindowIcon(QIcon())
    try:
        with pytest.raises(SystemExit) as stopped:
            hub.main()
        assert stopped.value.code == 0
        (window,) = opened
        try:
            assert not window.windowIcon().isNull()
            assert window.windowTitle() == "pyFLIC Analysis Hub"
        finally:
            window.close()
    finally:
        app.setWindowIcon(icon_before)
        app.setApplicationName(name_before)


def test_every_program_that_starts_an_application_says_who_it_is():
    """A new program with its own ``QApplication`` must call ``apply_app_identity``,
    or its windows show Python's icon in the taskbar."""
    starts = re.compile(r"\bQApplication\(sys\.argv\)")
    programs = [path for path in sorted((_REPO / "pyflic").rglob("*.py"))
                if starts.search(path.read_text(encoding="utf-8"))]
    assert {"hub.py", "qc_viewer.py", "plot_editor.py", "__main__.py"} <= {
        path.name for path in programs}
    for path in programs:
        source = path.read_text(encoding="utf-8")
        assert len(starts.findall(source)) == source.count("apply_app_identity(app)"), path


# --------------------------------------------------------------------------- Windows


class _Shell32:
    def __init__(self, fails: bool = False) -> None:
        self.fails = fails
        self.claimed: list[str] = []

    def SetCurrentProcessExplicitAppUserModelID(self, value: str) -> int:  # noqa: N802
        if self.fails:
            raise OSError("no such entry point")
        self.claimed.append(value)
        return 0


class _Windll:
    def __init__(self, shell32: _Shell32) -> None:
        self.shell32 = shell32


def test_on_windows_the_taskbar_is_told_the_windows_are_pyflics(app, monkeypatch):
    """Stood in for: this is not Windows.  What is checked is that the call is made,
    once, with the lab's identifier, before the icon is set."""
    shell32 = _Shell32()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", _Windll(shell32), raising=False)
    before = app.windowIcon()
    try:
        icons.apply_app_identity(app)
        assert shell32.claimed == ["PletcherLab.pyFLIC"]
        assert not app.windowIcon().isNull()
    finally:
        app.setWindowIcon(before)


def test_a_windows_that_refuses_never_stops_the_program(app, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", _Windll(_Shell32(fails=True)), raising=False)
    before = app.windowIcon()
    try:
        icons.apply_app_identity(app)
        assert not app.windowIcon().isNull()
    finally:
        app.setWindowIcon(before)


def test_a_windows_without_the_library_never_stops_the_program(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(ctypes, "windll", raising=False)
    icons.set_windows_app_id()


@pytest.mark.skipif(sys.platform == "win32", reason="the call is Windows' own there")
def test_off_windows_nothing_is_asked_of_the_taskbar(monkeypatch):
    shell32 = _Shell32()
    monkeypatch.setattr(ctypes, "windll", _Windll(shell32), raising=False)
    icons.set_windows_app_id()
    assert shell32.claimed == []


def test_a_pdf_report_names_the_app_by_its_official_name(tmp_path):
    """Document properties, page header and footer say pyFLIC, the shown name."""
    from pyflic.base import report_layout as rl

    doc = rl.ReportDocument("Experiment report", "quiet", generated="2026-01-01 12:00",
                            version="1.2.3")
    doc.add(rl.Cover("Experiment report", "quiet", ["Custom · single-well"]),
            rl.PageBreak(), rl.Paragraph("A second page, with a header and a footer."))
    texts = [t.get_text() for fig in doc._render_pages() for t in fig.texts]
    assert "pyFLIC · Experiment report" in texts
    assert any(t.endswith(" · pyFLIC 1.2.3") for t in texts)
    assert not any("pyflic" in t for t in texts)

    data = doc.save(tmp_path / "report.pdf").read_bytes()
    assert b"/Author (pyFLIC)" in data
    assert b"/Creator (pyFLIC 1.2.3)" in data
