"""Centralised icon factory.

Wraps ``qtawesome`` so glyph names live in one file and tinting follows
the active theme + category color.  Use ``icon("load")`` for a category
icon, or ``icon("fa5s.folder")`` for an explicit qtawesome name.

The app's own badge is here too: :func:`render_app_badge` draws it,
:func:`app_icon` is the window and taskbar icon made of it, and
:func:`apply_app_identity` is the one call each program makes once its
``QApplication`` exists.
"""

from __future__ import annotations

import sys

import qtawesome as qta
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import QApplication

from ... import APP_COLOR, APP_GLYPH, APP_NAME  # noqa: F401  (APP_NAME: for callers)
from .theme import Category, category_color, resolved_mode

# Logical name → (qtawesome glyph, default Category for tinting).
_GLYPHS: dict[str, tuple[str, Category | None]] = {
    # Navigation / sidebar
    "home":       ("fa5s.home",                Category.NEUTRAL),
    "project":    ("fa5s.folder-open",         Category.NEUTRAL),
    "run":        ("fa5s.bolt",                Category.LOAD),
    "plots":      ("fa5s.chart-bar",           Category.PLOTS),
    "qc":         ("fa5s.search",              Category.QC),
    "scripts":    ("fa5s.scroll",              Category.SCRIPTS),
    "tools":      ("fa5s.tools",               Category.TOOLS),
    "settings":   ("fa5s.cog",                 Category.NEUTRAL),
    "theme_dark": ("fa5s.moon",                Category.NEUTRAL),
    "theme_light":("fa5s.sun",                 Category.NEUTRAL),
    # Actions
    "load":       ("fa5s.download",            Category.LOAD),
    "remove":     ("fa5s.minus-circle",        Category.LOAD),
    "script":     ("fa5s.play",                Category.SCRIPTS),
    "basic":      ("fa5s.chart-area",          Category.ANALYZE),
    "csv":        ("fa5s.file-csv",            Category.ANALYZE),
    "binned":     ("fa5s.stream",              Category.ANALYZE),
    "weighted":   ("fa5s.balance-scale",       Category.ANALYZE),
    "tidy":       ("fa5s.table",               Category.ANALYZE),
    "bootstrap":  ("fa5s.dice",                Category.ANALYZE),
    "compare":    ("fa5s.code-branch",         Category.ANALYZE),
    "lightphase": ("fa5s.adjust",              Category.ANALYZE),
    "sensitivity":("fa5s.sliders-h",           Category.ANALYZE),
    "transition": ("fa5s.exchange-alt",        Category.ANALYZE),
    "pdf":        ("fa5s.file-pdf",            Category.ANALYZE),
    "plot":       ("fa5s.chart-line",          Category.PLOTS),
    "feeding":    ("fa5s.utensils",            Category.PLOTS),
    "dot":        ("fa5s.braille",             Category.PLOTS),
    "well":       ("fa5s.vials",               Category.PLOTS),
    "lint":       ("fa5s.spell-check",         Category.TOOLS),
    "compare_cfg":("fa5s.exchange-alt",        Category.TOOLS),
    "clear":      ("fa5s.trash-alt",           Category.TOOLS),
    "config":     ("fa5s.sliders-h",           Category.TOOLS),
    "reload":     ("fa5s.sync-alt",            Category.TOOLS),
    "refresh":    ("fa5s.sync-alt",            Category.TOOLS),
    "file":       ("fa5s.folder-plus",         Category.TOOLS),
    "add":        ("fa5s.plus-circle",         Category.LOAD),
    "delete":     ("fa5s.times-circle",        Category.QC),
    "menu":       ("fa5s.ellipsis-v",          Category.NEUTRAL),
    "report":     ("fa5s.file-pdf",            Category.ANALYZE),
    # File menu
    "open":       ("fa5s.folder-open",         Category.NEUTRAL),
    "save":       ("fa5s.save",                Category.LOAD),
    "save_as":    ("fa5s.file-export",         Category.LOAD),
    "new":        ("fa5s.file",                Category.NEUTRAL),
    # Tile strip (Batch / Project / AI)
    "batch":      ("fa5s.layer-group",         Category.NEUTRAL),
    "member":  ("fa5s.clone",               Category.NEUTRAL),
    "ai":         ("fa5s.robot",               Category.TOOLS),
    "analyze":    ("fa5s.chart-area",          Category.ANALYZE),
    # Misc
    "warning":    ("fa5s.exclamation-triangle",Category.QC),
    "info":       ("fa5s.info-circle",         Category.NEUTRAL),
    "help":       ("fa5s.question-circle",     None),
    "play":       ("fa5s.play",                Category.LOAD),
    "stop":       ("fa5s.stop",                Category.QC),
    "browse":     ("fa5s.ellipsis-h",          Category.NEUTRAL),
}


def _tint_for(category: Category | None) -> str:
    if category is None:
        # Default tint = a neutral foreground that reads on either theme.
        return "#cbd5e1" if resolved_mode() == "dark" else "#334155"
    return category_color(category)


#: Amber used for help affordances, light/dark.  Matches the dirty-state
#: colour already used by the script editor.  This is the *accent*: hover,
#: focus, the one help button in a window's top bar.
HELP_COLOR: dict[str, str] = {"light": "#d97706", "dark": "#fbbf24"}

#: Resting colour for inline ``?`` markers.  A form with a help button on
#: every row turned into a column of amber dots that read louder than the
#: fields themselves, so at rest they sit back in a warm grey and only take
#: the accent under the pointer.
HELP_COLOR_MUTED: dict[str, str] = {"light": "#a8a29e", "dark": "#9c968e"}


def help_color(*, muted: bool = False) -> str:
    """The colour help buttons use in the current theme.

    *muted* asks for the quiet resting tint used by inline ``?`` markers;
    the default is the amber accent used on hover and for top-bar buttons.
    """
    table = HELP_COLOR_MUTED if muted else HELP_COLOR
    return table[resolved_mode()]


def help_hover_background() -> str:
    """A faint amber wash for a help button under the pointer."""
    hexcol = HELP_COLOR[resolved_mode()].lstrip("#")
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
    alpha = 0.16 if resolved_mode() == "light" else 0.22
    return f"rgba({r}, {g}, {b}, {alpha})"


def icon(name: str, category: Category | None = None, color: str | None = None) -> QIcon:
    """Return a themed QIcon for *name*.

    *name* is either a logical key (``"load"``) or an explicit qtawesome
    glyph (``"fa5s.folder-open"``).  *category* overrides the default
    tint registered for that key; *color* overrides both with an explicit
    CSS colour, for affordances that sit outside the category palette.
    """
    if name in _GLYPHS:
        glyph, default_category = _GLYPHS[name]
    else:
        glyph, default_category = name, None
    if color is None:
        color = _tint_for(category if category is not None else default_category)
    return qta.icon(glyph, color=color)


# ---------------------------------------------------------------------------
# The app's badge
# ---------------------------------------------------------------------------

#: The sizes :func:`app_icon` holds the badge at, in px.
APP_ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)

#: What Windows files this app's windows under in the taskbar.  An identifier,
#: not a shown name: a shortcut pinned to the taskbar is tied to it.
WINDOWS_APP_ID = "PletcherLab.pyFLIC"


def render_app_badge(size: int) -> QPixmap:
    """The app's badge at *size* px: its glyph in white on a rounded square of its colour.

    The same badge the Lab Hub shows on this app's card.
    """
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    s = float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(APP_COLOR))
    corner = s * 0.22
    p.drawRoundedRect(QRectF(0, 0, s, s), corner, corner)
    glyph = s * 0.58
    side = max(1, round(glyph))
    glyph_pm = qta.icon(APP_GLYPH, color="#ffffff").pixmap(side, side)
    target = QRectF((s - glyph) / 2, (s - glyph) / 2, glyph, glyph)
    p.drawPixmap(target, glyph_pm, QRectF(glyph_pm.rect()))
    p.end()
    return pm


def app_icon() -> QIcon:
    """The window and taskbar icon of every pyFLIC program: the badge, at several sizes."""
    ico = QIcon()
    for size in APP_ICON_SIZES:
        ico.addPixmap(render_app_badge(size))
    return ico


def set_windows_app_id() -> None:
    """On Windows, file this process's windows under pyFLIC in the taskbar.

    Without an explicit AppUserModelID Windows groups them under ``python.exe``
    and shows Python's icon whatever icon the windows carry.  It must be set
    before the first window is created.  Does nothing on any other platform,
    and never raises: a taskbar icon is not worth a program that does not start.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
    except Exception:  # noqa: BLE001
        pass


def apply_app_identity(app: QApplication) -> None:
    """Make *app*'s windows pyFLIC's: the badge as their icon, and on Windows the
    taskbar entry too.

    Every program that opens a window calls this once, right after its
    ``QApplication`` exists and before it creates a window.  The application
    icon is what the taskbar shows on Windows, X11 and macOS, and what a window
    that sets no icon of its own carries.
    """
    set_windows_app_id()
    app.setWindowIcon(app_icon())
