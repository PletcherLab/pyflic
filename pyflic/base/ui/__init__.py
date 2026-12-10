"""pyFLIC's choices for pyLabKit's UI kit, made once, when this package is imported.

The theme, icons, widgets, settings, zoom views, tile strip and exception hook are
pyLabKit's (``labkit.ui``, in ``../pyLabKit``); pyFLIC's windows import them from there.
What is pyFLIC's own is said here, and every pyFLIC module that builds a window imports
this package first, so the choices are in place before the first widget:

* its glyphs: the analyses and plots only pyFLIC names, and its own versions of the five
  the apps draw differently (``ai``, ``batch``, ``csv``, ``help``, ``report``);
* its look: the Output and Errors logs wholly fixed-width, cards not outlined, a card's
  ``?`` beside its title, and a card's plain labels in qdarktheme's own text colours,
  which is how they read before the kit painted them;
* the plot dock's words (:data:`DOCK_LABELS`);
* the words an unexpected error is shown in (:func:`error_line`, :func:`error_report`);
* the card's ``?``, pyFLIC's help button, with pyFLIC's manual (:mod:`pyflic.help`).

The app's identity (its name, badge, ``Pyflic*`` object names and settings folder) is
said in :mod:`pyflic` itself.
"""

from __future__ import annotations

from collections.abc import Callable

from labkit.ui import icons as _icons
from labkit.ui import theme as _theme
from labkit.ui import widgets as _widgets
from labkit.ui.theme import Category
from labkit.ui.widgets import DockLabels

#: pyFLIC's glyphs beyond the 32 every app shares (``labkit.ui.icons.SHARED_GLYPHS``):
#: logical name -> (qtawesome glyph, the category it is tinted with).
GLYPHS: dict[str, tuple[str, Category | None]] = {
    # The five each app draws its own way.
    "ai":          ("fa5s.robot",               Category.TOOLS),
    "batch":       ("fa5s.layer-group",         Category.NEUTRAL),
    "csv":         ("fa5s.file-csv",            Category.ANALYZE),
    "help":        ("fa5s.question-circle",     None),
    "report":      ("fa5s.file-pdf",            Category.ANALYZE),
    # The analyses and plots, and the rest only pyFLIC names.
    "basic":       ("fa5s.chart-area",          Category.ANALYZE),
    "binned":      ("fa5s.stream",              Category.ANALYZE),
    "weighted":    ("fa5s.balance-scale",       Category.ANALYZE),
    "tidy":        ("fa5s.table",               Category.ANALYZE),
    "bootstrap":   ("fa5s.dice",                Category.ANALYZE),
    "lightphase":  ("fa5s.adjust",              Category.ANALYZE),
    "sensitivity": ("fa5s.sliders-h",           Category.ANALYZE),
    "transition":  ("fa5s.exchange-alt",        Category.ANALYZE),
    "feeding":     ("fa5s.utensils",            Category.PLOTS),
    "dot":         ("fa5s.braille",             Category.PLOTS),
    "well":        ("fa5s.vials",               Category.PLOTS),
    "compare_cfg": ("fa5s.exchange-alt",        Category.TOOLS),
    "reload":      ("fa5s.sync-alt",            Category.TOOLS),
    "file":        ("fa5s.folder-plus",         Category.TOOLS),
    "member":      ("fa5s.clone",               Category.NEUTRAL),
    "analyze":     ("fa5s.chart-area",          Category.ANALYZE),
}  # fmt: skip

#: The plot dock's clear buttons, in pyFLIC's words; its tabs are "Output" and "Errors".
DOCK_LABELS = DockLabels(
    "Clear Tabs",
    "Close all figure and artifact tabs and show the Output tab.",
    "Clear Output",
)


def error_line(exc_type: type[BaseException], exc: BaseException, _text: str) -> str:
    """The one line a window shows for an unexpected error (its traceback goes to the
    terminal): the action was abandoned, and what was raised."""
    return f"Unexpected error, and the action was abandoned: {exc_type.__name__}: {exc}"


def error_report(exc_type: type[BaseException], exc: BaseException, text: str) -> str:
    """What the Hub logs for an unexpected error: :func:`error_line`, then the
    traceback."""
    return f"{error_line(exc_type, exc, text)}\n{text}"


def status_bar_errors(window) -> Callable[[str], None]:
    """Where a window other than the Hub shows an unexpected error: one line in its
    status bar, for half a minute."""
    return lambda message: window.statusBar().showMessage(message, 30_000)


_icons.register_glyphs(GLYPHS)
_theme.configure(
    log_font="fixed",
    card_title_widgets="beside",
    card_outline=False,
    card_label_colors={"light": "#4d5157", "dark": "#e4e7eb"},
)

# The manual, and the card's ``?``: the help button draws on the glyphs above.
from labkit.help.button import card_help_button  # noqa: E402

from ... import help as _help  # noqa: E402,F401  (configures pyFLIC's manual)

_widgets.set_help_button_factory(card_help_button)

__all__ = [
    "DOCK_LABELS",
    "GLYPHS",
    "error_line",
    "error_report",
    "status_bar_errors",
]
