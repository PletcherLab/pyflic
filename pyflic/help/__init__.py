"""In-app help for pyflic: its pages, its table of contents, and its words.

Help topics are markdown files in :mod:`pyflic.help.content`, shipped with the
package so they are available to every install — including one made with
``pip install`` where no repository checkout exists.  The order they are read in,
and the reading guides, are :data:`~pyflic.help.toc.TOC` and
:data:`~pyflic.help.toc.GUIDES`.

The reader, the ``?`` button and F1 are pyLabKit's (``labkit.help``, in
``../pyLabKit``): this package gives them pyFLIC's manual, :data:`MANUAL`, once, when
it is imported.  What is pyFLIC's own is said here: its pages, its contents, every
word the reader shows, and the settings key it keeps its place under.

This package imports no Qt and nothing else of pyflic, so ``import pyflic.help`` works
headless (tests, ``pyflic help``'s topic list), and help can be changed without
touching the analysis pipeline.  See
``docs/adr/0004-help-rendering-and-reference-validation.md``.

Typical use from a GUI::

    from labkit.help import HelpButton, install_help_shortcut

    card.add_title_widget(HelpButton("app-hub#batch-panel"))
    install_help_shortcut(self, "app-hub")

and ``MANUAL.pages`` for the pages themselves (``available``, ``load``, ``search``).
"""

from __future__ import annotations

from labkit import help as _labhelp

from .toc import GUIDES, TOC, Guide, Section

#: The Markdown shown for a topic whose page is missing (``{topic}``).
_MISSING_MD = """# Help topic not available

The topic `{topic}` could not be loaded.

Nothing else in pyFLIC is affected — analysis, plotting and scripts work
normally. Use the topic list on the left to find what you need.
"""

#: Every word pyFLIC's reader and its ``?`` buttons show.
LABELS = _labhelp.HelpLabels(
    window_title="{app} Help",
    window_title_topic="{app} Help — {title}",
    back="Back",
    forward="Forward",
    search_placeholder="Search help…",
    no_matches="No matches for “{query}”",
    previous="‹ {title}",
    next="{title} ›",
    no_neighbour="—",
    missing_page=_MISSING_MD,
    button_tooltip="Open help for this section",
    contents_tip="Go to the first topic",
)

#: pyFLIC's manual: the pages in ``content/``, read in the order of :data:`TOC`, with
#: the reading guides of :data:`GUIDES`.  The reader keeps its place and size in the
#: settings under ``help_geometry``.
MANUAL = _labhelp.Manual.from_package(
    "pyflic.help", "content",
    contents=_labhelp.Contents.from_sections(TOC, GUIDES),
    labels=LABELS,
    geometry_key="help_geometry",
)

## The card's ``?`` (Card.set_help) is registered by pyflic.base.ui, which imports
## the widget kit; this package stays Qt-free.
_labhelp.configure(MANUAL, card_help=False)

__all__ = ["GUIDES", "LABELS", "MANUAL", "TOC", "Guide", "Section"]
