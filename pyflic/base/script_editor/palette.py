"""Action palette — scrollable library of action tiles.

Emits :pyattr:`Palette.actionRequested` with the action string when the user
picks a tile (click or double-click on the keyboard-navigable list).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import ui  # noqa: F401 - pyFLIC's choices for the UI kit
from labkit.ui.icons import icon
from labkit.ui.theme import Category, category_color
from .actions import EXPERIMENT_REGISTRY, Action, Registry, unmet


# ---------------------------------------------------------------------------
# Tile
# ---------------------------------------------------------------------------

class _ActionTile(QPushButton):
    """Single tile in the palette — icon + label + one-line blurb."""

    def __init__(self, action: Action, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.action = action
        self.setCheckable(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(10)

        ico = QLabel(self)
        ico.setPixmap(icon(action.icon, category=action.category).pixmap(22, 22))
        lay.addWidget(ico, 0, Qt.AlignmentFlag.AlignTop)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(0)
        lbl = QLabel(action.label, self)
        lbl.setStyleSheet("font-weight: 600;")
        text_col.addWidget(lbl)
        blurb = QLabel(action.blurb, self)
        blurb.setStyleSheet("color: palette(mid); font-size: 9pt;")
        blurb.setWordWrap(True)
        text_col.addWidget(blurb)
        lay.addLayout(text_col, 1)

        col = category_color(action.category)
        self.setStyleSheet(
            f"QPushButton {{"
            f"  border-left: 3px solid {col};"
            f"  border-top: 1px solid palette(mid);"
            f"  border-right: 1px solid palette(mid);"
            f"  border-bottom: 1px solid palette(mid);"
            f"  border-radius: 6px;"
            f"  padding: 0;"
            f"  text-align: left;"
            f"  background: palette(base);"
            f"}}"
            f"QPushButton:hover {{ background: palette(midlight); }}"
            f"QPushButton:disabled {{ color: palette(mid); }}"
        )
        self.setToolTip(action.blurb)

    #: How far a dimmed tile fades: enough to read as "not for this
    #: experiment", not so far that its name cannot be read.
    DIMMED_OPACITY = 0.45

    def set_dimmed(self, dimmed: bool, reason: str = "") -> None:
        """Fade the tile when the experiment's type cannot run its action,
        and say why in the tooltip; restore it when it can.

        The fade is an opacity effect over the whole tile, because its text
        is in child labels with style sheets of their own, which a colour on
        the button never reached (D17).  The tile stays enabled: the action
        can still be added, and the canvas then marks the step.
        """
        if dimmed:
            if not isinstance(self.graphicsEffect(), QGraphicsOpacityEffect):
                effect = QGraphicsOpacityEffect(self)
                effect.setOpacity(self.DIMMED_OPACITY)
                self.setGraphicsEffect(effect)
            self.setToolTip(f"{self.action.blurb}\n\n⚠ {reason}" if reason
                            else self.action.blurb)
        else:
            self.setGraphicsEffect(None)
            self.setToolTip(self.action.blurb)


# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------

class Palette(QWidget):
    """Scrollable action library with a search box and category headers."""

    actionRequested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None, *,
                 registry: Registry | None = None) -> None:
        super().__init__(parent)
        #: The script level's actions: an Experiment Script's by default.
        self._registry = registry or EXPERIMENT_REGISTRY
        self._tiles: list[tuple[_ActionTile, Action]] = []
        self._category_headers: dict[Category, QLabel] = {}
        self._experiment_type: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        # Header: the title, then any title widgets, then the slack
        title = QLabel("Actions", self)
        title.setStyleSheet("font-size: 12pt; font-weight: 600;")
        self._title_row = QHBoxLayout()
        self._title_row.setContentsMargins(0, 0, 0, 0)
        self._title_row.setSpacing(6)
        self._title_row.addWidget(title)
        self._title_row.addStretch(1)
        outer.addLayout(self._title_row)

        # Search
        self._search = QLineEdit(self)
        self._search.setPlaceholderText("Search actions…")
        self._search.textChanged.connect(self._refilter)
        outer.addWidget(self._search)

        # Scrollable list of tiles
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        host = QWidget()
        host.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._tiles_lay = QVBoxLayout(host)
        self._tiles_lay.setContentsMargins(0, 0, 0, 0)
        self._tiles_lay.setSpacing(6)

        for cat, actions in self._registry.by_category().items():
            header = QLabel(cat.name, host)
            header.setStyleSheet(
                f"color: {category_color(cat)}; font-size: 10pt; "
                f"font-weight: 700; letter-spacing: 0.08em; padding-top: 6px;"
            )
            self._tiles_lay.addWidget(header)
            self._category_headers[cat] = header
            for act in actions:
                tile = _ActionTile(act, host)
                tile.clicked.connect(
                    lambda _checked, a=act.action: self.actionRequested.emit(a)
                )
                self._tiles_lay.addWidget(tile)
                self._tiles.append((tile, act))
        self._tiles_lay.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll, 1)

        self.setMinimumWidth(260)

    def add_title_widget(self, widget: QWidget) -> None:
        """Add *widget* (the window's help button) right after the pane's
        title.  The pane knows nothing about help; it offers the slot, as
        :meth:`labkit.ui.widgets.Card.add_title_widget` does."""
        self._title_row.insertWidget(self._title_row.count() - 1, widget, 0,
                                     Qt.AlignmentFlag.AlignVCenter)

    def set_experiment_type(self, et) -> None:
        """Re-tint tiles so ones the experiment's capabilities *et*
        (:func:`~.actions.capabilities_for`) cannot run appear dimmed."""
        self._experiment_type = et
        for tile, act in self._tiles:
            problem = unmet(act.requires, et)
            tile.set_dimmed(bool(problem), reason=problem or "")

    # ------------------------------------------------------------------
    # Search filter
    # ------------------------------------------------------------------

    def _refilter(self, query: str) -> None:
        q = query.strip().lower()
        any_visible_in_cat: dict[Category, bool] = {}
        for tile, act in self._tiles:
            match = (
                not q
                or q in act.action.lower()
                or q in act.label.lower()
                or q in act.blurb.lower()
            )
            tile.setVisible(match)
            any_visible_in_cat[act.category] = any_visible_in_cat.get(
                act.category, False
            ) or match
        # Hide category headers for which no tile matches.
        for cat, header in self._category_headers.items():
            header.setVisible(any_visible_in_cat.get(cat, False))
