"""The offer to file one recording folder, as the windows show it.

Three choices, the same words everywhere: **Move them into data** (here),
**Into a new folder…** (asks for a name, then makes that folder beside this
one) and **Not now**.  The Experiment Editor shows them in a notice bar
(:class:`FilingNotice`), which blocks nothing; the Analysis Hub asks with
:func:`ask_filing` when it is asked to load such a folder, since it could
only fail otherwise.  The moving itself is :mod:`pyflic.base.recording_folder`.
Nothing moves until a person chooses.
"""

from __future__ import annotations

import os

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from .recording_folder import DATA_DIRNAME, name_problem
from . import ui  # noqa: F401 - pyFLIC's choices for the UI kit
from labkit.ui.theme import Category
from labkit.ui.widgets import ActionButton

MOVE_HERE = "Move them into data"
NEW_FOLDER = "Into a new folder…"
NOT_NOW = "Not now"

#: What each choice returns from :func:`ask_filing`.
HERE = "here"
NEW = "new"
NOTHING = ""

#: Said wherever the offer is made.
EXPLAINED = (f"pyFLIC reads a recording only from a folder named {DATA_DIRNAME} "
             "inside the recording's folder.")


def offer_text(folder) -> str:
    """The offer, for the folder *folder*."""
    return (f"The recording's files sit loose in {os.path.basename(str(folder))}.  "
            f"{EXPLAINED}  Move them there now, or into a new folder beside this one?")


class FilingNotice(QFrame):
    """The Experiment Editor's notice: the offer and its three buttons, in a
    bar across the window.  Hidden until a loose recording is opened."""

    move_here = pyqtSignal()
    new_folder = pyqtSignal()
    not_now = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PyflicFilingNotice")
        ## The look of the editor's other notice, the Design tab's banner.
        self.setStyleSheet(
            "#PyflicFilingNotice { border: 1px solid palette(mid); border-radius: 6px; }")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 6, 10, 6)
        self.label = QLabel("")
        self.label.setWordWrap(True)
        row.addWidget(self.label, 1)
        self.move_button = ActionButton(MOVE_HERE, Category.LOAD)
        self.new_button = ActionButton(NEW_FOLDER, Category.LOAD)
        self.not_now_button = ActionButton(NOT_NOW, Category.NEUTRAL)
        for button, signal in ((self.move_button, self.move_here),
                               (self.new_button, self.new_folder),
                               (self.not_now_button, self.not_now)):
            button.setMinimumWidth(button.sizeHint().width())
            button.clicked.connect(lambda _checked=False, s=signal: s.emit())
            row.addWidget(button)
        self.setVisible(False)

    def show_for(self, folder) -> None:
        self.label.setText(offer_text(folder))
        self.setVisible(True)


def filing_question(parent: QWidget | None, folder) -> tuple[QMessageBox, dict]:
    """The Hub's question for *folder*, and its buttons by choice."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("The recording's files are loose")
    box.setText(offer_text(folder))
    box.setInformativeText(
        f"“{MOVE_HERE}” puts the DFM files, Program.txt, Messages.csv and Baselines.csv "
        f"in a {DATA_DIRNAME} folder here; flic_config.yaml stays where it is.  "
        f"“{NEW_FOLDER}” does the same in a new folder you name, made beside this one.  "
        f"“{NOT_NOW}” moves nothing and loads nothing.")
    buttons = {
        HERE: box.addButton(MOVE_HERE, QMessageBox.ButtonRole.AcceptRole),
        NEW: box.addButton(NEW_FOLDER, QMessageBox.ButtonRole.ActionRole),
        NOTHING: box.addButton(NOT_NOW, QMessageBox.ButtonRole.RejectRole),
    }
    box.setDefaultButton(buttons[HERE])
    box.setEscapeButton(buttons[NOTHING])
    return box, buttons


def ask_filing(parent: QWidget | None, folder) -> str:
    """Ask what to do with *folder*'s loose recording: :data:`HERE`,
    :data:`NEW` or :data:`NOTHING` (Not now, or the box closed)."""
    box, buttons = filing_question(parent, folder)
    box.exec()
    clicked = box.clickedButton()
    choice = next((choice for choice, button in buttons.items() if button is clicked),
                  NOTHING)
    box.deleteLater()            # parented to the window, it would live as long
    return choice


class NewFolderDialog(QDialog):
    """Asks for the new folder's name.  It starts as the recording folder's
    own name, to be changed; OK waits for a name that can be used, and the
    line under the box says what is wrong with one that cannot."""

    def __init__(self, folder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.folder = os.path.abspath(str(folder))
        self.setWindowTitle("Into a new folder")
        layout = QVBoxLayout(self)
        parent_folder = os.path.dirname(self.folder)
        intro = QLabel(
            f"The new folder is made beside this one, in {parent_folder}.  The "
            f"recording's files go into a {DATA_DIRNAME} folder inside it, and "
            "flic_config.yaml goes to its top.  Name the new folder:")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.name_edit = QLineEdit(os.path.basename(self.folder))
        layout.addWidget(self.name_edit)
        self.problem_label = QLabel("")
        self.problem_label.setWordWrap(True)
        self.problem_label.setObjectName("PyflicCardSubtitle")
        layout.addWidget(self.problem_label)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Make it and move")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.name_edit.textChanged.connect(lambda _text: self._check())
        self._check()
        self.resize(520, self.sizeHint().height())

    def name(self) -> str:
        return self.name_edit.text()

    def problem(self) -> str:
        return name_problem(self.folder, self.name())

    def _check(self) -> None:
        problem = self.problem()
        self.problem_label.setText(problem)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(not problem)

    def accept(self) -> None:  # noqa: D102 - refuses a name that is taken
        if self.problem():
            self._check()
            return
        super().accept()


def ask_new_folder_name(parent: QWidget | None, folder) -> str | None:
    """The new folder's name, or ``None`` when the person cancels."""
    dialog = NewFolderDialog(folder, parent)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    name = dialog.name()
    dialog.deleteLater()         # parented to the window, it would live as long
    return name if accepted else None
