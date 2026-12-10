"""Environment hygiene for the pyflic desktop apps."""

from __future__ import annotations

import os

# GNOME/IBus on Wayland manages these through ibus-ui-gtk3.  Leaving inherited
# module overrides set can make Qt/GTK complain at app startup.
INPUT_METHOD_ENV_VARS = ("QT_IM_MODULE", "GTK_IM_MODULE")


def sanitize_input_method_environment() -> None:
    """Remove desktop-session input-method overrides before Qt starts."""
    for name in INPUT_METHOD_ENV_VARS:
        os.environ.pop(name, None)


def install_excepthook(window, report=None) -> None:
    """Log an uncaught exception instead of losing the app to it.

    PyQt6 treats an exception escaping a slot as fatal and aborts the process
    while ``sys.excepthook`` is the default, so one unexpected error in a
    button's handler took every open window with it.  With this hook the
    handler that raised is abandoned and the window stays up.  The traceback
    goes to stderr, and to the window: to *report* (a callable taking the
    text; the Hub passes its ``_log_issue``) when given, else one line in the
    window's status bar.

    The text reaches the window through a signal, because ``sys.excepthook``
    runs in whichever thread raised.  Carried from pySurvAnalysis's and
    pyEggAnalysis's ``install_excepthook`` (MIRRORED.md); every pyflic
    window's entry point installs it.
    """
    import sys
    import traceback

    from PyQt6.QtCore import QObject, pyqtSignal

    class _ExceptionRelay(QObject):
        raised = pyqtSignal(str, str)

    relay = _ExceptionRelay(window)
    if report is not None:
        relay.raised.connect(lambda summary, text: report(f"{summary}\n{text}"))
    else:
        relay.raised.connect(
            lambda summary, _text: window.statusBar().showMessage(summary, 30000))

    def _hook(exc_type, exc, tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        text = "".join(traceback.format_exception(exc_type, exc, tb)).rstrip()
        try:
            stream = sys.__stderr__ or sys.stderr
            stream.write(text + "\n")
            stream.flush()
        except Exception:  # noqa: BLE001 - no console (a windowed build) is fine
            pass
        summary = ("Unexpected error, and the action was abandoned: "
                   f"{exc_type.__name__}: {exc}")
        try:
            relay.raised.emit(summary, text)
        except RuntimeError:  # the window is already gone
            pass

    sys.excepthook = _hook
