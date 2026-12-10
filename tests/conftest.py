"""Every test runs against a throwaway pyflic settings folder, and every Qt
test in one QApplication.

The shared part is pyLabKit's pytest plugin, ``labkit.testing``: offscreen Qt and
the Agg backend, one QApplication for the session, ``XDG_CONFIG_HOME`` and
``XDG_DATA_HOME`` in folders of each test's own (the apps save preferences to
``~/.config/pyflic/ui.json``: the theme a toggle chooses, the help window's
geometry), no AI keys, and ``sys.excepthook`` put back after each test.

What is pyFLIC's own is here:

* matplotlib is imported before Qt (``pyflic.base``'s docstring says why), and
  pyFLIC's choices for the UI kit are made (``pyflic.base.ui``), before any test
  module imports a window;
* the session's QApplication is made for every test, not only those that ask:
  widgets outliving their application is undefined behaviour, and was the
  likeliest cause of an intermittent segmentation fault in
  ``test_hub_ribbon_ui``'s ``hub`` fixture a quarter of the way through a full run;
* ``PYFLIC_TYPE_LIBRARY`` is cleared, so the type library is the one in the
  test's settings folder and a lab's real types stay out of the tests' type lists.
"""

from __future__ import annotations

import pytest

import pyflic.base  # noqa: F401  (matplotlib before Qt: see its docstring)
import pyflic.base.ui  # noqa: F401  (pyFLIC's choices for the UI kit)

pytest_plugins = ["labkit.testing"]


@pytest.fixture(scope="session", autouse=True)
def _one_qapplication(qapp):
    return qapp


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    monkeypatch.delenv("PYFLIC_TYPE_LIBRARY", raising=False)
