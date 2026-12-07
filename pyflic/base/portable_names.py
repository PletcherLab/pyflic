"""Names a person types that become file names, held to one rule on every system.

The lab's data moves between its Linux and Windows computers, so a name made
on one must hold on the other.  Windows cannot have ``< > : " / \\ | ? *`` or a
control character in a file name, cannot end one with a full stop or a space,
and keeps ``CON``, ``PRN``, ``AUX``, ``NUL``, ``COM1`` to ``COM9`` and ``LPT1``
to ``LPT9`` for devices, whatever follows a full stop.  A ``:`` does worse
than fail there: ``Diet: pilot_Summary.csv`` is written into a hidden stream
of an empty file ``Diet``, which an ordinary copy leaves behind.

* :func:`name_problem` says why a new name cannot be used, so that it is
  refused where it is typed, on Linux too.
* :func:`file_stem` is the start of a file name made from a name already
  given, such as an old Project's: the name itself when Windows can hold it,
  so that such a Project's files keep the names they have, and otherwise the
  name with each character Windows refuses written ``_``.  Old work still
  opens and runs, whatever it is called.
"""

from __future__ import annotations

#: The characters Windows cannot have in a file or folder name.
WINDOWS_REFUSES = '<>:"/\\|?*'
#: The names Windows keeps for devices, matched before the first full stop,
#: in any case: a file cannot be called ``CON`` or ``nul.csv`` there.
DEVICE_NAMES = frozenset({"con", "prn", "aux", "nul",
                          *(f"com{i}" for i in range(1, 10)),
                          *(f"lpt{i}" for i in range(1, 10))})


def _refused(ch: str) -> bool:
    return ch in WINDOWS_REFUSES or ord(ch) < 32


def name_problem(name: str) -> str:
    """Why Windows cannot have *name* as a file or folder name, as a clause
    (``Windows cannot have “:” in a file name``), or ``""`` when it can."""
    bad = list(dict.fromkeys(ch for ch in name if _refused(ch)))
    if bad:
        shown = [f"“{ch}”" for ch in bad if ord(ch) >= 32]
        if len(shown) < len(bad):
            shown.append("a line break or another control character")
        listed = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " or " + shown[-1]
        return f"Windows cannot have {listed} in a file name"
    if name != name.rstrip(". "):
        return "Windows cannot have a file name that ends with a full stop or a space"
    if name.partition(".")[0].strip().casefold() in DEVICE_NAMES:
        return f"Windows keeps the name “{name.partition('.')[0].strip()}” for a device"
    return ""


def file_stem(name: str) -> str:
    """*name* as the start of a file name every system can hold (it is always
    followed by more, such as ``_Summary.csv``): *name* itself unless it has a
    character Windows refuses, each of which is then written ``_``."""
    return "".join("_" if _refused(ch) else ch for ch in name)
