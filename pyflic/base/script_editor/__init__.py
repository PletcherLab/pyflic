"""Graphical Script Editor for pyflic YAML configs.

Public entry points:

* :class:`ScriptEditorWindow` — embeddable ``QMainWindow``
* :func:`launch` — stand-alone runner for development

See the plan at ``/home/scott/.claude/plans/`` for the design rationale.

Both are imported when first asked for (PEP 562), not with the package: the
catalogue (:mod:`.actions`, :mod:`.project_actions`) and the runners load no
Qt, so ``pyflic lint`` (a Lookup) can check scripts with them and a headless
Batch Run can pick and run its script without a display.
"""

__all__ = ["ScriptEditorWindow", "launch"]


def __getattr__(name: str):
    if name in __all__:
        from . import window

        return getattr(window, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
