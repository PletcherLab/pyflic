"""
Unified ``pyflic`` CLI entry.

Run with no arguments to launch the analysis hub::

    pyflic                        -- launch the analysis hub GUI

Or dispatch to a subcommand::

    pyflic hub [dir] [--person HANDLE]
                                  -- launch the analysis hub GUI, for a
                                     person when a launcher names one
    pyflic config [dir | file]    -- launch the config editor GUI (default:
                                     the current folder's flic_config.yaml)
    pyflic experiment [dir | file] [--person HANDLE]
                                  -- launch the Experiment Editor: one
                                     recording's about:, design and chambers
                                     (default: the current folder), for a
                                     person when a launcher names one
    pyflic qc [dir]               -- launch the QC viewer (default: the
                                     current folder)
    pyflic plots [project]        -- launch the Plot Editor (project level)
    pyflic help [topic]           -- open the help window
    pyflic lint <dir | file> [--json]
                                  -- validate configs and report migrations;
                                     with --json, as JSON (a Lookup)
    pyflic inspect <folder>       -- say what a folder is, as JSON (a Lookup:
                                     it writes nothing)
    pyflic experiment-types [folder]
                                  -- the Experiment Types and Chamber Layouts
                                     a config can name, as JSON (a Lookup)
    pyflic describe show <folder> -- a recording's description, as the
                                     Experiment Editor shows it, as JSON (a
                                     Lookup)
    pyflic describe set <folder> [--from FILE | -] [--commit]
                                  -- write a description into flic_config.yaml
                                     as the Experiment Editor saves it (a Job:
                                     a dry run unless --commit)
    pyflic move-into-data <folder> [--new-folder NAME] [--commit]
                                  -- move a recording's loose files into
                                     data/ (a Job: a dry run unless --commit)
    pyflic project init <folder> [--design FILE | -] [--commit]
                                  -- make a Project of a folder of
                                     recordings, as Initialize existing
                                     directory... does (a Job: a dry run
                                     unless --commit)
    pyflic project create <folder> --recording R [--recording R ...] [--commit]
                                  -- make a new Project whose members read
                                     recordings where they are (a Job: a dry
                                     run unless --commit)
    pyflic run-qc <folder>        -- Run QC, as the Hub's button does (a Job:
                                     it writes its results each time)
    pyflic run-analysis <folder> [--binsize MIN]
                                  -- Run analysis; on a Project, Analyze all
                                     and the Combined Analysis (a Job: it
                                     writes its results each time)
    pyflic clear-cache <dir>      -- remove <dir>/.pyflic_cache
    pyflic report <dir> [--json]  -- write a PDF report; with --json, as a
                                     Job that says what it wrote
    pyflic batch <dir> [script]   -- run the designated Project Script in
                                     every Project under <dir>
    pyflic skill                  -- pyFLIC's own Skill for Claude, the text
                                     of its SKILL.md, as JSON (a Lookup)
    pyflic version [--json]       -- print the installed version; with
                                     --json, the name, version and commit

Commands taking a directory decide what to do from its marker file: a
``project.yaml`` means Project, a ``flic_config.yaml`` means Experiment
Directory. No command needs a level flag.

A Lookup prints one JSON answer and changes nothing on disk; a Job prints
one JSON answer saying what it would change, and changes it only with
``--commit``.  ``pyflic <command> --help`` says what each one does.

Use ``pyflic --help`` (or ``-h``) for this list; ``pyflic help`` opens the
graphical help.

Every tool also has an entry point of its own::

    pyflic-hub [dir]              -- the analysis hub (as pyflic hub)
    pyflic-config [dir | file]    -- the config editor (as pyflic config)
    pyflic-experiment [dir | file] [--person HANDLE]
                                  -- the Experiment Editor (as pyflic experiment)
    pyflic-qc [dir]               -- the QC viewer (as pyflic qc)
    pyflic-plots [project]        -- the Plot Editor (as pyflic plots)
    pyflic-lint <dir | file> [--json]
                                  -- the linter (as pyflic lint)
    pyflic-types [type]           -- the Experiment Type Editor, which has
                                     no pyflic subcommand
"""

from __future__ import annotations

import sys
from pathlib import Path


_COMMANDS = ("config", "experiment", "qc", "hub", "plots", "lint", "inspect",
             "experiment-types", "describe", "move-into-data", "project", "run-qc",
             "run-analysis", "clear-cache", "report", "batch", "skill", "version", "help")
#: The Jobs that are commands of their own (``pyflic.base.jobs``).
_JOBS = ("move-into-data", "run-qc", "run-analysis")

#: ``pyflic batch --help``.
_BATCH_HELP = """\
usage: pyflic batch <dir> [script]

Run one Project Script in every Project under <dir>: the script named
[script], else the one batch.yaml in <dir> names, else each Project's own
'batch' script (or its first).  A Project is a folder with a project.yaml
and at least one member folder in it; <dir> is the folder that holds the
Projects, never a Project itself.

The Exclusion Sheet in <dir> (remove_chambers.csv), if there is one, is
applied to the Projects that run, first.  Each Project's script is checked
before it runs.  A Project whose script has a problem, or a member of which
fails, is reported as failed, and the run goes on to the next Project.  The
last line says how many Projects completed and names the rest.

Exit status: 0 when every Project completed; 1 when any Project failed or
none was found; 2 when no <dir> is given.
"""

#: The Lookups that are commands of their own (``pyflic.base.lookups``).
#: ``lint --json`` and ``describe show`` are reached through ``lint`` and
#: ``describe``.
_LOOKUPS = ("inspect", "experiment-types", "skill")


def _classify(path) -> str:
    """What *path* is: ``"project"``, ``"experiment"``, ``"batch"``, or ``""``.

    The marker file is the whole test (ADR-0005/0006), which is why no
    level-aware command needs a flag.
    """
    from pyflic.base import batch as _batch
    from pyflic.base import project as _project

    if _project.is_project_dir(path):
        return "project"
    if _project.is_experiment_dir(path):
        return "experiment"
    if _batch.is_batch_dir(path):
        return "batch"
    return ""


def _print_help() -> None:
    print(__doc__ or "pyflic CLI")


_NO_DISPLAY_HINT = (
    "pyflic help needs a graphical display.\n"
    "On a headless machine, read the topics as plain text instead:\n"
    "  python -c \"from pyflic.help import MANUAL; "
    "print(MANUAL.pages.load('getting-started').source)\"\n"
    "Topic names are listed by:\n"
    "  python -c \"from pyflic.help import MANUAL; "
    "print(*MANUAL.contents.topic_ids(), sep=chr(10))\""
)


def _launch_help(topic: str | None) -> None:
    """Open the help window as a standalone application.

    Note that a missing or unusable Qt platform plugin aborts inside Qt
    itself (``qFatal``) before Python regains control, so that particular
    failure cannot be turned into a friendly message here.  Everything that
    *is* catchable gets one.
    """
    try:
        from PyQt6.QtWidgets import QApplication
    except Exception as exc:  # noqa: BLE001
        print(f"could not load the Qt GUI toolkit: {exc}", file=sys.stderr)
        print(_NO_DISPLAY_HINT, file=sys.stderr)
        raise SystemExit(1) from exc

    import pyflic.base.ui  # noqa: F401 - pyFLIC's choices for the UI kit, and its manual
    from labkit.gui_env import run_event_loop
    from labkit.help import open_help
    from labkit.ui.excepthook import install_excepthook
    from labkit.ui.icons import apply_app_identity
    from labkit.ui.theme import apply_saved_theme
    from pyflic.base.ui import error_line, status_bar_errors
    from pyflic.help import MANUAL

    available = MANUAL.pages.available()
    if topic is not None and topic not in available:
        print(f"unknown help topic: {topic!r}", file=sys.stderr)
        print("available topics:", file=sys.stderr)
        for name in available:
            print(f"  {name}", file=sys.stderr)
        raise SystemExit(2)

    try:
        app = QApplication.instance() or QApplication(sys.argv)
    except Exception as exc:  # noqa: BLE001
        print(f"could not start a graphical session: {exc}", file=sys.stderr)
        print(_NO_DISPLAY_HINT, file=sys.stderr)
        raise SystemExit(1) from exc

    apply_app_identity(app)
    apply_saved_theme(app)
    win = open_help(topic)
    if win is None:
        print("could not open the help window", file=sys.stderr)
        print(_NO_DISPLAY_HINT, file=sys.stderr)
        raise SystemExit(1)
    install_excepthook(status_bar_errors(win), owner=win, message=error_line)
    raise SystemExit(run_event_loop(app))


def _describe(rest: list[str]) -> int:
    """``pyflic describe show`` (a Lookup) and ``pyflic describe set`` (a Job)."""
    from pyflic.base.jobs import HELP

    if rest and rest[0] == "show":
        from pyflic.base.lookups import main as lookup_main
        return lookup_main("describe show", rest[1:])
    if rest and rest[0] == "set":
        from pyflic.base.jobs import main as job_main
        return job_main("describe set", rest[1:])
    if rest and rest[0] in ("-h", "--help"):
        sys.stdout.write(HELP["describe"])
        return 0
    print(HELP["describe"].split("\n\n")[0], file=sys.stderr)
    print("pyflic describe is followed by show or set.  Run `pyflic describe --help` to "
          "see what each does.", file=sys.stderr)
    return 2


def _project(rest: list[str]) -> int:
    """``pyflic project init`` and ``pyflic project create`` (Jobs)."""
    from pyflic.base.jobs import HELP

    if rest and rest[0] in ("init", "create"):
        from pyflic.base.jobs import main as job_main
        return job_main(f"project {rest[0]}", rest[1:])
    if rest and rest[0] in ("-h", "--help"):
        sys.stdout.write(HELP["project"])
        return 0
    print(HELP["project"].split("\n\n")[0], file=sys.stderr)
    print("pyflic project is followed by init or create.  Run `pyflic project --help` to "
          "see what each does.", file=sys.stderr)
    return 2


def _utf8_output() -> None:
    """Write stdout and stderr as UTF-8, whatever the system's code page.

    On Windows a stream sent to a file or a pipe (the log the Lab Hub keeps
    of a window, or ``pyflic batch DIR > log.txt``) takes the ANSI code page,
    cp1252, which has no "→": a progress line holding one stopped the run
    with a UnicodeEncodeError.  A console on Windows, and Linux and macOS,
    are UTF-8 already and are left as they are.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = str(getattr(stream, "encoding", None) or "").lower().replace("-", "")
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None or encoding in ("utf8", "utf_8"):
            continue
        try:
            reconfigure(encoding="utf-8", errors="backslashreplace")
        except (ValueError, OSError):      # a stream that cannot change; leave it
            pass


def main() -> None:
    _utf8_output()
    argv = sys.argv[1:]
    if argv and argv[0] in ("-h", "--help"):
        _print_help()
        return
    if not argv:
        # Bare ``pyflic`` launches the analysis hub — the same thing
        # ``pyflic-hub`` does.  Subcommands below are unaffected, and
        # ``pyflic --help`` still prints the command list.
        from pyflic.base.hub import main as hub_main
        sys.argv = ["pyflic-hub"]
        hub_main()
        return
    cmd, *rest = argv

    if cmd == "help":
        _launch_help(rest[0] if rest else None)
        return

    if cmd == "version":
        from labkit.version import print_version

        print_version("--json" in rest)
        return

    if cmd in _LOOKUPS:
        from pyflic.base.lookups import main as lookup_main
        raise SystemExit(lookup_main(cmd, rest))

    if cmd == "describe":
        raise SystemExit(_describe(rest))

    if cmd in _JOBS:
        from pyflic.base.jobs import main as job_main
        raise SystemExit(job_main(cmd, rest))

    if cmd == "project":
        raise SystemExit(_project(rest))

    if cmd == "report" and any(arg in ("--json", "-h", "--help") for arg in rest):
        ## With --json the report is a Job, which says what it wrote; without,
        ## pyflic report is as it always was.
        from pyflic.base.jobs import main as job_main
        raise SystemExit(job_main(cmd, rest))

    if cmd == "config":
        from pyflic.base.config_editor import launch
        sys.argv = ["pyflic-config", *rest]
        launch()
        return

    if cmd == "experiment":
        from pyflic.base.experiment_editor import launch as experiment_launch
        sys.argv = ["pyflic-experiment", *rest]
        experiment_launch()
        return

    if cmd == "qc":
        from pyflic.base.qc_viewer import main as qc_main
        sys.argv = ["pyflic-qc", *rest]
        qc_main()
        return

    if cmd == "hub":
        from pyflic.base.hub import main as hub_main
        sys.argv = ["pyflic-hub", *rest]
        hub_main()
        return

    if cmd == "lint":
        from pyflic.base.yaml_lint import main_cli
        sys.argv = ["pyflic-lint", *rest]
        main_cli()
        return

    if cmd == "clear-cache":
        from pyflic.base import cache as _cache
        if not rest:
            print("usage: pyflic clear-cache <experiment_dir>", file=sys.stderr)
            raise SystemExit(2)
        n = _cache.clear(Path(rest[0]))
        print(f"removed {n} cache file(s) from {rest[0]}")
        return

    if cmd == "plots":
        from pyflic.base.plot_editor import main as plots_main
        sys.argv = ["pyflic-plots", *rest]
        plots_main()
        return

    if cmd == "batch":
        if rest and rest[0] in ("-h", "--help"):
            sys.stdout.write(_BATCH_HELP)
            return
        if not rest:
            print("usage: pyflic batch <dir> [script]", file=sys.stderr)
            raise SystemExit(2)
        from pyflic.base.batch import Batch
        from pyflic.base.project import is_project_dir
        b = Batch(rest[0])
        if not len(b):
            if is_project_dir(rest[0]):
                ## A Project is never also a Batch: its folders are members.
                holder = Path(rest[0]).resolve().parent
                print(f"{rest[0]} is a Project, not a folder of Projects: "
                      f"pyflic batch runs every Project in the folder it is "
                      f"given — give the folder that holds it ({holder})",
                      file=sys.stderr)
            else:
                print(f"no Project found anywhere under {rest[0]} — a Project is "
                      f"a folder with a project.yaml and at least one member "
                      f"directory inside it", file=sys.stderr)
            raise SystemExit(1)
        summary = b.run(rest[1] if len(rest) > 1 else None)
        raise SystemExit(1 if summary["failed"] else 0)

    if cmd == "report":
        if not rest:
            print("usage: pyflic report <dir>", file=sys.stderr)
            raise SystemExit(2)
        target = rest[0]
        kind = _classify(target)
        if kind == "project":
            from pyflic.base.project import Project
            from pyflic.base.project_report import write_project_report
            out = write_project_report(Project(target), ai_summary=True)
        elif kind == "experiment":
            from pyflic import load_experiment_yaml
            from pyflic.base.pdf_report import write_experiment_report
            from pyflic.base.project import Project, is_project_dir
            member = Path(target).expanduser().absolute()
            if is_project_dir(member.parent):
                ## A member, with its Project's design, as run-analysis loads it.
                exp = Project(member.parent).load_member(member.name)
            else:
                exp = load_experiment_yaml(target)
            out = write_experiment_report(exp)
        else:
            print(f"{target!r} is neither a Project (project.yaml) nor an "
                  f"Experiment Directory (flic_config.yaml).", file=sys.stderr)
            raise SystemExit(2)
        print(f"wrote {out}")
        return

    print(f"unknown command: {cmd!r}\n", file=sys.stderr)
    _print_help()
    raise SystemExit(2)


if __name__ == "__main__":
    main()
