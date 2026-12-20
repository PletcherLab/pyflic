"""Jobs: what pyFLIC's windows do to a recording, without a window.

A **Job** changes something on disk and says what, in one JSON answer (the
Pletcher Lab's Lab App Standard, "A Job's answer").  It is a dry run unless
given ``--commit``: the dry run reads everything, works out the whole
answer, writes nothing, and gives a ``basis``, which ``--commit
--if-unchanged <basis>`` takes back so that nothing is written over a file
that changed since.

``pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]``
    writes the description into ``flic_config.yaml`` as the Experiment
    Editor's *File → Save* would (:func:`pyflic.base.describe.set_description`);
``pyflic move-into-data <folder> [--new-folder NAME]``
    what the Experiment Editor's **Move them into data** and **Into a new
    folder…** do (:func:`move_into_data`);
``pyflic project init <folder>`` and ``pyflic project create <folder> --recording R …``
    a Project, as **Initialize existing directory…** makes one, or of
    recordings that stay where they are (:mod:`pyflic.base.project_jobs`).

``pyflic run-qc``, ``pyflic run-analysis`` and ``pyflic report --json`` are
Jobs with no dry run: they write only their results, each time they run
(:mod:`pyflic.base.run_jobs`).

Every Job keeps these rules, and ``tests/test_jobs.py`` holds them:

* **A dry run writes nothing**, and gives the same answer on a folder pyFLIC
  cannot change, but for ``cannot_write``, which says why the commit could
  not write.  A Job with no dry run writes only inside the folder it is
  given, and says what it wrote.
* **It imports no Qt and needs no display.**
* **stdout holds the answer and nothing else**, in ASCII, every path
  absolute.  Whatever pyFLIC prints while working goes to stderr.
* **It exits 0 when ``ok``, 1 when not and 2 for a command typed wrongly**,
  and on failure the last line of stderr is a sentence a person can act on.
* It takes the person as pyFLIC's windows do: ``--person HANDLE``, then
  ``LABHUB_PERSON``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from . import utils
from .describe import DescribeFailure, _empty_answer, _problem, set_description
from .lookups import UsageError, _one_line

#: The environment variable the Lab Release arrives in (the Standard, clause 10).
ENV_RELEASE = "LABHUB_RELEASE"

_JOB_RULES = """\
What it keeps to:
  - Without --commit it is a dry run: it writes nothing, and gives the same
    answer on a folder pyFLIC cannot change, but for cannot_write, which says
    why the commit could not write.
  - With --commit --if-unchanged BASIS (the dry run's basis) it writes
    nothing if a file it read has changed since that dry run, or if what it
    is given is not that dry run's.
  - It writes only inside the folder it is given: a file it would write
    through a shortcut (symlink) to somewhere else is refused, and
    would_write and wrote name each file where it really is.
  - stdout holds only the JSON answer, in ASCII, with every path absolute.
  - It opens no window and needs no display.
  - It exits with 0 when ok, 1 when not and 2 for a command typed wrongly;
    on failure the last line it writes to stderr is a sentence saying what
    to do.
  - --person HANDLE (or the environment variable LABHUB_PERSON) names whom
    it runs for."""

_RUN_RULES = """\
What it keeps to:
  - It has no dry run: it writes its results each time it runs, and only
    inside the folder it is given.  It changes no config, no description and
    no exclusion, and writes nothing beside a recording a member names in
    another folder: a member's results go into the member's own folder.
  - It runs nothing on a member that is a shortcut (symlink) to a folder
    outside its Project, or where a folder it writes results into (analysis,
    qc, slices, figures, .pyflic_cache) is a shortcut to somewhere else.
  - wrote lists every file it wrote or rewrote, read off the folder, each
    where it really is; one written outside the folder is an error.
  - stdout holds only the JSON answer, in ASCII, with every path absolute;
    the run's progress, the lines the Hub's log shows, goes to stderr.  No
    answer holds the recording's signal.
  - It opens no window and needs no display.
  - It exits with 0 when ok, 1 when not and 2 for a command typed wrongly;
    on failure the last line it writes to stderr is a sentence saying what
    to do.
  - --person HANDLE (or the environment variable LABHUB_PERSON) names whom
    it runs for."""

_RUN_ANSWER = """\
The answer (the Lab App Standard's "A Job's answer"):
  ok            false when a problem of level error stopped it
  dry_run       always false: it has no dry run
  cannot_write  null
  problems      each with level (error | warning), where and message: what
                stopped it, and every warning pyFLIC gave while it ran
  wrote, removed   the files it wrote, and any it removed
  result        what it worked out (below)
  app           pyFLIC's name, version and commit, and the Lab Release"""

_ANSWER = """\
The answer (the Lab App Standard's "A Job's answer"):
  ok            false when a problem of level error stopped it
  dry_run       true without --commit
  cannot_write  in a dry run, null when the commit could write, else why not
  basis         in a dry run, what to give --if-unchanged on commit
  problems      each with level (error | warning), where (a key path),
                message (the Experiment Editor's words) and fix
  would_write, would_remove, would_move   what the commit would do
  wrote, removed, moved                   what the commit did
  result        what it worked out (below)
  app           pyFLIC's name, version and commit, and the Lab Release"""

HELP = {
    "describe": """\
usage: pyflic describe show <folder> [--person HANDLE]
       pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]

A recording's description, as the Experiment Editor shows and saves it:
about:, the design in global: and the chambers in dfms:.

  describe show   say what the description is, what the Editor's Save would
                  warn about, and what is still missing (a Lookup)
  describe set    write a description into flic_config.yaml, as the
                  Editor's File -> Save would (a Job: a dry run unless
                  --commit)

Run `pyflic describe show --help` or `pyflic describe set --help` for each.
""",
    "describe set": f"""\
usage: pyflic describe set <folder> [--from FILE | -] [--start-from RECORDING]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]

Write a recording's description into its flic_config.yaml, as the
Experiment Editor's File -> Save would.

What it is for: describing a recording without opening the Experiment
Editor, and getting the same file the Editor would have saved.

What it needs: the recording's folder (or its flic_config.yaml), and the
description, in flic_config.yaml's own keys, as YAML or JSON, from a file or
from stdin (--from -).  `pyflic describe show` gives one to start from.
  about:   title, purpose, experimenter, series, organism, sex (female, male,
           hermaphrodite or mixed), age_at_start, protocol (name, version, link), notes,
           and factors: each factor's kind and what each level means, as in
             factors:
               Diet:
                 kind: diet     (genotype, treatment, diet, condition,
                                 sex or other)
                 levels:
                   Ctrl:
                     definition: what Ctrl means
  global:  experiment_type, chamber_layout, well_names,
           experimental_design_factors, control_level
  dfms:    each DFM's id (1 to 98: 99 is the Environmental Monitor),
           chambers, paired_chambers or chamber_groups (Progressive
           Ratio), and params: pi_direction (two wells)
What it states replaces what the recording says; what it leaves out stays.
null or "" clears a field.  A DFM it lists is changed, or added as Add DFM
adds one; a DFM it leaves out stays as it is.  When the design it states
changes the factors, each chamber keeps its levels by factor name; a
chamber the description does not state that would be written otherwise is
warned of, chamber by chamber.  A Progressive Ratio DFM the file does not
describe yet, listed without paired_chambers or chamber_groups, takes
Program.txt's groups, as the file would be read.  One whose groups are left
to Program.txt is refused when Program.txt gives none, as the analysis
refuses it.  Without --from it types nothing, and writes what the Editor's
Save would write as the file is.

What it writes: flic_config.yaml, whole or not at all, keeping every key it
does not edit; never about.run, nor a level's term, label or role.  Like
the Editor, it cleans a chamber's text (spaces become _), gives a two-well
DFM that states no side the experiment's, fills an empty Organism with
Drosophila melanogaster and, with --person, an empty Experimenter with the
person.  Beside a recording of a lab Experiment Type it writes that type's
copy (experiment_type.yaml), and removes one for a shipped type.

What it refuses, with the Editor's message: a chamber whose levels are not
the design's, a DFM listed twice or numbered outside 1 to 98, what the
Experiment Type requires, a key the Editor has no field for, and a Project
member whose flic_member.yaml names a config in another folder.  It passes
on the Editor's warnings, such as one sex beside a Sex factor, or a DFM
described that the data does not hold, which QC and the analysis skip.

  --from FILE | -           the description; - reads it from stdin
  --start-from RECORDING    first do what Start from another recording...
                            does, from that recording's folder or config;
                            the description is typed after it
  --commit                  write; without it nothing is written
  --if-unchanged BASIS      with --commit: write nothing if a file read has
                            changed since the dry run that gave BASIS, or
                            if the description, the person or --start-from
                            is not that dry run's

{_ANSWER}
result holds: config, created, description (as written), defaults (the
values pyFLIC filled in, which no one stated), changed (key paths), diff,
kept (what the Editor keeps as read), and with --start-from, replaced (what
the Editor would have asked about) and took.

{_JOB_RULES}
""",
    "move-into-data": f"""\
usage: pyflic move-into-data <folder> [--new-folder NAME] [--commit]
                             [--if-unchanged BASIS] [--person HANDLE]

Move a recording's loose files into data/, as the Experiment Editor's
Move them into data and Into a new folder... do.

What it is for: filing a recording that PyMCU left loose at the top of its
folder, so that pyFLIC's loader and LabData read it.

What it needs: the folder.  It is offered for a folder with a DFM file
loose at its top and no data folder yet (or an empty one), whose config
reads no recording from elsewhere.

What it moves: the DFM files, Program.txt, Messages.csv and Baselines.csv
into data/; every other loose file into extra_files/.  Configs (.yaml) and
an Exclusion Sheet stay at the top.  Hidden files, shortcuts and folders
stay where they are.  With --new-folder NAME it makes the folder NAME beside
this one and moves everything into it, the configs to its top, then removes
the old folder if nothing is left in it.  Every move is a rename on one
drive; nothing is copied, overwritten or deleted.  Before it moves anything
it checks that pyFLIC may change the folder (with --new-folder, its parent
too) and any data/ or extra_files/ already there that a file goes into: if
not, nothing moves, and a dry run's cannot_write says which.

  --new-folder NAME     into a new folder NAME beside this one
  --commit              move; without it nothing moves
  --if-unchanged BASIS  with --commit: move nothing if the folder has
                        changed since the dry run that gave BASIS

{_ANSWER}
result holds: folder, target (where the recording ends up), new_folder,
into_data, into_extra, at_top and left (what stays, and why), and after a
commit, says: what the Editor would say.

{_JOB_RULES}
""",
}

HELP.update({
    "run-qc": f"""\
usage: pyflic run-qc <folder> [--person HANDLE]

Run QC on a recording, or on every member of a Project, as the Analysis
Hub's Run QC does.

What it is for: the QC reports of a recording without opening the Hub, the
same files the Hub's button writes.

What it needs: a recording's folder (its flic_config.yaml, or a member's
flic_member.yaml), or a Project's.  A recording whose files sit loose at its
top is refused: `pyflic move-into-data` files it first.

What it runs: the QC Set minus the items the recording's Selection leaves
out (global.omit.qc), on the whole recording and then on each Slice the
Selection keeps, into qc/ (the Progressive Ratio light QC into analysis/).
A member loads through its Project, with the Project's design.  On a
Project it does this in every member, as a Project Script's
run_in_experiments with a run_qc step does.  It never writes exclusions:
Save Exclusions... stays a person's act in the QC Viewer.

{_RUN_ANSWER}
result holds: folder, kind (experiment, member or project); runs (for each
of the whole recording and each Slice: slice, output_folder, ran, left_out
and not_applicable, each item with its id, label and why); dfms (what QC
found in each DFM, in counts: n_rawdata, generation, elapsed_minutes,
index_increments_by_one, lost_records, repeated_records, data_breaks_count,
unknown_instruction_rows, late_records, restarts, ceiling_wells,
ceiling_board_minutes); for a Project, members, each with name, folder,
runs, dfms and failed; and the files written, sorted into tables, figures,
reports and other.

{_RUN_RULES}
""",
    "run-analysis": f"""\
usage: pyflic run-analysis <folder> [--binsize MIN] [--person HANDLE]

Run the analysis of a recording, as the Analysis Hub's Run analysis does;
of a Project, as Analyze all members and then Build combined analysis do.

What it is for: the result tables, figures and experiment report without
opening the Hub, the same files the Hub writes.

What it needs: a recording's folder, a member's, or a Project's.  The
settings are the ones its files state: the recording's flic_config.yaml, or
the Project's design in project.yaml, and the Selection in each.

What it runs: on a recording, the core (auto-removal, removed_chambers.csv,
summary.txt, feeding_summary.csv and with Facets feeding_summary_facet.csv),
then the Analysis Set minus what the Selection leaves out
(global.omit.analyses), the experiment report last, on the whole recording
and then each Slice the Selection keeps, into analysis/.  On a Project, each
member's Basic analysis and experiment report, and every Slice's, then the
Combined Analysis of the whole recording and of every Slice.  If a member
fails, the Combined Analysis is not built, as in the Hub.

  --binsize MIN   the Bin size box: the bin of the binned summary and the
                  report's time courses, 0.5 to 600 minutes (default 30).
                  A Project's Analyze all does not use it.

{_RUN_ANSWER}
result holds: folder, kind (experiment, member or project), binsize; runs
(for each of the whole recording and each Slice: slice, output_folder, ran,
left_out and not_applicable, each item with its id, label and why); for a
Project, experiment_factor (project.yaml's, true unless it says false),
members (name, folder, failed) and combined (for the whole recording and
each Slice: slice, written, missing, not_covered, and experiment: factor,
and the measures corrected for the experiment, those whose treatment effect
differs between experiments (effect_differs), and why the experiment was
left out of the model where it was (not_a_factor)); and the files written,
sorted into tables, figures, reports and other.

{_RUN_RULES}
""",
    "report": f"""\
usage: pyflic report <folder> [--json] [--person HANDLE]

Write the report of a recording or a Project, as `pyflic report` always
has: the experiment report of a recording, or the Project Report of a
Project.  With --json it is a Job, and says what it wrote.

What it is for: the report as a PDF, with the same document as Markdown
beside it and the Markdown's figures in a folder beside that.

What it needs: a recording's folder (flic_config.yaml), a member's, or a
Project's (project.yaml).  A recording's report is worked out again from
the recording, as `pyflic run-analysis` writes it last: it applies the
design's auto-removal again.  A member loads through its Project, with the
Project's design, as run-analysis loads it, so its report agrees with the
analysis written there.  A Project's report builds the Combined Analysis
first when it is missing.

What it writes: on a recording or a member, analysis/experiment_report.pdf,
and analysis/removed_chambers.csv again; on a Project, <name>_report.pdf in
the Project's folder.  Beside each, <same name>.md and <same name>_figures/.

  --json          answer as a Job, in JSON; without it pyflic report prints
                  one line naming the PDF

{_RUN_ANSWER}
result holds: folder, kind (experiment, member or project), pdf, markdown,
figures_folder, figures (the files in it written), for a Project
experiment_factor (project.yaml's, true unless it says false), and the
files written, sorted into tables, figures, reports and other.

{_RUN_RULES}
""",
    "project": """\
usage: pyflic project init <folder> [--design FILE | -] [--write-design-copy]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]
       pyflic project create <folder> --recording RECORDING [--recording ...]
                             [--design FILE | -] [--commit]
                             [--if-unchanged BASIS] [--person HANDLE]

Make a Project, as the Analysis Hub's Project panel does.

  project init     make a Project of a folder of recordings, as Initialize
                   existing directory... does: its members inside it, ready
                   to be submitted to LabData
  project create   make a new Project in a folder of your own, whose members
                   read recordings where they are, such as runs already
                   filed

Both are Jobs: a dry run unless --commit.  Run `pyflic project init --help`
or `pyflic project create --help` for each.
""",
    "project init": f"""\
usage: pyflic project init <folder> [--design FILE | -] [--write-design-copy]
                           [--commit] [--if-unchanged BASIS] [--person HANDLE]

Make a Project of a folder that holds recordings, as the Project panel's
Initialize existing directory... does.

What it is for: a study whose recordings are already in one folder, to be
analysed together and submitted to LabData as one Project.

What it needs: the folder.  Each folder inside it that holds a
flic_config.yaml (or a flic_member.yaml) becomes a member.  It refuses a
folder that is a Project already, and a recording's own folder: initialize
the folder that holds it.

The design: read off the members, as the dialog reads it (the first
member's global:, every level any member declares), then put through the
Project design dialog's own rules, and written as its Save writes it.
--design states the design in project.yaml's own keys, as YAML or JSON:
  notes:            the Project's notes
  experiment_factor: true or false, the dialog's Treat each experiment as a
                    factor (true when not stated)
  design: global:   the design's keys, as a config's global: holds them
What it states replaces what was read; what it leaves out stays; null or ""
clears a key, and the dialog's default for it then stands.  A value it
states that the dialog would write otherwise, or not at all, is refused: a
number outside its box's range, a choice the dialog does not offer, a key
it has no field for or the Experiment Type decides.  A two-well param
(pi_direction, correct_for_dual_feeding) stated for a single-well layout
is left out, with a warning.  The dry run shows the design it would write,
and each member's state against it.

What it writes: project.yaml, named for the folder; for a lab Experiment
Type its copy (experiment_type.yaml), and for a shipped one it removes a
copy; the type's Plot Specs (plot_specs.yaml) when it has some.  A lab type
is read from the lab library, or, when this computer's library lacks it,
from the copy a member keeps beside its config.  With
--write-design-copy, also the design's copy into each member whose config
lacks it, as the dialog's Write the design into the members does: only
global:, and only for a member whose description agrees with the design.

If a write fails part-way, it stops there, and wrote lists what it had
written.

What it refuses, with the dialog's message: a design the dialog's Save
refuses, such as cutoffs that are not numbers or a level the design does
not declare.  It refuses an Experiment Type it cannot find, shipped, in the
lab library or beside a member.  It refuses to write a member's config through a shortcut
(symlink) to a folder outside this one.  It passes on its warnings, such as
members that conflict with the design, a member that is such a shortcut, or
a folder that is not a member.

  --design FILE | -       the design to state; - reads it from stdin
  --write-design-copy     also write the design's copy into the members
  --commit                write; without it nothing is written
  --if-unchanged BASIS    with --commit: write nothing if a file read has
                          changed since the dry run that gave BASIS, or
                          the design or --write-design-copy is not that
                          dry run's

{_ANSWER}
result holds: folder, project_file, name, design_read_from (the first
member), design (as written), experiment_type, notes, experiment_factor,
members (each with name, folder, config, reads_recordings_config, state:
in_step, write or conflict, and reasons), not_members, and design_copy
(offered, written).

{_JOB_RULES}
""",
    "project create": f"""\
usage: pyflic project create <folder> --recording RECORDING [--recording ...]
                             [--design FILE | -] [--commit]
                             [--if-unchanged BASIS] [--person HANDLE]

Make a new Project in a folder of your own whose members read recordings
where they are.

What it is for: an analysis of recordings that stay where they are, such as
runs already filed in the Lab Data Store, which pyFLIC must not write
beside.

What it needs: the new folder, which must not exist yet or be empty, and
each recording's folder (or its flic_config.yaml), with --recording once
for each.  Each recording must be described and filed: a flic_config.yaml,
and its DFM files in data/ (or where its data_folder: says).

What it writes: the folder; in it, a member folder for each recording, named
as the recording's folder is, holding a flic_member.yaml whose config: and
data_folder: name the recording's config and data by paths relative to the
member folder, with /, so the Project opens on Windows, macOS and Linux
alike (absolute only on another drive; pyFLIC's ADR-0031: the file LabData
writes, with the same keys); then
project.yaml, as project init writes it, with the design read off the
recordings.  Nothing is ever written beside a recording: the analysis goes
into the member folders.

The design: as for project init.  --design takes name: too, the Project's
name (the folder's name by default).  A lab Experiment Type the lab library
here lacks is read from the copy kept beside a recording
(experiment_type.yaml), and the Project gets a copy of its own.

What it refuses: a folder that already holds files, two recordings with one
name or with names that differ only in case, a recording named as one of
the Project's own files or folders (project.yaml, experiment_type.yaml,
plot_specs.yaml, analysis, figures, slices, its report), a recording that
is not described or has no DFM data, a recording and the Project inside one
another, and an Experiment Type it cannot find.  If a write fails part-way,
it stops there, and wrote lists what it had written.

  --recording RECORDING   a recording's folder; give it once for each
  --design FILE | -       the design to state; - reads it from stdin
  --commit                write; without it nothing is written
  --if-unchanged BASIS    with --commit: write nothing if a recording or the
                          folder has changed since the dry run that gave
                          BASIS, or the design is not that dry run's

{_ANSWER}
result holds: folder, project_file, name, design_read_from (the first
recording by name), design (as written), experiment_type, notes,
experiment_factor, and members (each with name, folder, member_file,
recording, config and data).

{_JOB_RULES}
""",
})

#: Each Job's options that take a value, and its flags.
_OPTIONS = {
    "describe set": (("--from", "--start-from", "--if-unchanged"), ("--commit",)),
    "move-into-data": (("--new-folder", "--if-unchanged"), ("--commit",)),
    "run-qc": ((), ()),
    "run-analysis": (("--binsize",), ()),
    "report": ((), ("--json",)),
    "project init": (("--design", "--if-unchanged"), ("--write-design-copy", "--commit")),
    "project create": (("--recording", "--design", "--if-unchanged"), ("--commit",)),
}
#: The options that may be given more than once.
_REPEATED = ("--recording",)
#: The Jobs with a dry run: they write only with --commit.
_DRY_RUN = ("describe set", "move-into-data", "project init", "project create")


def app_answer() -> dict:
    """``app`` in a Job's answer: pyFLIC's version Lookup, with the Lab
    Release it was handed."""
    from labkit.version import answer

    return {**answer(), "release": os.environ.get(ENV_RELEASE) or None}


def _parse(command: str, argv) -> tuple[str | None, list[str], dict] | None:
    """The person, the folders and the options; ``None`` when help was given."""
    from labkit.handover import take_person

    takes, flags = _OPTIONS[command]
    person, rest = take_person(list(argv))
    folders: list[str] = []
    options: dict = {}
    args = iter(rest)
    reading = True
    for arg in args:
        name, has_value, value = arg.partition("=")
        if reading and arg == "--":
            reading = False
        elif reading and arg in ("-h", "--help"):
            sys.stdout.write(HELP[command])
            return None
        elif reading and name in takes:
            if not has_value:
                value = next(args, None)
                if value is None:
                    raise UsageError(f"{name} needs a value.  Run `pyflic {command} --help` "
                                     "to see what it takes.")
            if name in _REPEATED:
                options.setdefault(name, []).append(value)
            else:
                options[name] = value
        elif reading and arg in flags:
            options[arg] = True
        elif reading and arg.startswith("-") and arg != "-":
            raise UsageError(f"pyflic {command} has no option {arg}.  Run `pyflic {command} "
                             "--help` to see what it takes; write -- before a folder whose "
                             "name starts with -.")
        else:
            folders.append(arg)
    if len(folders) != 1:
        raise UsageError(f"pyflic {command} takes one folder, and was given {len(folders)}.  "
                         f"Run `pyflic {command} --help` to see what it takes.")
    return person, folders, options


def _read_from(source: str) -> str:
    if source == "-":
        data = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else \
            sys.stdin.read().encode("utf-8")
        where = "stdin"
    else:
        try:
            data = Path(source).expanduser().read_bytes()
        except OSError as err:
            raise DescribeFailure(f"pyFLIC could not read the description from {source} "
                                  f"({err.strerror or err}).") from None
        where = source
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DescribeFailure(f"The description from {where} is not UTF-8 text.") from None


# ---------------------------------------------------------------------------
# move-into-data
# ---------------------------------------------------------------------------


def _listing(folder: str) -> list[tuple]:
    out = []
    try:
        with os.scandir(folder) as found:
            for entry in found:
                try:
                    info = entry.stat(follow_symlinks=False)
                    out.append((entry.name, stat.S_IFMT(info.st_mode), info.st_size,
                                info.st_mtime_ns))
                except OSError:
                    out.append((entry.name, None, None, None))
    except OSError as err:
        out.append(("", err.errno))
    return sorted(out, key=repr)


def _move_basis(folder: str, target: str) -> str:
    from .recording_folder import DATA_DIRNAME, EXTRA_DIRNAME

    digest = hashlib.sha256()
    for where in (folder, os.path.join(folder, DATA_DIRNAME),
                  os.path.join(folder, EXTRA_DIRNAME)):
        digest.update(os.fsencode(where) + repr(_listing(where)).encode())
    digest.update(os.fsencode(target) + repr(os.path.lexists(target)).encode())
    return f"v1:{digest.hexdigest()[:32]}"


def move_into_data(folder, new_name: str | None = None, *, commit: bool = False,
                   if_unchanged: str | None = None) -> dict:
    """``pyflic move-into-data``: the Experiment Editor's **Move them into
    data** (or, with *new_name*, **Into a new folder…**).  A dry run unless
    *commit*.  Returns the Job's answer, without ``app``."""
    from . import recording_folder as rf

    answer = _empty_answer(not commit)
    problems = answer["problems"]
    folder = os.path.abspath(os.path.expanduser(str(folder)))
    if not os.path.isdir(folder):
        problems.append(_problem("error", None, f"There is no folder at {folder}."))
        return answer
    plan = rf.plan(folder, new_name, check_access=False)
    if plan.refused or not plan.possible:
        why = plan.refused or "there is nothing to move"
        problems.append(_problem("error", None, f"Nothing can be moved: {why}."))
        return answer
    moves = [{"from": m.source, "to": m.destination} for m in plan.moves]
    removes = [plan.folder] if plan.new_folder and not plan.left else []
    answer["result"] = {
        "folder": plan.folder,
        "target": plan.target,
        "new_folder": plan.new_folder,
        "into_data": [m.name for m in plan.of_kind(rf.INTO_DATA)],
        "into_extra": [m.name for m in plan.of_kind(rf.INTO_EXTRA)],
        "at_top": [m.name for m in plan.of_kind(rf.AT_TOP)],
        "left": [{"name": name, "why": why} for name, why in plan.left],
    }
    cannot = rf.access_problem(folder, new_name, plan.moves)
    cannot = f"{cannot}, so nothing can be moved." if cannot else None
    basis = _move_basis(plan.folder, plan.target)
    answer["ok"] = True
    if not commit:
        answer.update({"would_move": moves, "would_remove": removes,
                       "cannot_write": cannot, "basis": basis})
        return answer
    if if_unchanged is not None and if_unchanged != basis:
        answer["ok"] = False
        problems.append(_problem(
            "error", None, f"{folder} has changed since the dry run that gave this basis.  "
            "Nothing was moved.", "Run the dry run again, read what it would move, and "
            "commit with its basis."))
        return answer
    if cannot:
        answer["ok"] = False
        answer["cannot_write"] = cannot
        problems.append(_problem("error", None, cannot))
        return answer
    outcome = rf.carry_out(rf.plan(folder, new_name))
    answer["moved"] = [{"from": m.source, "to": m.destination} for m in outcome.moved]
    answer["removed"] = [plan.folder] if outcome.removed_old else []
    answer["result"]["says"] = outcome.describe()
    if not outcome.ok:
        answer["ok"] = False
        problems.append(_problem("error", None, " ".join(outcome.describe().split())))
    return answer


# ---------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------


def _run(command: str, person: str | None, folder: str, options: dict) -> dict:
    commit = bool(options.get("--commit"))
    if_unchanged = options.get("--if-unchanged")
    if if_unchanged is not None and not commit:
        raise UsageError("--if-unchanged goes with --commit: it is the basis of the dry run "
                         "the commit follows.")
    if command == "describe set":
        text = _read_from(options["--from"]) if "--from" in options else ""
        answer = set_description(folder, text, start_from=options.get("--start-from"),
                                 person=person, commit=commit, if_unchanged=if_unchanged)
    elif command == "move-into-data":
        answer = move_into_data(folder, options.get("--new-folder"), commit=commit,
                                if_unchanged=if_unchanged)
    elif command in ("project init", "project create"):
        from .project_jobs import project_create, project_init

        text = _read_from(options["--design"]) if "--design" in options else ""
        if command == "project init":
            answer = project_init(folder, text,
                                  write_design_copy=bool(options.get("--write-design-copy")),
                                  commit=commit, if_unchanged=if_unchanged)
        else:
            if not options.get("--recording"):
                raise UsageError("pyflic project create needs --recording RECORDING, once for "
                                 "each recording its members read.  Run `pyflic project "
                                 "create --help` to see what it takes.")
            answer = project_create(folder, options["--recording"], text,
                                    commit=commit, if_unchanged=if_unchanged)
    elif command == "report":
        from .run_jobs import report_job

        answer = report_job(folder)
    else:
        from .run_jobs import binsize_value, run_analysis_job, run_qc_job

        if command == "run-qc":
            answer = run_qc_job(folder)
        else:
            try:
                binsize = binsize_value(options.get("--binsize"))
            except ValueError as err:
                raise UsageError(str(err)) from None
            answer = run_analysis_job(folder, binsize, binsize_given="--binsize" in options)
    answer["result"].setdefault("person", person)
    return answer


_ORDER = ("ok", "dry_run", "cannot_write", "basis", "problems", "would_write",
          "would_remove", "would_move", "wrote", "removed", "moved", "result", "app")


def _os_error_sentence(err: OSError, folder) -> str:
    """What a Job says when the system refused it.  On Windows a refused
    write is most often a file open in another program (a table in Excel, a
    report in a PDF reader), which no folder permission explains."""
    where = err.filename or folder
    if isinstance(err, PermissionError) and utils.OPEN_FILES_ARE_LOCKED:
        return (f"pyFLIC could not write {where}: it may be open in another program, "
                "such as Excel.  Close it and run again.")
    return (f"pyFLIC could not read or write {where} ({err.strerror or err}).  Check "
            "that you may change the folder.")


def main(command: str, argv) -> int:
    """Run the Job *command* (``describe set``, ``move-into-data``,
    ``project init``, ``project create``, ``run-qc``, ``run-analysis`` or
    ``report``) on *argv* and return the exit code."""
    try:
        parsed = _parse(command, argv)
        if parsed is None:
            return 0
        person, folders, options = parsed
        with redirect_stdout(sys.stderr):
            try:
                answer = _run(command, person, folders[0], options)
            except DescribeFailure as err:
                answer = _empty_answer(command in _DRY_RUN and "--commit" not in options)
                answer["problems"].append(_problem("error", None, str(err)))
            except OSError as err:
                answer = _empty_answer(command in _DRY_RUN and "--commit" not in options)
                answer["problems"].append(_problem(
                    "error", err.filename, _os_error_sentence(err, folders[0])))
            except UsageError:
                raise
            except Exception as err:  # noqa: BLE001 - a fault must still end in a sentence
                traceback.print_exc(file=sys.stderr)
                answer = _empty_answer(command in _DRY_RUN and "--commit" not in options)
                answer["problems"].append(_problem(
                    "error", None, f"`pyflic {command}` stopped on a fault in pyFLIC "
                    f"({type(err).__name__}: {err}).  Report it to whoever keeps pyFLIC, "
                    "with the lines above."))
            answer["app"] = app_answer()
    except UsageError as err:
        print(HELP[command].splitlines()[0], file=sys.stderr)
        print(_one_line(err), file=sys.stderr)
        return 2
    answer = {key: answer[key] for key in _ORDER if key in answer}
    sys.stdout.write(json.dumps(answer, indent=2) + "\n")
    sys.stdout.flush()
    if answer["ok"]:
        return 0
    errors = [p["message"] for p in answer["problems"] if p["level"] == "error"]
    print(_one_line(errors[0] if errors else f"`pyflic {command}` did not finish."),
          file=sys.stderr)
    return 1
