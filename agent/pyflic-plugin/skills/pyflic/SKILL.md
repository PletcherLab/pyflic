---
name: pyflic
description: Describe, check, analyse and report on FLIC feeding recordings and Projects with pyFLIC's own commands (pyflic inspect, describe show and set, move-into-data, lint, run-qc, run-analysis, project init and create, report). Use when someone asks to describe a new FLIC recording or a replicate of one, fill in or check a flic_config.yaml, file a recording's loose DFM files, run QC or the analysis on a FLIC recording or Project, make a Project of FLIC recordings, or say what a FLIC analysis found.
---

# Working with FLIC recordings through pyFLIC

pyFLIC analyses FLIC recordings: the DFM files PyMCU writes, one set per DFM
(a board of 12 wells). A person usually works in pyFLIC's windows. Each step
of that work that you may take for them has a command that answers in JSON,
and you take it with that command, never with code of your own. The person
decides; you read, ask, show what would change, and do it once they agree.

## Before you start

- **Run the commands as `pyflic <command>`.** If `pyflic` is not found, ask
  the person where pyFLIC is installed, and use that installation's own
  `pyflic` (for example `<pyFLIC's folder>/.venv/bin/pyflic`). Never install
  anything, and never run pyFLIC with another Python.
- **Read a command's help the first time you use it:** `pyflic <command> --help`
  says what it needs, what it does and every field of its answer.
- **Ask whom you are working for.** If the person has a lab handle (such as
  `ada`), give `--person HANDLE` to every command. The answers then name them,
  and a recording that names no Experimenter gets them as its Experimenter,
  which pyFLIC reports as a default.
- **Two kinds of command.**
  - A *Lookup* prints one JSON answer and writes nothing, so it is always
    safe: `pyflic inspect`, `pyflic lint --json`, `pyflic experiment-types`,
    `pyflic describe show`, `pyflic skill`, `pyflic version --json`.
  - A *Job* prints one JSON answer saying what it did or would do.
    `pyflic describe set`, `pyflic move-into-data`, `pyflic project init` and
    `pyflic project create` write nothing unless given `--commit`: without
    it they are a dry run. `pyflic run-qc`, `pyflic run-analysis` and
    `pyflic report --json` have no dry run; each writes its results inside
    the folder it is given, every time it runs, and changes nothing else.
  - A Job's answer holds `ok`, `problems` (each with `level`, `where`,
    `message` and `fix`), what it would write, move or remove (or did),
    a `basis` from a dry run, and a `result`.
  - Exit code 0 means it answered (for a Job, `ok`); 1 means it could not,
    and the last line on stderr says why in a sentence; 2 means the command
    was typed wrongly. Repeat that sentence to the person rather than
    guessing at a cause.

## Rules you keep

1. **Read results before raw data.** pyFLIC's commands answer with results
   and never with a recording's signal. Read its reports, figures, result
   tables, QC findings and configs first. Open a recording's DFM files
   yourself only when those do not answer the question, and say that you did.
2. **Biology comes from the person or from a file, never from you.**
   Genotype, treatment, diet, sex, age, purpose, and what each level of a
   factor means, are never guessed. A level named `Exp`, a folder named
   `males` or a well named `S5Y5` tells you a name, not a fact. What no one
   knows stays empty, and you ask. Keep a note, value by value, of where each
   value came from:
   - the person said it;
   - a file gave it: name the file (this recording's flic_config.yaml, its
     Program.txt, or the recording you started from);
   - pyFLIC filled it in: these are listed in `defaults`. pyFLIC writes
     *Drosophila melanogaster* as the Organism of a recording that names
     none. Call it pyFLIC's default, not the person's word, and ask if the
     flies were another species.
   Show those sources when you show a description, and keep them: whoever
   files the recording later will need them.
3. **pyFLIC decides what is valid.** Run its checks and repeat what they
   find, in plain words, with where it is and the fix it gives:
   - An error is refused. `describe set` and `project init` or
     `project create` write nothing while a problem of level `error` stands.
     Correct it only with what the person tells you. Never get round it by
     editing a file yourself.
   - A warning is passed on. pyFLIC writes despite it, as its windows do;
     tell the person each one before they agree, and let them decide.
   - Never compute a result pyFLIC did not compute, choose a statistical
     test, or set a check aside. Never write pyFLIC's files by hand:
     `flic_config.yaml`, `project.yaml`, `flic_member.yaml` or an
     exclusion file.
4. **Show before writing.** Run every Job that has a dry run without
   `--commit` first. Show the person what it would write, move or remove,
   with every problem. Only when they agree, run the same command again
   with `--commit --if-unchanged BASIS`, where BASIS is the dry run's
   `basis`. If the commit says a file changed since, run the dry run again
   and show it again. `run-qc`, `run-analysis` and `report` have no dry run:
   say what each will write and where, and run it when the person asks for
   that step.
5. **Leave the windows' work to the windows.** Some decisions are a
   person's, made while looking at the data (see *Leave these to pyFLIC's
   windows*, below). Open the window and say what to do there; never decide
   them yourself.

## 1. Look

Ask which folders the work is about, then ask pyFLIC what each one is:

- `pyflic inspect <folder>`: its `kind` (a Project, a member, an Experiment
  Directory, a recording with no config, a folder of Projects, or none),
  its `status`, and in `says`, one sentence. A recording whose DFM files
  sit loose at its top cannot be analysed until they are filed into
  `data/`; `move_into_data.offered` says whether pyFLIC would move them.
- `pyflic describe show <folder>`: the description as the Experiment
  Editor would show it. Read `description`, `problems`, `missing` (what it
  does not say yet, each as a question), `defaults`, `dfms_in_data` beside
  `dfms_described`, and `program` (what Program.txt says was run, and when).
- `pyflic experiment-types <folder>`: the Experiment Types and Chamber
  Layouts there are to choose from, with what each requires.
- `pyflic lint <folder> --json` on a folder that already has configs.

To file loose DFM files, run `pyflic move-into-data <folder>` and show what
would move; with the person's agreement, commit it. Give
`--new-folder NAME` if they want the recording in a new folder beside this
one. Moves are renames: nothing is copied or overwritten. With
`--new-folder`, the old folder is removed once it is left empty.

## 2. Ask

Read the files first, and ask only what they do not say. The order:

1. **Is it a replicate?** If an earlier recording was run the same way,
   start from it: `pyflic describe set <folder> --start-from <earlier folder>`
   as a dry run. Its `took` says what it took (the About, the design, each
   DFM's chambers and PI Direction), and `replaced` what it would replace
   here. Then ask only what differs, such as the title, the age at start
   and the notes, and check with the person that the chambers held the same
   flies. A DFM the earlier recording does not describe is not taken: ask
   what its chambers held, unless this recording already says.
2. **The design.** The Experiment Type (offer the ones
   `pyflic experiment-types` lists), the Chamber Layout (`single_well` or `two_well`), for two wells
   what is in well A and in well B, the factors and their levels, and the
   control level where the type has a Treatment control.
3. **The chambers.** For each DFM in the data, what each chamber held, as
   levels of the factors; and for two wells, each DFM's PI Direction: the
   side well A is on, left or right. A new recording starts as `two_well`
   with PI Direction `left`. Those are where pyFLIC starts, not facts: ask.
4. **The About.** Title (one line of at most 60 characters), purpose,
   experimenter, series, sex (female, male, hermaphrodite or mixed), genotype, age at start,
   protocol (name, version, link) and notes; and for each factor its kind
   (genotype, treatment, diet, condition, sex or other) and what each level
   means. The genotype is one from the lab's list (its ID, such as
   `GEN-0012`, or its name; a name not on the list yet is kept as said), or
   `mixed` when the flies are of more than one genotype: then a Genotype
   factor of two or more levels says which chambers are which. A Genotype
   factor of one level is never right: that genotype is the recording's.

Ask a few questions at a time, in the person's terms, not as a form.
`missing` is your list; it shrinks as the description grows. "I don't
know" is an answer: leave the field empty and say it is still missing.

If what the person says does not fit the files, say so and ask which is
right. Do not change either to make them agree. For example: they describe
a DFM the data does not hold (a warning in `problems` says so), or the
data holds DFMs they do not describe (`dfms_in_data`, and a question in
`missing`); Program.txt names another protocol; they say one sex while a
factor is Sex, or one genotype while a factor is Genotype.

## 3. Show, then write

1. Write the description in flic_config.yaml's own keys, as `description`
   in `describe show` has them, stating only what changes: `about:`, the
   design in `global:`, the chambers in `dfms:`. A level's meaning is its
   `definition:`. `pyflic describe set --help` lists every key.
2. Give it to the dry run on stdin:

   ```bash
   pyflic describe set <folder> --from - --person HANDLE <<'EOF'
   about:
     title: ...
   EOF
   ```

3. Show the person the whole description as it would be written, each
   value with its source, the `defaults` pyFLIC filled in, every problem,
   and for a config that exists, the `diff`.
4. When `ok` is true and the person agrees, run the same command with
   `--commit --if-unchanged BASIS`.

What `describe set` will not do, and where it is done instead:
- Save over an error, or remove a DFM from a description: the person does
  it in the Experiment Editor, `pyflic experiment <folder> --person HANDLE`.
- Edit a field the Editor has no field for, or the keys it lists in `kept`:
  they stay as the file has them.
- Change a Project member whose `flic_member.yaml` names a config in
  another folder: that config is another recording's.

## 4. Check

- `pyflic lint <folder> --json`: repeat each error and warning, with its fix.
- `pyflic run-qc <folder>`: QC on the recording, or on every member of a
  Project, as the Analysis Hub's **Run QC** does, into `qc/`. Its `dfms`
  say what QC found in each DFM (lost or repeated records, data breaks,
  ceiling wells, restarts), and `problems` hold every warning, such as a
  DFM described with no data, which the analysis skips. Read the QC reports
  it lists for detail.
- QC never decides an exclusion, and neither do you. Tell the person what
  QC found and open the QC Viewer for them to look and decide.

## 5. Analyse

- **One recording:** `pyflic run-analysis <folder>`, as the Analysis Hub's
  **Run analysis** does. `--binsize MIN` is the Bin size box (default 30
  minutes); change it only if the person asks.
- **Several recordings analysed together** need a Project. Which kind:
  - `pyflic project init <folder>`: the recordings sit inside one folder,
    which becomes the Project. This is the Project to file with its
    recordings, as one study.
  - `pyflic project create <new folder> --recording R --recording R ...`:
    an analysis of recordings already filed elsewhere, which must not be
    written beside. The Project is made in a new folder of the person's
    own; its members read the recordings where they are.

  Both are dry runs first. The answer shows the design read off the
  recordings and, for `init`, each member's `state` against it (`in_step`,
  `write` or `conflict`). `--design -` states the notes or the design on
  stdin, and the name too, but only `project create` takes a name:
  `project init` names the Project after its folder. A value the design
  states that pyFLIC would write otherwise is an error: ask the person.
  `project init --write-design-copy` also writes the design into
  each member that lacks it: ask first. Then
  `pyflic run-analysis <project folder>` does what the Analysis Hub's
  **Analyze all members** and then **Build combined analysis** do.
- **Each experiment as a factor.** A Project treats each member as a
  factor unless its `project.yaml` says `experiment_factor: false` (the
  Project design dialog's **Treat each experiment as a factor**). The
  answers of `project init` and `project create` give it as
  `experiment_factor`; `--design -` may state it, as `true` or `false`,
  when the person asks. `run-analysis` and `report` read it from the file
  and give it as `experiment_factor`; there is no option for it. With it
  on, each Combined Analysis in `combined` carries `experiment`: the
  measures whose figures were corrected for the experiment (`corrected`),
  those whose treatment effect differs between experiments
  (`effect_differs`), and why the factor was left out where it was
  (`not_a_factor`). Say each to the person.
- **The report:** `pyflic report <folder> --json` writes the PDF, the same
  document as Markdown, and its figures, and names each. A recording's or a
  member's report is the one `pyflic run-analysis` writes last, worked out
  again (a member's with its Project's design), so after `run-analysis` it
  is needed only to write it again. On a Project it writes the Project's
  report.

QC and the analysis take minutes on a large recording or a Project. Let
each run to its end, in the background if a command may take longer than
your shell waits; never stop one halfway and start it again.

## 6. Report

Read the results as pyFLIC's interpretation guide says. It is
`docs/ai-agent-interpretation-guide.md` in pyFLIC's folder, and
`pyflic skill` gives its full path as `interpretation_guide`. Read its
section 1 (ground rules) before you say anything, then section 8 (quality
control), 11 (workflow) and 12 (writing the summary), and the others as the
question needs. Name the file each number comes from, keep pyFLIC's numbers
apart from any arithmetic of yours, and say where the PDF is.

## Leave these to pyFLIC's windows

| What | Window | Command |
|---|---|---|
| Excluding chambers or DFMs after QC; **Save Exclusions…** | FLIC QC Viewer | `pyflic qc <folder>` |
| Plots and figures for a Project | pyFLIC Plot Editor | `pyflic plots <project folder>` |
| Making or changing an Experiment Type | Experiment Type Editor | `pyflic-types` |
| Detailed settings: thresholds, parameters, Slices | FLIC Config Editor | `pyflic config <folder>` |
| Which QC items and analyses run | pyFLIC Analysis Hub | `pyflic hub <folder> --person HANDLE` |
| Saving a description over an error; removing a DFM | FLIC Experiment Editor | `pyflic experiment <folder> --person HANDLE` |

A window runs until the person closes it, so start it in the background,
and say what to do in it, with the labels it shows. It needs a display.
When the person has finished, run the Lookups again to see what changed,
and carry on from there.

## Stop and ask

- The files and the person's words disagree.
- A problem of level `error` that the person's answers do not settle.
- The person asks you to guess a value, set a check aside, write without a
  dry run, or edit pyFLIC's files by hand. Say why you will not, and offer
  the window that does it.
