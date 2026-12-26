# Lab Hub integration: what pyFLIC must keep working

**Who this is for:** anyone, person or AI agent, changing this repository. pyFLIC is one of
the lab's apps that the **Lab Hub** opens and talks to, and LabData records what pyFLIC
works on. Much of pyFLIC's development happens here, in its own repository, without the
Lab Hub's or LabData's code in view. This file says what other repositories rely on in
this one, so that a change here does not quietly break them.

**Status:** written 2026-11-28 by the Lab Hub's session, from the contract it summarises:
`../PletcherLabHub/docs/LAB_APP_STANDARD.md` (the Lab App Standard). Where this file and
the Standard disagree, the Standard is right. The Lab Hub's words (Lab App, App Manifest,
Window, Lookup, Job, Handover, Current Person, Lab Data Store, Wizard, Chat) are defined in
`../PletcherLabHub/CONTEXT.md`. Vita (BioAI_Initiative) is not covered yet.

## How the pieces fit

- **The Lab Hub** (`../PletcherLabHub`) is one PyQt6 window from which a lab member reaches
  every lab app. It never imports an app's code. It starts each app as a separate process,
  from the root of the app's clone, in the app's own uv environment (`.venv`). Everything
  it knows about an app comes from the app's **App Manifest**, `labapp.toml`, at the root of
  the app's repository, and from **Lookups**: commands named in the manifest that print
  JSON.
- **The Handover** is what the Lab Hub tells an app as it starts it. It goes as a
  command-line option first and an environment variable second:
  - the **Current Person**, a LabData handle such as `scott`, as `--person=HANDLE`, and in
    `LABHUB_PERSON` always;
  - a **folder** to work in, as a bare path for the analysis apps;
  - the **Lab Data Store**, LabData's managed root, as `--managed=FOLDER` for LabData, and
    in `LABHUB_STORE` always.
- **A Chat** is a person having Claude do the lab's work (the Lab Hub's ADR-0011). Claude
  reaches pyFLIC only through the Lab Hub, with the Lookups and **Jobs** pyFLIC's manifest
  publishes: `labhub lookup` and `labhub job` now, the Lab Connector (`labhub mcp`) later.
  A Job is work done with no window. Their `help` in the manifest is all Claude is told
  about them. Every command Claude runs in a Chat carries `LABHUB_CHAT=1`, set by the Lab
  Plugin or the Chat Panel; a Lookup or a Job inherits it, and a Window never does, since a
  Window is the person's (the Standard's "In a Chat: `LABHUB_CHAT`"). An analysis app need
  not read it.
- **The Lab Plugin** (`../PletcherLabHub/agent/lab-plugin/`) is what Claude Code loads for
  a Chat. Its Skills follow the Wizards' steps with the apps' Lookups and Jobs. Its guard
  refuses any call to pyFLIC's own commands, and names the Hub Command that does the same,
  worked out from `labapp.toml` alone. Beside it, `../PletcherLabHub/agent/lab-settings.json`
  denies each program `labapp.toml` starts, by its first word (by its module after
  `python -m`): a new program there must join that list, which the Lab Hub's
  `tests/test_lab_settings.py` checks against this repository.
- **The Wizards** are the Lab Hub's step-by-step pages, one card per analysis app: **File a
  new recording** (pySurv's is **File a finished survival experiment**), **Bring in a Project** and
  **Make an analysis**.
  - Each step tells the person what to press in which app's window, quoting the labels on
    screen.
  - Its shortcuts open an app's Window on a folder, for the person, through the manifest,
    or copy a path or a version to paste.
  - A Wizard never does the work itself: every save, file and seal happens in the app's
    own window.
- **LabData** (`../labdata_project`) holds the lab's records: runs, analyses, studies,
  people. It reads the files the analysis apps write (their configs, their `about:`
  sections, their Projects and results) when a person files a recording or a Project. It
  writes small member files into an analysis folder, which the analysis apps then read.
  Those files are the **data contract** between LabData and each analysis app.
- **The analysis apps** (pyFLIC, pyTrack, pySurv, pyEggs, pyConEx and pySeq) never
  import or call LabData. They reach it only through the Lab Hub's Hub Command: by asking
  for one of its Lookups (since 2026-12-11 pyLabKit asks for the lab's genotypes when an
  About opens, `genotype-terms`) or, for pySeq, by opening one of its Windows (`labhub
  window`). They must keep working for other labs, with no Lab Hub and no LabData: then
  the person types the genotype.

## The hard rules

Break one of these and a Lab Hub card, a Wizard step or LabData's filing stops working,
usually with no test failing in this repository.

1. **Keep `labapp.toml` true, and change it in the same commit as what it names.**
   - Every command it names must be installed by `uv sync` (`[project.scripts]` or
     `[project.gui-scripts]` in `pyproject.toml`).
   - Never rename or remove a Window or a Lookup the Lab Hub uses: they are listed in the
     section for this app below. Add new ones freely.
   - A placeholder (`{person}`, `{folder}`, `{store}`, or in format 2 a value the
     command declares) must stand inside a single argument with its option, as in
     `--person={person}`. The Lab Hub drops the whole argument when it has nothing to
     hand over.
   - **Format 2** (2026-12-02) adds what a Chat needs; the Standard's "Format 2: values,
     help and Jobs" gives it in full:
     - `help` on every Window, Lookup, Job and value: plain text that stands on its own,
       saying what it is for, what it needs and which rule it keeps. Claude reads only this;
     - each command's own values, under `[lookups.<name>.values.<value>]` or
       `[jobs.<name>.values.<value>]`, each with a `kind` (`folder`, `file`, `name`, `text`
       or `flag`), and `required` and `many` when they apply;
     - `stdin = "<value>"` for a value sent on standard input;
     - Jobs, under `[jobs.<name>]`, with `run`, and `commit` naming the argument that makes
       one write.
   - Move to `format = 2` only once Scott says the Lab Hub that reads it is on every
     computer. An older Lab Hub refuses the manifest, and pyFLIC's card disappears.
   - `needs_folder = true` marks a Window that must only ever be opened on a folder. Keep
     it on any Window that would do harm if started bare.
2. **Take the Handover, option first and variable second, and behave exactly as before
   without it.**
   - Accept `--person HANDLE` and `--person=HANDLE`, before or after other arguments, and
     fall back to `LABHUB_PERSON`. `--person=` (empty) means nobody, whatever the variable
     says.
   - With no Handover at all, the app must behave exactly as it did: its existing tests
     pass unedited. Other labs run the analysis apps with no Lab Hub.
   - A Window started for a person shows whose it is, usually in its title, and keeps that
     person while it is open, even if the Lab Hub's Current Person changes.
   - A person handed over fills in starting values, such as **Experimenter** for a new
     recording, but never replaces a value a file already holds.
3. **A Lookup prints JSON and does nothing else.**
   - It writes nothing, anywhere, and opens no window.
   - It gives every folder as an absolute path valid on this computer.
   - It answers in well under 60 seconds: the Lab Hub gives up after that. It runs from the
     clone's root with `PYTHONIOENCODING=utf-8`.
   - stdout holds the JSON and nothing else. On failure it exits non-zero, and the last
     line of stderr is a sentence a person can act on, because the Lab Hub shows exactly
     that line.
4. **The version comes from git and is never typed.**
   - Use `hatch-vcs` (`dynamic = ["version"]`), and keep `[tool.uv] cache-keys` naming the
     git commit and tags, so a rebuilt environment restates the version.
   - The `version` Lookup prints `{"name": "<the app's name>", "version": "<the version it
     states everywhere>", "commit": "<short hash of the clone's commit, read live, or
     null>"}`.
   - Never create or move a version tag: Scott chooses the numbers.
5. **One name and one badge.**
   - People read the app's name as written in `labapp.toml` (`name`), capitals included,
     in every window title, message and report.
   - The badge (the manifest's `icon`, a Font Awesome 5 glyph, in white on a rounded square
     of its `colour`) is the icon of every window and of the taskbar entry. On Windows the
     taskbar identity is `PletcherLab.<name>`.
   - Identifiers never change for the name's sake: the repository, the commands, the Python
     package, file names, column names, record fields and keys.
6. **Carry no copy of another Lab App.** Never add another lab app as a dependency, import
   one, or vendor its code. The four analysis apps share their shell through pyLabKit
   (`../pyLabKit`, package `labkit`), a library and not a Lab App (the Lab Hub's
   ADR-0012): the Handover reader, `about`, the UI kit, help, reports, the AI providers,
   the figure core and the description layer. Change shared code there, following its
   `CLAUDE.md` and its own `docs/LAB_HUB_INTEGRATION.md`, never by copying it into an app.
   What an app still copies is listed in its `MIRRORED.md`. Every label the shell shows is
   passed in by the app, so the labels below stay this app's own words. The About's
   **Genotype** list comes from LabData's `genotype-terms` Lookup, which pyLabKit asks for
   through the Hub Command (`labkit/genotypes.py`); the app never reads the Lab Data Store.
7. **Treat the data contract with LabData as shared.** The files LabData reads from this
   app, and the files it writes for this app to read, are listed in the section for this
   app below and specified in `../labdata_project/specs/SOURCE_FORMATS.md`. Change their
   names, places, keys or meaning only together with LabData: say so to Scott before
   merging, and never "fix" LabData's side from here.
8. **Treat the labels the Wizards and the Lab Plugin's Skills quote as shared.** Each
   Wizard step, and each Skill that tells Claude what to say of a window, names buttons,
   tabs, fields and window titles in this app exactly as they appear on screen. Before you
   rename, move or remove one, search the Lab Hub for it:

   ```
   grep -rn "Old label" ../PletcherLabHub/src/labhub/wizards ../PletcherLabHub/src/labhub/help/content ../PletcherLabHub/agent/lab-plugin/skills
   ```

   If it is quoted, keep the old label, or make the change and tell Scott which Wizard
   step, help topic or Skill now needs new words. The labels quoted today are listed in
   the section for this app below.
9. **Keep `uv sync` enough.** `uv sync` at the clone's root must build everything the app
   needs, with nothing typed. The Lab Hub's **Rebuild its environment…** runs
   `uv sync --inexact`, only after showing the person what it would change. **Get the
   latest** runs it too, on every app, once each clone is on the newest `alpha_trial`
   (ADR-0013).
   - Commit `uv.lock` in step with `pyproject.toml`, and, for an app built on pyLabKit,
     with pyLabKit's. When uv has to write the lock again during **Get the latest**, the
     Lab Hub puts the committed one back, so the clone is not left changed, and the
     tester's report says the lock is behind.
10. **A Job does a window's work with no window, and writes only where that window would**
    (clause 12, widened on 2026-12-02). This holds for any Job pyFLIC publishes.
    - Name it in `labapp.toml`, in format 2. Nothing runs that is not named there.
    - It writes only where pyFLIC's own window would write. For an analysis app that is an
      analysis folder, or a recording not yet filed, in the person's own folder; never a
      run's recording.
    - The Lab Hub never gives a Job a place to write inside the Lab Data Store: it compares
      the paths before it starts the Job. Mark a folder or file the Job only reads
      `writes = false`. Only LabData's Jobs name `{store}`; its quarantine submission is
      the one Job that writes there. A Job that names `{store}` is not run when no store
      is set, so it never falls back to a store of the app's own setting.
    - A Job that changes a description, moves a file or makes a Project is a dry run as
      written, and writes only when given its `commit` argument. A dry run checks
      everything, says exactly what it would write, and writes nothing, even on a folder it
      cannot write.
    - It prints one JSON object on stdout, as the Standard's "A Job's answer" says: `ok`,
      `dry_run`, `problems`, what it would write or wrote as absolute paths, `result` and
      `app`. Results, never raw data. Progress goes to stderr. It exits 0 when `ok`, 1 when
      not, and 2 for a command typed wrongly, and on failure the last line of stderr is a
      sentence a person can act on.
11. **Work the same on Windows, macOS and Linux.** The lab's computers run all three, and
    share the Lab Data Store and Projects between them; the code was written on Linux
    (reviewed for the other two on 2026-12-12).
    - Name UTF-8 for every text file and pipe: `encoding="utf-8"` in `open`,
      `read_text`, `write_text`, and in `subprocess.run(..., text=True)`. Windows'
      default is its own code page, which garbles `µ` or `w¹¹¹⁸`, or cannot write them.
      Excel on Windows saves CSV in cp1252: read UTF-8 first, then cp1252.
    - Write the tables an analysis writes for people (results, summaries, statistics,
      exports) as `encoding="utf-8-sig"`, so Excel on Windows shows `µ` and `°`; read
      them back as `utf-8-sig` (Scott, 2026-12-12). LabData's readers accept the mark.
      Exclusion files, member files, configs and other files read as input keep their
      own encoding.
    - Write every text file with `\n` line endings, on Windows too (`newline="\n"`;
      a `csv` writer keeps `newline=""`), so a file is the same bytes on every computer
      (Scott, 2026-12-12). pyLabKit's `atomic_write_text` does so unless told otherwise.
    - Write a path inside a file with `/`, relative to the file's folder (a Project's
      member paths too: Scott, 2026-12-12), and read `\` too. A relative path cannot
      cross drives on Windows (`os.path.relpath` raises `ValueError`): then write it
      absolute, or say so in a sentence.
    - Compare paths without regard to case on Windows and on a Mac. `os.path.normcase`
      folds case only on Windows.
    - Expect a file to be open in another program on Windows (a CSV in Excel, a PDF in a
      reader): replacing or moving it fails with `PermissionError`. Say which file, and to
      close it. pyLabKit's `atomic_write_text` tries again for a moment, then says so.
    - Refuse a name a person types for a new folder or file that Windows cannot make:
      one holding `< > : " / \ | ? *`, ending in a dot or a space, or `CON`, `PRN`,
      `AUX`, `NUL`, `COM1` to `COM9`, `LPT1` to `LPT9`. pyLabKit's `labkit.names` holds
      the rule (`name_problem`). A folder already on disk is taken as it is. The Lab Hub
      refuses such a `name` value before a Job starts.
    - When a task fails in a window, say why in the message, not only in the log:
      pyLabKit's worker puts the reason on the failure's first line, and `{reason}` in a
      `failure_text`.
    - Start any subprocess on Windows with `creationflags=subprocess.CREATE_NO_WINDOW`,
      so no console flashes up.

## Before you finish a change that touches any of this

- Run this repository's integration tests, listed in the section for this app below.
- From the Lab Hub's folder (its own environment; `uv run` is fine there):

  ```
  cd ../PletcherLabHub
  uv run labhub apps                       # this app is listed, and no "unknown key" notes
  uv run labhub lookup pyFLIC version      # prints the JSON above
  uv run labhub window pyFLIC <window> --folder <a test folder> --person <your handle>
  uv run labhub job pyFLIC <job> --help     # a Job's values and their help, as Claude reads them
  ```

  A Job's dry run, with `--folder <a test folder> --person <your handle> --store
  ../labdata_project/test-store/Managed` after the Job's name, writes nothing.

- Never point a test at the lab's real data: use a test folder, or LabData's test store
  (`../labdata_project/test-store/Managed`).
- If the Lab Hub or LabData must change too, do not edit their repositories from here:
  their own sessions work there. Write what is needed, and why, under a heading **For the
  Lab Hub** or **For LabData** in your handoff note or changelog entry, and tell Scott.

## How work reaches this repository

The lab's repositories are built by a small team of Claude sessions, led by the Lab Hub's
session (the Lab Hub's ADR-0014; its `docs/TEAM.md` holds the rules).

- **A worker** may work here: an agent the lead starts for one work package of a plan
  Scott has okayed. It works in a worktree beside this clone,
  `../pyflic.worktrees/<branch>`, on a branch of its own. This repository's instructions
  come first for it, as for anyone working here; its brief adds the package.
- **The lead merges** a worker's branch into `alpha_trial` once this repository's whole
  suite passes, run with its own interpreter by the Lab Hub's `tools/check_all.py`, and
  then tells Scott. Scott alone pushes.
- **What this repository needs from the Lab Hub or LabData** goes under **For the Lab
  Hub** or **For LabData** in a handoff note or changelog entry. The lead or Scott takes
  it from there.
- **Its tests run on Windows too** (first run there on 2026-12-25: the Lab Hub's
  `docs/WINDOWS_PLAN.md`). A test that needs a symbolic link, a path past 260 characters,
  or a file `chmod` makes unreadable asks pyLabKit's `labkit.testing` for it by name
  (`needs_symlinks`, `needs_long_paths`, `needs_chmod`), and is skipped, with the
  reason, only where the computer cannot do it. No repository builds a probe of its own.
  Text a test writes and then compares as bytes is written as bytes, or with
  `newline=""`.

## Proposed, not built yet

Build none of these unasked, and avoid choices that would block them.

- **A readiness Lookup** for every app (Standard, clause 13): whether it can work on this
  computer, and if not, what is missing, in words a person can act on.
- **Lab Releases** (clause 10): one commit of each app, tested together. An app will stamp
  the release's name, handed over as `LABHUB_RELEASE`, on its outputs beside its own
  version.
- **The Hub Command** (clause 11): an app asks the Lab Hub, through the `labhub` command
  named in `LABHUB_COMMAND`, to open another app's Window, put it a Lookup or have it do a
  Job. `labhub window`, `labhub lookup` and `labhub job` exist; their names are proposed,
  not agreed. The analysis apps use it once, through pyLabKit, for LabData's
  `genotype-terms` Lookup. Anything new that uses it must work as well without it: no
  `LABHUB_COMMAND`, or no answer, and the window still does its work.
- **API keys** handed over by the Lab Hub, under each provider's own variable name: an app
  reads the environment first, then its own settings.
- **What LabData still owes the Lab Hub** (`../PletcherLabHub/docs/requests/labdata.md`):
  - its version from git, and a `version` Lookup;
  - opening its window on a folder or an analysis.

## Where the Lab Hub's side is

| What | Where, in `../PletcherLabHub` |
|---|---|
| The contract, and where each app stands against it | `docs/LAB_APP_STANDARD.md` |
| The words | `CONTEXT.md` |
| Reading `labapp.toml` | `src/labhub/manifest.py` |
| The Handover | `src/labhub/handover.py` |
| Opening a Window, putting a Lookup, running a Job | `src/labhub/runner.py` |
| A command's values, and keeping a Job out of the Lab Data Store | `src/labhub/values.py` |
| Reading LabData's people and analyses | `src/labhub/people.py`, `src/labhub/tasks.py` |
| Reading a version | `src/labhub/versions.py` |
| The Wizards' steps | `src/labhub/wizards/` (`flic_*`, `track_*`, `surv_*`, `egg_*`) |
| The Wizards' help topics | `src/labhub/help/content/wizard-*.md` |
| What the Lab Hub asked of LabData | `docs/requests/labdata.md` |
| Why it is built this way | `docs/adr/` |

## pyFLIC's part

### What the Lab Hub uses

| In `labapp.toml` | Command | Used by |
|---|---|---|
| Window `main`, "pyFLIC" | `pyflic hub {folder} --person={person}` | The app's card; Wizard steps "Open pyFLIC" and "Open pyFLIC on it" (a recording, a Project, or an analysis folder that is a Project) |
| Window `experiment`, "FLIC Experiment Editor", `needs_folder = true` | `pyflic experiment {folder} --person={person}` | Wizard step **Describe it in pyFLIC**. Started bare it would open on pyFLIC's own folder |
| Lookup `version` | `pyflic version --json` | The card's version; **Copy pyFLIC's version** for LabData's **Code version** |
| Lookup `inspect` | `pyflic inspect {folder}` | Claude in a Chat, through the Lab Plugin's Skills: what a folder is, its recording and its config |
| Lookup `lint` | `pyflic lint {folder} --json` | Claude in a Chat: a description's problems, and (since the batch plan's BS-A1) each script a run would refuse, as an error saying it "is not runnable". The Skills pass that one on and go on, since filing reads no script. Exits 0 whenever it could check |
| Lookup `experiment-types` | `pyflic experiment-types {in_folder}` (a folder value, not required) | Claude in a Chat: the Experiment Types and Chamber Layouts on offer |
| Lookup `describe-show` | `pyflic describe show {folder}` | Claude in a Chat: a recording's description, every problem the Experiment Editor's Save would list, and what is missing, as questions |
| Job `describe-set` | `pyflic describe set {folder} --from=- --start-from={start_from} --if-unchanged={if_unchanged} --person={person}`, the description on stdin, `commit = "--commit"` | Claude in a Chat: write a recording's description as the Experiment Editor's Save would |
| Job `move-into-data` | `pyflic move-into-data {folder} --new-folder={new_folder} --if-unchanged={if_unchanged}`, `commit = "--commit"` | Claude in a Chat: what **Move them into data** and **Into a new folder…** do |
| Job `run-qc` | `pyflic run-qc {folder}`, no dry run | Claude in a Chat: what **Run QC** runs; never writes exclusions |
| Job `run-analysis` | `pyflic run-analysis {folder} --binsize={binsize}`, no dry run | Claude in a Chat: **Run analysis**; on a Project, **Analyze all** then the Combined Analysis |
| Job `project-init` | `pyflic project init {folder} --design=- {write_design_copy} --if-unchanged={if_unchanged}`, `commit = "--commit"` | Claude in a Chat: **Initialize existing directory…**, a Project to submit to LabData |
| Job `project-create` | `pyflic project create {folder} --recording={recording} --design=- --if-unchanged={if_unchanged}`, `commit = "--commit"` | Claude in a Chat: a Project of recordings left where they are (`writes = false`), each named by a `flic_member.yaml` pyFLIC writes with absolute paths; for an analysis of runs already filed |
| Job `report` | `pyflic report {folder} --json`, no dry run | Claude in a Chat: today's report, naming the PDF, the Markdown and the figures |
| Lookup `skill` | `pyflic skill` | The Lab Plugin: pyFLIC's own Skill, exactly `agent/pyflic-plugin/skills/pyflic/SKILL.md`, for a client that loads no Skill |

`labapp.toml` is format 2 (F3): help on every Window, Lookup, Job and value.
pyFLIC's own plugin, `agent/pyflic-plugin/`, holds its Skill, which names neither LabData nor
the Lab Hub; `docs/agent_pilot/HANDOFF.md` says how a Claude Code session uses it.

The Handover is read by pyLabKit's `labkit.handover` (`take_person`, `titled`), which
began as pyFLIC's `handover.py` and which the four analysis apps share.

### What the Wizards rely on

The Wizards are `flic-file-recording`, `flic-bring-project` and `flic-make-analysis`
(`../PletcherLabHub/src/labhub/wizards/flic_*.py`; help topics `wizard-flic-*.md`).
They rely on this behaviour:

- **The Experiment Editor and PyMCU's folder.** It opens a folder exactly as PyMCU wrote it
  (DFM files, `Program.txt`, `Messages.csv`, `Baselines.csv` loose at the top). It saves
  `flic_config.yaml` at the folder's top.
  - Opened for a person, its title names them, and **Experimenter** starts as their handle
    when the recording names nobody.
  - When the files are loose, it offers to move them: **Move them into data**, **Into a new
    folder…** or **Not now**. The main window asks the same in a dialog titled **The
    recording's files are loose**. Every file LabData counts as part of the recording goes
    into `data/` (`pyflic/base/recording_folder.py`).
- **The main window.** Given a Project's folder, it opens that Project. **Initialize existing
  directory…** makes a Project of an analysis folder LabData made.

Labels the Wizards and the Lab Plugin's Skills quote from pyFLIC's
windows: **About**, **Add factor**, **Browse…**,
**Chamber Layout**, **Chambers**, **Design**, **Design factors**, **Directory**, **Edit…**,
**Errors**, **Experiment**, **Experiment Type**, **Experimenter**, **FLIC Experiment
Editor**, **File → Save**, **Genotype**, **Initialize existing directory…**, **Into a new
folder…**,
**Kind**, **Member configs…**, **Move them into data**, **Not now**, **Notes**, **Open QC
Viewer**, **PI Direction**, **Project**, **Project design…**, **Purpose**, **QC**, **Run
QC**, **Save Exclusions…**, **Series**, **Start from another recording…**, **Title**,
**Treat each experiment as a factor**, **View**, **Well A**, **Well B**, **What each level
means**.

### What the Lab Plugin relies on

The Lab Plugin's Skills **File a new recording**, **Bring in a pyFLIC Project** and **Make
an analysis from runs**, in `../PletcherLabHub/agent/lab-plugin/skills/` (`file-recording/`,
`bring-project/` and `make-analysis/`), do the three Wizards' work in a Chat through the
Lookups and Jobs above. They rely on this behaviour:

- **`labhub lookup pyFLIC skill`** answers `text`, pyFLIC's own Skill, and
  `interpretation_guide`, the path of the guide to reading pyFLIC's results. Claude reads
  the Skill as know-how, and takes each `pyflic …` command it gives with the Hub Command
  instead.
- **Every command pyFLIC's Skill gives is published** in `labapp.toml`, or is one of the
  windows the Lab Plugin reaches through the Analysis Hub: `pyflic qc`, `pyflic plots` and
  `pyflic config`. The Lab Hub's `tests/test_skills.py` (test 9) checks it against this
  repository. A new command in the Skill needs a Lookup, a Job or a Window, or a word to
  Scott.
- **The answers it reads:** `describe-show`'s `missing`, `defaults` and `program`; a dry
  run's `basis`, given back as `--if-unchanged`; and in `describe-set`'s `result`,
  `defaults` (each with `where`; among them `about.sex` and a DFM's `paired_chambers` when
  pyFLIC fills them in), `changed` and `took`, from which Claude writes where each value
  came from in LabData's statement. For a Project: `project-init`'s `design` and each
  member's `state` (`in_step`, `write`, `conflict`), and `project-create`'s `members`, each
  with the `config` and `data` it reads. Keep their names and meaning.
- **`project-init` makes a Project to submit, `project-create` an analysis of runs already
  filed.** LabData refuses a Project whose member reads a recording outside it unless that
  recording is a filed run, so the Skills never give `project-create` a recording that is
  not one. `project-create` must write nothing beside a recording it reads, and each
  `flic_member.yaml` must keep naming the recording's own `flic_config.yaml` and `data/`.
- **What the Jobs refuse, and the paths they answer:**
  - `run-qc`, `run-analysis` and `report` refuse a member, or a results folder, that is a
    link leading out of the Project; `project-init` and `project-create` refuse a write
    through one. `would_write`, `would_remove` and `wrote` name real paths, links
    followed, and a file written outside the folder anyway is an error in the answer.
  - `report` on a member loads it through its Project, as `run-analysis` does, and answers
    `result.kind` `member`.
  - A value stated with `--design` that pyFLIC would write differently, or not at all, is an
    error naming its key, and nothing is written; so is an Experiment Type found nowhere.
  - Every dry-run Job's basis binds what the command states as well as the files read:
    `project-init`'s and `project-create`'s the design, notes, name and
    `--write-design-copy`; `describe-set`'s the description, the person and
    `--start-from`, and the lab library's type file. A commit whose values differ from its
    dry run's writes nothing.
  - `describe-set` refuses a DFM id outside 1 to 98 (99 is the Environmental Monitor) and a
    Progressive Ratio DFM whose groups are left to a Program.txt that gives none. It warns
    of each chamber the description does not state but that would be written differently,
    keeping each chamber's levels by factor name. A two-well param stated for one well, in
    `describe-set` or in a Project's `--design`, is left out with a warning.
  - `move-into-data`'s dry run gives `cannot_write` when `data/` or `extra_files/` cannot
    change.
- **The Experiment as a factor, in the Jobs' answers** (2026-12-11): `project-init` and
  `project-create` take `experiment_factor:` in `--design`, refuse a value that is neither
  true nor false, and answer `result.experiment_factor`; `run-analysis` and `report` on a
  Project answer `result.experiment_factor`, and each of `run-analysis`'s
  `result.combined[]` gains `experiment` (`factor`, `corrected`, `effect_differs`,
  `not_a_factor`; the lists may name `BreakingPoint` and the Paired-Yoked Difference's
  measures, such as `dLicksA`). pyFLIC's Skill tells Claude to say what `experiment`
  reports. No command option was added.
- **A member opens in the Analysis Hub as an experiment,** `labhub window pyFLIC --folder
  <member>`, whether it holds `flic_config.yaml` or `flic_member.yaml`. The Skills send the
  person from there to the QC Viewer, by the labels **QC**, **Experiment**, **View** and
  **Open QC Viewer**.
- **Its labels** are in the list above, with the Wizards'.

### The data contract with LabData

Specified in `../labdata_project/specs/SOURCE_FORMATS.md` (sections "FLIC instrument
folder", "pyflic" and "The `about:` section").

- **Read by LabData:**
  - a recording folder: the instrument files, loose at the top or in `data/`, and
    `flic_config.yaml` with its `about:` section, its design
    (`experimental_design_factors`; LabData refuses a description without them) and each
    DFM's chambers;
  - `experiment_type.yaml`, a lab-built type copied with the run;
  - a Project's `project.yaml`, and its results (each member's `analysis/` and `qc/`, the
    Project's reports and figures), which LabData copies when it files a Project.
    `.pyflic_cache/` is never filed.
- **A PNG of each Publication Figure** (2026-12-13): `<plot_id>.png` beside its `.svg` or
  `.pdf`, in the Project's `figures/` and a Slice's, the same figure at 300 dpi, written by
  `pubfigures.save_figure` through pyLabKit (`save_figure(..., png_copy=True)`). LabData
  files it with the Project's results, and its AI summaries are sent it, since no model is
  sent an SVG (LabData's decision CK). Keep it.
- **The Experiment as a factor** (2026-12-11, the Lab Hub's
  `docs/PROJECT_REPLICATES_PLAN.md`): `experiment_factor` at the top level of
  `project.yaml`, true when it is absent, never in `design.global`, set by **Treat each
  experiment as a factor** beside **Combined analysis:** in the dialog that **Initialize
  existing directory…** and **Project design…** open. Changing it makes no member `re-run
  needed`. With it on and two members or more, the Combined Analysis also writes, in
  `analysis/` and each `slices/<slice>/analysis/`, `<name>_ExperimentTests.csv`. When a
  measure is corrected, it writes `<name>_Summary_Facet_corrected.csv` (or
  `<name>_Summary_corrected.csv`) and `<name>_LightSummary_Facet_corrected.csv` (or
  `<name>_LightSummary_corrected.csv`), and, for a Progressive Ratio Project,
  `<name>_BreakingPoint_corrected.csv` and `<name>_PairedYokedDiff_corrected.csv`; it
  removes those it no longer backs. The tables as measured are unchanged;
  `<name>_Stats.txt` gains a `p_fixed` column.
- **Written by LabData and by pyFLIC, read by pyFLIC:** `flic_member.yaml` in each member
  folder of an analysis, naming the run's own config and data (`config:`, `data_folder:`;
  pyFLIC's ADR-0031). pyFLIC's `project create` writes it too, with the same keys and
  meaning (agreed 2026-12-03). Since 2026-12-12 its paths are relative to the member
  folder, with `/`, as LabData writes them, and absolute only for a run on another drive
  (Scott's decision, so a Project opens on every computer). Everything pyFLIC writes for
  such a member stays in the analysis folder, never in the run's folder.
- **Filed by LabData as an analysis of runs** (T26 step 8):
  `labdata file-project`, and so **Add Package Project...** and an AI submission of kind
  `analysis`, files a Project whose members' `flic_member.yaml` name runs already filed as
  an analysis of those runs, and files no run again. `config:` and `data_folder:` must name
  the run's own `flic_config.yaml` and `data/`: any other place in the Lab Data Store is
  refused, naming the member. A relative path is read from the member folder, and an
  absolute one as it is. A `flic_member.yaml` naming a recording that is not filed is
  refused: "File that recording first (labdata new-run --from), and name its run's own
  flic_config.yaml and data". In a Chat it says instead to submit that recording on its own first, and the
  Project again once a registry owner has accepted it. Two members that name one run are
  refused, naming both, and nothing is written in a run filed already.
- **Read by people, for LabData's Code version:** the version at the head of `summary.txt`
  (`pyFLIC version: …`) and in each report's footer.

### Integration tests in this repository

`tests/test_handover.py`, `tests/test_app_identity.py`, `tests/test_experiment_editor_ui.py`,
`tests/test_recording_folder.py`, `tests/test_filing_offer_ui.py`, `tests/test_help_refs.py`.
