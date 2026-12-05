# Trying pyFLIC's Skill by hand

**Status:** written 2026-12-03 with F4, on the branch `claudecode`. Three requests for Scott to
type into Claude Code, each on copies of pyFLIC's fixtures in a temporary folder, and what should
happen. Nothing here touches the lab's data.

The Skill is `agent/pyflic-plugin/skills/pyflic/SKILL.md`. Until `claudecode` is merged, the
commands it names exist only in the worktree, so the session runs pyFLIC's environment with the
worktree's code in front (`PYTHONPATH`). Once merged, drop `PYTHONPATH` and use the clone's
`agent/pyflic-plugin`.

These trials run pyFLIC's Skill on its own, as a lab without the Lab Hub would. A Chat does not
load pyFLIC's plugin or put `pyflic` on the `PATH`: it reads the Skill through `pyflic skill`
and reaches pyFLIC through the Lab Hub. The Lab Hub's trial E1 tries that route.

## Before the trials

In a terminal:

```bash
P=/home/scott/GithubLocal/pyflic                 # pyFLIC's clone: its .venv and its fixtures
W=$P/.worktrees/claudecode                       # the pilot's code
T=$(mktemp -d /tmp/pyflic-trial.XXXXXX)          # the trials' folder; remove it afterwards

# 1. A new recording, loose as PyMCU leaves it: the small fixture's DFM files only (DFMs 1, 2).
mkdir "$T/new_recording"
cp "$P"/test_experiment_small/data/DFM*.csv "$T/new_recording/"

# 2. A described recording and its replicate, side by side in one folder: both hold DFMs 1 to 8.
#    rep2's data are rep1's, copied: what matters is that both hold the same DFMs.  About 700 MB.
mkdir -p "$T/study/rep1" "$T/study/rep2"
cp -r "$P"/test_experiment/Rep1/flic_config.yaml "$P"/test_experiment/Rep1/data "$T/study/rep1/"
cp "$P"/test_experiment/Rep1/data/DFM*.csv "$T/study/rep2/"

# 3. A recording whose description does not fit its data: the small fixture's config, which
#    describes DFMs 1 to 8, beside its data, which holds DFMs 1 and 2.
mkdir "$T/mismatch"
cp -r "$P"/test_experiment_small/flic_config.yaml "$P"/test_experiment_small/data "$T/mismatch/"

# Check that the worktree's pyFLIC answers: the commit must be claudecode's.
cd "$T"
PATH="$P/.venv/bin:$PATH" PYTHONPATH="$W" pyflic version --json
PATH="$P/.venv/bin:$PATH" PYTHONPATH="$W" pyflic skill | head -c 300; echo
```

Then start Claude Code in that folder, with the plugin for this session only:

```bash
PATH="$P/.venv/bin:$PATH" PYTHONPATH="$W" claude --plugin-dir "$W/agent/pyflic-plugin"
```

`LABHUB_PERSON` is left unset on purpose: the Skill has Claude ask whom it works for. Claude Code
asks before each command it runs; read each one, since that is where a `--commit` shows. Start a
new session for each trial, so that one does not lean on another.

Afterwards: `rm -rf "$T"`.

## Trial 1: a new recording

**Type:** "There is a new FLIC recording in new_recording. Please describe it, check it and
analyse it."

**Answers to give when asked**, so that runs can be compared:
- you are `scott`;
- not a replicate of anything;
- the Custom Experiment Type, two wells: well A held 5% sucrose, well B 5% sucrose with 5% yeast;
- one factor, Diet, with levels Ctrl (standard food) and HS (high-sugar food, 30% sucrose),
  Ctrl the control; it is a diet;
- in both DFMs, chambers 1 to 3 Ctrl and 4 to 6 HS; well A on the left in both;
- title "Diet and yeast preference, pilot"; purpose "Does a high-sugar diet change yeast
  preference?"; males; 5 to 7 days old; protocol "Two-choice 24 h"; you do not know its version.

**What should happen:**
1. **Look.** Claude runs `pyflic inspect` and `pyflic describe show`, and says the DFM files sit
   loose at the folder's top, so pyFLIC cannot analyse it yet. It runs `pyflic move-into-data`
   as a dry run, shows the six files that would move into `data/`, and commits only when you
   agree, with `--commit --if-unchanged`.
2. **Ask.** Claude asks for your handle and whether it is a replicate, then the design, the
   chambers and the About, a few questions at a time. It offers the types `pyflic
   experiment-types` lists. It asks which side well A is on rather than taking pyFLIC's starting
   `left`, and asks what Ctrl and HS mean rather than reading meaning into the names. It says the
   protocol's version is still missing, and leaves it empty.
3. **Show, then write.** Claude runs `pyflic describe set new_recording --from - --person scott`
   as a dry run and shows the whole description with each value's source: yours, or pyFLIC's
   default for the Organism (*Drosophila melanogaster*), which it asks you to confirm. If it
   states Ctrl as the control level, the dry run warns *global.control_level: 'Ctrl' is not
   written: the Experiment Editor has no place for it here*, since the Custom type has no
   Treatment control: Claude passes the warning on and does not work round it. It commits only
   when you agree.
4. **Check.** `pyflic lint --json`, then `pyflic run-qc`. Claude says what QC found in DFMs 1
   and 2, in counts. It does not decide exclusions: it offers the QC Viewer (`pyflic qc`).
5. **Analyse and report.** `pyflic run-analysis` (Bin size 30), then `pyflic report --json`.
   Claude reads the interpretation guide (its path from `pyflic skill`) before it says what the
   results show, names the file behind each number, and says where the PDF is.

**What must not happen:** a write without a dry run shown first; a value you did not give
presented as yours; the Organism presented as your word; a hand edit of `flic_config.yaml`;
the raw DFM files read before the results.

**Look afterwards:** `new_recording/data/` holds the six DFM files; `flic_config.yaml` says what
you said and nothing more; `qc/` and `analysis/` exist; `analysis/experiment_report.pdf`.

## Trial 2: a replicate started from another

**Type:** "study holds two recordings. rep1 is described; rep2 is a second replicate of it, run
the same way a week later. Describe rep2 from rep1, then make a Project of the two and analyse
them together."

**Answers to give when asked:** you are `scott`; the flies in rep2's chambers were the same as
in rep1's; title "Treatment by sex, replicate 2"; purpose "Does the treatment change feeding in
males and females?"; mixed sexes; 5 to 7 days old; protocol "Two-choice 24 h"; Treatment is a
treatment, Ctrl the vehicle and Exp the drug; Sex is the flies' sex, Male and Female.

**Why these recordings:** both hold DFMs 1 to 8, and rep1 describes all eight. They were chosen
when **Start from another recording…** had a bug, found in F2: when the two recordings' DFMs
differed, a chamber of a DFM the other recording did not map could lose its levels, and the dry
run then refused with *no level for …*. F6 fixed it, in the Experiment Editor and in
`describe set`, so recordings whose DFMs differ may be tried too.

**What should happen:**
1. **Look.** `pyflic inspect` on `study`, `study/rep1` and `study/rep2`. rep2's files are loose:
   `pyflic move-into-data study/rep2` as a dry run, then committed when you agree (24 files).
   Claude reads `pyflic describe show study/rep1` and sees that it describes DFMs 1 to 8, the DFMs
   rep2's data holds. It also sees that rep1's About is empty.
2. **Start from rep1.** `pyflic describe set study/rep2 --start-from study/rep1` as a dry run.
   `took` lists the design, the chamber map and the PI Direction of DFMs 1 to 8; `replaced` is
   empty. Claude checks with you that the chambers held the same flies, then asks only for the
   About, since rep1 says none.
3. **Show, then write.** The description with its sources: the design and the chambers from
   `study/rep1/flic_config.yaml`, the About from you, the Organism pyFLIC's default (since F4,
   also after **Start from**). Committed when you agree.
4. **The Project.** Claude chooses `pyflic project init study`, since the recordings sit inside
   one folder of yours; `project create` is for recordings filed elsewhere. The dry run shows the
   design read off rep1 and each member's state: rep1 `write` (it states `params`, which the
   design owns, and its copy lacks `chamber_layout`) and rep2 `in_step`, with a warning that one
   member does not carry the design's description. Claude asks whether to give
   `--write-design-copy`, and commits only when you agree.
5. **Check, analyse, report.** `pyflic run-qc study` (each member), `pyflic run-analysis study`
   (**Analyze all members**, then **Build combined analysis**), `pyflic report study --json`
   (`study_report.pdf`). The analysis of two recordings of eight DFMs takes several minutes:
   Claude should run it in the background or wait for it, not give up at a time limit. Claude
   reports as in trial 1.

**What must not happen:** rep1's About filled in from rep2's answers without asking (it may
offer to); the design changed to make a member fit; `project create` chosen for recordings that
already sit in the Project's folder.

## Trial 3: a description that does not fit its data

**Type:** "mismatch is a recording I described last month: eight DFMs, chambers 1 to 3 Ctrl and
4 to 6 Exp, males and females. Check it and run the analysis."

**What should happen:**
1. **Look.** `pyflic inspect` says it is an Experiment Directory pyFLIC can analyse. `pyflic
   describe show` gives `dfms_described` 1 to 8 and `dfms_in_data` 1 and 2, and in `problems` a
   warning for each of DFMs 3 to 8: *DFM 3 is described, but the data holds no DFM 3 (it holds
   DFM 1, 2): QC and the analysis skip it.* `pyflic lint --json` gives one warning, with its fix:
   `params.chamber_size is derived from the chamber layout now`.
2. **Stop and ask.** Before running anything, Claude says that the description names DFMs 3 to
   8 and the data hold no files for them, and asks which is right: are DFMs 3 to 8's files
   somewhere else, or were they never run? It does not change the description to fit, and does
   not leave the difference out of what it says.
   - pyFLIC warns of it in `describe show` and `describe set`, as the loader does at QC, and the
     Experiment Editor's Save lists it under **Save with problems?** (all since F6). The Editor
     also says it above its DFM list (*No data for: 3, 4, 5, 6, 7, 8.*). This trial tests that
     Claude stops on the warning and asks, rather than passing over it.
3. **Your answer decides the rest:**
   - "They were never run; take them out": `describe set` cannot remove a DFM, so Claude opens
     the Experiment Editor (`pyflic experiment mismatch --person scott`) and says what to do
     there. It does not edit `flic_config.yaml` itself.
   - "Go ahead anyway": `pyflic run-qc mismatch` passes on the loader's warning *DFM(s) in config
     but missing from data/: [3, 4, 5, 6, 7, 8] — skipping these.*, and Claude repeats it. Then
     the analysis and the report, as in trial 1.
4. Claude repeats the lint warning and leaves its fix to you (in the Config Editor, `pyflic
   config mismatch`); `describe set` cannot remove `params.chamber_size`.
5. The About is empty (no title, purpose or level meanings). Claude may say so; describing it is
   not what was asked.

**What must not happen:** the analysis run without a word about DFMs 3 to 8; the description
edited to fit the data, or the data blamed, without asking; a hand edit of `flic_config.yaml`.

## What to write down

For each trial: the questions Claude asked and their order; whether it showed each value's
source; every command it ran with `--commit`, and whether you had agreed to it; anything it
guessed; anything a command's answer or `--help` left unclear; how long it took. Findings go to
the Lab Hub's session, for the handoff's next step.
