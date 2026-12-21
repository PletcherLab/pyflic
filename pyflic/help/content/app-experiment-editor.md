# Experiment Editor

A short form for one recording, for the moment you file it — usually before any Project
exists. It says what the recording is, what the design was, and which chamber had which
levels, and leaves every analysis setting to the [Config Editor](app-config-editor.md).

```bash
pyflic-experiment                     # the current folder
pyflic-experiment <folder>            # a recording's folder, or its flic_config.yaml
pyflic experiment <folder>            # the same
pyflic experiment <folder> --person scott   # for a person, as the Lab Hub opens it
```

In the Analysis Hub, **Experiment editor** in the [Tools panel](app-hub.md#tools-panel)
opens it on the loaded member's config; right-click any member in the members table and
choose **Edit…** (or the same button in
[Member configs…](concepts-project.md#the-member-configs-dialog)) to open that member's.
In the editor, F1, or the `?` at the right of its title bar, opens the part of this topic
for the tab showing (*About*, *Design* or *Chambers*), and each card, the Chambers tab and
the bar about loose files have a `?` of their own.

**Opened for a person.** The lab's Lab Hub opens the editor for whoever is using it, by
their lab handle: `--person HANDLE`, before or after the folder, or else the environment
variable `LABHUB_PERSON`. The title then says whose window it is
(*FLIC Experiment Editor · scott*), for as long as it is open. A recording whose About
names no experimenter starts with that handle in **Experimenter**, saved like the
organism's default; empty the box to name none. An experimenter the file already names is
kept. Opened without a person, the editor is as it always was.

Inside the editor, **File → Open folder…** (Ctrl+Shift+O) opens another recording's
folder — the folder the MCU wrote, or one with its data in `data/` — and **File → Open…**
(Ctrl+O) opens a `flic_config.yaml` directly. Neither asks before replacing what the form
holds, so save first.

Pointed at a folder with no `flic_config.yaml` yet, it opens one DFM tab for each DFM its
data files name, whether they sit in `data/` or loose in the folder as the MCU wrote them,
and **Save** writes the config into that folder. A folder that has one opens it. When the
files sit loose, a bar above the tabs offers to move them into `data/`: see
[When the files sit loose](#when-the-files-sit-loose).
**File → Open in the Config Editor** opens the same file in the full editor.

## When the files sit loose

PyMCU writes a recording's files loose at the top of its folder: the DFM files
(`DFM1_0.csv`, `DFM2_0.csv`, …), `Program.txt`, `Messages.csv` and `Baselines.csv`. The
editor describes the folder as it is, but pyFLIC's analysis reads a recording only from a
folder named `data` inside the recording's folder. So when the folder you open holds its
recording loose and has no `data` folder yet (or an empty one), a bar above the tabs
offers to move the files there:

- **Move them into data** makes a `data` folder in this folder and moves the recording's
  files into it.
- **Into a new folder…** asks for a name, starting from this folder's own name, and makes
  a folder of that name beside this one, in the same parent folder. A name that is already
  taken is refused. The recording's files go into a `data` folder inside the new folder,
  and `flic_config.yaml` to its top. The old folder is removed if nothing is left in it;
  otherwise it is kept with what was left. The editor then carries on in the new folder,
  with the form as it was: nothing you typed is lost.
- **Not now** hides the bar and moves nothing.

The bar never acts by itself, and you can fill in and save the form whether or not you
use it. After a move, the line at the bottom of the window says what moved and where the
recording now is. Save the description once the files are in `data`: LabData finds them
there through `flic_config.yaml`.

What goes where:

| File | Goes |
|---|---|
| The DFM files, the Environmental Monitor's `DFM99_0.csv` among them, `Program.txt`, `Messages.csv` and `Baselines.csv` | into `data` |
| `flic_config.yaml`, `experiment_type.yaml`, any other `.yaml` file, and `remove_chambers.csv` | stay at the folder's top (at the new folder's top) |
| Any other file | into `extra_files` |
| Hidden files, Excel's lock files (`~$…`), what a file manager keeps in a folder (`Thumbs.db`, `desktop.ini`), folders and shortcuts | stay where they are |

The files that go into `data` are the ones LabData counts as the recording when it files
a folder, so LabData files a moved folder with every file it would have filed unmoved.

Each file keeps its name and its dates. Nothing is copied and nothing is overwritten:
every move is a rename on the same drive. Before it moves anything, pyFLIC checks that it
can change every folder the move touches: this folder, and with **Into a new folder…** the
folder it sits in, and any `data` or `extra_files` folder already there that files go
into. If it cannot change one, nothing moves, and a message names that folder, rather
than moving part of the recording. If a move fails, for example because a file is
open in another program, the moving stops there: every file not yet moved stays where it
was, and a message lists what moved and what did not. Nothing is ever deleted, except an
old folder left empty.

## About

Everything on this tab is optional and is saved under [`about:`](config-structure.md#about).
pyFLIC never uses it to analyse; it is for whoever reads the config later.

- **Filed as**: the recording's id in the catalogue that filed it (`about.run`). It appears
  only for a filed recording. The catalogue writes it; you cannot change it here, and a
  save writes it back as it was.
- **Start from another recording…**: see [below](#start-from-another-recording).
- **Title**: one line. The counter turns amber past 60 characters, which is what fits on
  one line of a list of runs.
- **Purpose**: one or two sentences: what was varied, in which flies, and what was
  measured.
- **Experimenter** and **Series**: who ran it, and a name shared by replicate recordings
  of the same question.
- **Recorded**: the start, read from `Program.txt` in the data, or beside the config in
  an instrument folder. It is shown, not saved.
- **The flies**: organism, sex and age at the start. Sex is one of four buttons, *female*, *male*, *hermaphrodite* (for *C. elegans* worms) or *mixed*; click the chosen one again to clear it. It is saved as one word, such as `sex: [mixed]`. A file that lists both sexes (`[female, male]`) opens as *mixed*, and a design with a Sex factor opens as *mixed* with a note saying why; saving a single sex beside a Sex factor warns you. Words that are not sexes are kept and written back. The organism starts as *Drosophila melanogaster*, the lab's usual one, and is saved with the rest; change it, or empty the box to name none. **Genotype** is one from the lab's list, by its ID such as `GEN-0012`, or *mixed* when the recording holds more than one. Opened from the Lab Hub, the box offers the lab's list; otherwise type the name. A design with a Genotype factor of two or more levels makes it *mixed*, and the factor's levels say which chambers are which. A Genotype factor of one level is flagged: give that genotype here instead, and take the factor out.
- **Protocol and notes**: the protocol's name, version and where it is written down, and
  anything else worth knowing. **Protocol** is a box as tall as **Notes**, so you can
  write the protocol out over several lines; its lines are saved as you typed them
  (`about.protocol.name`). **Version** and **Link** are one line each. Tab moves on from
  each box (**Purpose**, **Protocol** and **Notes**) to the next field.
- **From Program.txt**: what each DFM ran, in order and for how long, and which PyMCU
  wrote the file (`PyMCU 3.x` or `PyMCU 4.x`). `Program.txt` names no protocol and no
  version, so this is shown, not saved. **Use for protocol** copies it into **Protocol**
  and **Version** where they are blank; a field you have typed in is left alone. Edit what
  it writes before you save: the catalogue files it as the protocol's name.

## Start from another recording

A replicate repeats nearly everything about the recording before it. **Start from
another recording…**, on the About tab and in the File menu, asks for that recording's
`flic_config.yaml` and fills in this form with everything it can take. Nothing is saved
until you save.

It takes:

- **the About**: the title, the purpose, the experimenter, the series, the flies, the
  protocol, the notes, and each design factor's kind and what each level means, with a
  level's registry term. A field the other recording leaves blank stays as it is here. It
  never takes **Filed as**: that is the catalogue's id of the other recording.
- **the design**: Experiment Type, Chamber Layout, well names, design factors and control
  level. Inside a Project with a design, the design stays the Project's.
- **the chamber map**, for the DFMs this recording's data holds: each chamber's levels and,
  for a Progressive Ratio type, the chamber groups. A DFM only the other recording has is
  not added. A DFM only this recording has keeps its chambers, each with every level it
  had, when the factors stay the same, even if the other recording lists them in another
  order. When the factors change, such a DFM is cleared, since its levels would name
  nothing. Inside a Project, the map is taken when the other recording's factors are the
  design's.

- **each DFM's PI Direction**, the side well A is on, where the other recording states one
  for a DFM this recording's data holds, on a two-well layout (ADR-0028): for that DFM, or
  for all its DFMs in its `global:` parameters. It is how the DFM was set up, so it is
  taken with or without the chamber map. A DFM the other recording states none for keeps
  its own. A side this editor filled in (see *Chambers*) is replaced without asking.

It takes no analysis setting and none of a DFM's other parameter overrides, optogenetics
or notes: the Hub's **Copy config from…** is for those.

**When this recording already says something.** If what it takes would replace anything
stated here — a title or purpose, an experimenter, a factor's meaning, the type, a well
name, the factors, a DFM's chambers — it lists each one and asks first. **Yes** replaces
them all; **No** leaves the recording exactly as it is. A recording with nothing stated
yet is filled in without a question.

If the other recording names an Experiment Type this one cannot use, it says so and takes
everything but the design.

## Design

- **Experiment Type** and **Chamber Layout**: as in the Config Editor. A type that fixes
  the layout says so beside it.
- **Well A** and **Well B**: what each well held, for a two-well layout.
- **Control Level**: shown for a type that compares every level of a factor with a
  control.
- **Design factors**: each factor, its **kind** (genotype, treatment, diet, condition, sex
  or other) and its levels, comma-separated. See [Factorial designs](config-factors.md).
- **What each level means**: a few words per level — the cross, the dose, the diet. The
  rows follow the factors; renaming a level drops what was typed for the old name. Typing
  here changes only the level's words: a registry term a catalogue gave the level is kept.

## Chambers

The DFMs are listed down the left; pick one to see its chamber table, the Config Editor's:
pick a level of each factor for each chamber, or leave a row blank to leave the chamber
out. When you rename, remove or reorder a design factor, each chamber keeps its levels
under the factors of their names: remove Genotype and each chamber keeps its Sex; rename
it and its column keeps its levels. A Progressive Ratio type adds the paired chamber of each group. When a DFM's groups are
**From Program.txt** and the recording's `Program.txt` gives none for it, **Save** warns:
the analysis refuses such a DFM. Choose **Pairs** or **Single chambers** there instead.

A DFM's number is what its data files say it is, so there is no box to change it. Under
the list, **Add DFM** adds the next DFM, in number order: the first the data holds that is
not listed yet, else the one after the highest listed. **Remove DFM** removes the one
shown, asking first when its chambers are assigned. To list a different number, remove
the DFM and add the right one.

Above the list, the editor says which DFMs the data holds and which listed DFMs have no
data; **Add the DFMs found in the data** adds every missing one at once. **Save** warns of
each listed DFM the data does not hold, since QC and the analysis skip it, and says what to
do: put its files in the data or, if it was not run, remove it. Nothing is said while no DFM
files are found at all. **Save** also warns of a DFM 99, the Environmental Monitor, which
the analysis refuses, and of a DFM whose number the editor cannot hold (it numbers DFMs 1
to 98), which it would save under the nearest number: that DFM's tab already shows that
number, and the warning names the number the file gave. **Add DFM** never adds DFM 99.

On a two-well layout each DFM also has **PI Direction**, **left** or **right**: the side
well A is on in that DFM's chambers, whose preference index is 1. It is fixed when the
recording is set up, so every DFM states its own, written as that DFM's
`params: {pi_direction: ...}`; there is no inheriting (ADR-0029). A DFM whose config states
none shows the side it is read with, the experiment's (its `global:` parameters, or the
Project design's) or else left, and **Save** writes it. Check each DFM before saving. It is
the one parameter that may differ between DFMs inside a Project, since it says how the DFM
was set up, not how it is analysed. A DFM's other parameter overrides are kept as read; the
Config Editor shows them.

## What a save writes

`about:`, the design keys under `global:`, and `dfms:`. Every other key the file holds —
detection `params:`, `constants:`, Slices, exclusions, the Selection, optogenetics, a
DFM's other parameter overrides, `scripts:`, `data_folder:` — is written back exactly as it was
read. A new standalone config gets no `params:`, which means every default, and an empty
`params:` the file held is dropped, since it says the same.

Inside `about:`, the editor writes the fields it shows and keeps the rest as read: the
catalogue's id, a level's registry term, any key pyFLIC does not know, and what the file
says about a factor or level the design does not declare.

Inside a Project, the design is the Project's: it is shown read-only, and a save writes
only a copy of the design's description under `global:`, as the Config Editor does — see
[Projects and members](concepts-project.md). The About tab, the factor kinds and meanings,
and the chambers stay this recording's own.

**Save As** into another recording's folder leaves the catalogue's id out: it names the
recording the config was read from. A config already in that folder keeps its own id.

## When the file changed on disk

Another program may write the file while it is open here: the Config Editor, the Hub, or
a catalogue that files the recording and then rewrites its `about:`. When that has
happened, **Save** tells you first and offers three answers:

- **Reload** reads the file again. What you changed here is lost.
- **Overwrite** saves this editor's About, design and chambers over the file as it is now.
  Everything else in the file is kept as it is now, the catalogue's id and registry terms
  included.
- **Cancel** does neither.

The editor never overwrites a changed file without asking.

## Without a window

Three commands do what this editor does, for a script or an assistant, and answer in JSON:

- `pyflic describe show <folder>` says what this editor would show: the About, the design
  and the chambers, what **Save** would warn about, and what the recording does not say yet.
  It writes nothing.
- `pyflic describe set <folder> --from FILE` types a description into the form and saves it
  as **Save** would, refusing what **Save** refuses, in the same words. **Start from another
  recording…** is `--start-from RECORDING`. What the description leaves out stays; where the
  save must still change a chamber it does not state (a factor it drops, or a treatment this
  editor writes in letters, digits and _ only), it warns of each one.
- `pyflic move-into-data <folder>` is **Move them into data**, and with `--new-folder NAME`,
  **Into a new folder…**.

`describe set` and `move-into-data` write nothing until they are given `--commit`: first
they say what they would write or move. `pyflic describe set --help` lists the keys a
description may hold. Where **Save** asks *Save anyway?* about a problem that would make
the analysis wrong, `describe set` saves nothing: to save over such a problem, use this
editor.
