# Projects and members

pyFLIC has three structural levels, each recognised by a marker file:

| Level | Marker | Its children are | Found by |
|---|---|---|---|
| **Batch** | none (structural) | Projects | a recursive walk that stops at each Project |
| **Project** | `project.yaml` | Members | its *immediate* subdirectories |
| **Experiment Directory** | `flic_config.yaml` | — | — |

```
my_study/                     ← a Batch
  drug_trial/                 ← a Project
    project.yaml
    experiment_type.yaml      ← the copy of a lab type, when the design names one
    remove_chambers.csv       ← an exclusion sheet, optional
    analysis/                 ← the Combined Analysis
    figures/                  ← publication figures
    plot_specs.yaml
    drug_trial_report.pdf     ← with drug_trial_report.md and its figures beside it
    rep1/                     ← a Member
      flic_config.yaml
      data/                   ← DFM CSVs
      analysis/
      qc/
    rep2/
```

Projects may sit at any depth *below the batch folder*, because grouping folders like
`Sept2026/` are transparent to the scan — but a Project's own members are its immediate
children and nothing deeper. See
[Running many projects at once](scripts-batch.md).

An **Experiment Directory** is one FLIC recording. A **Member** is an Experiment
Directory inside a Project. If you are working on a single recording with no siblings, you
never need a Project at all — open the Experiment Directory directly.

## Members are not replicates

A Project's members are **different experiments that address one question** — a dose
series, a genotype panel, a pilot beside its follow-up — not repeats of one another. That
is the difference from the sister application PyTrackingAnalysis, whose projects hold
replicates.

It matters in two places. The Design still forces one detection rule across every member,
because comparing them otherwise would be meaningless. But the Combined Analysis keeps
`Experiment` as a column and the mixed model nests DFM *within* Experiment, because the
rows are not interchangeable: DFM 1 in one member is a different physical device from DFM 1
in another, and the members themselves are different experiments. Unless the Project turns
it off, the experiment is also a factor in the headline test, and a measure whose
experiments differ is corrected before its figures pool them: see
[The experiment as a factor](#the-experiment-as-a-factor).

## The experiment as a factor

One option for each Project, **Treat each experiment as a factor**, on unless the Project
turns it off. It is set on the **Project** card of **Project design…** (**Combined
analysis**), and saved at the top of `project.yaml`, outside `design:`:

```yaml
name: drug_trial
experiment_factor: true      # the default; false analyses as before
design:
  global: ...
```

It belongs to the Combined Analysis alone, so changing it asks no member to run again:
build the Combined Analysis again (**Combine** on the Hub's Project panel, a Project
Script's **Build combined analysis** step, or `pyflic run-analysis` on the Project). A value that is neither `true` nor `false` stops the
Project loading, as a design problem does. Scripts, `batch` and `pyflic run-analysis` and
`pyflic report` read it from the file; no command takes it as an option.

With it on, and more than one member pooled:

- **The headline test has the experiment in it.** Two treatments are compared by the
  linear model `Value ~ Treatment + Experiment` on the chambers, each DFM kept inside its
  experiment as before; with more than two treatments, each pair is compared in that model
  and Holm-adjusted. `<project>_Stats.txt` shows it as `p_fixed`, before `p_pooled` (every
  chamber pooled, ignoring the experiment) and `p_mixed` (the mixed model), which stay
  beside it so you can compare; the Project Report's **p** is `p_fixed` and **p (pooled)**
  the pooled test. A star marks `p_fixed < 0.05`. A paired − yoked difference against zero
  gains `p_fixed` too: the mean of the experiments' means, the experiment a fixed factor.
  The treatment-by-experiment interaction is not in this model.
- **Each measure is tested for a difference between the experiments**, Facet by Facet: the
  joint test of the experiment in that model. The measures are those the Combined Analysis
  compares between treatments (the preference indexes, licks, events and bout durations;
  the time between events on a single-well recording) and the light table's headline
  measures; under the Ratio module, the breaking point and the Paired-Yoked Difference
  (Test phase). A count or a rate — licks, events, Activations, licks per minute lit or
  dark, the breaking point — is fitted through a log link (a quasi-Poisson model), so that
  its correction is a factor.
- **Where the experiments differ (p < 0.05), the pooled figures correct the measure before
  pooling it.** Each value is moved to the *average experiment*: its experiment's effect,
  as the model estimates it beside the treatments, is taken away, or for a count or a rate
  divided out. Units are kept, so a corrected figure reads like one as measured. Where the
  experiments do not differ, the figure pools the values as measured.
- **Every pooled figure of a tested measure says which, under it**, with the p value:
  *Corrected for the experiment: the experiments differ (p = 0.012), …* or *Pooled as
  measured: the experiments do not differ (p = 0.41).* The saved figures, the Plot Editor's
  preview and the Project Report all carry it.
- **A time course is never corrected**: it has no model. When the experiments differ for
  its measure, each experiment's own mean is drawn as a thin line beside the pooled line,
  and the caption says so. The paired − yoked cumulative licks follow the Paired-Yoked
  Difference's `dLicksA`, and the breaking point's still-responding curve, a survival curve,
  follows the breaking point: where its experiments differ, each experiment's own curve is
  drawn thin beside the pooled one.
- **The tables as measured are written as they always were.** Beside each table a pooled
  figure draws from goes a corrected table of the values the figures show, for each
  measure the experiments differ for: `<project>_Summary_Facet_corrected.csv` (or
  `<project>_Summary_corrected.csv` without Facets) and `<project>_LightSummary_Facet_corrected.csv`
  (or `<project>_LightSummary_corrected.csv`); under the Ratio module,
  `<project>_BreakingPoint_corrected.csv` and `<project>_PairedYokedDiff_corrected.csv`,
  whose values the breaking point figures and the paired − yoked dot plots draw. It keeps
  the table's Experiment, DFM,
  Chamber, Treatment, design factors and Facet columns. `<project>_ExperimentTests.csv`
  lists every test: the table, measure and Facet, `experiment_p`, whether it was
  `corrected`, the `interaction_p`, a `note`, the `scale` (difference or factor) and the
  `change` applied to each experiment's values. Neither is written when nothing is
  tested, and a rebuild removes any that it no longer backs.
- **Whether the treatment's effect differs between experiments** is tested, by comparing
  the model with the interaction to the one without, and said only as a warning, under the
  figure and in the report: *The treatment's effect differs between experiments (p = …):
  the pooled result is an average over experiments that disagree.*
- **When the experiment cannot be told apart from the treatment** — each experiment holds
  treatments no other experiment holds — the factor is left out and the reason said;
  `p_fixed` is n/a, the star falls back to `p_pooled`, and the figures pool as measured.

The Project Report's cover says what was corrected under **At a glance** (*Experiment*), and
its Statistics open with the table of the tests. A Project of one member has no factor, and
is analysed as before. With the option off nothing of this is written or said: the Combined
Analysis, the figures and the report are as they were.

**The type's control comparisons** (see [Control comparisons](concepts-experiment-types.md#control-comparisons))
take the experiment in the Project Report too. The Role comparison's **p** is the Role's
p in `Value ~ Role + Experiment` on each treatment's chambers; the Treatment control's
**p** is each level's p against the control in `Value ~ level + Experiment` on the
chambers held at the same levels, Holm-adjusted across the levels compared with the
control (the family Dunnett's test holds). **p (pooled)** beside it is the pooled Welch or
Dunnett test, and **p (experiments)** whether the experiments differ there; the highlight
follows **p**, an interaction is a warning under the table, and the dot plot under it is
corrected where the experiments differ, with its caption. These comparisons are in the
Project Report alone, so no corrected table is written for them.

**The Paired against yoked figure** (one point per yoked group, the paired value against
the yoked) is never corrected: no model is fitted to the paired or the yoked value it plots,
only to their difference, which the tables above it test with the experiment as a fixed
factor. Its caption says whether the experiments differ for that difference.

## The design is an authority

The `design:` section of `project.yaml` owns **every** key under a member's `global:` —
the experiment type and chamber layout, the detection parameters, `well_names`,
`transform_licks`, the `constants:` cutoffs, the design factors, the Facets
(`facet_cutoffs`, `facet_labels`, `facet_source`), `optogenetics`, the exclusion groups
(`exclusion_group`, `also_exclude`), the [Slices](concepts-slices.md) (`slices`,
`slice_tolerance_min`), the `control_level`, and the Selection (`omit:`) that the QC,
Analyze and Plots panels'
ticks write (see [The ticks are configuration](app-hub.md#the-ticks-are-configuration)).

A member that contradicts any of them, or states a `global:` key the design does not own,
**fails to load**. This is stricter than it might
seem necessary, and deliberately so: if `well_names` says well A is S5 in one member and
S5Y5 in another, a pooled licks figure is not noisy, it is *wrong*, and nothing in the
output would show it.

```yaml
# project.yaml
name: drug_trial
experiment_factor: true
design:
  global:
    experiment_type: Hedonic
    transform_licks: false
    facet_cutoffs: [60]
    params:
      feeding_threshold: 20
      samples_per_second: 5
    well_names: {A: S5, B: S5Y5}
    experimental_design_factors:
      TreatmentNew: [Ctrl, Exp]
```

## Writing the design

**Project panel → Project design…** is the editor for `project.yaml` — the Project's name,
its notes, whether it treats each experiment as a factor, and the whole design. **Create project…** and **Initialize existing directory…** open
the same editor, so a Project states its design when it is created rather than acquiring
one later by accident.

Three ways in, because a folder can be in three states: it already has a `project.yaml`
(**Open Project**), it does not exist yet (**Create project…**), or it exists without one
(**Initialize existing directory…**). Each refuses the other two's case rather than guessing.

The Project's name goes into the names of its tables and report (`<name>_Summary.csv`,
`<name>_report.pdf`), so a new name Windows cannot make is refused on every computer: one
holding any of `< > : " / \ | ? *`, ending in a dot or a space, or a name Windows keeps for
a device, such as `CON`. A Project already saved keeps its name.

The button reads **Project design… (none set)** for a Project with no `design:` block. Such
a Project still loads, but it validates its members against *each other* instead of against
an authority: whichever member happens to be first becomes the standard, silently, and
editing that member moves the standard. Writing a design fixes the rule in one place.

Opening the editor on a folder that is not a Project yet reads the design off the first
member it finds, which is the migration path — a folder of standalone experiments becomes a
Project without retyping what they already agree on.

It finds the design's Experiment Type where `pyflic project init` finds it: shipped, in the
lab library, or, when this computer's library lacks it, in the copy a member keeps beside
its config, which the Project then carries as its own. A type that the design names and
pyFLIC finds nowhere is said under **Experiment type**, with Custom shown in its place, and
**Save** writes nothing until the type is found (add it with **New type…**) or you choose
one.

Saving writes `project.yaml`. When the design's type is one of your lab's, saving also
writes its copy, `experiment_type.yaml`, beside it, and a new Project starts its
`plot_specs.yaml` with the type's own Plot Specs; choosing a shipped type removes the copy
(see [Where types live](concepts-experiment-types.md#where-types-live)).

### The Project design dialog

One dialog, titled *New Project*, *Edit Project design* or *Initialize existing directory*
by what it is doing, with four cards:

- **Project** — the **Directory** (its **Browse…** can make a new folder; an existing
  Project's design fills the form once you finish typing the path or pick it), the **Project
  name** (the folder's name by default, and fixed when initializing in place),
  **Notes**, shown near the top of the Project Report, and **Combined analysis: Treat each
  experiment as a factor**, ticked unless the Project turned it off
  ([The experiment as a factor](#the-experiment-as-a-factor)).
- **Design** — what every member inherits: the **Experiment type**, with **New type…** to
  build one in the [Experiment Type Editor](app-type-editor.md) and, when the Project's copy
  of a lab type differs from the library's, **Update the copy from the library**; the
  **Chamber layout** (fixed by a type that owns it); **Well A** and **Well B**; **Transform
  licks**; **Optogenetics** (auto, yes or no); the **Facet source**, **Facet cutoffs** and
  **Phase names** ([Facets](concepts-facets.md)); the **Exclusion group** every member's
  `remove_chambers.csv` is read under, and **Also exclude**, the groups the whole recording
  also leaves out ([Exclusions](concepts-slices.md#exclusions)); the **Control level**, for
  a type with a [Treatment control](concepts-experiment-types.md#control-comparisons); and
  the **Design factors**.
- **Slices**: the [Slices](concepts-slices.md#slices-in-the-design) every member runs,
  one row each. A row gives the name, the start and end minute (`end`, or blank, for the end
  of the recording), the Slice's own exclusion group (its name unless you change it), the groups it also
  excludes, and the auto-removal cutoffs it overrides (blank keeps the design's). Below the
  rows is the **Coverage tolerance** ([Coverage](concepts-slices.md#coverage)). A Slice that
  cannot be used stops the save, and the dialog lists why. For a type with the Ratio
  analysis the card is greyed out with the reason, since such a type has no Slices.
- **Detection parameters** — the [detection parameters](reference-parameters.md), one rule
  for every member; the **Auto-filter thresholds**, each with a **Use** box (unticked turns
  that filter off; ticked and blank takes the type's default); for a type with the
  Progressive Ratio module, the **Progressive ratio light QC** and **Progressive ratio
  breaking point** groups ([Light QC](concepts-progressive-ratio.md#light-qc),
  [Breaking point](concepts-progressive-ratio.md#breaking-point)); and, unless
  Optogenetics is *no*, the **Optogenetic light QC** thresholds
  ([Thresholds](concepts-optogenetics.md#thresholds)).

Pointed at an Experiment Directory, *Initialize existing directory* offers to initialize
its parent instead, so the experiment becomes one of its members.

Initializing a folder of experiments seeds the design from the first member, with each
factor's levels widened to every level any member declares — the members of a Project are
different experiments, so the first one's levels are rarely all of them.

When you save a design, the members whose config does not carry its **description** are
listed, and you are offered to **write it into them** (below). Any analysis setting a
member states is removed, since the design owns it; its `dfms:`, `about:`, `scripts:` and
`data_folder:` are left untouched. A member whose own description **conflicts** with the
design — other well names, another chamber layout, a level the design does not declare —
is never rewritten: it is named with the reason, and the Project will not load until you
correct the design or the member.

## Members carry the design's description, and inherit the rest

The design owns all of `global:`, but each member's `flic_config.yaml` carries a copy of
the part that says what the recording *is* — `experiment_type`, `chamber_layout`,
`well_names`, `experimental_design_factors` and `control_level` — so the config can be
read on its own. Every analysis setting is inherited:

```yaml
# rep1/flic_config.yaml
global:                         # the design's description, copied
  experiment_type: Hedonic
  well_names: {A: Sucrose, B: Yeast}
  experimental_design_factors: {Genotype: [Ctrl, MBON10, MBON11]}
dfms:
  - id: 1
    params: {pi_direction: left}
    chambers: {1: Ctrl, 2: Ctrl, 3: MBON10}
```

A `global:` block that is present is validated key by key, so a copy that differs from the
design is an error, as any deviation is. A member with no `global:` at all still loads and
inherits everything; the Project warns that its config does not read on its own.

Writing the copy never changes what a member says its recording was. It may fill in keys
the member does not state, give a Custom member the design's type when the layout agrees,
and widen the member's declared levels to the design's — its chambers, which say which
flies had which level, are never touched.

That is why the **config editor** reads the parent's design when you open a member's
config. The global settings are filled in from the design and shown **read-only**, with a
banner naming the `project.yaml` they came from, and the per-DFM override checkboxes are
limited to the physical keys. Saving writes `dfms:` (and leaves `scripts:` and `about:`
alone) with only the design's description under `global:` — a member's config cannot be
turned into a design violation by editing it. A standalone experiment, governed by
nothing, keeps every field editable.

## What stays free

- the whole `dfms:` block — DFM count, chamber → treatment assignment, and a DFM's own
  keys such as `paired_chambers`, `chamber_groups` and `optogenetics` (whether that DFM's
  lid was lit is a fact about the recording)
- per-DFM `params:` overrides, but **only** the physical keys `pi_direction` and
  `chamber_sets`

`pi_direction` genuinely varies between DFMs of one recording — it says which side of the
chamber the reference well sits on. An override of an *analysis* key is rejected inside a
Project, because it would reintroduce the divergence the design outlaws, one level lower
and much harder to see.

## Blocked members

A folder inside a Project can hold a perfectly good recording and still be unusable. The
loader reads `experiment_dir/data` — or the folder the config's
[`data_folder`](config-structure.md#data-folder) names — and nothing else, so DFM CSVs
sitting at the folder's root are invisible — not broken, not warned about, simply absent
from the Project.

The Project panel lists these as **blocked members**, in red, with the reason in the
tooltip, and the Batch panel counts them for each Project:

| Reason | Fix |
|---|---|
| `unfiled recording` — DFM CSVs at the root, not in `data/` | **File unfiled recordings** |
| `no config` — `data/` holds DFM CSVs but there is no `flic_config.yaml` | **Member configs…** or **Initialize existing directory…** |
| `no recording` — a config, but no DFM CSV the loader can find (a CSV whose name is spelled in the wrong case is named), or a `data_folder` that does not exist or is a file | by hand |
| `ambiguous` — the same DFM id both loose and in `data/`, or a `data` that is a file, or a `data_folder` beside a recording of the member's own | by hand: decide which copy is the experiment |
| `duplicate` — reads the same recording as a member before it by name, so only that one is analysed | by hand: decide which member reads that recording |
| `unreadable` — the folder cannot be listed (permissions?) | by hand |

Double-click a blocked row for its repair in place. In the Batch panel, right-click a
Project for **Fix blocked members in …**, which opens the
[review window](scripts-batch.md#the-review-window) on it.

Blocked belongs to the **member**, never to the Project: a Project with four healthy
members and one blocked one analyses the four.

**Filing** moves `DFM*.csv` into `data/`, with the `Program.txt`, `Messages.csv` and
`Baselines.csv` PyMCU exported beside them, since pyFLIC reads them only from `data/`. Every other loose
file goes into `extra_files/`. Every `.yaml` file and any `remove_chambers.csv` stays
exactly where it is — at a member root those are configuration and declaration, never
data — and so do hidden files, Excel's lock files (`~$…`), subfolders, and what a file
manager leaves in a folder (`Thumbs.db`, `ehthumbs.db`, `desktop.ini`, a Mac's folder
icon). Nothing is ever overwritten. A member whose config names a `data_folder` is never
filed: its recording is read where the key says, and nothing is moved into or out of it.

## A member whose recording is elsewhere

A member does not have to hold its recording. When the recording must stay where it was
recorded — a run folder that is locked once registered — the member's `flic_config.yaml`
names it with [`data_folder`](config-structure.md#data-folder), relative to the member:

```
managed/
  runs/flic/2026/R-20261020-asmith-01/
    data/                          ← the recording, only ever read
  studies/mbon10-silencing/analyses/A-20261105-asmith-01/
    project.yaml                   ← the Project
    R-20261020-asmith-01/          ← a member
      flic_config.yaml             ← data_folder: ../../../../../runs/flic/2026/R-20261020-asmith-01/data
      analysis/  qc/               ← everything pyFLIC writes for it
```

Such a member's config usually holds `data_folder:`, `dfms:` and the design's description
under `global:`, and inherits every analysis setting like any other. Everything pyFLIC writes for it — the analysis,
the QC, its report, its Slices, the cache — stays in the member's folder, and the pooled
outputs in the Project's. Two Projects may read one recording with different designs;
neither changes the other. Within one Project a recording is read once: a second member
naming the same folder is a `duplicate`.

A Project whose members read their recordings this way no longer carries them. Copy the
analysis folder on its own and those members are blocked, each naming the folder it
looked for; move the whole tree and the relative paths still resolve.

## A member that reads its recording's own config

A member does not have to hold a config either. A recording filed in the lab's catalogue
keeps one `flic_config.yaml`, beside its `data/`, and a member of a Project analysing it
can read that config where it is rather than hold a copy that drifts from it. Such a
member holds `flic_member.yaml` instead, naming the config with `config:` and, optionally,
the data with `data_folder:`, both relative to the member:

```
managed/
  runs/flic/2026/R-20261020-asmith-01/
    flic_config.yaml               ← the recording's one config: its About, design, chamber map
    data/                          ← the recording
  studies/mbon10-silencing/analyses/A-20261105-asmith-01/
    project.yaml                   ← the Project: every analysis setting
    R-20261020-asmith-01/          ← a member
      flic_member.yaml             ← config: ../../../../../runs/flic/2026/R-20261020-asmith-01/flic_config.yaml
                                     data_folder: ../../../../../runs/flic/2026/R-20261020-asmith-01/data
      remove_chambers.csv  analysis/  qc/   ← everything pyFLIC writes for it
```

Without `data_folder:` the data are the `data/` beside the named config. Correct a chamber
map or a DFM's PI Direction in the recording's config, in the
[Experiment Editor](app-experiment-editor.md) for instance, and every Project reading it
sees the correction at once; opened on such a member's folder, the editors open the
recording's config.

Inside the Project, the recording's config says what the recording *is*: its
experiment type, chamber layout, well names and factors must agree with the design, as
any member's must, and each DFM's PI Direction is read from it. Every analysis setting is
the design's: detection parameters, constants and transforms the recording's config
states are **not used**, and the Project's warnings name them. So two Projects may analyse
one recording with different settings, and neither changes the recording. *Write the
design into the members* never writes such a member, and nothing pyFLIC writes for it goes
beside the recording's config.

The member is blocked, with the path it looked for, when `config:` is missing or names a
config that does not exist, when the member also holds a `flic_config.yaml` of its own
("which is the experiment's config?") or a recording of its own, or when the recording's
folder holds the member folder.

## Adding a member

The same three cases, one level down — **Create member…** when it does not exist yet,
**Initialize existing directory…** when the folder is there but its config is not, and
**Member configs…** for doing the second in bulk. Double-clicking a blocked row offers the
same repair in place.

Right after **Create member…** the Hub asks how to finish the config: **Edit config…**
opens the scaffold in the Experiment Editor, where its chambers are assigned, or **Copy config from…** replaces it with a config from a member that
already works — the common case for the second and later members of a run. A copy is
**checked against the design before it is written**, using the same test every member
passes at load. That ordering is the point: a non-conforming member makes the whole Project
refuse to load, and you would otherwise have to find and undo the copy by hand. A copy that
conforms is still not necessarily *ready* — it carries the other member's chamber
assignments, which are about that plate. Two things are not copied, because they belong to
the other member's recording: its `data_folder:`, and from its
[`about:`](config-structure.md#about) the title, the purpose, the notes and the
catalogue's id (`run:`). What members share of `about:` is copied, as scaffolding copies
it (below).

**Initialize existing directory…** files what is loose before it configures anything: the DFM
CSVs into `data/`, everything else into `extra_files/`. A config written first would
describe a member whose data the loader cannot see.

Scaffolding copies the `dfms:` block from the first existing member — members of one
design almost always reuse the plate layout, and retyping forty-eight chamber assignments is
the work worth avoiding — then reconciles it against the DFM ids actually in `data/`:

- an id in the data with no entry is **added**, chambers unassigned
- an entry with no data is **flagged**, never silently dropped, because a missing CSV is
  usually a copy that has not finished

Scaffolding also copies what members share of the first member's
[`about:`](config-structure.md#about): the experimenter, the series, the organism, the sex,
the genotype, the age at the start, the protocol, and what the design's factors and levels mean, with a
level's registry term when a catalogue has given it one. Members of one design share
those, so nobody types them twice. It never copies the title, the purpose, the notes or
the catalogue's id (`run:`): give the new member its own in the
[Experiment Editor](app-experiment-editor.md). The copy is made once; after that each
member's `about:` is its own.

An existing config is never overwritten.

If the folder's DFM CSVs are still loose at its root, file them first — scaffolding
reconciles against what is in `data/`, and doing it beforehand would write a config
reconciled against nothing.

### The Member configs dialog

**Member configs…** lists every folder of the Project that holds a recording or a config,
with whether it has a `flic_config.yaml`; a blocked one is red, with its reason in the
tooltip.

- **Create config** scaffolds the selected folder's config as described above, filing a
  loose recording first.
- **Create n missing config(s)** does the same for every folder that has none.
- **Edit…** opens a configured folder's config in the **Experiment Editor**: its About, the
  design (the Project's, shown and not edited) and the chamber map. A member's config holds
  just these and its Design Copy; every analysis setting is the design's. This is where two
  members that describe one level differently are made to agree: the Hub's note *members
  describe Genotype 'W' differently* names each member's words, and each member's **About**
  tab, under *What each level means*, is where to change them.
- **All settings…** opens the same config in the **Config Editor**, for what else a member
  may state: a DFM's optogenetics and other overrides, its `scripts:`.

Double-clicking a row does whichever applies: **Create config**, or **Edit…**. Every note the scaffolding makes — a DFM
added with chambers unassigned, one kept and flagged — goes to the Hub's log, because each
is something to finish by hand. The Batch Run's review window hands a member whose reason
is `no config` to the same dialog.
