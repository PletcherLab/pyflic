# Setting up an experiment directory

An **Experiment Directory** is one folder holding one FLIC recording: its configuration,
its raw data, and everything pyFLIC writes about it. You make the folder and its `data/`
subfolder yourself; pyFLIC creates the rest.

## What you create

```
my_experiment/
  flic_config.yaml        <-- you create this (next step)
  data/                   <-- you create this; put your CSVs here
    DFM1_0.csv
    DFM2_0.csv
    Messages.csv          <-- optional: what the MCU logged while it recorded
    Program.txt           <-- optogenetic recordings: the program the MCU exported
    Baselines.csv         <-- optional: the baselines PyMCU measured, when it wrote them
```

Only two things are required: a configuration file named `flic_config.yaml`, and a `data/`
folder containing your raw CSVs. The folder name is yours to choose — pyFLIC never reads
meaning from it.

For an optogenetic recording, copy the `Program.txt` the MCU wrote out into `data/` too. It
tells pyFLIC each well's threshold, the linkage and the rule the light followed, which the
light QC needs to judge the light fully. The data name each Paradigm but not its type, so
without its `Program.txt` pyFLIC warns loudly. pyFLIC also reads the older export, with
`F:`, `P:` and `D:` on each line. See
[Optogenetic experiments](concepts-optogenetics.md#programtxt).

Copy the `Messages.csv` PyMCU writes beside the data into `data/` as well. It is optional
too: the integrity report checks the lost records and restarts it logs against the data,
and the QC Viewer lists it under each DFM's integrity report. Copy the `Baselines.csv` PyMCU
writes, when there is one, too: the light QC reads from it the baselines each record's
thresholds were measured from.

## What pyFLIC adds

```
my_experiment/
  flic_config.yaml
  experiment_type.yaml    <-- only for a type your lab built: its copy, kept with the data
  data/
  remove_chambers.csv     <-- optional; chamber exclusions you declare
  qc/                     <-- quality-control output; qc/opto/ and qc/program/ for optogenetic experiments
  analysis/               <-- summaries, CSV exports, plots, the experiment report
  .pyflic_cache/          <-- cached feeding summaries; safe to delete
```

`experiment_type.yaml` is written when you save a config whose `experiment_type` is one your
lab built, so the recording analyses the same on a machine without your lab's library. Inside
a Project it sits beside `project.yaml` instead. See
[Experiment types](concepts-experiment-types.md#where-types-live).

The whole recording's results always go to `analysis/` and `qc/`. Time windows within one
analysis are [Facets](concepts-facets.md) — a column in the output, not a separate folder.
A part of the recording analysed on its own, with its own excluded chambers, is a
[Slice](concepts-slices.md), declared once in the design; its results go to
`slices/<name>/`, so re-running never scatters results across differently named folders.

An Experiment Directory holds exactly **one** configuration. To analyse the same recording
two ways, make a second Experiment Directory with its own copy of `data/`.

## Naming your data files

Your CSVs must live in `data/` and follow one of these patterns:

- **v3 format:** `DFM{id}_{segment}.csv` — for example `DFM1_0.csv`, `DFM1_1.csv`
- **v2 format:** `DFM_{id}.csv` or `DFM_{id}_{segment}.csv`

The `{id}` is the device number, and it must match the DFM entry in your configuration
file. If your rig wrote `DFM3_0.csv`, your config needs a DFM numbered `3`.

Experiments recorded in several segments are stitched together automatically in filename
order, so `DFM1_0.csv`, `DFM1_1.csv`, `DFM1_2.csv` load as one continuous recording. You
do not need to concatenate them yourself.

CSVs left at the folder's root rather than in `data/` are not read. Inside a Project the Hub
shows such a folder as a **blocked member** and offers to file them for you.

> **The `data_dir` key no longer exists.** Older configurations sometimes carry one. Data
> is read from `<experiment directory>/data/`, or from the folder
> [`data_folder`](config-structure.md#data-folder) names, and `pyflic lint` will flag a
> leftover `data_dir` so you can delete it.

## More than one experiment

When several recordings address one question — a dose series, a genotype panel, a pilot
and its follow-up — put their Experiment Directories side by side inside a **Project**: a
folder with a `project.yaml` whose design every member shares, and where results are pooled.
The Hub's **Create project…** and **Initialize existing directory…** set one up. See
[Projects and members](concepts-project.md), and
[Running many projects at once](scripts-batch.md) for a folder of Projects.

---

Next: **[Creating the configuration file](getting-started-config.md)**
