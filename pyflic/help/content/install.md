# Installing pyFLIC

## Requirements

- **Python 3.13 or later**
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or pip

Everything else — PyQt6, matplotlib, pandas, numpy, statsmodels, plotnine — is installed
automatically as a dependency.

## From GitHub

The usual way to install.

```bash
uv add git+https://github.com/PletcherLab/pyflic.git
```

To pin a version, which is what you want once an analysis is underway, name its release
tag in place of `<version>`, for example the version `pyflic version` prints:

```bash
uv add git+https://github.com/PletcherLab/pyflic.git@v<version>
```

Into a standalone environment, or with pip:

```bash
uv pip install git+https://github.com/PletcherLab/pyflic.git
pip install git+https://github.com/PletcherLab/pyflic.git
```

## From a wheel file

If you were sent a `.whl`, use its file name, which carries its version:

```bash
uv add pyflic-<version>-py3-none-any.whl
uv pip install pyflic-<version>-py3-none-any.whl
pip install pyflic-<version>-py3-none-any.whl
```

## Checking it worked

```bash
pyflic version
```

Then open the help you are reading now:

```bash
pyflic help
```

Both working means the package and its GUI dependencies are installed correctly.

## Commands

| Command | What it does |
|---|---|
| `pyflic` | Analysis Hub — the same as `pyflic hub` |
| `pyflic hub [folder]` | Analysis Hub, opened on a Batch, a Project or an Experiment Directory |
| `pyflic config [folder]` | Config Editor, on the folder's `flic_config.yaml` (or a YAML file you name; default: the current folder's, else an empty editor) |
| `pyflic qc [experiment]` | QC Viewer on an Experiment Directory (default: the current folder) |
| `pyflic plots [project]` | Plot Editor, on a Project's publication figures |
| `pyflic help [topic]` | This help window |
| `pyflic lint <folder>` | Validate every `flic_config.yaml` under the folder, and report old layouts; with `--json`, the same findings as JSON |
| `pyflic inspect <folder>` | Say what a folder is, as JSON: a recording, an Experiment Directory, a member, a Project; its DFMs, its config and its files |
| `pyflic experiment-types [folder]` | List the Experiment Types and Chamber Layouts a config can name, as JSON |
| `pyflic describe show <folder>` | Say a recording's description as JSON: its About, design and chambers, what the Experiment Editor's Save would warn about, and what is still missing |
| `pyflic describe set <folder> --from FILE` | Write a description into the recording's `flic_config.yaml`, as the Experiment Editor's **Save** would; a dry run unless `--commit` |
| `pyflic move-into-data <folder>` | Move a recording's loose files into `data/`, as **Move them into data** does (with `--new-folder NAME`, **Into a new folder…**); a dry run unless `--commit` |
| `pyflic project init <folder>` | Make a Project of a folder of recordings, as **Initialize existing directory…** does; a dry run unless `--commit` |
| `pyflic project create <folder> --recording R …` | Make a new Project whose members read recordings where they are, each through a `flic_member.yaml`; a dry run unless `--commit` |
| `pyflic run-qc <folder>` | Run QC on a recording, or on every member of a Project, as **Run QC** does, and say what it found and wrote |
| `pyflic run-analysis <folder>` | Run the analysis, as **Run analysis** does (on a Project, **Analyze all members** and **Build combined analysis**), and say what it wrote |
| `pyflic report <folder>` | Write the PDF report of a Project or an Experiment Directory; with `--json`, say what it wrote |
| `pyflic batch <folder> [script]` | Run the designated Project Script in every Project under the folder |
| `pyflic clear-cache <experiment>` | Remove an Experiment Directory's cached feeding summaries |
| `pyflic skill` | Print pyFLIC's own Skill for Claude, the text of its `SKILL.md`, as JSON |
| `pyflic version` | Print the installed version |
| `pyflic-types [type]` | Experiment Type Editor, on the shipped types and your lab's library (optionally opened on one type) |

`pyflic inspect`, `pyflic experiment-types`, `pyflic describe show`, `pyflic skill` and
`pyflic lint --json` print one JSON answer for a script or an assistant to read, and write nothing, so they work
on a folder that cannot be written. `pyflic describe set` and `pyflic move-into-data` do what
the Experiment Editor does, without a window, and `pyflic project init` and `pyflic project
create` what the Project panel does: each first says, in one JSON answer, what it would write
or move, and writes nothing until it is given `--commit`. `pyflic run-qc`, `pyflic run-analysis`
and `pyflic report --json` do what the Hub's buttons do: each writes its results inside the
folder it is given, every time, and says in one JSON answer what it wrote.
`pyflic <command> --help` says what each answers.

`pyflic --help` prints the command list as text. The Experiment Type Editor has no
`pyflic` subcommand: run `pyflic-types`, or open it from the Hub's Tools panel
(**Experiment type editor**).

## Working with Claude

pyFLIC carries a Skill of its own for Claude, in the folder `agent/pyflic-plugin` of its
clone: a plugin for Claude Code. It tells Claude how to describe, check, analyse and report on
a recording or a Project with the commands above. Claude reads the folder first, asks you only
what the files do not say, shows you each change before it is written, repeats pyFLIC's own
checks, and opens a window for what you decide there yourself: exclusions in the QC Viewer,
plots, Experiment Types and detailed settings.

To use it in Claude Code for one session, start Claude in a folder of your recordings with
`claude --plugin-dir <pyFLIC's folder>/agent/pyflic-plugin`. To install it for good, run
`claude plugin marketplace add <pyFLIC's folder>/agent` and then
`claude plugin install pyflic@pyflic`. `pyflic skill` prints the same text for an assistant
that loads no Skill.

## Updating

```bash
uv add --upgrade git+https://github.com/PletcherLab/pyflic.git
pip install --upgrade --force-reinstall git+https://github.com/PletcherLab/pyflic.git
```

Pin a version for work in progress. Detection parameters and their defaults can change
between releases, and re-analysing half of an experiment on a different version is a
reproducibility problem that is very hard to notice afterwards. Record the output of
`pyflic version` alongside your results.

## Version control for your data

pyFLIC writes results beside your data. If you keep experiments in git, exclude the
generated folders:

```gitignore
analysis/
qc/
figures/
.pyflic_cache/
```

Keep `flic_config.yaml`, `project.yaml`, `batch.yaml`, `experiment_type.yaml`,
`plot_specs.yaml` and `remove_chambers.csv` under version control — together they define the
analysis, and they are small.

---

Next: **[Getting started](getting-started.md)**
