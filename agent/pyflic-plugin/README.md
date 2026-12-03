# pyflic-plugin

pyFLIC's own plugin for Claude Code. It holds one Skill,
[skills/pyflic/SKILL.md](skills/pyflic/SKILL.md), which tells Claude how to
describe, check, analyse and report on a FLIC recording or a Project with
pyFLIC's commands:

- read what a folder holds first (`pyflic inspect`, `pyflic describe show`);
- ask the person only what the files do not say, in a set order, starting a
  replicate from an earlier recording;
- show every dry run before anything is written (`pyflic describe set`,
  `pyflic move-into-data`, `pyflic project init`, `pyflic project create`);
- repeat pyFLIC's checks, refusing what they refuse and passing on their
  warnings;
- run QC, the analysis and the report (`pyflic run-qc`, `pyflic run-analysis`,
  `pyflic report --json`), and read the results as pyFLIC's interpretation
  guide says;
- leave to pyFLIC's windows what a person decides there: exclusions, plots,
  Experiment Types and detailed settings.

It has no tool server and no hooks: Claude runs pyFLIC's commands in its
shell. Each command's `--help` says what it does without the Skill.

## What it needs

pyFLIC installed from its clone, with `pyflic` on the PATH of the shell
Claude runs commands in. If it is not, the Skill has Claude ask where pyFLIC
is installed. Nothing here installs anything.

## Using it

For one session, from the folder you will work in:

```bash
claude --plugin-dir /path/to/pyflic/agent/pyflic-plugin
```

To install it on a computer, from the marketplace file in `agent/`:

```bash
claude plugin marketplace add /path/to/pyflic/agent
claude plugin install pyflic@pyflic
```

The Skill is then `/pyflic:pyflic`, and Claude also uses it unasked when a
request is about FLIC recordings.

`pyflic skill` prints the same text in JSON, with where the plugin and the
interpretation guide are, for a client that loads no Skill.

## Keeping it true

- `tests/test_skill.py` fails when the Skill names a command or option that
  pyFLIC's command line does not take, or one that the command's own `--help`
  does not mention; when `pyflic skill` does not give SKILL.md exactly; when
  the Skill leaves out a Lookup or Job that `labapp.toml` publishes; and when
  the plugin is not laid out as Claude Code loads one.
- Check the layout with `claude plugin validate agent/pyflic-plugin`. It
  warns that `plugin.json` has no `version`, and that is on purpose: pyFLIC's
  version comes from git and is never typed, and a plugin loaded from a local
  marketplace or with `--plugin-dir` is read in place, so a version would pin
  nothing.
