# pyFLIC: notes for agents

The user guide is `README.md`; the decisions are in `docs/adr/`.

## The shared shell is pyLabKit

The shell pyFLIC shares with the lab's other analysis apps is pyLabKit (package `labkit`, the clone `../pyLabKit`; the Lab Hub's ADR-0012). Import it; never copy its code here. It holds the identity (`labkit.appinfo`), `about`, `handover`, `version`, `gui_env`, the task worker, the UI kit (`labkit.ui`), the manual's reader (`labkit.help`), the AI providers (`labkit.ai`), the figure core (`labkit.figures`), the changed-on-disk question and the Exclusion Groups file (`labkit.description`), and the test setup (`labkit.testing`). pyFLIC's choices for them are said once: `pyflic/__init__.py`, `pyflic/base/ui/__init__.py`, `pyflic/help/__init__.py`, `pyflic/base/ai/__init__.py`, `pubfigures.py`, `exclusions.FORMAT`, `experiment_editor.DISK_QUESTION` and `hub.StatusTile`. When a shared part needs to change, change the library, following `../pyLabKit/CLAUDE.md`: a new option whose default keeps the other apps' behaviour, a test there, and its row in `../pyLabKit/ORIGINS.md`. pyFLIC's labels and file formats stay its own. `MIRRORED.md` lists what pyFLIC still copies from a sibling.

## Lab Hub integration: read before changing windows, commands, configs or labels

pyFLIC is a Lab App: the lab's Lab Hub (`../PletcherLabHub`) opens it from a card and from step-by-step Wizards, and LabData (`../labdata_project`) files what it analyses. Read **`docs/LAB_HUB_INTEGRATION.md`** before you change any of these:
- `labapp.toml`;
- the commands it names, or how they read their arguments;
- the version;
- `flic_config.yaml`, its `about:` section, a recording folder's `data/`, `flic_member.yaml` or a Project's files;
- a button, tab, field or window title the Wizards quote.

In short:
- **`labapp.toml` stays true**, changed in the same commit as what it names. Never rename or remove the Windows `main` and `experiment` or the Lookup `version`. Keep `needs_folder = true` where it is.
- **The Handover:** `--person HANDLE` / `--person=HANDLE`, then `LABHUB_PERSON`; `--person=` means nobody. A folder is a bare path. pyLabKit's `labkit.handover` reads them (`take_person`, `titled`); pyFLIC keeps no copy.
- **With nothing handed over, behave exactly as before.** Existing tests pass unedited.
- **A Lookup prints only JSON to stdout.** It writes nothing, gives absolute paths, answers within seconds, and on failure ends stderr with a sentence a person can act on.
- **The version comes from git** (hatch-vcs and uv `cache-keys`), and is never typed. Never create a version tag.
- **One name and one badge:** pyFLIC, in every window and report. Identifiers (package, commands, keys, columns) never change for it.
- **Carry no copy of another Lab App.** Never import another lab app or add it as a dependency. pyLabKit is a library, not a Lab App: it is the one shared dependency.
- **The files LabData reads or writes here are a shared contract** (`../labdata_project/specs/SOURCE_FORMATS.md`). Change them only together with LabData, and tell Scott.
- **Before renaming a label, search for it:** `grep -rn "Label" ../PletcherLabHub/src/labhub/wizards ../PletcherLabHub/src/labhub/help/content`. If it is quoted there, tell Scott.
- **Never edit `../PletcherLabHub` or `../labdata_project` from here.** Write what they need under **For the Lab Hub** or **For LabData** in your handoff note or changelog entry.
