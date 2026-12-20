# Getting Started with pyflic

> **pyflic is under active development.** Its features, screens and installation steps
> change from time to time, so some details in this guide may be out of date. The latest
> code and documentation are always on pyflic's GitHub page:
> <https://github.com/PletcherLab/pyflic>. To move to the newest version, see
> [Updating pyflic](#updating-pyflic).

This guide takes you from nothing installed to pyflic running on your computer. It
assumes no experience with Python, GitHub, or the command line. Setup takes about
15 minutes, most of it waiting for downloads.

> **In the Pletcher Lab, the Lab Hub usually does this for you.** It builds pyFLIC's
> environment and starts its windows from its own card. Setting up a computer for the Lab
> Hub and every app is in the Lab Hub's user guide, chapter 2, *Setting up a computer*
> (`PletcherLabHub/docs/user-guide/2-running-the-lab-hub.md` in the Software Folder). Use
> this guide to install and run pyFLIC by hand.

It covers **Windows**, **macOS**, and **Linux**. Where the steps differ, each system
gets its own section. Follow the one for your computer and skip the others. On Windows
every command is typed in PowerShell, and is the same as on the other systems unless the
guide says otherwise.

---

## What you are about to do

You will do these things once:

1. **Open a terminal.** A terminal is a window where you type commands instead of
   clicking buttons. You will only need a handful of short commands, and this guide
   gives you each one to copy and paste.
2. **Install uv.** uv is a free tool that installs Python and every package pyflic
   needs, then runs pyflic. You do not need to install Python yourself; uv does it for
   you and keeps it separate from anything else on your computer.
3. **Download pyflic and pyLabKit** from GitHub, the website where their code is stored,
   with **Git**, a tool for downloading and updating code. pyLabKit is the library pyflic
   shares with the lab's other analysis apps, and pyflic does not run without it. The two
   go side by side in one folder, the **Software Folder**. pyLabKit is private: you need a
   GitHub account that the lab has given access to its code.
4. **Install pyflic's packages and run it.**

After that, starting pyflic takes two commands (see [Everyday use](#everyday-use)).

> **Typing commands.** In this guide, text in a grey box like `uv --version` is a
> command. Type it (or copy and paste it) into the terminal exactly as shown, then
> press **Enter**. Capital letters, spaces, and punctuation all matter.

---

## Step 1: Open a terminal

### Windows

1. Press the **Windows key**, type `PowerShell`, and press **Enter**.
2. A window with a blue or black background opens. This is your terminal.

(If you have **Windows Terminal**, it works too. It opens PowerShell by default.)

### macOS

1. Press **Command (⌘) + Space** to open Spotlight.
2. Type `Terminal` and press **Enter**.

### Linux

Press **Ctrl + Alt + T**, or look for **Terminal** in your applications menu.

---

## Step 2: Install uv

### Windows

In PowerShell, paste this command and press Enter:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### macOS and Linux

In Terminal, paste this command and press Enter:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

(On macOS, if you already use Homebrew, `brew install uv` also works.)

### All systems: check that it worked

**Close the terminal and open a new one.** This is required: an already-open terminal
won't find newly installed programs. Then type:

```
uv --version
```

You should see something like `uv 0.9.x`. If you get "not recognized" or "command not
found", see [Troubleshooting](#troubleshooting).

---

## Step 3: Download pyflic and pyLabKit

**You need a GitHub account with access to the lab's code.** pyLabKit, and several of the
lab's other repositories, are private: ask the person who looks after the lab's software
to give your account access.

**Install Git** if you don't have it. To check, type this in the terminal:

```
git --version
```

If you see something like `git version 2.45.1`, Git is already installed; skip ahead to
**Make the Software Folder** below. If you see an error such as "not recognized" or
"command not found", install it:

- **Windows:** go to <https://git-scm.com/downloads/win>, download the installer
  ("64-bit Git for Windows Setup"), and run it. Clicking **Next** on every screen and
  keeping the default choices is fine. It brings Git Credential Manager, which signs you
  in to GitHub in your browser. Then **close PowerShell and open a new one**.
- **macOS:** running `git --version` offers to install the **Command Line Developer
  Tools**. Click **Install** and wait for it to finish (this can take several minutes).
  To sign in to GitHub in your browser, as on Windows, also install Git Credential
  Manager (the `.pkg` for macOS on its
  [releases page](https://github.com/git-ecosystem/git-credential-manager/releases)).
  Without it, Git asks for your GitHub user name and a personal access token in place of
  a password.
- **Linux:** use your distribution's package manager:
  - Ubuntu / Debian: `sudo apt update && sudo apt install git`
  - Fedora: `sudo dnf install git`
  - Arch: `sudo pacman -S git`

  `sudo` asks for your computer password. Nothing appears on screen as you type it; that
  is normal. Type it and press Enter.

Run `git --version` again to confirm it worked.

**Make the Software Folder.** One folder holds pyflic and pyLabKit side by side (and, on a
computer with the Lab Hub, the Lab Hub and every other app). **Put it on the computer's
own disk, never in an online, synced folder** such as OneDrive, iCloud Drive, Dropbox or
Google Drive: each folder holds thousands of small files of installed software, and
syncing them makes building and running pyflic slow, and can lock or half-sync files.
Windows often keeps Documents and the Desktop in OneDrive, and a Mac may keep them in
iCloud Drive, so keep it out of those too. Make it and move the terminal into it:

- **Windows (PowerShell):** `C:\LabSoftware`, a short path that also keeps clear of
  Windows' limit on the length of a path:

  ```powershell
  mkdir C:\LabSoftware
  cd C:\LabSoftware
  ```

- **macOS / Linux:** a folder `LabSoftware` in your home folder, not in Documents or on
  the Desktop:

  ```bash
  mkdir ~/LabSoftware
  cd ~/LabSoftware
  ```

`cd` means "change directory" (a directory is a folder). `~` is short for your home
folder.

**Clone pyLabKit and pyflic.** These two commands are the same on every system. They
fetch the `alpha_trial` branch, the code the lab is testing:

```
git clone -b alpha_trial https://github.com/spletcher1/pyLabKit.git
git clone -b alpha_trial https://github.com/PletcherLab/pyflic.git
```

Git makes a `pyLabKit` folder and a `pyflic` folder in the Software Folder. Downloading
with Git is called **cloning**. The first clone asks you to sign in to GitHub. **Keep the
folders' names as Git makes them:** pyflic finds pyLabKit beside it by the name
`pyLabKit`, capitals and all.

---

## Step 4: Install pyflic's packages

First, move the terminal into the `pyflic` folder:

**Windows (PowerShell):**

```powershell
cd C:\LabSoftware\pyflic
```

**macOS / Linux:**

```bash
cd ~/LabSoftware/pyflic
```

Then run:

```
uv sync
```

uv now downloads the right version of Python (3.13) and all the packages pyflic
depends on, and installs pyLabKit from the folder beside it. **The first run takes a few
minutes** and prints a long list of package names. When the list stops and the prompt
returns, it is done.

You only need to do this once. After updating pyflic, `uv run` in the next step
installs anything new automatically.

---

## Step 5: Run pyflic

From inside the `pyflic` folder:

```
uv run pyflic
```

The **pyflic analysis hub** opens in its own window. The first launch can take several
seconds.

That's it: pyflic is installed and running. 🎉

To check from the terminal, run `uv run pyflic version`, which prints the installed
version number, worked out from the code Git fetched.

### Other pyflic commands

Every pyflic command is typed as `uv run` followed by the command. For example:

| What you want | Command |
|---|---|
| Open the analysis hub | `uv run pyflic` |
| Open the hub on a recording, a Project or a folder of Projects | `uv run pyflic hub "path/to/my_project"` |
| Open the config editor on a recording | `uv run pyflic config "path/to/my_experiment"` |
| Open the Experiment Type Editor | `uv run pyflic-types` |
| Check a config for mistakes | `uv run pyflic lint "path/to/my_experiment"` |
| Check a recording's quality in the QC viewer | `uv run pyflic qc "path/to/my_experiment"` |
| Make a PDF report | `uv run pyflic report "path/to/my_project"` |
| Open the Plot Editor for a project's figures | `uv run pyflic plots "path/to/my_project"` |
| Run a project script in every project under a folder | `uv run pyflic batch "path/to/my_study"` |
| Delete pyflic's cached results for a folder | `uv run pyflic clear-cache "path/to/my_experiment"` |
| Show the installed version | `uv run pyflic version` |
| Open the built-in help | `uv run pyflic help` |
| List all commands | `uv run pyflic --help` |

Put folder paths in double quotes, especially if they contain spaces.

> **Finding a folder's path.** You can drag a folder from File Explorer (Windows) or
> Finder (macOS) into the terminal window, and its full path is typed in for you.

See the [README](../README.md) for what each command does.

---

## Next steps: your first analysis

pyflic is installed. From here on the work happens in pyflic's own windows, and the
built-in help walks you through it: press **F1** in the hub, or run `uv run pyflic help`.
Its **Guides** list starts with *Your first experiment*, which goes from an empty folder
to your first plot.

In outline:

1. **Make a folder for the recording**, outside the pyflic folder, with a `data`
   folder inside it. Copy everything the MCU exported for the recording into `data`: the
   DFM files and, when the MCU wrote them, `Program.txt`, `Messages.csv` and
   `Baselines.csv`. pyflic reads recordings from every version of PyMCU and the DFM
   firmware. `Program.txt` matters most for an optogenetic recording: pyflic uses it to
   check that the light followed the flies, and that the recording fits its Experiment
   Type. Without it, pyflic warns and leaves the light results blank.

   ```
   my_experiment/
     data/
       DFM1_0.csv
       DFM2_0.csv
       Program.txt
       Messages.csv
       Baselines.csv
   ```

   Or keep the folder the MCU wrote as it is, with its files loose at the top. When
   pyFLIC's Experiment Editor (`uv run pyflic experiment "path/to/folder"`) or its
   Analysis Hub opens such a folder, it offers to move the files into `data` for you:
   **Move them into data** does it in that folder, and **Into a new folder…** makes a
   folder with a name you give beside it and moves the recording there. **Not now**
   leaves everything as it is. Nothing moves until you choose, and `flic_config.yaml`
   stays at the folder's top.

2. **Describe the experiment** in the config editor. Give it the recording's folder:

   ```
   uv run pyflic config "path/to/my_experiment"
   ```

   For a folder with no config yet, it finds the DFM files in `data/` and opens a tab for
   each DFM, ready for you to assign its chambers. On the **Experiment** tab you choose the **Experiment Type** from
   its menu; see [Which Experiment Type?](#which-experiment-type) below. **File → Save**
   writes your answers as `flic_config.yaml` in the recording's folder.

   Always name the folder. Started without one, the config editor opens the
   `flic_config.yaml` of the folder the terminal is in, if it has one. Anywhere else it
   opens empty, and **File → Save** asks where to save.

   The Experiment Editor (`uv run pyflic experiment "path/to/my_experiment"`) writes the
   same file with fewer settings, and its **About** tab says what the recording is: its
   title and purpose, and the flies, including **Sex** (female, male, hermaphrodite or mixed) and
   **Genotype**. Genotype is one from the lab's list, or *mixed* when the design has a
   Genotype factor; opened from the Lab Hub the box offers the lab's list, and otherwise
   you type the name.
3. **Open the hub on the folder:**

   ```
   uv run pyflic hub "path/to/my_experiment"
   ```

   The hub loads the recording, and the **Experiment** tile opens a second row of tiles:
   **QC · Analyze · Plots · Scripts · AI**.
4. **Check the data before you believe any result.** Click **QC**, then **Run QC**. It
   writes the integrity report, the signal plots and the other checks into the `qc/`
   folder. Then click **Open QC Viewer**, on the panel's **View** card, to look at them.
5. **Analyse.** Click **Analyze**, then **Run analysis**. It always writes the feeding
   summary and `summary.txt` into the `analysis/` folder, then each ticked analysis, and
   the experiment report (`experiment_report.pdf`) last.
6. **Draw the figures.** Click **Plots**, then **Generate plots**. Each ticked figure is
   saved into `analysis/` and opens in a tab of its own.

The QC, Analyze and Plots panels list what their button writes as checkboxes, in groups,
and every box starts ticked. Untick what you do not need: the choice is saved at once, in
the recording's `flic_config.yaml`, and the next run leaves out the same. A box that is
missing does not apply to this recording (a two-well check on a single-well layout, say),
and a greyed box is one the data cannot answer. One line under the groups names what is
not offered; hover over it, or over a greyed box, for the reason.

Several recordings that answer one question belong together in a **Project**, a folder
whose `project.yaml` holds the design they share. The hub's **Project** panel sets one up
(**Create project…**, or **Initialize existing directory…** for a folder of recordings you
already have), and you load a member by double-clicking its row. In a Project the boxes are
saved in `project.yaml` and apply to every member. The Project panel's **Analyze all** runs
every member's QC, analysis and report in one go, whatever the boxes say, and **Combine**
pools the members into the Combined Analysis.

Give a Project a name that would do as a file name: pyflic names the Project's results
after it (`<name>_Summary.csv`, `<name>_report.pdf`). A new name Windows cannot make is
refused on every computer: one holding any of `< > : " / \ | ? *`, ending in a dot or a
space, or a name Windows keeps for a device, such as `CON` or `NUL`.

When a Project pools more than one member, **Treat each experiment as a factor**, under
**Combined analysis** on the **Project** card of **Project design…**, is ticked unless you
untick it. Each member is one experiment: the Project's tests then include which
experiment a chamber came from, each measure is tested for a difference between the
experiments, and where they differ the pooled figures are corrected for it and say so
under the figure. The tables as measured are kept, with `_corrected.csv` tables beside
them. Changing the box asks no member to run again: press **Combine** again. The help's
*Projects and members* explains it.

### Which Experiment Type?

The Experiment Type is the assay. It fixes the chamber layout where the assay needs one,
names the wells that must be labelled, decides which analyses and figures the hub offers,
and states the light the recording should have: a recording whose `Program.txt` runs
other light fails to load, with the Paradigm named. Whatever the type, pyflic judges the
light against each Paradigm's own rule and reports its own measures.

pyflic ships four types. The config editor's menu names them as below, with the name
`flic_config.yaml` stores in brackets:

| Your experiment | Experiment Type |
|---|---|
| No light, or any light program you do not want to declare | **Custom Experiment** (`Custom`), with its chamber layout: single-well or two-well |
| A two-well hedonic design, where bout duration matters, without light | **Hedonic Feeding** (`Hedonic`) |
| A ratio program (ProgressiveRatio or FixedRatio Paradigms), with or without yoked controls, and no other light but open-loop intervals | **Progressive Ratio** (`ProgressiveRatio`) |
| One fly in each chamber of a single-well DFM, twelve to a DFM, each chamber offering one food, and no light | **Simple 12-well** (`Simple12Well`) |
| Anything your lab runs again and again: a hedonic design under closed-loop light, ClosedLoop Training before a ratio, a genotype panel against its control | a **type of your own**, built once in the Experiment Type Editor |

A paired and yoked design under Custom, or under a type with the *Paired and yoked*
module, gets its paired − yoked comparison.

**The Experiment Type Editor** builds a type of your own. Open it with
`uv run pyflic-types`, with **Experiment type editor** on the hub's **Tools** panel, or
with **New type…** beside the Experiment Type menu. The four shipped types open
read-only; **New from…** copies one under a name of your own, as a starting point. A type
states its chamber layout, the light it expects, the wells and design factors it needs,
its **Analysis Modules** (Progressive Ratio, Hedonic, Paired and yoked, Light and dark),
and, if you want them, the **control comparisons** its reports lead with: two Roles
compared, or every level of a factor against a control level. **Save to library** keeps it
in your lab's type library (by default `~/.config/pyflic/experiment_types`; point it at a
shared drive to share it), and the menu then lists it marked *(lab)*. Saving a config that
names it writes a copy beside the config as `experiment_type.yaml`, so a colleague's
machine analyses the recording the same way. The built-in help's *Experiment types and
chamber layouts* and *Experiment Type Editor* topics cover the rest.

Two more guides sit beside this one:

| Guide | Read it when |
|---|---|
| [Checking your data](qc-user-guide.md) | you want to know what every quality-control check, table and figure means, for ordinary and optogenetic experiments alike |
| [Analysing a Progressive Ratio assay](progressive-ratio-user-guide.md) | you run Progressive Ratio experiments |

---

## Everyday use

Once setup is done, each time you want to use pyflic:

1. Open a terminal ([Step 1](#step-1-open-a-terminal)).
2. Go to the pyflic folder:
   - Windows: `cd C:\LabSoftware\pyflic`
   - macOS / Linux: `cd ~/LabSoftware/pyflic`
3. Start pyflic: `uv run pyflic`, or open the hub straight on your work with
   `uv run pyflic hub "path/to/my_project"`.
4. In the hub, open your Project from the **Project** panel (**Open Project**) and
   double-click a member to load it; then use its **QC**, **Analyze** and **Plots** tiles,
   as in [Next steps](#next-steps-your-first-analysis).

Keep your own experiment data **outside** the Software Folder, for example in
`Documents/FLIC data`. Then updating pyflic can never touch your data.

**On Windows, close a results file before you run again.** A CSV or PDF open in Excel
or another program cannot be written over, so a run that reaches it stops and names the
file: *… could not be written: it may be open in another program, such as Excel. Close it
and run again.* The tables open in Excel as written, `µ` and `é` included.

### Updating pyflic

On a computer with the Lab Hub, its **Get the latest** updates pyflic, pyLabKit and
every other app at once. By hand, run `git pull` in both folders, pyLabKit first:

**Windows (PowerShell):**

```powershell
cd C:\LabSoftware\pyLabKit
git pull
cd C:\LabSoftware\pyflic
git pull
```

**macOS / Linux:**

```bash
cd ~/LabSoftware/pyLabKit
git pull
cd ~/LabSoftware/pyflic
git pull
```

then `uv run pyflic` as usual. If `git pull` complains that your local changes would
be overwritten, you have edited files inside the pyflic folder; ask for help before
going further.

---

## Troubleshooting

**"uv" or "git" is not recognized / command not found**
Close every terminal window and open a new one. Terminals only find programs that were
installed before they opened. If it still fails on macOS or Linux, run
`source ~/.local/bin/env` (or log out and back in). On Windows, restart the computer.

**Windows: "running scripts is disabled on this system"**
This affects the uv install command. Make sure you pasted the full command from
[Step 2](#step-2-install-uv), including `-ExecutionPolicy ByPass`.

**"Cannot find path … LabSoftware\pyflic" or "No such file or directory"**
The folder isn't where the command expects. Check that the Software Folder holds folders
named exactly `pyflic` and `pyLabKit`, side by side
([Step 3](#step-3-download-pyflic-and-pylabkit)).

**"No `pyproject.toml` found" or "Failed to spawn: pyflic"**
The terminal isn't inside the right folder. `cd` into it
([Everyday use](#everyday-use), step 2) and try again. On Windows, `dir` lists the files
in the current folder; on macOS/Linux, `ls` does. You should see `pyproject.toml` and
`README.md` among them.

**`uv sync` stops with an error naming `pylabkit` or `pyLabKit`**
pyflic installs pyLabKit from the folder beside it, `../pyLabKit`. Clone pyLabKit into the
Software Folder ([Step 3](#step-3-download-pyflic-and-pylabkit)), keep its folder's name
exactly `pyLabKit`, and run `uv sync` again.

**Cloning pyLabKit says "Repository not found"**
GitHub says this when your account may not see a private repository, or when Git signed
in to another account. Ask the person who looks after the lab's software to give your
GitHub account access, then clone again.

**"fatal: destination path 'pyflic' already exists"**
You have already cloned pyflic. Carry on with [Step 4](#step-4-install-pyflics-packages).

**Linux: the window doesn't open and the terminal mentions the "xcb" platform plugin**
pyflic's windows use Qt, which needs a system library that some Linux installs lack.
On Ubuntu / Debian: `sudo apt install libxcb-cursor0`. On Fedora:
`sudo dnf install xcb-util-cursor`. Then run `uv run pyflic` again.

**macOS: a security warning appears**
If macOS asks whether Terminal may access your Documents or Desktop folder, click
**Allow**.

**The config editor opened settings you did not enter**
It was started without a folder, so it opened the `flic_config.yaml` of the folder the
terminal was in. Close it without saving, and start it on your recording:
`uv run pyflic config "path/to/my_experiment"`.

**The Experiment tile is greyed, and there is no QC, Analyze or Plots tile**
No recording is loaded. Open it with `uv run pyflic hub "path/to/my_experiment"`, or, in a
Project, double-click the member's row on the **Project** panel. Once the load finishes,
the Experiment tile opens its row of tiles.

**A checkbox you expected is missing or greyed**
A missing box does not apply to this recording: a two-well check on a single-well layout,
a light check on a recording without light, or an analysis the Experiment Type does not
include. One line under the groups names what is not offered. A greyed box applies but the
data cannot answer it, such as the Program timeline without a `Program.txt`. Hover over
the line or the box for the reason.

**A run left something out, or a file in `analysis/` or `qc/` is out of date**
Its box was unticked, perhaps by someone else in the same Project. The log lists every item
a run left out. Tick the box and run again. A run never removes a file, so the copy from
an earlier run stays until a run writes it again.

**Windows: a run stops with "could not be written: it may be open in another program"**
The file it names is open in Excel or another program, and Windows lets nothing write
over a file that is open. Close it, and run again: the run writes everything again. A
message that says *Permission denied* and a file's name means the same.

**Windows: a file that is plainly there cannot be found, deep in a folder**
Windows refuses a path longer than 260 characters unless long paths are turned on. Keep
your Projects in a short folder near the top of the drive, or ask the person who looks
after the lab's software to turn on long paths.

**A member says its recording's config "does not exist", on another computer**
A member that reads a recording kept elsewhere names it in its `flic_member.yaml`.
`pyflic project create`, as Claude uses it in a Chat, names it relative to the member's
folder, so the Project opens on any computer that reaches the Project and its recordings
in the same shared folder. A Project made before 12 December 2026, or one whose
recordings are on another drive than the Project, names them by their full path on the
computer that made it, such as `Z:\runs\…` or `/Volumes/lab/runs/…`. Open it on a
computer that reaches the recordings at the same path (on Windows, the same drive
letter), or ask the person who looks after the lab's software.

**Loading fails with "does not satisfy experiment_type"**
The recording does not fit the Experiment Type its config names. When the message says
*the Opto Program runs ClosedLoop* (or another Paradigm type), the `Program.txt` runs light
that type does not expect: choose another type, or build one that expects that light in
the Experiment Type Editor ([Which Experiment Type?](#which-experiment-type)).

**Stuck? Ask Claude.**
Press **Chat with Claude…** at the top of the Lab Hub and tell Claude what you were doing
and the message you saw, word for word. Claude reads the lab's help and guides, explains
what the message means and what to do next, and does the work with you, asking for your
folder when the work needs one. It asks before it saves anything, and it never changes
anything already filed or writes in the Lab Data Store. A Chat needs Claude Code on the
computer, signed in to your own Claude account (see the Lab Hub's help, *Chat with
Claude*). If it does not help, ask the person who looks after the lab's software.

**Something else**
Copy the full error text from the terminal and include it when you ask for help, or
open an issue at <https://github.com/PletcherLab/pyflic/issues>.

---

## Glossary

| Term | Meaning |
|---|---|
| **Terminal** | A window where you type commands. On Windows it is PowerShell; on macOS and Linux it is Terminal. |
| **Command** | A line of text you type into the terminal and run with Enter. |
| **Folder / directory** | The same thing. Terminals usually say "directory". |
| **`cd`** | "Change directory": moves the terminal into a folder. |
| **GitHub** | The website where pyflic's code is stored. |
| **Repository (repo)** | A project's folder of code, as stored on GitHub. |
| **Git** | A tool that downloads code and keeps it up to date. |
| **Clone** | Download a repository with Git so it can be updated later. |
| **Software Folder** | The one folder that holds pyflic and pyLabKit side by side, and on a computer with the Lab Hub every other app too. On the computer's own disk, never in OneDrive, iCloud Drive, Dropbox or Google Drive. |
| **pyLabKit** | The library pyflic shares with the lab's other analysis apps: its windows' look, its help and its reports. pyflic runs only with pyLabKit beside it. |
| **Python** | The programming language pyflic is written in. uv installs it for you. |
| **uv** | A tool that installs Python and pyflic's packages, and runs pyflic. |
| **Package** | A piece of code that pyflic depends on (for example, for plotting). |
| **Analysis Hub (hub)** | pyflic's main window, which `uv run pyflic` opens. |
| **Experiment Directory** | One recording's folder: its `flic_config.yaml`, its `data/` folder of DFM files, and the `qc/` and `analysis/` folders pyflic writes. |
| **Project** | A folder with a `project.yaml` whose Experiment Directories, its **members**, are different experiments addressing one question. The Project's design is shared by every member, and the Project pools their results. |
| **Experiment Type** | The assay a recording is analysed as. pyflic ships Custom, Hedonic, ProgressiveRatio and Simple12Well; a lab builds its own in the Experiment Type Editor. |
