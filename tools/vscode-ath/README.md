# Athena++ Workbench

Runs, campaigns, verification, figures and input files of an [Athena++](https://github.com/PrincetonUniversity/athena)
tree, inside VS Code. Start a run from a form, watch it live, read its health, draw it in
2D or as a 3D volume, and write input files that know what the code does with every key.

![A run's dashboard](media/screenshots/dashboard.png)

The workbench is the editor side of `ath`, the command-line tool at the root of the tree:
it reads the folders `ath` writes under `results/` and calls `ath --json <command>` for
every action. It keeps no state of its own, so the terminal and the editor always agree.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Share it with someone](#share-it-with-someone)
- [Get started](#get-started)
- [What it does](#what-it-does)
- [Commands](#commands)
- [Settings](#settings)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Develop](#develop)

## Requirements

| what | why |
|---|---|
| An Athena++ tree with `ath` at its root (`./ath doctor` passes) | every action is an `ath` command |
| Python 3.10+ with numpy, scipy, matplotlib; h5py for `.athdf`; ffmpeg for movies | what `ath` itself needs |
| Linux, macOS, or Windows through WSL | the extension runs where the files are (`extensionKind: workspace`) |
| VS Code 1.90 or newer | |

## Install

**From a `.vsix` file** (what a colleague sends you):

1. Open the Athena++ tree in VS Code. On Windows, open it *in WSL*
   (`code .` from a WSL terminal, or *WSL: Connect to WSL*).
2. Extensions view → `···` → **Install from VSIX…** → pick `athena-workbench-<version>.vsix`.
   From a terminal in that window: `code --install-extension athena-workbench-<version>.vsix`.
3. **Developer: Reload Window**. The torus icon appears in the activity bar.

**From source**, in the tree:

```bash
tools/vscode-ath/install
```

It builds, runs the tests, packages `athena-workbench.vsix` and installs it into the VS
Code that serves this machine (the WSL server when there is one). It needs Node 22
(`nvm install 22`). `ath doctor` reports whether the installed version is the current one.

## Share it with someone

The `.vsix` is a single file of under two megabytes (mostly screenshots) with no runtime dependencies: send
it, and the other person installs it as above. What they also need is the tree itself:

```bash
git clone <your fork of athena-collab> && cd athena-collab
./ath setup     # once: ath on PATH, git hooks, the host disk
./ath doctor    # every line ok
```

Publishing to the Visual Studio Marketplace (`vsce publish`, a publisher account) or to
Open VSX is possible but not needed for a group; the file is enough.

## Get started

*Help → Welcome → Walkthroughs → Get started with Athena++ Workbench* goes through the
main steps with buttons that do them. Or, in short:

1. Click the torus icon. **Runs** lists what is running, every run, campaigns and
   verification; **Problems** lists the problems and their parameters.
2. **▶** in the Runs view title (or *Athena: Run Problem…*): pick a problem, change
   parameters in the form, **Start**. The run's dashboard opens and follows it.
3. When it ends, a notification gives the verdict. Open the dashboard, or right-click
   the run for figures, a movie, a comparison, or to run it again with changes.

## What it does

### The Runs panel

![Runs, campaigns and verification](media/screenshots/runs.png)

![Rendering: a movie being drawn, with Stop](media/screenshots/rendering.png)

- **Rendering** first while figures or a movie are being drawn (and for ten minutes after):
  each job with its progress (`41/101 frames`), **Stop** inline, and its files once done.
  Figure sets drawn when a run ends appear here too.
- **Active** (only while something runs), then **Single runs**, **Campaigns** and
  **Verification**, newest first. The icon is the state and the verdict: running,
  queued, ok, warn, FAIL, collapsed, stopped. A run's note shows after its name.
- Under each run: its figures, its health checks, `README.md`, `log.txt` and the input.
- Right-click: dashboard, log in a terminal, folder, check, compare, draw, movie, stop,
  resume, run again with changes, run again exactly, note, attach to a study, copy the id,
  delete.
- **Problems**: each problem's parameters by kind (physical, numerical, run, build) with
  defaults, units and documentation; click a parameter to start a run with it changed.
  Variants show how far the base generator has moved since they forked.
- **Studies**: `materials/studies`, newest first.

### Dashboards

A run's dashboard (above) updates while the run goes:

- progress, ETA, the timestep, how far it has fallen, and which limit holds it (Courant
  or viscous);
- history charts of any `.hst` column with a crosshair shared across charts (click the
  chips to choose; mass columns are drawn relative to t = 0, the timestep in log);
- the health checks `ath check` wrote: floors at every history row, the margin above
  them, the mass budget through the boundaries, drift, the timestep;
- changed and derived parameters; **build and source**: the binary, the commit (and whether
  the tree had uncommitted changes), the generator's and the problem plugin's hashes, the
  figure preset, and a link to `source/`, the copy of what the run was built from;
- the figure gallery, with what is being drawn for the run and a *stop* link; a PDF drawn
  for a paper sits on its PNG's tile, a movie shows its last frame;
- the run's note, and the end of the log.

Campaigns show the spread of outcomes and a table of runs with the parameters that vary;
verification sessions show every check, grouped, with its number.

![A campaign](media/screenshots/campaign.png)

### Running

![The run form](media/screenshots/run-form.png)

The form lists every parameter of the problem with its current value; pick one to change
it, or type `alpha=0.01 orbits=50` and Enter. Raw input keys pass through
(`time/cfl_number=0.3`). **Checks and estimate** runs `ath`'s checks and cost estimate
without starting anything; a FAIL offers *Run anyway*. **Figures** chooses what is drawn
when the run ends: your default preset, another preset, a set of kinds for this run, or
nothing; **Style** how it reads. Typing a name filters the list; Enter then opens what
matches, never Start.

*Run Again Exactly* repeats a run with its own binary and input file, byte for byte;
*Run Again with Changes…* opens the form on its parameters and keeps its figure set.

### Figures, movies and volumes

**Draw Figure…** and **Make Movie…** (on a run, or on *any folder of Athena++ output* in
the Explorer) ask what to draw: a map, a 3D volume, a deviation from the azimuthal mean,
a profile, space-time, history, the generator's diagnostics, azimuthal modes, the force
balance, a summary. Every coordinate system of Athena++ is drawn in real space, Kerr-Schild
with its spin; `.tab`, `.vtk` and `.athdf` are read.

![A 2D GR torus revolved into a volume](media/screenshots/cube.png)

A volume is rendered by marching rays through the data, as in athena-desktop: *auto*
(the bulk see-through), *surface* (a lit level surface), *threshold*, *mip*. A movie of a
volume runs through time, or with one snapshot turns the camera round it.

![The text-and-style step](media/screenshots/vis-form.png)

Before it draws, a last step sets how the figure reads: the **style**, the **title** (a
template: `{run}`, `{time}`, `{field}`, any parameter such as `{alpha}`, mathtext in `$…$`),
the **parameter block** (which parameters, and where: beside, below, in the title, in a
corner, nowhere), **labels** (`rho=$\Sigma$` renames the symbol and keeps the unit; any other
text replaces the whole label), the axis labels, more `ath vis` options. *Save as a style…*
keeps these settings under a name; *Add to a preset…* adds the figure to a preset, so every
run of that preset draws it.

In a movie the colour limits, the y axes and the title stand still: they are fixed over the
whole run before the first frame is drawn, and the time sits in a slot as wide as its widest
value. *Axes: free* lets each frame scale itself. A movie renders in the background; its
progress and **Stop** are under Runs → Rendering.

### Styles and presets

Labels are written as an article would: symbols in mathtext, with the run's coordinates
(v_φ in cylindrical, v_θ in spherical), and units from the problem
(`ρ / ρ₀`, `t / P_orb`). Three styles are built in: **screen** (the default), **paper**
(serif type with matching mathematics, ticks inside, panels (a), (b), PDF with a PNG beside
it) and **talk** (large type). A preset is a list of figures, each a kind or a table of
options, movies included.

Both live in `~/.config/ath/vis.toml`; **Edit Figure Styles and Presets** opens it (with an
example the first time), **Set Figure Defaults…** chooses the default style and the
default preset — the one every run draws when it ends.

### Input files that know the code

![Hover](media/screenshots/hover.png)

Files named `athinput*` open as **Athena++ input**: highlighting, outline, folding, and:

- **hover** a key: its type, whether it is required, its default in the C++, the `ath`
  parameter it comes from, and every line that reads it, as links;
- **completion** of blocks, of the keys this code actually reads, and of legal values;
- **F12** goes to the C++ that reads the key;
- **diagnostics** from `ath lint` on open and save: a key the generator ignores, a
  duplicate, a wrong type. A problem's template is checked as `ath` renders it.

![A key the generator never reads](media/screenshots/lint.png)

### Status bar and notifications

The status bar shows `N running · M queued` and `K rendering`; it turns amber when a run's
timestep has fallen more than tenfold. When a run, a campaign or a verification ends, a notification
gives its verdict with buttons to its dashboard or figures.

## Commands

All under **Athena:** in the Command Palette.

| command | does |
|---|---|
| Run Problem… | the form; start, or dry-run with checks and estimate |
| Open Dashboard | a run, campaign or verification |
| Check Health | `ath check`: verdict and README |
| Redraw Figures / Draw Figure… / Make Movie… | `ath vis` |
| Stop Rendering | `ath jobs stop`: a figure set or movie being drawn |
| Edit Figure Styles and Presets / Set Figure Defaults… | `~/.config/ath/vis.toml`, `ath presets` |
| Stop / Resume / Run Again with Changes… / Run Again Exactly | the life of a run |
| Note… / Delete… | `ath note`, `ath rm` (asks first) |
| Compare With… | input differences and history overlay |
| Follow Log in Terminal / Reveal Folder / Copy Id | |
| Attach to Study… / New Study… | `materials/studies` |
| Verify (Quick) / Verify (Full, Detached) | `ath verify` |
| Theory Predictions / Theory Audit | `ath theory` |
| Preview Input File… | the input `ath` would write, as an editable document |
| Launch Campaign | on a `plan.toml`: estimate, then start |
| New Problem… / Variant Status | scaffolding and variants |
| Lint Input File / Doctor | |

## Settings

| setting | default | |
|---|---|---|
| `ath.command` | `""` | the `ath` to call; empty: `./ath` at the workspace root, else `ath` on PATH |
| `ath.notifications` | `all` | `problems`: only failed, collapsed, stopped, warn and FAIL; `off` |
| `ath.lint.enabled` | `true` | lint input files on open and save |
| `ath.dashboard.openAfterRun` | `true` | open a run's dashboard when it starts |
| `ath.runs.recent` | `40` | runs listed before the rest fold into *Older* |

## How it works

- The views read the files `ath` writes into every run folder: `run.json` (what was run),
  `status.json` (state, process ids), `progress.json` (time, cycle, dt, ETA),
  `health.json` (verdict and checks); `sweep.json` and `verify.json` for campaigns and
  verification; `.ath/jobs/*.json` for what is being drawn. A file watcher updates them at once, a poll every 2 s while something
  runs (every 15 s otherwise) covers what the watcher cannot see.
- Every action is an `ath --json` call; *Output → ath* shows each one with what it said.
- Dashboards are web views themed by VS Code's own colours, so they follow the theme.
- Input-file intelligence comes from `ath keys` (every key the tree reads, from the C++)
  and `ath lint`.

## Troubleshooting

| symptom | |
|---|---|
| *This workspace has no ath tool at its root* | open the folder that contains `ath`, or set `ath.command` |
| an action does nothing or fails | *Output → ath* has the command and its error |
| a run stays *running* after it died | it shows as *lost*; `ath resume` or Resume continues it from its last dump |
| figures or movies are slow | they render at low priority on two workers (`jobs` in `~/.config/ath/config.toml`) |
| hovers show only core keys | the file's generator is unknown: add `configure = --prob=<name>` under `<comment>` |

## Develop

```bash
cd tools/vscode-ath
npm ci
npm run watch      # and F5 in VS Code: an Extension Development Host
npm test           # the parts that run without VS Code
npm run walk       # a real VS Code window walked through the main steps, screenshots in walk/
```

The dashboard is plain HTML, CSS and JS in `media/`, themed only through VS Code's CSS
variables. `scripts/walk.js` downloads a VS Code once into `.vscode-test/` and drives it
with Playwright; nothing it does is saved into the tree.
