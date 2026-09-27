# Athena++ Workbench

VS Code for an Athena++ tree driven by `ath`: runs, campaigns and verification in a side
bar, a live dashboard per run, and input files that know what the code does with each key.

Everything goes through `ath`: the extension reads the files it writes under `results/`
(`run.json`, `status.json`, `progress.json`, `health.json`, `sweep.json`, `verify.json`) and
calls `ath --json <command>` for every action. It has no state of its own.

## Install

```bash
tools/vscode-ath/install
```

Builds, tests, packages and installs into the WSL VS Code server (or the local VS Code);
then **Developer: Reload Window**. `ath doctor` says whether the installed version is the
current one. Needs Node 22 (`nvm install 22`).

## What it gives

| where | what |
|---|---|
| activity bar, **Runs** | active runs first, then runs, campaigns, verification; status and verdict as icons; figures, health checks, README, log and input under each run |
| activity bar, **Problems** | parameters by kind with defaults and docs (click one to start a run with it changed), variants with their drift from the base generator, the problem's files |
| activity bar, **Studies** | `materials/studies`, newest first |
| dashboard (click a run) | progress with ETA, dt drop and the limiting constraint; history charts of any `.hst` column with a shared crosshair; health; changed and derived parameters; figure gallery; log tail. Live while it runs |
| campaign / verification dashboard | outcome counts, per-run table with the varied parameters, results grouped by check, summary thumbnails |
| status bar | `N running · M queued`, amber when a run's dt has fallen over 10x; click for the list |
| notifications | when a run, campaign or verification ends, with its verdict (`ath.notifications`: all, problems, off) |
| athinput files | highlighting, outline, folding; hover shows type, default, the ath parameter and every place the key is read, with links; completion of blocks, keys and legal values; F12 jumps to the C++ read; `ath lint` findings as diagnostics on open and save (templates are checked as rendered with the defaults) |

## Commands (palette: `Athena:`)

Run Problem… (a form with every parameter, `key=value` typing, dry run with checks and
estimate), Open Dashboard, Check Health, Redraw Standard Figures, Draw Figure… (map,
deviation, profile, spacetime, history, modes, forces, summary), Make Movie…, Stop,
Resume, Run Again with Changes…, Compare With…, Follow Log in Terminal, Attach to Study…,
Verify (Quick) / (Full, Detached), Theory Predictions, Theory Audit, Preview Input File…,
Launch Campaign (on a `plan.toml`), New Study…, New Problem…, Variant Status, Doctor,
Lint Input File.

## Settings

| setting | default | |
|---|---|---|
| `ath.command` | `""` | `./ath` at the workspace root, else `ath` on PATH |
| `ath.notifications` | `all` | `problems` keeps only failed, collapsed, stopped, warn and FAIL |
| `ath.lint.enabled` | `true` | lint input files on open and save |
| `ath.dashboard.openAfterRun` | `true` | open a run's dashboard when it starts |
| `ath.runs.recent` | `40` | runs listed before the rest fold into "Older" |

## Develop

`npm run watch` and F5 from this folder (an Extension Development Host); `npm test` runs
the tests of the parts without VS Code (`model`, `hst`). The dashboard is plain HTML, CSS
and JS in `media/`, themed only through VS Code's CSS variables.
