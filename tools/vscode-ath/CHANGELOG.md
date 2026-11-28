# Changelog

## 0.3.0 - 2026-10-01

- Rendering: figure sets and movies are jobs, listed under Runs → Rendering and in the
  status bar with their progress, with Stop; a run's dashboard shows what is being drawn
  for it.
- The run form chooses the figures drawn when the run ends (a preset, a set of kinds, or
  none) and their style; reruns keep the old run's set.
- Draw Figure… and Make Movie… end in a text-and-style step: style, title, parameter block
  and its place, labels, axis labels; save as a style, add to a preset. Movies keep fixed
  axes unless asked otherwise.
- Edit Figure Styles and Presets, Set Figure Defaults….
- Run Again Exactly (same binary, same input), Note…, Delete….
- The dashboard shows the build and source of a run, its note, PDFs on their PNG's tile and
  a still for every movie; a PDF opens in the system viewer.
- Typing a parameter name in the run form no longer leaves Start under the Enter key.

## 0.2.0 - 2026-10-01

- 3D volumes: Draw Figure… and Make Movie… offer the cube (auto, surface, threshold,
  mip) with its camera, and a turntable for one snapshot.
- Any folder of Athena++ output can be drawn from the Explorer, not only ath runs.
- The generator's diagnostics: a `diagnostics` figure, history charts that open on the
  timestep, mass, accretion and floor columns, and `dt_visc` without viscosity drawn as
  absent rather than as 1.8e308.
- Relativistic and MHD fields in the pickers (W, vmag, B, pmag, beta).
- The problem picker opens at once and fills in while ath answers; problems are read in
  the background when the extension starts.
- Untagged runs are named by problem and time; the section of single runs is called so.
- Hovers show the block of a key (`<time>/cfl_number`), which Markdown used to swallow.
- The Health card spans the dashboard.
- A Getting Started walkthrough, a manual in this README, and `npm run walk`.

## 0.1.0 - 2026-09-28

- First build: the Runs, Problems and Studies views; run, campaign and verification
  dashboards; the run form; status bar and notifications; Athena++ input files with
  hover, completion, go to definition and `ath lint` diagnostics.
