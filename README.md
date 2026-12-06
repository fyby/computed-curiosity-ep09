# Computed Curiosity EP09: How Big a Wave Does a Falling Mountain Make?

The 1958 Lituya Bay rockslide and megatsunami (run-up 524 m), rebuilt as a computed fluid.

- **Side view:** a 2D MLS-MPM simulation (water + granular rock on one grid) of the Gilbert Inlet cross-section used in the
  1:675 lab model of Fritz, Hager & Minor (2001): 45° slopes, 122 m deep, 1,342 m shore to shore. The slide is Miller's (1960)
  30.6 million m³ of rock at 2.7 t/m³ over its 823 m width (37,200 m³ per metre), a lens 606 m long and 92 m thick, launched at
  the shoreline at 110 m/s. Engine: Objective-C + Metal (`engine/host.m`, `engine/mpm.metal`), Apple M4 GPU; grid sums in
  fixed-point integers, so runs are bit-reproducible on one machine.
- **Plan view:** a 2D shallow-water model (`swe.py`, NumPy) on a simplified outline of the bay (`bay.py`), driven by the side
  view's slide as a moving bed (`plan.py`).

## What we found (in our model)
- Wave at the lab's gauge position (885 m from the slide shore): 152 m at our gauge, mean of 3 runs (148-156); the lab's
  capacitance wave gauge measured 152 m. Our gauge reads the water column standing on the floor (top of the contiguous
  water + rock column). When an empty pocket opens under the water (~11.8 s; the model has no air) the free surface keeps rising:
  it peaks at about 170 m (170-176 m in the 3 runs, ~13 s). Re-measurement: `analysis/gauge885_remeasure.py`,
  `analysis/gauge885_batch.sh`, results `analysis/gauge885_remeasure.json` (CREST885 values in RESULTS.json).
  The free-surface track drawn in the film's gauge shot: `results/surf885_base_s1.json`; the rock still under the gauge at the
  peak (about 86 m at 11.8 s): `analysis/rock_under_gauge.py`, `results/rock_under_gauge_base_s1.txt`.
- This holds for the dense-rock slide; the lab's own looser slide, run in our model, gives a much taller wave
  (gauge 224-246 m, free surface 270-378 m, 3 runs).
- Run-up on the far slope: 444 m on the 2 m grid (410-487), but NOT grid-converged: 322 / 444 / 793 m on 4 / 2 / 1 m grids.
  The trimline is 524 m and the lab measured 526 m. Treat our run-up as a range, not a number.
- All numbers: `results/RESULTS.json` (each value names its source), `results/RESULTS.md`, `results/stages/*.json`.

## Run
```
make all          # build, base runs, validation, plan view, lab slide, sensitivity, dials, results (~1.5-2 h on an M4 Mac mini)
python3 run.py film base_s1 300 330     # regenerate output frames 300-330 of a run for rendering (deterministic)
```
Needs macOS with Metal, clang, Python 3 with numpy and scipy. `runs/` (~2-3 GB) is not in git. When the code is not inside
a git checkout, set `GIT_COMMIT` so `run_meta.json` records it.

## Validation
Ritter dam break (MPM, 0.5 m grid): depth at the gate within 4 %, front 19-30 % slow; long-wave crest speed within 2 % of
sqrt(gh) and 4.4 % of exact linear theory; restart from a checkpoint is bit-identical; shallow-water solver: lake at rest to
machine precision, Ritter L1 error 0.1 %, wave speed within 0.3 %, mass exact.

## Known limits
2D slice (no flow around or past the slide); no air (cavities are empty); water with a sound speed of 300 m/s instead of 1,480
(stiffer water climbs less); slide friction and run-up definition (water layer ≥ 2 m) are our choices; the run-up does not
converge with the grid; the bay outline is a schematic.

## Sources
Miller 1960, USGS Professional Paper 354-C; Fritz, Hager & Minor 2001, Science of Tsunami Hazards 19(1), 3-22; Mader &
Gittings 2002, Science of Tsunami Hazards 20(5), 241-250. See the episode description for the full list.

Code and scripts were written with AI assistance (Claude) and checked by independent AI review passes. MIT licence.
