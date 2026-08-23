# Borehole-image spatial analysis

中文说明见 [`README.zh-CN.md`](README.zh-CN.md)。

Code accompanying the manuscript *Measurement ...*. The repository contains
the algorithms and scripts used to turn manually annotated borehole-image
segments into whole-borehole spatial summaries. No manuscript, image, or
derived data files are distributed here.

## Included code

- `src/borehole_analysis/core.py`: interval union/merging, depth mapping
  helpers, coverage index, depth occupancy, percentile bootstrap, interval
  morphology, and leave-one-out utilities.
- `analysis/extract_annotations.py`: matches Word-embedded image segments to
  the original JPG files and maps red annotation rectangles to depth intervals.
- `analysis/analyze_and_plot_stage4.py`: main distance, position and
  depth-resolved figures (Figs. 1-5 in the final workflow).
- `analysis/extra_figures_stage4.py`: distribution, near/far, position-ranking,
  morphology and variability figures (Figs. 6-10).
- `analysis/stage4_sensitivity_analysis.py`: common 0-7 m denominator and
  candidate cut-point calculations.
- `scripts/reproduce_tables.py`: table-level regeneration from local CSV
  inputs.

## Reproducing the analysis locally

1. Install Python 3.10+ and the packages in `requirements.txt`.
2. Put the manuscript source DOCX and the original distance/position JPG
   folders next to the repository, matching the paths configured at the top of
   `analysis/extract_annotations.py`.
3. Run the extraction script, then the Stage 4 and plotting scripts from the
   repository root. The scripts write CSV results and figures below `analysis/`.
4. Run `pytest -q` to verify the reusable algorithm module.

The analysis treats one complete borehole (distance x cross-sectional position)
as the statistical unit. The three image segments belonging to one borehole
are technical segments, not independent replicates. All bootstrap intervals are
descriptive percentile resampling with seed `20260818`; they are not population
confidence intervals.

## Main equations

For a borehole with effective depth `L` and mapped annotation intervals
`[a_j, b_j]`, the reported coverage is:

`C = length(union_j [a_j, b_j]) / L * 100%`.

Depth occupancy uses 0.05 m grids. A hole enters a grid denominator only when
its effective depth reaches that grid's upper boundary; an annotation counts
when it intersects the grid. The common-window sensitivity analysis clips all
intervals to 0-7 m and uses 7 m as the denominator.

## Data and licensing

Input images, the Word annotation document, and derived CSV tables remain
local because they are source/provenance materials rather than code. Add an
appropriate data-use statement and license before publishing any input data.
