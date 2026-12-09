# Borehole-Image Spatial Analysis

Code accompanying the manuscript *"Whole borehole coverage reconstruction from segmented images with explicit observation support"*.

This repository provides only clean public code and documentation directly aligned with the manuscript. Raw borehole images, source annotation documents, restricted mine-site interval tables, manuscripts and temporary test outputs are excluded.

## Repository structure

- `borehole_supplement/`: submission workflow corresponding to Appendix D.1 and Supplementary Material (`MEAS_code.zip`), including the interval-union reconstruction, grid-occupancy display analysis, conditional Monte Carlo endpoint-sensitivity runner, input schema and 14 synthetic known-answer checks:
  - `recompute_audit.py`: reproducible workflow runner and known-answer check suite
  - `test_synthetic.py`: standalone synthetic verification runner
  - `INPUT_SCHEMA.md`: input file schema and provenance boundaries
  - `requirements.txt`: dependencies for the workflow runner
  - `README.md`: usage guide for synthetic checks and authorised local runs
- `src/borehole_analysis/`: reusable core interval and coverage helpers (`merge_intervals`, `union_length`, `clip_intervals`, `coverage_index`, `percentile_bootstrap_mean`, `depth_occupancy`, `interval_morphology`, `leave_one_out_differences`), preserved from baseline commit `496d0aa`.
- `tests/test_core.py`: unit tests for `src/borehole_analysis`.

## Quick verification

Run the 14 synthetic known-answer tests in `borehole_supplement/` (no source images or restricted files required):

```bash
cd borehole_supplement
python -m pip install -r requirements.txt
python recompute_audit.py --tests-only --output-dir synthetic_results
python test_synthetic.py
```

Run unit tests for the reusable processing core from the repository root:

```bash
pytest -q
```

## Scope boundary

Visible-interval coverage (VIC) is defined strictly as a record-level property on the archived nominal along-borehole observation support. Repeating the full source-to-result archive audit requires separately authorised local inputs matching `borehole_supplement/INPUT_SCHEMA.md`.
