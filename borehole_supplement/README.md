# Supplementary computational code

This package contains the portable CLI runner, input schema and known-truth synthetic tests for whole-borehole visible-interval coverage (VIC) reconstruction and conditional endpoint-sensitivity analysis. It contains no raw mine-site images, source annotation documents or confidential source paths. Full archive reanalysis requires separately authorised local inputs matching `INPUT_SCHEMA.md`.

Python 3.10+ is required. Install dependencies and run the standalone synthetic checks:

```bash
python -m pip install -r requirements.txt
python recompute_audit.py --help
python recompute_audit.py --tests-only --output-dir synthetic_results
python test_synthetic.py
```

To run the authorised local source audit, grid sensitivity and conditional endpoint scenarios:

```bash
python recompute_audit.py --source-root /path/to/authorized/source --output-dir /path/to/new/results
```

`--audit-report` optionally selects the audit markdown path; by default it is `OUTPUT/data_audit.md`. Source inputs are read only. Never set the output directory to the original input `analysis` or derived-data folders.

The conditional simulation uses 5,000 Monte Carlo draws per borehole and endpoint scenario, deterministic seed `20261010`, uniform half-widths of `±0.025`, `±0.05` and `±0.10` m, four prescribed endpoint-dependence models, deterministic clipping and zero-gap interval union. Crossed endpoints collapse to a zero-length interval at their midpoint. Scenario SDs and percentile intervals describe conditional numerical sensitivity rather than empirical measurement uncertainty. Ten batches of 500 draws and a fourth-moment estimator quantify Monte Carlo SD sampling precision, and a second-seed check (`20261011`) at `±0.05` m checks numerical variation across all 45 boreholes.

The 14 synthetic known-answer tests cover interval union under overlap/duplication/adjacency, positive-gap retention, empty/zero-length intervals, invalid-input rejection, finite clipping, grid extent and boundary observability, vectorised/scalar agreement, analytical uniform-variance, translation/dilation invariances, normal-distribution SD-SE precision and exact shared-scale cancellation.
