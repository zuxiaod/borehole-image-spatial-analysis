"""Regenerate the manuscript's table-level results from the bundled CSV data."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from borehole_analysis import (  # noqa: E402
    clip_intervals,
    coverage_index,
    depth_occupancy,
    interval_morphology,
    percentile_bootstrap_mean,
)

DATA = ROOT / "data"


def main() -> None:
    annotations = pd.read_csv(DATA / "manual_annotations.csv")
    summary = pd.read_csv(DATA / "hole_damage_summary.csv")
    if len(annotations) != 167 or len(summary) != 45:
        raise ValueError("Expected 167 annotations and 45 whole-borehole observations")

    effective = {(row.distance_m, row.hole): row.observed_end_m for row in summary.itertuples()}
    occupancy = depth_occupancy(annotations.to_dict("records"), effective)
    pd.DataFrame(occupancy).to_csv(DATA / "depth_occupancy_reproduced.csv", index=False)

    common_rows = []
    for (distance, hole), group in annotations.groupby(["distance_m", "hole"]):
        intervals = clip_intervals(group[["depth_start_m", "depth_end_m"]].to_numpy(), 0.0, 7.0)
        common_rows.append({
            "distance_m": distance,
            "hole": hole,
            "coverage_common_0_7m": coverage_index(intervals, 7.0),
        })
    common = pd.DataFrame(common_rows)
    common.to_csv(DATA / "common_window_reproduced.csv", index=False)

    distance_rows = []
    for distance, group in common.groupby("distance_m"):
        values = group.coverage_common_0_7m.to_numpy() * 100
        low, high = percentile_bootstrap_mean(values, seed=20260818)
        distance_rows.append({"distance_m": distance, "mean_pct": values.mean(), "bootstrap_low_pct": low, "bootstrap_high_pct": high})
    pd.DataFrame(distance_rows).to_csv(DATA / "distance_bootstrap_reproduced.csv", index=False)

    morphology = []
    for (distance, hole), group in annotations.groupby(["distance_m", "hole"]):
        metrics = interval_morphology(group[["depth_start_m", "depth_end_m"]].to_numpy())
        morphology.append({"distance_m": distance, "hole": hole, **metrics})
    pd.DataFrame(morphology).to_csv(DATA / "interval_morphology_reproduced.csv", index=False)
    print(f"reproduced occupancy={len(occupancy)} grids; common_window={len(common)} holes")


if __name__ == "__main__":
    main()
