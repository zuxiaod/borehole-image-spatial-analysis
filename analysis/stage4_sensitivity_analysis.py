"""Stage 4 descriptive sensitivity analyses for effective-depth denominators."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis"


def union_length(intervals):
    intervals = sorted((max(0.0, a), min(7.0, b)) for a, b in intervals if b > a)
    intervals = [(a, b) for a, b in intervals if b > a]
    if not intervals:
        return 0.0
    total = 0.0
    start, end = intervals[0]
    for a, b in intervals[1:]:
        if a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    return total + end - start


def main():
    annotations = pd.read_csv(DATA / "manual_annotations.csv")
    summary = pd.read_csv(DATA / "hole_damage_summary.csv")

    common = []
    for (distance, hole), group in annotations.groupby(["distance_m", "hole"]):
        intervals = group[["depth_start_m", "depth_end_m"]].to_numpy(float).tolist()
        common.append({
            "distance_m": int(distance),
            "hole": hole,
            "coverage_original": float(summary.loc[
                (summary.distance_m == distance) & (summary.hole == hole),
                "damage_depth_coverage",
            ].iloc[0]),
            "common_depth_window_m": 7.0,
            "coverage_common_0_7m": union_length(intervals) / 7.0,
        })
    common = pd.DataFrame(common)
    common.to_csv(DATA / "stage4_common_depth_by_hole.csv", index=False, encoding="utf-8-sig")

    distance_rows = []
    for distance, group in common.groupby("distance_m"):
        distance_rows.append({
            "distance_m": int(distance),
            "n_holes": len(group),
            "original_mean_pct": group.coverage_original.mean() * 100,
            "common_0_7m_mean_pct": group.coverage_common_0_7m.mean() * 100,
            "common_0_7m_min_pct": group.coverage_common_0_7m.min() * 100,
            "common_0_7m_max_pct": group.coverage_common_0_7m.max() * 100,
        })
    distance_table = pd.DataFrame(distance_rows).sort_values("distance_m")
    distance_table.to_csv(DATA / "stage4_common_depth_by_distance.csv", index=False, encoding="utf-8-sig")

    cutpoint_rows = []
    for cutoff in (40, 50, 60, 100):
        near = common.loc[common.distance_m <= cutoff, "coverage_common_0_7m"]
        far = common.loc[common.distance_m > cutoff, "coverage_common_0_7m"]
        cutpoint_rows.append({
            "cutpoint_m": cutoff,
            "left_n_holes": len(near),
            "right_n_holes": len(far),
            "left_mean_pct": near.mean() * 100,
            "right_mean_pct": far.mean() * 100,
            "difference_pct_points": (near.mean() - far.mean()) * 100,
        })
    pd.DataFrame(cutpoint_rows).to_csv(DATA / "stage4_cutpoint_sensitivity.csv", index=False, encoding="utf-8-sig")

    observed = summary["observed_end_m"].astype(float)
    corr = summary["damage_depth_coverage"].corr(observed)
    report = [
        "# Stage 4 Sensitivity Analysis",
        "",
        "## Effective-depth evidence",
        "",
        f"The raw JPG rulers and filename segment ranges yield observed_end_m from {observed.min():.2f} to {observed.max():.2f} m across 45 holes.",
        f"The Pearson correlation between observed_end_m and original coverage is {corr:.3f}; this is descriptive and not a missing-at-random test.",
        "",
        "## Common-depth analysis",
        "",
        "All 45 holes reach at least 7.0 m. Damage intervals were clipped to 0–7.0 m and recomputed as an interval union divided by 7.0 m.",
        "The resulting distance and position tables are stored in stage4_common_depth_by_distance.csv and stage4_common_depth_by_hole.csv.",
        "",
        "## Cut-point sensitivity",
        "",
        "Cut-points at 40, 50, 60 and 100 m are reported without selecting a single change point. The differences are descriptive contrasts under the fixed distance groups, not estimates of a universal boundary.",
        "",
        "## Interpretation rule",
        "",
        "If the common-depth results preserve the broad near-field elevation and the position ordering, the original findings are not driven solely by unequal effective depth. This does not establish that effective-depth missingness is ignorable or that the candidate transition is a confirmed physical boundary.",
    ]
    (DATA / "stage4_sensitivity_analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print({
        "n_holes": len(common),
        "observed_end_min_m": float(observed.min()),
        "observed_end_max_m": float(observed.max()),
        "observed_coverage_corr": round(float(corr), 4),
    })


if __name__ == "__main__":
    main()
