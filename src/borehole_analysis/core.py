"""Small, dependency-light implementations of the manuscript algorithms.

The statistical unit is one complete borehole (distance x position). Image
segments are technical pieces and are never counted as independent replicates.
Intervals use a half-open convention [start, end) for grid intersection tests.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np


Interval = tuple[float, float]


def merge_intervals(intervals: Iterable[Sequence[float]]) -> list[Interval]:
    """Merge overlapping or directly adjacent depth intervals."""
    normalized = sorted((min(float(a), float(b)), max(float(a), float(b)))
                        for a, b in intervals if float(b) > float(a))
    if not normalized:
        return []
    merged: list[list[float]] = [[normalized[0][0], normalized[0][1]]]
    for start, end in normalized[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def union_length(intervals: Iterable[Sequence[float]]) -> float:
    """Return the length of the interval union."""
    return float(sum(end - start for start, end in merge_intervals(intervals)))


def clip_intervals(intervals: Iterable[Sequence[float]], lower: float, upper: float) -> list[Interval]:
    """Clip intervals to [lower, upper] and discard empty intersections."""
    if upper <= lower:
        raise ValueError("upper must be larger than lower")
    clipped = []
    for a, b in intervals:
        start, end = max(lower, min(float(a), float(b))), min(upper, max(float(a), float(b)))
        if end > start:
            clipped.append((start, end))
    return clipped


def coverage_index(intervals: Iterable[Sequence[float]], effective_depth: float) -> float:
    """Union length divided by effective borehole depth (0-1 scale)."""
    if effective_depth <= 0:
        raise ValueError("effective_depth must be positive")
    return union_length(intervals) / float(effective_depth)


def percentile_bootstrap_mean(values: Sequence[float], *, seed: int = 20260818,
                              n_boot: int = 10_000,
                              percentiles: tuple[float, float] = (2.5, 97.5)) -> tuple[float, float]:
    """With-replacement percentile interval for a sample mean.

    This is descriptive resampling for the observed position set, not an
    inferential confidence interval for an independent population.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("values must be a non-empty finite sequence")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    return tuple(np.percentile(draws, percentiles).tolist())


def depth_occupancy(records: Iterable[Mapping[str, object]], effective_depths: Mapping[tuple[object, object], float],
                    *, depth_max: float = 10.15, bin_width: float = 0.05) -> list[dict[str, object]]:
    """Calculate the fraction of observable holes intersecting each depth grid.

    A hole enters the denominator only when its effective depth reaches the
    upper edge of the grid. An annotation counts when it intersects the grid,
    which preserves short intervals crossing a bin boundary.
    """
    if depth_max <= 0 or bin_width <= 0:
        raise ValueError("depth_max and bin_width must be positive")
    edges = np.arange(0.0, depth_max + bin_width + 1e-9, bin_width)
    groups: dict[tuple[object, object], list[Interval]] = {}
    for row in records:
        key = (row["distance_m"], row["hole"])
        groups.setdefault(key, []).append((float(row["depth_start_m"]), float(row["depth_end_m"])))
    distances = sorted({key[0] for key in effective_depths})
    holes = sorted({key[1] for key in effective_depths})
    output: list[dict[str, object]] = []
    for distance in distances:
        for left, right in zip(edges[:-1], edges[1:]):
            observable = 0
            damaged = 0
            for hole in holes:
                end = float(effective_depths[(distance, hole)])
                if end + 1e-9 < right:
                    continue
                observable += 1
                intervals = groups.get((distance, hole), [])
                if any(start < right and end_i > left for start, end_i in intervals):
                    damaged += 1
            output.append({
                "distance_m": distance,
                "depth_m": round((left + right) / 2.0, 3),
                "depth_bin_end_m": round(right, 3),
                "observable_hole_count": observable,
                "damaged_hole_count": damaged,
                "damaged_hole_fraction": damaged / observable if observable else np.nan,
            })
    return output


def interval_morphology(intervals: Iterable[Sequence[float]]) -> dict[str, float]:
    """Return separated merged-interval count and longest/union ratio."""
    merged = merge_intervals(intervals)
    total = union_length(merged)
    longest = max((end - start for start, end in merged), default=0.0)
    return {
        "merged_interval_count": float(len(merged)),
        "longest_interval_fraction": longest / total if total else np.nan,
        "union_length_m": total,
    }


def leave_one_out_differences(groups: Mapping[object, Sequence[float]], near_keys: Sequence[object],
                              far_keys: Sequence[object]) -> list[dict[str, object]]:
    """Recompute near-minus-far means after removing one group at a time."""
    near_keys, far_keys = list(near_keys), list(far_keys)
    all_rows = []
    for removed in [*near_keys, *far_keys]:
        near = [value for key in near_keys if key != removed for value in groups[key]]
        far = [value for key in far_keys if key != removed for value in groups[key]]
        all_rows.append({
            "removed_group": removed,
            "near_mean": float(np.mean(near)),
            "far_mean": float(np.mean(far)),
            "difference": float(np.mean(near) - np.mean(far)),
        })
    return all_rows
