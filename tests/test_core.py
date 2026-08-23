import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from borehole_analysis import (  # noqa: E402
    clip_intervals,
    coverage_index,
    interval_morphology,
    merge_intervals,
    percentile_bootstrap_mean,
)


def test_union_merges_overlap_and_adjacency():
    assert merge_intervals([(0, 1), (0.8, 2), (2, 3), (4, 5)]) == [(0.0, 3.0), (4.0, 5.0)]
    assert math.isclose(coverage_index([(0, 1), (0.8, 2)], 4), 0.5)


def test_common_window_clips_intervals():
    assert clip_intervals([(-1, 1), (6.5, 8)], 0, 7) == [(0, 1), (6.5, 7)]


def test_bootstrap_is_deterministic():
    assert percentile_bootstrap_mean([1, 2, 3], seed=7, n_boot=100) == percentile_bootstrap_mean([1, 2, 3], seed=7, n_boot=100)


def test_morphology_is_union_based():
    result = interval_morphology([(0, 1), (0.5, 2), (4, 5)])
    assert result["merged_interval_count"] == 2
    assert math.isclose(result["longest_interval_fraction"], 2 / 3)
