from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import re
import shutil
import sys
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from PIL import Image

DISTANCES = [10, 20, 30, 40, 50, 60, 100, 200, 300]
POSITIONS = ["顶中孔", "工帮侧顶孔", "工帮孔", "煤柱侧顶孔", "煤柱帮孔"]
POSITION_EN = dict(zip(POSITIONS, ["Roof center", "Solid-coal-side shoulder", "Solid-coal-side rib",
                                  "Pillar-side shoulder", "Pillar-side rib"]))
MODELS = ["independent_endpoints", "interval_translation", "hole_translation", "interval_dilation"]
SEED = 20261010
N = 5000
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"}


def merge(intervals, lower=0.0, upper=math.inf):
    if not (math.isfinite(lower) and upper > lower):
        raise ValueError("invalid observation window")
    pairs = []
    for a, b in intervals:
        if not (math.isfinite(a) and math.isfinite(b)) or b < a:
            raise ValueError("endpoints must be finite and ordered")
        a, b = max(lower, float(a)), min(upper, float(b))
        if b > a:
            pairs.append((a, b))
    result = []
    for a, b in sorted(pairs):
        if result and a <= result[-1][1]:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return result


def union(intervals, lower=0.0, upper=math.inf):
    return sum(b - a for a, b in merge(intervals, lower, upper))


def batch_union(endpoints, upper, lower=0.0):
    v = np.clip(np.asarray(endpoints, float), lower, upper).copy()
    crossed = v[:, :, 1] < v[:, :, 0]
    midpoint = v.mean(axis=2)
    v[:, :, 0] = np.where(crossed, midpoint, v[:, :, 0])
    v[:, :, 1] = np.where(crossed, midpoint, v[:, :, 1])
    if v.shape[1] == 0:
        return np.zeros(v.shape[0])
    ix = np.argsort(v[:, :, 0], axis=1, kind="stable")
    starts = np.take_along_axis(v[:, :, 0], ix, axis=1)
    ends = np.take_along_axis(v[:, :, 1], ix, axis=1)
    previous_end = np.maximum.accumulate(ends, axis=1)
    floor = np.concatenate([np.full((len(v), 1), lower), previous_end[:, :-1]], axis=1)
    return np.maximum(ends - np.maximum(starts, floor), 0.0).sum(axis=1)


def grid_edges(width, maximum=10.15):
    full = int(math.floor(maximum / width + 1e-10))
    edges = np.arange(full + 1, dtype=float) * width
    if maximum - edges[-1] > 1e-10:
        edges = np.append(edges, maximum)
    else:
        edges[-1] = maximum
    return edges


def occupancy(intervals, length, edges):
    observed = edges[1:] <= length + 1e-9
    present = np.zeros(len(edges) - 1, bool)
    for a, b in merge(intervals, upper=length):
        present |= (a < edges[1:]) & (b > edges[:-1])
    return observed, present & observed


def stats(values, baseline):
    values = np.asarray(values)
    q = np.quantile(values, [0.025, 0.5, 0.975])
    return {"baseline_pct": float(baseline), "MC_mean_pct": float(values.mean()),
            "MC_bias_pp": float(values.mean() - baseline), "MC_sd_pp": float(values.std(ddof=1)),
            "scenario_q025_pct": float(q[0]), "scenario_median_pct": float(q[1]),
            "scenario_q975_pct": float(q[2]), "MC_mean_standard_error_pp": float(values.std(ddof=1) / np.sqrt(len(values)))}


def sd_precision(values):
    v = np.asarray(values, float)
    s = float(v.std(ddof=1))
    batches = v.reshape(10, len(v) // 10).std(axis=1, ddof=1)
    if s < 1e-10:
        return {"n_draws": len(v), "n_batches": 10, "draws_per_batch": len(v) // 10,
                "effectively_invariant": True, "MC_sd_pp": s, "SD_SE_fourth_moment_pp": 0.,
                "SD_SE_batch_pp": 0., "SD_relative_SE_fourth_moment_pct": np.nan,
                "SD_relative_SE_batch_pct": np.nan, "batch_sd_min_pp": float(batches.min()),
                "batch_sd_max_pp": float(batches.max()), "SD_MC_precision_halfwidth_approx95_pp": 0.}
    centered = v - v.mean()
    m2, m4 = np.mean(centered ** 2), np.mean(centered ** 4)
    moment_se = float(np.sqrt(max(m4 - m2 ** 2, 0) / (4 * len(v) * m2)))
    batch_se = float(batches.std(ddof=1) / np.sqrt(10))
    return {"n_draws": len(v), "n_batches": 10, "draws_per_batch": len(v) // 10,
            "effectively_invariant": False, "MC_sd_pp": s, "SD_SE_fourth_moment_pp": moment_se,
            "SD_SE_batch_pp": batch_se, "SD_relative_SE_fourth_moment_pct": 100 * moment_se / s,
            "SD_relative_SE_batch_pct": 100 * batch_se / s, "batch_sd_min_pp": float(batches.min()),
            "batch_sd_max_pp": float(batches.max()),
            "SD_MC_precision_halfwidth_approx95_pp": 1.96 * max(moment_se, batch_se)}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save_csv(out, name, records):
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(out / name, index=False, encoding="utf-8-sig", float_format="%.12g")
    return frame


def compare_existing(root, out, holes, distance, bands, cutpoints):
    data = root / "_code_repo_excluded_inputs/data"
    checks = []

    def check(file, keys, old_col, new, new_col, scale=1, tolerance=1e-9):
        if not file.is_file():
            checks.append({"source_file": str(file), "source_column": old_col, "recomputed_column": new_col,
                           "matched_rows": 0, "max_absolute_difference": np.nan, "tolerance": tolerance,
                           "consistent": np.nan, "status": "optional_source_not_supplied"})
            return
        old = pd.read_csv(file)
        joined = new.merge(old, on=keys, suffixes=("_new", "_old"))
        nc = new_col + "_new" if new_col in old.columns else new_col
        oc = old_col + "_old" if old_col in new.columns else old_col
        delta = np.abs(joined[nc] - scale * joined[oc])
        checks.append({"source_file": str(file), "source_column": old_col, "recomputed_column": new_col,
                       "matched_rows": len(joined), "max_absolute_difference": float(delta.max()),
                       "tolerance": tolerance, "consistent": len(joined) == len(old) and bool((delta <= tolerance).all())})
        assert checks[-1]["consistent"], checks[-1]

    check(data / "hole_damage_summary.csv", ["distance_m", "hole"], "damage_interval_length_m", holes, "L_union_m")
    check(data / "hole_damage_summary.csv", ["distance_m", "hole"], "damage_depth_coverage", holes, "VIC_pct", 100, .005000001)
    check(data / "stage4_common_depth_by_hole.csv", ["distance_m", "hole"], "coverage_common_0_7m", holes, "VIC_common_0_7_pct", 100)
    check(data / "stage4_common_depth_by_distance.csv", ["distance_m"], "common_0_7m_mean_pct", distance, "common_0_7_mean_pct")
    check(data / "distance_profile_statistics.csv", ["distance_m"], "mean", distance, "VIC_mean_pct", 100, .005000001)
    check(data / "stage4_cutpoint_sensitivity.csv", ["cutpoint_m"], "difference_pct_points", pd.DataFrame(cutpoints), "common_0_7_difference_pp")
    bands = bands.copy()
    bands["depth_band"] = bands.band_start_m.astype(str) + "-" + bands.band_end_m.astype(str) + " m"
    check(root / "analysis/fig16_depth_band_statistics.csv", ["distance_m", "depth_band"], "mean_band_coverage_pct", bands, "mean_band_VIC_pct")
    save_csv(out, "existing_result_comparisons.csv", checks)
    if not (root / "github_repo_borehole_analysis/src/borehole_analysis/core.py").is_file():
        return {"status": "optional_public_repository_not_supplied"}
    sys.path.insert(0, str(root / "github_repo_borehole_analysis/src"))
    from borehole_analysis.core import depth_occupancy, merge_intervals
    records = pd.read_csv(data / "manual_annotations.csv").to_dict("records")
    helper_grid = depth_occupancy(records, {(r.distance_m, r.hole): r.observed_end_m for r in holes.itertuples()})
    public = {"public_helper_occupancy_rows": len(helper_grid), "saved_005_occupancy_rows": 1827,
              "public_helper_last_bin_end_m": float(helper_grid[-1]["depth_bin_end_m"]),
              "public_helper_reversed_interval_output": merge_intervals([(2, 1)]),
              "public_repository_bundled_csv_count": len(list((root / "github_repo_borehole_analysis/data").glob("*.csv")))}
    assert public["public_helper_occupancy_rows"] == 1836 and public["public_helper_last_bin_end_m"] == 10.2
    return public


def source_checks(root, out, annotations, manifest):
    docx = root / "11512辅运巷沿空段窥视展开图.docx"
    originals = [root / str(x).replace("\\", "/") for x in manifest.original_file]
    assert len(set(originals)) == len(manifest) == 135
    hashes = [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in originals]
    features = []
    sizes = []
    for p in originals:
        with Image.open(p) as im:
            sizes.append(im.size)
            features.append(np.asarray(im.convert("L").resize((64, 128)), np.float32))
    features = np.asarray(features)
    matches = []
    geometry = []
    with zipfile.ZipFile(docx) as z:
        document = ET.fromstring(z.read("word/document.xml"))
        relationships = {node.attrib["Id"]: node.attrib["Target"]
                         for node in ET.fromstring(z.read("word/_rels/document.xml.rels"))}
        paragraphs = document.findall(".//w:body/w:p", NS)
        for i, row in enumerate(manifest.itertuples()):
            target = row.media if row.media.startswith("word/") else "word/" + row.media
            data = z.read(target)
            with Image.open(io.BytesIO(data)) as im:
                f = np.asarray(im.convert("L").resize((64, 128)), np.float32)
            scores = np.mean(np.abs(features - f), axis=(1, 2))
            order = np.argsort(scores)
            best = int(order[0])
            span, start = row.span_m, row.start_m
            filename = originals[i].name
            parsed = re.search(r"[-_](\d+)[-_](\d+)(?: \(\d+\))?\.jpg$", filename, re.I)
            assert parsed, filename
            nominal_span, nominal_start = [int(x) / 100 for x in parsed.groups()]
            override = filename == "100m煤柱侧顶孔_331_331 (2).jpg"
            if override:
                nominal_span, nominal_start = 3.31, 0.0
            assert np.isclose(span, nominal_span) and np.isclose(start, nominal_start)
            images = [d for d in paragraphs[row.paragraph_index].findall(".//w:drawing", NS)
                      if d.find(".//a:blip", NS) is not None]
            rid = images[row.image_index].find(".//a:blip", NS).attrib[
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"]
            assert rid == row.rid and relationships[rid] == row.media
            box = images[row.image_index].find("./wp:inline", NS)
            if box is None:
                box = images[row.image_index].find("./wp:anchor", NS)
            extent = box.find("./wp:extent", NS)
            assert int(extent.attrib["cx"]) == row.display_w == 2062800
            assert int(extent.attrib["cy"]) == row.display_h == 7200000
            matches.append({"original_file": row.original_file, "media": row.media,
                            "distance_m": row.source_distance_m, "hole": row.source_hole,
                            "source_width_px": sizes[i][0], "source_height_px": sizes[i][1],
                            "raster_increment_mm": 1000 * span / sizes[i][1],
                            "nearest_matches_manifest": best == i,
                            "feature_MAE": float(scores[i]), "runner_up_gap": float(scores[order[1]] - scores[order[0]]),
                            "feature_error_vs_manifest": float(scores[i] - row.match_error),
                            "range_override": override})
        for row in annotations.itertuples():
            drawings = [d for d in paragraphs[row.paragraph_index].findall(".//w:drawing", NS)
                        if d.find(".//wps:wsp", NS) is not None]
            d = drawings[row.shape_index]
            box = d.find("./wp:anchor", NS)
            if box is None:
                box = d.find("./wp:inline", NS)
            coords = [int(box.find(f"./wp:position{axis}/wp:posOffset", NS).text) for axis in ["H", "V"]]
            extent = box.find("./wp:extent", NS)
            assert coords == [row.x_emu, row.y_emu]
            assert [int(extent.attrib[k]) for k in ["cx", "cy"]] == [row.w_emu, row.h_emu]
            color = d.find(".//a:solidFill/a:srgbClr", NS).attrib["val"]
            assert color.upper() == "EE0000"
            m = manifest[(manifest.paragraph_index == row.paragraph_index) & (manifest.image_index == row.image_index)].iloc[0]
            column = max(0, min(2, int((row.x_emu + row.w_emu / 2) // m.display_w)))
            assert column == row.image_index
            assert row.media == m.media and row.original_file == m.original_file
            assert (row.distance_m, row.hole) == (m.source_distance_m, m.source_hole)
            start = np.clip(m.start_m + max(0, row.y_emu) / m.display_h * m.span_m, m.start_m, m.end_m)
            end = np.clip(m.start_m + max(0, row.y_emu + row.h_emu) / m.display_h * m.span_m, m.start_m, m.end_m)
            assert abs(start - row.depth_start_m) <= 0.0000500001
            assert abs(end - row.depth_end_m) <= 0.0000500001
            geometry.append({"distance_m": row.distance_m, "hole": row.hole,
                             "paragraph_index": row.paragraph_index, "shape_index": row.shape_index,
                             "depth_start_unrounded_m": start, "depth_end_unrounded_m": end,
                             "start_rounding_difference_m": start - row.depth_start_m,
                             "end_rounding_difference_m": end - row.depth_end_m})
        red_count = sum(d.find(".//wps:wsp", NS) is not None and
                        d.find(".//a:solidFill/a:srgbClr", NS) is not None and
                        d.find(".//a:solidFill/a:srgbClr", NS).attrib.get("val", "").upper() == "EE0000"
                        for d in document.findall(".//w:drawing", NS))
    assert red_count == len(geometry) == 167
    assert all(x["nearest_matches_manifest"] for x in matches)
    assert max(abs(x["feature_error_vs_manifest"]) for x in matches) <= 0.05
    save_csv(out, "source_image_match_checks.csv", matches)
    save_csv(out, "source_geometry_checks.csv", geometry)
    save_csv(out, "source_jpg_hashes.csv", hashes)
    return pd.DataFrame(matches), pd.DataFrame(geometry), red_count


class ComputationalChecks(unittest.TestCase):
    def test_overlap_duplicates_adjacency_order(self):
        self.assertEqual(merge([(4, 5), (2, 3), (0, 1), (.8, 2), (0, 1)]), [[0., 3.], [4., 5.]])
        self.assertEqual(union([(0, 1), (.8, 2), (2, 3), (4, 5)]), 4)

    def test_positive_gap_retained(self):
        self.assertEqual(len(merge([(0, 1), (1 + 1e-8, 2)])), 2)

    def test_finite_clipping(self):
        self.assertEqual(merge([(-2, 1), (6.5, 8), (8, 9)], upper=7), [[0., 1.], [6.5, 7.]])
        self.assertEqual(union([(-2, 1), (6.5, 8)], upper=7), 1.5)

    def test_empty_and_point(self):
        self.assertEqual(union([]), 0)
        self.assertEqual(union([(1, 1)]), 0)

    def test_invalid_rejected(self):
        for x in [[(2, 1)], [(math.nan, 1)], [(0, math.inf)]]:
            with self.assertRaises(ValueError):
                merge(x)

    def test_vector_known_truth(self):
        p = np.array([[[0, 1], [.5, 2], [3, 4]], [[-1, .5], [2, 3], [4, 6]]])
        np.testing.assert_allclose(batch_union(p, 5), [3, 2.5])

    def test_crossing_collapses(self):
        self.assertEqual(batch_union(np.array([[[2, 1]]]), 3)[0], 0)

    def test_grid_touch_and_finite_observability(self):
        obs, marked = occupancy([(0, 1), (1.5, 2)], 1.5, np.array([0, 1, 2]))
        np.testing.assert_array_equal(obs, [True, False])
        np.testing.assert_array_equal(marked, [True, False])
        obs, marked = occupancy([(0, 1)], 2, np.array([0, 1, 2]))
        np.testing.assert_array_equal(marked, [True, False])

    def test_shared_scale_exact_cancellation(self):
        intervals = [(1, 2), (4, 5)]
        v = union(intervals, upper=8) / 8
        for factor in [.995, 1.005, 2.0]:
            self.assertAlmostEqual(union([(a * factor, b * factor) for a, b in intervals], upper=8 * factor) / (8 * factor), v)

    def test_known_independent_uniform_variance(self):
        rng = np.random.default_rng(1818)
        v = np.array([[[2., 4.]]]) + rng.uniform(-.1, .1, (5000, 1, 2))
        self.assertAlmostEqual(batch_union(v, 8).std(ddof=1), np.sqrt(2 / 3) * .1, delta=.003)

    def test_mc_precision_against_normal_known_truth(self):
        rng = np.random.default_rng(8899)
        result = sd_precision(rng.normal(size=N))
        self.assertAlmostEqual(result["SD_SE_fourth_moment_pp"], 1 / np.sqrt(2 * N), delta=.0008)
        self.assertGreater(result["SD_SE_batch_pp"], 0)

    def test_known_translation_and_dilation(self):
        u = np.linspace(-.1, .1, 5000)
        p = np.broadcast_to(np.array([[[2., 4.]]]), (5000, 1, 2)).copy()
        np.testing.assert_allclose(batch_union(p + u[:, None, None], 8), 2, atol=1e-14)
        p[:, :, 0] += u[:, None]
        p[:, :, 1] -= u[:, None]
        np.testing.assert_allclose(batch_union(p, 8), 2 - 2 * u)

    def test_grid_extent(self):
        self.assertEqual(len(grid_edges(.025)) - 1, 406)
        self.assertEqual(len(grid_edges(.05)) - 1, 203)
        self.assertEqual(len(grid_edges(.1)) - 1, 102)
        self.assertEqual(grid_edges(.1)[-1], 10.15)

    def test_random_vector_reference(self):
        rng = np.random.default_rng(1717)
        p = np.sort(rng.uniform(-1, 8, (250, 6, 2)), axis=2)
        np.testing.assert_allclose(batch_union(p, 7), [union(x, upper=7) for x in p], atol=1e-13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", "--root", dest="source_root", type=Path,
                        help="Read-only workspace root matching INPUT_SCHEMA.md")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Output directory; default is this script's directory")
    parser.add_argument("--tests-only", action="store_true", help="Run only known-truth synthetic checks; no source data read")
    parser.add_argument("--audit-report", type=Path, help="Audit markdown path; default OUTPUT/data_audit.md")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.source_root and (out == args.source_root.resolve() or out in [args.source_root.resolve() / "analysis", args.source_root.resolve() / "_code_repo_excluded_inputs/data"]):
        parser.error("output-dir must not overwrite the original input analysis/data folders")
    out.mkdir(parents=True, exist_ok=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ComputationalChecks)
    buffer = io.StringIO()
    tests = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    (out / "computational_checks.txt").write_text(buffer.getvalue(), encoding="utf-8")
    assert tests.wasSuccessful(), buffer.getvalue()
    if args.tests_only:
        print(json.dumps({"status": "passed", "synthetic_tests": tests.testsRun, "output": str(out / "computational_checks.txt")}))
        return
    if args.source_root is None:
        parser.error("--source-root is required unless --tests-only is set")
    root = args.source_root.resolve()
    audit_path = args.audit_report.resolve() if args.audit_report else out / "data_audit.md"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    data = root / "_code_repo_excluded_inputs/data"
    a = pd.read_csv(data / "manual_annotations.csv")
    m = pd.read_csv(data / "image_match_manifest.csv")
    old_summary = pd.read_csv(data / "hole_damage_summary.csv")
    watched = list(data.glob("*")) + [root / "11512辅运巷沿空段窥视展开图.docx",
        root / "analysis/generate_measurement_uncertainty_assets.py", root / "analysis/measurement_uncertainty_by_hole.csv"]
    initial_hashes = {p: sha(p) for p in watched if p.is_file()}
    assert len(a) == 167 and len(m) == 135 and len(old_summary) == 45
    assert not a.duplicated().any() and not old_summary.duplicated(["distance_m", "hole"]).any()
    expected = {(d, p) for d in DISTANCES for p in POSITIONS}
    assert set(a.groupby(["distance_m", "hole"]).groups) == expected
    assert set(m.groupby(["source_distance_m", "source_hole"]).groups) == expected
    assert (m.groupby(["source_distance_m", "source_hole"]).size() == 3).all()
    copies = []
    for p in data.glob("*"):
        other = root / "analysis" / p.name
        if other.is_file():
            copies.append({"filename": p.name, "analysis_sha256": sha(other), "excluded_sha256": sha(p),
                           "byte_identical": p.read_bytes() == other.read_bytes()})
    assert all(x["byte_identical"] for x in copies)
    save_csv(out, "input_copy_identity.csv", copies)
    image_checks, geometry, nred = source_checks(root, out, a, m)
    rows, merged_rows, band_rows = [], [], []
    intervals_by_key = {}
    for d, p in [(d, p) for d in DISTANCES for p in POSITIONS]:
        g = a[(a.distance_m == d) & (a.hole == p)]
        strips = m[(m.source_distance_m == d) & (m.source_hole == p)].sort_values("start_m")
        edges = strips[["start_m", "end_m"]].to_numpy(float)
        assert abs(edges[0, 0]) < 1e-12
        assert np.allclose(edges[:-1, 1], edges[1:, 0], atol=1e-12, rtol=0)
        L = float(edges[-1, 1])
        iv = g[["depth_start_m", "depth_end_m"]].to_numpy(float)
        assert (iv[:, 1] > iv[:, 0]).all() and (iv >= 0).all() and (iv <= L + 1e-9).all()
        intervals_by_key[(d, p)] = iv
        merged = merge(iv, upper=L)
        total = union(iv, upper=L)
        gg = geometry[(geometry.distance_m == d) & (geometry.hole == p)]
        highprecision = union(gg[["depth_start_unrounded_m", "depth_end_unrounded_m"]].to_numpy(float), upper=L)
        orig = old_summary[(old_summary.distance_m == d) & (old_summary.hole == p)].iloc[0]
        row = {"distance_m": d, "hole": p, "position": POSITION_EN[p], "n_annotations": len(iv),
               "n_merged": len(merged), "sum_annotation_lengths_m": float(np.diff(iv, axis=1).sum()),
               "L_union_m": total, "observed_end_m": L, "VIC_pct": 100 * total / L,
               "common_0_7_union_m": union(iv, upper=7), "VIC_common_0_7_pct": 100 * union(iv, upper=7) / 7,
               "unrounded_EMU_union_m": highprecision, "EMU_vs_CSV_VIC_difference_pp": 100 * (highprecision - total) / L,
               "stored_union_difference_m": total - orig.damage_interval_length_m,
               "stored_VIC_rounding_difference_pp": 100 * (total / L - orig.damage_depth_coverage),
               "minimum_positive_gap_m": min([merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)], default=np.nan)}
        assert abs(L - orig.observed_end_m) < 1e-9
        assert abs(row["stored_union_difference_m"]) < 0.0005
        assert abs(row["stored_VIC_rounding_difference_pp"]) <= .005000001
        rows.append(row)
        for i, (start, end) in enumerate(merged):
            merged_rows.append({"distance_m": d, "hole": p, "merged_interval_index": i,
                                "start_m": start, "end_m": end, "length_m": end - start})
        for lower, upper in [(0, 2), (2, 4), (4, 6), (6, 7)]:
            band_rows.append({"distance_m": d, "hole": p, "band_start_m": lower, "band_end_m": upper,
                              "band_union_m": union(iv, lower, upper), "band_VIC_pct": 100 * union(iv, lower, upper) / (upper - lower)})
    holes = save_csv(out, "hole_results.csv", rows)
    save_csv(out, "merged_intervals.csv", merged_rows)
    bands = save_csv(out, "depth_band_by_hole.csv", band_rows)
    band_summary = bands.groupby(["distance_m", "band_start_m", "band_end_m"], as_index=False).agg(mean_band_VIC_pct=("band_VIC_pct", "mean"))
    save_csv(out, "depth_band_by_distance.csv", band_summary)
    distance = holes.groupby("distance_m", as_index=False).agg(n_holes=("hole", "size"), VIC_mean_pct=("VIC_pct", "mean"),
                  VIC_sd_pp=("VIC_pct", "std"), common_0_7_mean_pct=("VIC_common_0_7_pct", "mean"),
                  observed_end_min_m=("observed_end_m", "min"), observed_end_max_m=("observed_end_m", "max"))
    position = holes.groupby(["hole", "position"], as_index=False).agg(n_holes=("distance_m", "size"), VIC_mean_pct=("VIC_pct", "mean"),
                  VIC_sd_pp=("VIC_pct", "std"), common_0_7_mean_pct=("VIC_common_0_7_pct", "mean"))
    save_csv(out, "distance_means.csv", distance)
    save_csv(out, "position_means.csv", position.sort_values("VIC_mean_pct", ascending=False))
    cutpoints = []
    for cutoff in [40, 50, 60, 100]:
        left, right = holes[holes.distance_m <= cutoff], holes[holes.distance_m > cutoff]
        cutpoints.append({"cutpoint_m": cutoff, "left_n_holes": len(left), "right_n_holes": len(right),
                          "original_difference_pp": left.VIC_pct.mean() - right.VIC_pct.mean(),
                          "common_0_7_difference_pp": left.VIC_common_0_7_pct.mean() - right.VIC_common_0_7_pct.mean()})
    save_csv(out, "cutpoint_sensitivity.csv", cutpoints)
    public_code_checks = compare_existing(root, out, holes, distance, band_summary, cutpoints)
    near, far = holes.distance_m <= 50, holes.distance_m >= 100
    contrasts = {"near_n_holes": int(near.sum()), "far_n_holes": int(far.sum()),
                 "near_mean_pct": float(holes.loc[near, "VIC_pct"].mean()), "far_mean_pct": float(holes.loc[far, "VIC_pct"].mean()),
                 "original_difference_pp": float(holes.loc[near, "VIC_pct"].mean() - holes.loc[far, "VIC_pct"].mean()),
                 "common_0_7_difference_pp": float(holes.loc[near, "VIC_common_0_7_pct"].mean() - holes.loc[far, "VIC_common_0_7_pct"].mean())}
    loo = []
    for name, omissions in [("position", POSITIONS), ("distance", [10, 20, 30, 40, 50, 100, 200, 300])]:
        for omit in omissions:
            keep = holes.hole != omit if name == "position" else holes.distance_m != omit
            loo.append({"type": name, "omitted": omit,
                        "common_0_7_difference_pp": holes.loc[keep & near, "VIC_common_0_7_pct"].mean() - holes.loc[keep & far, "VIC_common_0_7_pct"].mean()})
    save_csv(out, "leave_one_out.csv", loo)
    grid_rows, grid_summary = [], []
    for width in [.025, .05, .1]:
        edges = grid_edges(width)
        for d in DISTANCES:
            obs, damage = [], []
            dilated_lengths, observed_lengths = [], []
            exact_on_full_bins = []
            for p in POSITIONS:
                row = holes[(holes.distance_m == d) & (holes.hole == p)].iloc[0]
                o, b = occupancy(intervals_by_key[(d, p)], row.observed_end_m, edges)
                obs.append(o)
                damage.append(b)
                dilated_lengths.append(float(np.diff(edges)[b].sum()))
                observed_lengths.append(float(np.diff(edges)[o].sum()))
                last = float(edges[1:][o][-1])
                exact_on_full_bins.append(union(intervals_by_key[(d, p)], upper=last))
            obs, damage = np.array(obs).sum(axis=0), np.array(damage).sum(axis=0)
            frac = np.divide(damage, obs, out=np.full(len(obs), np.nan), where=obs > 0)
            common = edges[1:] <= 7 + 1e-9
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                grid_rows.append({"grid_width_m": width, "distance_m": d, "bin_start_m": lo, "bin_end_m": hi,
                                  "actual_bin_width_m": hi - lo, "observable_hole_count": int(obs[i]),
                                  "marked_hole_count": int(damage[i]), "marked_hole_fraction": frac[i]})
            exact_common = float(distance[distance.distance_m == d].common_0_7_mean_pct.iloc[0])
            common_grid = 100 * float(np.sum(frac[common] * np.diff(edges)[common])) / 7
            grid_summary.append({"grid_width_m": width, "distance_m": d, "display_bins": len(obs),
                                 "empty_denominator_bins": int((obs == 0).sum()), "full_five_hole_bins": int((obs == 5).sum()),
                                 "depth_with_any_observation_m": float(edges[1:][obs > 0].max()),
                                 "exact_common_0_7_mean_pct": exact_common, "any_overlap_grid_common_0_7_mean_pct": common_grid,
                                 "grid_dilation_common_pp": common_grid - exact_common,
                                 "grid_marked_full_bin_length_m": sum(dilated_lengths),
                                 "exact_marked_full_bin_length_m": sum(exact_on_full_bins),
                                 "full_observable_bin_hole_length_m": sum(observed_lengths)})
    grids = save_csv(out, "depth_grid_occupancy.csv", grid_rows)
    grid_stats = save_csv(out, "depth_grid_sensitivity.csv", grid_summary)
    current = grids[grids.grid_width_m == .05].reset_index(drop=True)
    old_grid_verified = False
    if (data / "depth_occupancy.csv").is_file():
        old_grid = pd.read_csv(data / "depth_occupancy.csv")
        assert len(current) == len(old_grid) == 1827
        assert np.array_equal(current.observable_hole_count, old_grid.observable_hole_count)
        assert np.array_equal(current.marked_hole_count, old_grid.damaged_hole_count)
        assert np.allclose(current.marked_hole_fraction, old_grid.damaged_hole_fraction, equal_nan=True)
        old_grid_verified = True
    mc_holes, mc_groups, mc_overall, scale_rows, precision_rows, seed_rows = [], [], [], [], [], []
    for h in [.025, .05, .1]:
        for model_index, model in enumerate(MODELS):
            full_draws, common_draws = [], []
            for row in holes.itertuples():
                iv = intervals_by_key[(row.distance_m, row.hole)]
                pid = POSITIONS.index(row.hole)
                rng = np.random.default_rng(np.random.SeedSequence([SEED, row.distance_m, pid, model_index]))
                if model == "independent_endpoints":
                    displacement = rng.uniform(-h, h, (N, len(iv), 2))
                elif model == "interval_translation":
                    displacement = np.repeat(rng.uniform(-h, h, (N, len(iv), 1)), 2, axis=2)
                elif model == "hole_translation":
                    displacement = np.broadcast_to(rng.uniform(-h, h, (N, 1, 1)), (N, len(iv), 2))
                else:
                    displacement = rng.uniform(-h, h, (N, len(iv), 1)) * np.array([1., -1.])
                endpoints = iv[None, :, :] + displacement
                crossing = (endpoints[:, :, 1] < endpoints[:, :, 0]).sum(axis=1)
                clipped = ((endpoints < 0) | (endpoints > row.observed_end_m)).sum(axis=(1, 2))
                vf = 100 * batch_union(endpoints, row.observed_end_m) / row.observed_end_m
                vc = 100 * batch_union(endpoints, 7) / 7
                full_draws.append(vf)
                common_draws.append(vc)
                record = {"half_width_m": h, "correlation_model": model, "distance_m": row.distance_m,
                          "hole": row.hole, "position": row.position, "n_simulations": N, "seed": SEED,
                          "crossed_interval_draw_fraction": float((crossing > 0).mean()),
                          "crossed_interval_count": int(crossing.sum()), "any_clipped_endpoint_draw_fraction": float((clipped > 0).mean())}
                for label, vals, baseline in [("actual_depth", vf, row.VIC_pct), ("common_0_7", vc, row.VIC_common_0_7_pct)]:
                    mc_holes.append({**record, "window": label, **stats(vals, baseline)})
                    precision_rows.append({"half_width_m": h, "correlation_model": model, "distance_m": row.distance_m,
                                           "hole": row.hole, "window": label, **sd_precision(vals)})
                if h == .05 and model == "independent_endpoints":
                    rng2 = np.random.default_rng(np.random.SeedSequence([SEED + 1, row.distance_m, pid, model_index]))
                    ep2 = iv[None, :, :] + rng2.uniform(-h, h, (N, len(iv), 2))
                    for label, primary, secondary in [("actual_depth", vf, 100 * batch_union(ep2, row.observed_end_m) / row.observed_end_m),
                                                       ("common_0_7", vc, 100 * batch_union(ep2, 7) / 7)]:
                        p1, p2 = sd_precision(primary), sd_precision(secondary)
                        se = np.hypot(p1["SD_SE_fourth_moment_pp"], p2["SD_SE_fourth_moment_pp"])
                        seed_rows.append({"half_width_m": h, "correlation_model": model, "window": label,
                                          "distance_m": row.distance_m, "hole": row.hole, "primary_seed": SEED, "secondary_seed": SEED + 1,
                                          "primary_sd_pp": p1["MC_sd_pp"], "secondary_sd_pp": p2["MC_sd_pp"],
                                          "sd_difference_pp": p2["MC_sd_pp"] - p1["MC_sd_pp"],
                                          "sd_relative_difference_pct": 100 * (p2["MC_sd_pp"] / p1["MC_sd_pp"] - 1),
                                          "difference_over_combined_SD_SE": (p2["MC_sd_pp"] - p1["MC_sd_pp"]) / se,
                                          "mean_difference_pp": float(secondary.mean() - primary.mean())})
            for label, draws, col in [("actual_depth", full_draws, "VIC_pct"), ("common_0_7", common_draws, "VIC_common_0_7_pct")]:
                draws = np.asarray(draws)
                for kind, names in [("distance", DISTANCES), ("position", POSITIONS)]:
                    for name in names:
                        mask = (holes.distance_m == name) if kind == "distance" else (holes.hole == name)
                        values = draws[mask].mean(axis=0)
                        mc_groups.append({"half_width_m": h, "correlation_model": model, "window": label,
                                          "group_type": kind, "group": name, "n_holes": int(mask.sum()),
                                          **stats(values, holes.loc[mask, col].mean())})
                diff = draws[near].mean(axis=0) - draws[far].mean(axis=0)
                contrast_stats = {k.replace("_pct", "_pp"): v for k, v in stats(diff, holes.loc[near, col].mean() - holes.loc[far, col].mean()).items()}
                mc_overall.append({"half_width_m": h, "correlation_model": model, "window": label,
                                   "metric": "near_minus_far_pp", **contrast_stats,
                                   "positive_draw_fraction": float((diff > 0).mean()),
                                   "mean_draw_fraction_20m_maximum": float((np.array([draws[holes.distance_m == d].mean(axis=0) for d in DISTANCES]).argmax(axis=0) == 1).mean()),
                                   "mean_draw_fraction_60m_minimum": float((np.array([draws[holes.distance_m == d].mean(axis=0) for d in DISTANCES]).argmin(axis=0) == 5).mean())})
    mc = save_csv(out, "conditional_endpoint_mc_by_hole.csv", mc_holes)
    scenario_summary = mc.groupby(["half_width_m", "correlation_model", "window"], as_index=False).agg(
        n_holes=("hole", "size"), scenario_sd_min_pp=("MC_sd_pp", "min"), scenario_sd_max_pp=("MC_sd_pp", "max"),
        scenario_mean_hole_sd_pp=("MC_sd_pp", "mean"), bias_min_pp=("MC_bias_pp", "min"), bias_max_pp=("MC_bias_pp", "max"),
        crossed_interval_count=("crossed_interval_count", "sum"), max_crossed_draw_fraction=("crossed_interval_draw_fraction", "max"))
    save_csv(out, "conditional_endpoint_mc_scenario_summary.csv", scenario_summary)
    save_csv(out, "conditional_endpoint_mc_group_means.csv", mc_groups)
    save_csv(out, "conditional_endpoint_mc_contrasts.csv", mc_overall)
    precision = save_csv(out, "mc_precision_by_hole.csv", precision_rows)
    seed_check = save_csv(out, "mc_seed_check_005.csv", seed_rows)
    precision_summary = precision[~precision.effectively_invariant].groupby(["half_width_m", "correlation_model", "window"], as_index=False).agg(
        n_noninvariant_holes=("hole", "size"), SD_SE_min_pp=("SD_SE_fourth_moment_pp", "min"),
        SD_SE_max_pp=("SD_SE_fourth_moment_pp", "max"), relative_SD_SE_min_pct=("SD_relative_SE_fourth_moment_pct", "min"),
        relative_SD_SE_max_pct=("SD_relative_SE_fourth_moment_pct", "max"),
        batch_relative_SD_SE_min_pct=("SD_relative_SE_batch_pct", "min"), batch_relative_SD_SE_max_pct=("SD_relative_SE_batch_pct", "max"),
        max_MC_precision_halfwidth95_pp=("SD_MC_precision_halfwidth_approx95_pp", "max"))
    save_csv(out, "mc_precision_summary.csv", precision_summary)
    for row in holes.itertuples():
        rng = np.random.default_rng(np.random.SeedSequence([SEED, row.distance_m, POSITIONS.index(row.hole), 99]))
        factor = 1 + rng.uniform(-.005, .005, N)
        iv = intervals_by_key[(row.distance_m, row.hole)]
        shared = np.array([100 * union(iv * f, upper=row.observed_end_m * f) / (row.observed_end_m * f) for f in factor])
        denominator_only = row.VIC_pct / factor
        assert np.max(np.abs(shared - row.VIC_pct)) < 1e-10
        scale_rows.append({"distance_m": row.distance_m, "hole": row.hole, "scale_half_width_relative": .005,
                           "shared_scale_max_absolute_VIC_change_pp": float(np.max(np.abs(shared - row.VIC_pct))),
                           "denominator_only_scenario_sd_pp": float(denominator_only.std(ddof=1))})
    save_csv(out, "shared_scale_cancellation_checks.csv", scale_rows)
    evidence = [root / "11512辅运巷沿空段窥视展开图.docx"]
    evidence += list(data.glob("*")) + [root / "analysis/generate_measurement_uncertainty_assets.py",
        root / "analysis/measurement_uncertainty_by_hole.csv", root / "github_repo_borehole_analysis/src/borehole_analysis/core.py",
        root / "github_repo_borehole_analysis/analysis/extract_annotations.py", root / "github_repo_borehole_analysis/analysis/stage4_sensitivity_analysis.py"]
    save_csv(out, "input_sha256.csv", [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for p in evidence if p.is_file()])
    assert all(sha(p) == digest for p, digest in initial_hashes.items()), "source changed during audit"
    metadata = {"status": "completed", "seed": SEED, "samples_per_hole_per_scenario": N,
                "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                "annotation_authority": str(data / "manual_annotations.csv"),
                "annotations": len(a), "image_segments": len(m), "holes": len(holes), "source_red_boxes_verified": nred,
                "input_copies_byte_identical": True, "all_image_matches_recomputed": True,
                "L_min_m": float(holes.observed_end_m.min()), "L_max_m": float(holes.observed_end_m.max()),
                "total_union_length_m": float(holes.L_union_m.sum()),
                "total_sum_annotation_length_m": float(holes.sum_annotation_lengths_m.sum()),
                "overlap_removed_m": float((holes.sum_annotation_lengths_m - holes.L_union_m).sum()),
                "max_stored_union_difference_m": float(holes.stored_union_difference_m.abs().max()),
                "max_stored_VIC_rounding_difference_pp": float(holes.stored_VIC_rounding_difference_pp.abs().max()),
                "max_EMU_VIC_rounding_difference_pp": float(holes.EMU_vs_CSV_VIC_difference_pp.abs().max()),
                "pearson_effective_length_VIC": float(holes.observed_end_m.corr(holes.VIC_pct)),
                "near_far": contrasts, "tests_run": tests.testsRun, "tests_passed": tests.wasSuccessful(),
                "grid_005_matches_saved_occupancy": old_grid_verified,
                "public_code_checks": public_code_checks,
                "all_baseline_merged_count_equals_mark_count": bool((holes.n_merged == holes.n_annotations).all()),
                "common_window_position_rank_changed": position.sort_values("VIC_mean_pct", ascending=False).hole.tolist() != position.sort_values("common_0_7_mean_pct", ascending=False).hole.tolist(),
                "shortest_historical_interval_m": float((a.depth_end_m - a.depth_start_m).min()),
                "watched_input_hashes_unchanged": True,
                "distance_means": distance.to_dict("records"), "position_means": position.to_dict("records"),
                "new_scenario_summary": scenario_summary.to_dict("records"),
                "mc_precision_summary": precision_summary.to_dict("records"),
                "secondary_seed_check_h005": {"secondary_seed": SEED + 1, "holes": 45, "window_rows": len(seed_check),
                    "max_absolute_relative_SD_difference_pct": float(seed_check.sd_relative_difference_pct.abs().max()),
                    "max_absolute_mean_difference_pp": float(seed_check.mean_difference_pp.abs().max()),
                    "max_absolute_difference_over_combined_SD_SE": float(seed_check.difference_over_combined_SD_SE.abs().max())},
                "grid_sensitivity_summary": grid_stats.to_dict("records"),
                "scenario_amplitudes_absolute_m": [.025, .05, .1], "endpoint_models": MODELS,
                "simulation_claim": "conditional sensitivity, not empirical measurement uncertainty, confidence interval or validation",
                "simulation_rules": {"distribution": "uniform(-h,+h)", "denominator": "fixed observable depth L, or fixed common 7m",
                "correlation": "independent endpoints; same per-interval displacement; same per-hole displacement; opposite per-interval displacement",
                "between_holes": "independent seeded streams for group aggregation; unverified modeling choice",
                "crossing": "collapse inverted interval to midpoint, zero length", "merge": "zero gap, exact overlap/adjacency only",
                "clipping": "[0,L] actual depth; [0,7] common window", "amplitude_comparison": "paired random numbers within each model"},
                "missing_empirical_inputs": ["blinded repeat annotations", "inter-reader records", "acquisition/depth calibration",
                                             "recorded borehole geometry/reference-datum metadata", "co-located independent validation"],
                "output_directory": str(out), "audit_report": str(audit_path)}
    write_report(out, audit_path, holes, distance, position, grid_stats, mc, metadata)
    write_manuscript_material(out, distance, grid_stats, mc, metadata)
    (out / "results_summary.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "tests": tests.testsRun, "holes": len(holes),
                      "audit": str(audit_path), "summary": str(out / "results_summary.json")}, ensure_ascii=False))


def write_report(out, path, holes, distance, position, grids, mc, metadata):
    independent = mc[(mc.correlation_model == "independent_endpoints") & (mc.window == "actual_depth")]
    text = ["# Source-data and computational audit", "", "## Reconstruction and sensitivity summary", "",
            f"- Verified 167 historical red Word rectangles against OOXML coordinates, all 135 image matches by recomputing grayscale-image feature distances, and 45 complete distance–position cells (9×5). Every hole contains three contiguous file-range segments beginning at 0. Effective along-image borehole coordinate spans {metadata['L_min_m']:.2f}–{metadata['L_max_m']:.2f} m. This verifies stored archive reconstruction, not calibrated physical depth or reader accuracy.",
            f"- Original and excluded-input data copies are byte-identical. Summed interval union is {metadata['total_union_length_m']:.4f} m; simple annotation sum is {metadata['total_sum_annotation_length_m']:.4f} m; actual overlap removed is {metadata['overlap_removed_m']:.4f} m. Maximum saved-union discrepancy is {metadata['max_stored_union_difference_m']:.8f} m. Maximum stored 4-decimal ratio rounding difference is {metadata['max_stored_VIC_rounding_difference_pp']:.6f} pp; maximum change from unrounded OOXML mapping is {metadata['max_EMU_VIC_rounding_difference_pp']:.6f} pp. Keep CSV endpoints as the declared primary reproduction authority and round only for display.",
            f"- All holes continuously cover 0–7 m. Actual-length/coverage Pearson r={metadata['pearson_effective_length_VIC']:.6f} is descriptive and does not diagnose missingness, calibration, or causality.", "",
            "| Advance distance (m) | n holes | Actual-depth mean VIC (%) | Common 0–7 m mean VIC (%) |",
            "|---:|---:|---:|---:|"]
    for row in distance.itertuples():
        text.append(f"| {row.distance_m} | {row.n_holes} | {row.VIC_mean_pct:.6f} | {row.common_0_7_mean_pct:.6f} |")
    text += ["", "| Recorded position | n holes | Actual-depth mean (%) | Common 0–7 m mean (%) |",
             "|---|---:|---:|---:|"]
    for row in position.sort_values("VIC_mean_pct", ascending=False).itertuples():
        text.append(f"| {row.position} ({row.hole}) | {row.n_holes} | {row.VIC_mean_pct:.6f} | {row.common_0_7_mean_pct:.6f} |")
    nf = metadata["near_far"]
    same_count = bool((holes.n_merged == holes.n_annotations).all())
    overlap_text = (f"All {int(holes.n_annotations.sum())} baseline marks remain separate after union: no overlap or exact adjacency occurs in this archive (smallest positive gap {holes.minimum_positive_gap_m.min():.4f} m). The algorithm is overlap-safe, but this case does not demonstrate a reduction in double-counted length. Such behavior is demonstrated only by known-truth computational cases." if same_count else
                    f"The baseline union removes {metadata['overlap_removed_m']:.4f} m of duplicate length.")
    ranks_differ = position.sort_values("VIC_mean_pct", ascending=False).hole.tolist() != position.sort_values("common_0_7_mean_pct", ascending=False).hole.tolist()
    text += ["", overlap_text + f" Common-window position ranking differs from the actual-depth ranking: {ranks_differ}. **Do not claim all position ordering is preserved when these rankings differ**.", "",
             f"Near=10–50 m (25 holes), far=100–300 m (15 holes), 60 m excluded from this contrast: actual-depth near-minus-far={nf['original_difference_pp']:.6f} pp; common-window contrast={nf['common_0_7_difference_pp']:.6f} pp. The cutpoint<=50 versus>50 contrast includes 60 m and is a different comparison. Report both definitions explicitly. Each distance–position cell contains one borehole; 135 segments, 167 marks, and 5,000 Monte Carlo draws are not independent field replicates. Spatial independence has not been established.", "",
             "## Grid width and finite observability", "",
             "Recomputed 0.025, 0.05 and 0.10 m grids on the same 0–10.15 m display extent. The 0.10 m display has a final partial 10.10–10.15 m bin; no endpoint is extended to 10.20 m. The display upper limit is a plotting extent above the maximum recorded 10.08 m, not an observed depth. A hole enters a denominator only if it reaches the actual upper edge; any overlap counts a mark. Zero denominator is NaN (unobservable), not zero coverage. Saved 0.05 m occupancy is reproduced exactly (1,827 distance-bin cells). Continuous union VIC is independent of display grid size.", "",
             "Any-overlap binary bins expand annotation footprints, so integrated grid occupancy is not an exact VIC estimator. The following difference quantifies that display effect using 0–7 m, where all five holes are observable.", "",
             "| Grid width (m) | Bins per distance | Range of grid-minus-exact mean (pp) | Mean grid-minus-exact (pp) |",
             "|---:|---:|---:|---:|"]
    for width, g in grids.groupby("grid_width_m"):
        text.append(f"| {width:.3f} | {g.display_bins.iloc[0]} | {g.grid_dilation_common_pp.min():.6f} to {g.grid_dilation_common_pp.max():.6f} | {g.grid_dilation_common_pp.mean():.6f} |")
    text += ["", "## Conditional endpoint sensitivity", "",
             f"For each historical raw interval [a,b], sample endpoint displacements from Uniform(−h,+h) for h=0.025, 0.05, 0.10 m; 5,000 draws per hole/scenario; seed {SEED}. Clip to [0,L] or [0,7], collapse crossed intervals to zero length at their midpoint, then apply exact zero-gap union. L and the 7 m archive window are fixed. There is no random merge parameter, reannotation, empirical calibration, or independent validation. The amplitudes bracket a selected display resolution (half, one and two 0.05 m bins); this is a numerical scenario rationale, not evidence of reader uncertainty. Halving/doubling h need not linearly change output spread because of clipping, merging and crossings.", "",
             "| Independent endpoint half-width (m) | Across-hole scenario SD range (pp) | Across-hole mean-bias range (pp) |",
             "|---:|---:|---:|"]
    for h, g in independent.groupby("half_width_m"):
        text.append(f"| ±{h:.3f} | {g.MC_sd_pp.min():.6f}–{g.MC_sd_pp.max():.6f} | {g.MC_bias_pp.min():.6f}–{g.MC_bias_pp.max():.6f} |")
    text += ["", "Correlation scenarios use the same marginal endpoint displacement width: independent endpoints (rho=0 within a mark); interval translation (rho=+1 within a mark, independent between marks); hole translation (one displacement for every endpoint in the hole); and interval dilation/contraction (rho=−1 within a mark, independent between marks). These choices are labeled scenarios, not estimated covariance. Group summaries assume independent perturbation streams between holes; source spatial dependence is not estimated. `conditional_endpoint_mc_by_hole.csv` reports all endpoint models, both windows, SD, bias, quantiles, clipping and crossing fractions; `conditional_endpoint_mc_group_means.csv` and `conditional_endpoint_mc_contrasts.csv` aggregate simulated datasets under these declared choices. Monte Carlo mean standard errors are numerical diagnostics, not field uncertainty.", "",
             "The same marginal amplitude has different consequences depending on correlation. The scenario summary CSV quantifies SD ranges, mean SD, bias ranges and crossings for every model/amplitude/window. Whole-hole translation and common-scale cancellation are invariance checks, not proof of reader stability.", "",
             "## Numerical precision of 5,000 Monte Carlo draws", "",
             "The runner divides each simulated distribution into ten disjoint batches of 500 draws, estimates the full-run SD sampling standard error both from across-batch SD variation divided by sqrt(10) and from the fourth central moment (IID delta-method formula), and exports both estimates. Near-invariant results below 1e-10 pp have no meaningful relative SD precision and are flagged separately. Approximate precision widths are numerical Monte Carlo diagnostics conditional on the model, not uncertainty about the physical quantity. One independent second-seed run at h=0.05 m checks all 45 holes for both windows; no seeds were selected for favorable results.", ""]
    for window in ["actual_depth", "common_0_7"]:
        subset = [r for r in metadata["mc_precision_summary"] if r["correlation_model"] == "independent_endpoints" and r["window"] == window]
        low = min(r["relative_SD_SE_min_pct"] for r in subset)
        high = max(r["relative_SD_SE_max_pct"] for r in subset)
        maxhalf = max(r["max_MC_precision_halfwidth95_pp"] for r in subset)
        text.append(f"- {window}: across h and holes, fourth-moment relative SD standard error={low:.3f}–{high:.3f}%; maximum approximate SD numerical-precision half-width={maxhalf:.6f} pp (1.96 times the larger of moment/batch estimates).")
    second = metadata["secondary_seed_check_h005"]
    text += [f"- Second seed {second['secondary_seed']}: maximum absolute relative SD change={second['max_absolute_relative_SD_difference_pct']:.3f}%; maximum |SD change| divided by combined estimated SD sampling SE={second['max_absolute_difference_over_combined_SD_SE']:.3f}; maximum absolute simulated-mean change={second['max_absolute_mean_difference_pp']:.6f} pp across 90 hole-window results. Report appropriately rounded scenario values; this diagnoses simulation precision and does not establish model validity.", "",
             "Rare clipping/overlap effects in translation scenarios yield small nonzero SDs with substantially larger relative Monte Carlo SE than the independent-endpoint scenario; inspect `mc_precision_summary.csv` rather than assuming a uniform 1% precision. Approximately invariant cases are flagged separately. No global convergence guarantee is claimed.", "",
             "## Computational verification and limits", "",
             f"{metadata['tests_run']} known-truth/edge-case checks passed: overlapping/duplicated/adjacent intervals; positive-gap retention; empty and point intervals; reversed/nonfinite rejection; finite clipping; exact bin touch; incomplete-bin observability; vectorized/scalar random agreement; analytical variance of a single independently shifted interval; constant-length translation; anticorrelated dilation; multiplicative-scale cancellation; and grid extent. These are software checks, not external scientific validation.", "",
             "No blinded repeated annotation dataset, reader-identity/reader-agreement dataset, historical acquisition/depth calibration certificate, surveyed borehole orientation/reference-datum file, or co-located independent measurement was identified among the audited sources. Existing provenance explicitly acknowledges missing reader and independent measurement data. Define the variable as archived image-based **along-borehole distance from the strip's nominal 0 m origin**, not vertical depth, depth below ground, or confirmed distance from a surveyed collar. Effective observability is continuity of archived segment ranges, not proven clarity at every pixel. Source image matching is an algorithmic content check, not physical accuracy certification.", "",
             "## Output/evidence map", "",
             "- `hole_results.csv`, `merged_intervals.csv`: primary 45-hole zero-gap recomputation, finite L, exact common window and rounding comparisons.",
             "- `distance_means.csv`, `position_means.csv`, `cutpoint_sensitivity.csv`, `leave_one_out.csv`, `depth_band_by_hole.csv`, `depth_band_by_distance.csv`: descriptive manuscript numbers and figure-worker inputs.",
             "- `depth_grid_occupancy.csv`, `depth_grid_sensitivity.csv`: all three grids with finite observable denominators and display-footprint differences.",
             "- `conditional_endpoint_mc_by_hole.csv`, `conditional_endpoint_mc_group_means.csv`, `conditional_endpoint_mc_contrasts.csv`, `conditional_endpoint_mc_scenario_summary.csv`: conditional endpoint-sensitivity scenarios.",
             "- `mc_precision_by_hole.csv`, `mc_precision_summary.csv`, `mc_seed_check_005.csv`: ten-batch/fourth-moment SD precision and one second-seed diagnostic.",
             "- `manuscript_analysis_material.md`, `existing_result_comparisons.csv`: bounded ready-to-paste Methods/Results language and old derived-table checks.",
             "- `source_geometry_checks.csv`, `source_image_match_checks.csv`, `source_jpg_hashes.csv`, `input_copy_identity.csv`, `input_sha256.csv`: raw source, geometry, matching, continuity and integrity evidence.",
             "- `shared_scale_cancellation_checks.csv`, `computational_checks.txt`, `results_summary.json`, `recompute_audit.py`: covariance diagnostic, checks, machine-readable summary and reproducible runner.", "",
             f"All result paths are under `{out}`. Source originals remain unchanged.", ""]
    path.write_text("\n".join(text), encoding="utf-8")


def write_manuscript_material(out, distance, grids, mc, metadata):
    selected = mc[(mc.correlation_model == "independent_endpoints") & (mc.window == "actual_depth")]
    ranges = []
    for h, g in selected.groupby("half_width_m"):
        ranges.append(f"±{h:.3f} m: {g.MC_sd_pp.min():.3f}–{g.MC_sd_pp.max():.3f} percentage points")
    peak = distance.loc[distance.VIC_mean_pct.idxmax()]
    low = distance.loc[distance.VIC_mean_pct.idxmin()]
    nf = metadata["near_far"]
    mean_sd = mc[(mc.window == "actual_depth") & (mc.half_width_m == .05)].groupby("correlation_model").MC_sd_pp.mean()
    dilation = grids.groupby("grid_width_m").grid_dilation_common_pp.mean()
    text = f"""# Summary of conditional sensitivity outputs

## Conditional sensitivity methods

Visible-interval coverage (VIC) was calculated continuously as 100 times the union length of archived manual annotation intervals divided by the effective recorded along-borehole observation length. Only overlapping or exactly adjacent intervals were merged; the gap tolerance was zero. All 45 holes had contiguous archived segment ranges beginning at the nominal 0 m origin and extending beyond 7 m, allowing a common 0–7 m calculation. This archived coordinate is not a surveyed vertical-depth measurement.

To assess sensitivity to prescribed boundary displacements, we generated 5,000 annotation sets per hole for absolute endpoint half-widths of 0.025, 0.05 and 0.10 m (uniform distributions; seed 20261010). Each shifted endpoint was clipped to the fixed observation window. An inverted interval collapsed to a zero-length interval at its midpoint, after which the same deterministic zero-gap union was applied. The baseline scenario used independent endpoint displacements. Separate scenarios used a shared displacement within each interval, a shared displacement across a hole, or opposite displacements at the two ends of an interval. The amplitudes and correlations were modeling choices and were not estimated from repeated annotations or calibration records. Standard deviations and 2.5th–97.5th percentile intervals describe conditional simulation distributions; they are not empirical measurement uncertainties, confidence intervals, or independent validation.

Depth occupancy was displayed at grid widths of 0.025, 0.05 and 0.10 m over the same 0–10.15 m extent. A hole contributed to a bin denominator only when its recorded effective length reached the upper bin edge; any positive intersection with an annotated interval counted as a marked bin. Bins with no observable holes were left undefined. The final 0.10 m display bin was truncated at 10.15 m. Continuous VIC was computed from interval unions rather than binary grid footprints.

## Results supported by this audit

The reconstruction contained {metadata['annotations']} historical annotations, {metadata['image_segments']} image segments and {metadata['holes']} distance–position observations. All stored image assignments and annotation coordinates were reproduced from the source files. Effective recorded lengths ranged from {metadata['L_min_m']:.2f} to {metadata['L_max_m']:.2f} m. The simple annotation sum was {metadata['total_sum_annotation_length_m']:.4f} m and union length was {metadata['total_union_length_m']:.4f} m; removed duplicate length was {metadata['overlap_removed_m']:.4f} m. The algorithm's response to overlaps and duplicates was verified using computational cases with known interval unions, rather than inferred from this archive.

The {int(peak.distance_m)} m distance mean was highest ({peak.VIC_mean_pct:.3f}% using actual observation lengths; {peak.common_0_7_mean_pct:.3f}% using 0–7 m), and the {int(low.distance_m)} m mean was lowest ({low.VIC_mean_pct:.3f}% and {low.common_0_7_mean_pct:.3f}%, respectively). The descriptive near-minus-far difference was {nf['original_difference_pp']:.3f} percentage points using actual lengths and {nf['common_0_7_difference_pp']:.3f} percentage points using the common window (near: 10–50 m; far: 100–300 m; 60 m excluded). Examine both position-mean columns before claiming preservation of their ordering. Each distance–position cell contained one borehole, and spatial independence was not established.

For independent endpoint shifts, the across-hole ranges of conditional VIC standard deviations were {'; '.join(ranges)}. At a half-width of 0.05 m, the mean hole-level scenario standard deviation was {mean_sd['independent_endpoints']:.3f} percentage points under independent shifts, {mean_sd['interval_translation']:.3f} under interval translation, {mean_sd['hole_translation']:.3f} under whole-hole translation, and {mean_sd['interval_dilation']:.3f} under interval dilation/contraction. These differences show dependence on the prescribed correlation structure. A common multiplicative change of all endpoint coordinates and the observation length cancels algebraically in actual-depth VIC; it cannot be represented by an independent denominator-only scale term without additional justification.

The any-overlap grid calculation enlarged displayed footprints. Averaged over the nine distances in the fully observed 0–7 m window, grid-based mean occupancy exceeded continuous mean VIC by {dilation[.025]:.3f}, {dilation[.05]:.3f} and {dilation[.1]:.3f} percentage points for 0.025, 0.05 and 0.10 m bins, respectively. This is a display-resolution effect, not a measurement error estimate. All continuous-union distance means were independent of grid width.

"""
    (out / "manuscript_analysis_material.md").write_text(text, encoding="utf-8")
    summary = mc[mc.window == "actual_depth"].groupby(["half_width_m", "correlation_model"])
    table = ["", "## Correlation scenario ranges for discussion (actual-depth window)", "",
             "| Half-width (m) | Prescribed model | Across-hole SD range (pp) | Across-hole mean-bias range (pp) |",
             "|---:|---|---:|---:|"]
    for (h, model), g in summary:
        table.append(f"| ±{h:.3f} | {model} | {g.MC_sd_pp.min():.3f}–{g.MC_sd_pp.max():.3f} | {g.MC_bias_pp.min():.3f}–{g.MC_bias_pp.max():.3f} |")
    precision = metadata["mc_precision_summary"]
    indep = [r for r in precision if r["correlation_model"] == "independent_endpoints"]
    all_nonzero = [r for r in precision if r["n_noninvariant_holes"]]
    second = metadata["secondary_seed_check_h005"]
    table += ["", f"For independent endpoints, fourth-moment estimates of the SD Monte Carlo standard error range from {min(r['relative_SD_SE_min_pct'] for r in indep):.2f}% to {max(r['relative_SD_SE_max_pct'] for r in indep):.2f}% of SD across both windows and all amplitudes. Rare nonzero translation effects can have relative SD Monte Carlo standard errors as high as {max(r['relative_SD_SE_max_pct'] for r in all_nonzero):.2f}%. A single second-seed check at ±0.05 m changed hole-window SD by at most {second['max_absolute_relative_SD_difference_pct']:.2f}% ({second['max_absolute_difference_over_combined_SD_SE']:.2f} combined estimated sampling standard errors). These are numerical precision diagnostics; they do not validate the prescribed distributions.", ""]
    with (out / "manuscript_analysis_material.md").open("a", encoding="utf-8") as f:
        f.write("\n".join(table))


if __name__ == "__main__":
    main()
