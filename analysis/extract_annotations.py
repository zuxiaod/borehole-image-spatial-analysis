import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


# Keep source data outside the public code repository by default. Override
# these paths when running against the local manuscript workspace.
ROOT = Path(os.environ.get("BOREHOLE_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
DOCX = Path(os.environ.get("BOREHOLE_DOCX", ROOT / "11512辅运巷沿空段窥视展开图.docx"))
OUT = Path(os.environ.get("BOREHOLE_OUTPUT_DIR", ROOT / "analysis"))
OUT.mkdir(exist_ok=True)

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wps": "http://schemas.microsoft.com/office/word/2010/wordprocessingShape",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
}
RID = "{%s}embed" % NS["r"]
DISPLAY_W = 2_062_800
DISPLAY_H = 7_200_000

# Confirmed during Stage 2.5 correction round 1. The source document and file
# names conflict for this group; the author confirmed it is pillar-side shoulder.
HOLE_PATH_OVERRIDES = {
    (50, "50米煤柱帮侧顶孔JPG"): "煤柱侧顶孔",
}

# The first 100 m pillar-side shoulder strip was duplicated with a misleading
# `_331_331 (2)` suffix, while its visible scale starts at 0.0 m.
FILE_RANGE_OVERRIDES = {
    "100m煤柱侧顶孔_331_331 (2).jpg": (3.31, 0.0),
}


def feature(data):
    image = Image.open(io.BytesIO(data)).convert("L").resize((64, 128))
    return np.asarray(image, dtype=np.float32)


def parse_file_range(path):
    if path.name in FILE_RANGE_OVERRIDES:
        return FILE_RANGE_OVERRIDES[path.name]
    match = re.search(r"[-_](\d+)[-_](\d+)(?: \(\d+\))?\.jpg$", path.name, re.I)
    if not match:
        return None, None
    return int(match.group(1)) / 100.0, int(match.group(2)) / 100.0


def normalize_hole(text):
    text = text.replace("煤柱帮侧顶孔", "煤柱侧顶孔")
    text = text.replace("工帮侧顶孔", "工帮侧顶孔")
    for name in ("煤柱侧顶孔", "工帮侧顶孔", "顶中孔", "煤柱帮孔", "工帮孔"):
        if name in text:
            return name
    return None


def resolve_hole_label(relative, current_hole):
    source_distance = int(re.search(r"\d+", relative.parts[0]).group())
    folder_name = relative.parts[1]
    override = HOLE_PATH_OVERRIDES.get((source_distance, folder_name))
    if override:
        return override, "author_confirmed_path_override"
    folder_hole = normalize_hole(folder_name)
    file_hole = normalize_hole(relative.name)
    if folder_hole and current_hole and folder_hole == current_hole:
        return folder_hole, "word_heading_and_folder"
    if folder_hole:
        return folder_hole, "folder"
    if current_hole:
        return current_hole, "word_heading"
    if file_hole:
        return file_hole, "filename"
    raise ValueError(f"Cannot resolve borehole position for {relative}")


def parse_heading(text):
    match = re.search(r"(\d+)米", text)
    if not match:
        return None
    hole = normalize_hole(text)
    if hole is None:
        return None
    return int(match.group(1)), hole


def text_of(paragraph):
    return "".join(node.text or "" for node in paragraph.findall(".//w:t", NS))


def get_position(box, child):
    node = box.find(f"./wp:{child}/wp:posOffset", NS)
    return int(node.text) if node is not None else 0


def get_extent(box):
    node = box.find("./wp:extent", NS)
    if node is None:
        return 0, 0
    return int(node.attrib["cx"]), int(node.attrib["cy"])


def shape_color(shape):
    node = shape.find(".//a:solidFill/a:srgbClr", NS)
    return node.attrib.get("val", "") if node is not None else ""


def union_length(intervals):
    intervals = sorted((min(a, b), max(a, b)) for a, b in intervals if b > a)
    if not intervals:
        return 0.0, None, None
    total = 0.0
    start, end = intervals[0]
    for a, b in intervals[1:]:
        if a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    total += end - start
    return total, intervals[0][0], intervals[-1][1]


def main():
    originals = sorted(ROOT.rglob("*.jpg"))
    original_features = [feature(path.read_bytes()) for path in originals]
    original_by_hash = {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in originals}

    with zipfile.ZipFile(DOCX) as archive:
        relationships = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        rel_targets = {node.attrib["Id"]: node.attrib["Target"] for node in relationships}
        body = ET.fromstring(archive.read("word/document.xml"))
        paragraphs = body.findall(".//w:body/w:p", NS)

        current = {"distance_m": None, "hole": None}
        rows = []
        text_rows = []
        image_map = {}
        image_rows = []
        hole_ends = defaultdict(float)

        for paragraph_index, paragraph in enumerate(paragraphs):
            text = text_of(paragraph)
            heading = parse_heading(text)
            if heading:
                current = {"distance_m": heading[0], "hole": heading[1]}
            elif text and normalize_hole(text) and current["distance_m"] is not None:
                current["hole"] = normalize_hole(text)
            if text and current["distance_m"] is not None and not heading:
                text_rows.append({
                    "paragraph_index": paragraph_index,
                    "distance_m": current["distance_m"],
                    "hole": current["hole"],
                    "text": text,
                })

            drawings = paragraph.findall(".//w:drawing", NS)
            image_drawings = []
            shape_drawings = []
            for drawing in drawings:
                blip = drawing.find(".//a:blip", NS)
                shape = drawing.find(".//wps:wsp", NS)
                if blip is not None:
                    rid = blip.attrib.get(RID)
                    target = rel_targets.get(rid, "")
                    image_drawings.append((drawing, rid, target))
                if shape is not None:
                    shape_drawings.append((drawing, shape))

            matched_images = []
            for image_index, (drawing, rid, target) in enumerate(image_drawings):
                data = archive.read("word/" + target if not target.startswith("word/") else target)
                digest = hashlib.sha256(data).hexdigest()
                if digest in original_by_hash:
                    original = original_by_hash[digest]
                    distance = 0.0
                    second_best_gap = None
                else:
                    f = feature(data)
                    scores = [float(np.mean(np.abs(f - candidate))) for candidate in original_features]
                    order = np.argsort(scores)
                    best = int(order[0])
                    original = originals[best]
                    distance = scores[best]
                    second_best_gap = scores[int(order[1])] - scores[best]
                span, start = parse_file_range(original)
                if span is None:
                    raise ValueError(f"Unparseable borehole image range: {original}")
                relative = original.relative_to(ROOT)
                source_distance = int(re.search(r"\d+", relative.parts[0]).group())
                source_hole, label_source = resolve_hole_label(relative, current["hole"])
                box = drawing.find("./wp:inline", NS)
                if box is None:
                    box = drawing.find("./wp:anchor", NS)
                cx, cy = get_extent(box)
                if (cx, cy) != (DISPLAY_W, DISPLAY_H):
                    raise ValueError(f"Unexpected displayed image extent {(cx, cy)} for {relative}")
                matched = {
                    "paragraph_index": paragraph_index,
                    "image_index": image_index,
                    "rid": rid,
                    "media": target,
                    "original_file": str(original.relative_to(ROOT)),
                    "source_distance_m": source_distance,
                    "source_hole": source_hole,
                    "word_hole": current["hole"],
                    "folder_hole": normalize_hole(relative.parts[1]),
                    "filename_hole": normalize_hole(relative.name),
                    "hole_label_source": label_source,
                    "match_error": round(distance, 5),
                    "second_best_gap": round(second_best_gap, 5) if second_best_gap is not None else "",
                    "span_m": span,
                    "start_m": start,
                    "end_m": start + span,
                    "display_w": cx,
                    "display_h": cy,
                }
                matched_images.append(matched)
                image_rows.append(matched.copy())
                image_map[(paragraph_index, image_index)] = matched
                hole_ends[(source_distance, source_hole)] = max(
                    hole_ends[(source_distance, source_hole)], start + span
                )

            # Manual boxes are anchored over the three inline image columns.
            for shape_index, (drawing, shape) in enumerate(shape_drawings):
                if shape_color(shape).upper() != "EE0000":
                    continue
                box = drawing.find("./wp:anchor", NS)
                if box is None:
                    box = drawing.find("./wp:inline", NS)
                x = get_position(box, "positionH")
                y = get_position(box, "positionV")
                cx, cy = get_extent(box)
                center_x = x + cx / 2.0
                column = max(0, min(2, int(center_x // DISPLAY_W)))
                if column >= len(matched_images):
                    raise ValueError(
                        f"Annotation column {column} has no image in paragraph {paragraph_index}"
                    )
                image = matched_images[column]
                depth_start = image["start_m"] + max(0.0, y) / DISPLAY_H * image["span_m"]
                depth_end = image["start_m"] + max(0.0, y + cy) / DISPLAY_H * image["span_m"]
                depth_start = max(image["start_m"], min(image["end_m"], depth_start))
                depth_end = max(image["start_m"], min(image["end_m"], depth_end))
                rows.append({
                    "paragraph_index": paragraph_index,
                    "distance_m": image["source_distance_m"],
                    "hole": image["source_hole"],
                    "hole_label_source": image["hole_label_source"],
                    "shape_index": shape_index,
                    "media": image["media"],
                    "original_file": image["original_file"],
                    "image_index": column,
                    "shape_color": shape_color(shape),
                    "x_emu": round(x),
                    "y_emu": round(y),
                    "w_emu": round(cx),
                    "h_emu": round(cy),
                    "depth_start_m": round(depth_start, 4),
                    "depth_end_m": round(depth_end, 4),
                    "depth_length_m": round(max(0.0, depth_end - depth_start), 4),
                })

    fields = list(rows[0]) if rows else []
    with (OUT / "manual_annotations.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (OUT / "word_text_annotations.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(text_rows[0]))
        writer.writeheader()
        writer.writerows(text_rows)
    image_fields = list(image_rows[0]) if image_rows else []
    with (OUT / "image_match_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=image_fields)
        writer.writeheader()
        writer.writerows(image_rows)

    grouped = defaultdict(list)
    for row in rows:
        key = (row["distance_m"], row["hole"])
        grouped[key].append((row["depth_start_m"], row["depth_end_m"]))
    summaries = []
    for key, intervals in sorted(grouped.items()):
        length, start, end = union_length(intervals)
        summaries.append({
            "distance_m": key[0],
            "hole": key[1],
            "n_boxes": len(intervals),
            "damage_interval_length_m": round(length, 4),
            "damage_depth_min_m": round(start, 4),
            "damage_depth_max_m": round(end, 4),
            "observed_end_m": round(hole_ends[key], 4),
            "damage_depth_coverage": round(length / hole_ends[key], 4) if hole_ends[key] else "",
        })
    with (OUT / "hole_damage_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    manifest = {
        "manifest_version": "2.0",
        "n_original_jpg": len(originals),
        "n_embedded_images": len(image_rows),
        "n_boxes": len(rows),
        "n_hole_summaries": len(summaries),
        "file_range_overrides": FILE_RANGE_OVERRIDES,
        "hole_path_overrides": [
            {"distance_m": distance, "folder": folder, "hole": hole}
            for (distance, folder), hole in HOLE_PATH_OVERRIDES.items()
        ],
        "quality_checks": {
            "expected_original_jpg": 135,
            "expected_embedded_images": 135,
            "expected_red_boxes": 167,
            "expected_hole_summaries": 45,
        },
    }
    expected = manifest["quality_checks"]
    observed = {
        "expected_original_jpg": len(originals),
        "expected_embedded_images": len(image_rows),
        "expected_red_boxes": len(rows),
        "expected_hole_summaries": len(summaries),
    }
    if observed != expected:
        raise ValueError(f"Extraction completeness check failed: observed={observed}, expected={expected}")
    (OUT / "annotation_extraction_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"n_original_jpg": len(originals), "n_boxes": len(rows), "n_hole_summaries": len(summaries)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
