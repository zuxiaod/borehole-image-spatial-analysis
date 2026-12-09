# Input schema and provenance boundaries

The supplemental code does **not** contain confidential observations, annotations, images, source documents, or manuscript/reviewer files. The synthetic tests require none of them. A complete audit is restricted to the original fixed 9-distance × 5-position archive (45 holes, 135 strips, 167 rectangles); it is not a generic ingestion tool or independent scientific validation.

`--source-root` must contain the following **locally authorized** inputs:

```text
SOURCE/
  11512辅运巷沿空段窥视展开图.docx
  _code_repo_excluded_inputs/data/
    manual_annotations.csv
    image_match_manifest.csv
    hole_damage_summary.csv
  <original JPG files addressed by image_match_manifest.original_file>
```

CSV files accept a UTF-8 BOM. Coordinates are metres on the archived along-borehole axis, not surveyed vertical depth. Inputs are read only. The output directory must be separate from the original `analysis/` or `_code_repo_excluded_inputs/data/` folders. Outputs contain confidential derived observations and source paths when actual source data are provided; do not include them in the public code archive.

## Required CSV fields

| File | Required columns | Definition |
|---|---|---|
| `manual_annotations.csv` | `paragraph_index,distance_m,hole,hole_label_source,shape_index,media,original_file,image_index,shape_color,x_emu,y_emu,w_emu,h_emu,depth_start_m,depth_end_m,depth_length_m` | One historical red rectangle per row. Zero-based paragraph/image/shape indexes; shape index includes all Word shapes, not only red ones. EMU coordinates/extent match the DOCX drawing anchors. Endpoints are ordered and rounded to 0.0001 m. |
| `image_match_manifest.csv` | `paragraph_index,image_index,rid,media,original_file,source_distance_m,source_hole,word_hole,folder_hole,filename_hole,hole_label_source,match_error,second_best_gap,span_m,start_m,end_m,display_w,display_h` | One strip per row. Relative JPG path uses either Windows or POSIX separators. `rid` resolves through Word relationships; `media` identifies an embedded image. Span/start/end are archived file/ruler ranges; displayed size is 2,062,800 × 7,200,000 EMU. Feature MAE and second-best gap are content-match diagnostics, not accuracy estimates. |
| `hole_damage_summary.csv` | `distance_m,hole,n_boxes,damage_interval_length_m,damage_depth_min_m,damage_depth_max_m,observed_end_m,damage_depth_coverage` | One hole per distance-position cell. `damage_depth_coverage` is a fraction, not percent. Used only to compare the old result with the independent recomputation. |

Distances: `10,20,30,40,50,60,100,200,300` m. Position codes: `顶中孔,工帮侧顶孔,工帮孔,煤柱侧顶孔,煤柱帮孔`. The runner checks completeness, unique records, contiguous strip ranges starting at zero, source image identity, Word geometry and segment bounds. The original archive's file-range correction for `100m煤柱侧顶孔_331_331 (2).jpg` is explicitly encoded as start 0 m, span 3.31 m; this is an archive-specific recorded correction, not a rule for other datasets.

## Optional comparison inputs

Additional CSVs below `_code_repo_excluded_inputs/data/`: `depth_occupancy.csv`, `stage4_common_depth_by_hole.csv`, `stage4_common_depth_by_distance.csv`, `distance_profile_statistics.csv`, `stage4_cutpoint_sensitivity.csv`. Their absence skips only the corresponding old-file comparison. `analysis/fig16_depth_band_statistics.csv` enables a depth-band comparison. Matching copies in `SOURCE/analysis/` are checked for byte identity if present.

`github_repo_borehole_analysis/src/borehole_analysis/core.py` is optional; if supplied, the runner diagnoses the original helper's extra terminal grid and reversed-interval behavior. It does not modify that repository.
