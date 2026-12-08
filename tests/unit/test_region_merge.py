"""Merging overlapping layout regions before lines join them (ADR-0031)."""

import pytest

from strataocr.pipeline.ocr import PipelineConfig, _check_config, pipeline_config_with
from strataocr.pipeline.reading_order import MERGE_TYPES, Box, assemble_blocks, merge_overlapping_regions

H = 14


def _lines(n: int, y0: float = 100.0) -> list[Box]:
    return [Box(50, y0 + i * 20, 600, y0 + i * 20 + H) for i in range(n)]


def test_interleaved_paragraph_and_list_become_one_region():
    # The model alternated labels over neighbouring bands: both boxes span all eight lines.
    regions = [("paragraph", 0.6, Box(40, 95, 610, 260)), ("list", 0.7, Box(45, 110, 560, 275))]
    out = merge_overlapping_regions(regions, 0.5)
    assert out is not None and len(out) == 1
    cat, score, box = out[0]
    assert cat == "paragraph"  # label of the larger box
    assert (box.x0, box.y0, box.x1, box.y1) == (40, 95, 610, 275)
    assert 0.6 < score < 0.7


def test_reading_order_no_longer_interleaves_the_two_regions():
    lines = _lines(8)
    # paragraph component covers lines 0, 2, 4, 6 and list component lines 1, 3, 5, 7: their boxes overlap
    regions = [("paragraph", 0.6, Box(45, 98, 605, 236)), ("list", 0.6, Box(45, 118, 605, 256))]
    split = assemble_blocks(lines, H, regions, col_gap=0.5)
    assert len(split) == 2  # before: each region took half of the lines
    merged = assemble_blocks(lines, H, merge_overlapping_regions(regions, 0.5), col_gap=0.5)
    assert len(merged) == 1 and merged[0].lines == list(range(8))


def test_figures_tables_and_distant_regions_are_kept():
    regions = [("figure", 0.9, Box(0, 0, 300, 300)), ("paragraph", 0.9, Box(10, 10, 290, 290)),
               ("table", 0.9, Box(0, 400, 300, 600)), ("list", 0.9, Box(5, 405, 295, 595)),
               ("paragraph", 0.9, Box(400, 0, 700, 300))]
    assert merge_overlapping_regions(regions, 0.5) == regions


def test_small_overlap_is_not_merged_and_threshold_matters():
    a, b = ("paragraph", 0.8, Box(0, 0, 100, 100)), ("paragraph", 0.8, Box(0, 60, 100, 160))  # 40 % overlap
    assert len(merge_overlapping_regions([a, b], 0.5)) == 2
    assert len(merge_overlapping_regions([a, b], 0.3)) == 1


def test_merging_repeats_when_a_union_reaches_another_region():
    regions = [("paragraph", 0.8, Box(0, 0, 100, 100)), ("list", 0.8, Box(0, 50, 100, 150)),
               ("paragraph", 0.8, Box(0, 120, 100, 220))]
    # third box overlaps the first two's union (0..150) by 30 of its 100 px height
    out = merge_overlapping_regions(regions, 0.3)
    assert out is not None and len(out) == 1 and out[0][2].y1 == 220


def test_types_body_and_text():
    regions = [("heading", 0.8, Box(0, 0, 400, 30)), ("paragraph", 0.8, Box(0, 5, 400, 200))]
    assert len(merge_overlapping_regions(regions, 0.5, MERGE_TYPES["body"])) == 2
    assert len(merge_overlapping_regions(regions, 0.5, MERGE_TYPES["text"])) == 1


def test_empty_and_order_are_stable():
    assert merge_overlapping_regions(None, 0.5) is None
    assert merge_overlapping_regions([], 0.5) == []
    regions = [("caption", 0.5, Box(0, 0, 10, 10)), ("paragraph", 0.8, Box(0, 20, 100, 100)),
               ("list", 0.8, Box(0, 30, 100, 90))]
    out = merge_overlapping_regions(regions, 0.5)
    assert out is not None and [r[0] for r in out] == ["caption", "paragraph"]


def test_pipeline_settings():
    cfg = PipelineConfig()
    assert (cfg.region_merge_overlap, cfg.region_merge_types, cfg.region_merge_line_share) == (0.5, "text", 0.25)
    off = pipeline_config_with({"region_merge_overlap": None, "region_merge_line_share": None})
    assert off.region_merge_overlap is None and off.region_merge_line_share is None
    on = pipeline_config_with({"region_merge_overlap": 0.5, "region_merge_types": "text"})
    assert (on.region_merge_overlap, on.region_merge_types) == (0.5, "text")
    _check_config(on)
    with pytest.raises(ValueError, match="region_merge_types"):
        _check_config(pipeline_config_with({"region_merge_types": "everything"}))


def test_regions_splitting_centred_lines_down_the_middle_are_merged():
    from strataocr.pipeline.reading_order import merge_regions_sharing_lines

    # centred lines of varying width; the model labelled the left half "list" and the right half "paragraph", so
    # lines reaching further left join the list and the others the paragraph
    lines = [Box(250, 100 + i * 20, 450, 114 + i * 20) if i % 2 == 0 else Box(350, 100 + i * 20, 600, 114 + i * 20)
             for i in range(6)]
    regions = [("list", 0.9, Box(245, 95, 410, 220)), ("paragraph", 0.9, Box(390, 95, 630, 220))]
    assert merge_overlapping_regions(regions, 0.5) == regions  # the boxes hardly overlap
    before = assemble_blocks(lines, H, regions, col_gap=0.5)
    assert sum(len(u.lines) for u in before) == 6 and len(before) == 2
    merged = merge_regions_sharing_lines(lines, regions, 0.25)
    assert merged is not None and len(merged) == 1 and merged[0][0] == "paragraph"
    after = assemble_blocks(lines, H, merged, col_gap=0.5)
    assert len(after) == 1 and after[0].lines == list(range(6))


def test_real_columns_share_no_line_and_stay_apart():
    from strataocr.pipeline.reading_order import merge_regions_sharing_lines

    left = [Box(0, 100 + i * 20, 400, 114 + i * 20) for i in range(6)]
    right = [Box(420, 100 + i * 20, 820, 114 + i * 20) for i in range(6)]
    regions = [("paragraph", 0.9, Box(0, 95, 405, 220)), ("paragraph", 0.9, Box(415, 95, 825, 220)),
               ("figure", 0.9, Box(0, 300, 800, 500))]
    assert merge_regions_sharing_lines(left + right, regions, 0.25) == regions
    assert merge_regions_sharing_lines([], regions, 0.25) == regions
    assert merge_regions_sharing_lines(left, None, 0.25) is None
