import cv2
import numpy as np
import pytest

from strataocr.core.errors import ValidationFailed
from strataocr.tables.structure import recognize_table, table_to_csv, table_to_html

COLS = [20, 120, 220, 320]
ROWS = [20, 60, 100, 140]


def _page(merge_first_row: bool = False, ruled: bool = True):
    img = np.full((200, 360), 255, np.uint8)
    words, texts = [], []
    if ruled:
        for y in ROWS:
            cv2.line(img, (COLS[0], y), (COLS[-1], y), 0, 1)
        for i, x in enumerate(COLS):
            if merge_first_row and i == 1:
                cv2.line(img, (x, ROWS[1]), (x, ROWS[-1]), 0, 1)  # separator missing inside row 0
            else:
                cv2.line(img, (x, ROWS[0]), (x, ROWS[-1]), 0, 1)
    for r in range(3):
        for c in range(3):
            if merge_first_row and r == 0 and c == 1:
                continue
            x0, y0 = COLS[c] + 10, ROWS[r] + 12
            cv2.rectangle(img, (x0, y0), (x0 + 40, y0 + 14), 0, -1)  # ink blob standing in for a word
            words.append((x0, y0, x0 + 40, y0 + 14))
            texts.append(f"<r{r}c{c}>")
    return img, words, texts


def test_ruled_grid():
    img, words, texts = _page()
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.ruled, t.csv_valid) == (3, 3, True, True)
    assert t.grid()[1][2] == "<r1c2>"
    assert "&lt;r0c0&gt;" in table_to_html(t)  # text is escaped
    assert table_to_csv(t).splitlines()[0] == "<r0c0>,<r0c1>,<r0c2>"


def test_merged_cell_detected_and_csv_refused():
    img, words, texts = _page(merge_first_row=True)
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    first = [c for c in t.cells if c.row == 0 and c.col == 0][0]
    assert first.col_span == 2 and not t.csv_valid and "merged_cells_present" in t.warnings
    assert 'colspan="2"' in table_to_html(t)
    with pytest.raises(ValidationFailed):
        table_to_csv(t)


def test_unruled_table_from_alignment():
    img, words, texts = _page(ruled=False)
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.ruled) == (3, 3, False)
    assert any("unruled" in w for w in t.warnings)
    assert t.grid()[2][0] == "<r2c0>"


# --- T-038: row spans, interrupted separators, shading bands --------------------------------------------------


def _grid_page(rowspan_col: int | None = None, fold_x: int | None = None):
    """3x3 ruled grid; optionally the horizontal separator between rows 1 and 2 is missing in ``rowspan_col``
    (a row span) and a shaded band like the generator's ``fold`` degradation crosses the table at ``fold_x``."""
    img = np.full((200, 360), 255, np.uint8)
    if fold_x is not None:  # adaptive thresholding turns both band edges into straight full-height "lines"
        img[:, fold_x : fold_x + 20] = 204
    for i, y in enumerate(ROWS):
        for c in range(3):
            if i == 2 and c == rowspan_col:
                continue
            cv2.line(img, (COLS[c], y), (COLS[c + 1], y), 0, 1)
    for x in COLS:
        cv2.line(img, (x, ROWS[0]), (x, ROWS[-1]), 0, 1)
    words, texts = [], []
    for r in range(3):
        for c in range(3):
            if rowspan_col is not None and r == 2 and c == rowspan_col:
                continue
            x0, y0 = COLS[c] + 10, ROWS[r] + 12
            cv2.rectangle(img, (x0, y0), (x0 + 40, y0 + 14), 0, -1)
            words.append((x0, y0, x0 + 40, y0 + 14))
            texts.append(f"<r{r}c{c}>")
    return img, words, texts


def test_row_span_detected_from_missing_horizontal_separator():
    img, words, texts = _grid_page(rowspan_col=1)
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.ruled) == (3, 3, True)
    spans = {(c.row, c.col): (c.row_span, c.col_span) for c in t.cells}
    assert spans[(1, 1)] == (2, 1) and (2, 1) not in spans
    assert all(v == (1, 1) for k, v in spans.items() if k != (1, 1))
    assert 'rowspan="2"' in table_to_html(t) and not t.csv_valid


def test_shading_band_edges_are_not_ruling_lines():
    img, words, texts = _grid_page(fold_x=180)  # v0.1 read 5 columns
    t = recognize_table(img, (30, 32, 310, 126), words, texts)
    assert (t.n_rows, t.n_cols, t.csv_valid) == (3, 3, True)


# --- T-038: synthetic table variety (generator ground truth + evaluation) ------------------------------------

from strataocr.synthetic.pages import PagesConfig, generate_pages, render_page  # noqa: E402
from strataocr.tables.evaluate import evaluate_table_structure, gt_tables  # noqa: E402
from strataocr.training.detection import load_page_records  # noqa: E402
from strataocr.training.layout import block_regions  # noqa: E402

_BASE = {
    "dataset": {"id": "tbl-test", "name": "t", "description": "t"},
    "languages": {"en": 2, "hi": 1},
    "workers": 1,
}


def _pages_cfg(out, **extra) -> PagesConfig:
    return PagesConfig.model_validate({**_BASE, "output_dir": str(out), **extra})


def test_table_flags_off_reproduce_existing_datasets_byte_for_byte(tmp_path):
    common = {"seed": 5, "layouts": {"table": 1, "invoice": 1}, "emit_blocks": True, "splits": {"train": 2}}
    a = generate_pages(_pages_cfg(tmp_path / "a", **common), overwrite=True)
    b = generate_pages(
        _pages_cfg(tmp_path / "b", **common, table_merge_probability=0.0, table_unruled_probability=0.0),
        overwrite=True,
    )
    ann_b = (b.parent / "train.jsonl").read_bytes()
    ann_a = (a.parent / "train.jsonl").read_bytes()
    assert ann_a == ann_b
    for img in sorted((a.parent / "images" / "train").iterdir()):
        assert img.read_bytes() == (b.parent / "images" / "train" / img.name).read_bytes()
    assert b"-rs1-cs1" not in ann_a and b'"tables"' not in ann_a  # no per-cell GT or table meta when off


def test_table_flags_do_not_change_non_table_layouts():
    """The new flags only draw extra random numbers inside table generation."""
    off = _pages_cfg("unused", seed=3, layouts={"paragraphs": 1, "letter": 1}, splits={"train": 1}).model_dump()
    on = {**off, "table_merge_probability": 0.9, "table_unruled_probability": 0.9}
    for i in range(2):
        img_a, reg_a, meta_a = render_page(off, 2, i)
        img_b, reg_b, meta_b = render_page(on, 2, i)
        assert np.array_equal(img_a, img_b) and reg_a == reg_b and meta_a == meta_b


@pytest.fixture(scope="module")
def merged_tables(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables") / "merged"
    cfg = _pages_cfg(
        out,
        seed=11,
        layouts={"table": 1},
        splits={"test": 3},
        emit_blocks=True,
        table_merge_probability=1.0,
        degradation_probability=0.0,
        geometric_probability=0.0,
    )
    return generate_pages(cfg, overwrite=True)


def test_generated_span_ground_truth_tiles_each_table(merged_tables):
    _, recs = load_page_records(merged_tables, "test")
    n_spans = 0
    for r in recs:
        meta = {t["id"]: t for t in r.meta["tables"]}
        tabs = gt_tables(r)
        assert set(tabs) == set(meta)
        for tid, t in tabs.items():
            assert meta[tid]["ruling"] == "full"  # unruled probability is 0
            assert (t["n_rows"], t["n_cols"]) == (meta[tid]["rows"], meta[tid]["cols"])
            cover = np.zeros((t["n_rows"], t["n_cols"]), int)
            for (row, col), (rs, cs) in t["cells"].items():
                cover[row : row + rs, col : col + cs] += 1
                n_spans += int(rs > 1 or cs > 1)
            assert (cover == 1).all()  # every grid slot belongs to exactly one cell
            assert {(row, col) for row, col, _ in t["words"]} <= set(t["cells"])  # words sit in anchor cells
        # layout training ignores per-cell regions; the table block itself is still there
        cats = [c for c, _, _ in block_regions(r, ["table", "title"])]
        assert "table" in cats and "table_cell" not in cats
        assert any(g.category == "table_cell" and g.order is None for g in r.regions if g.level == "block")
    assert n_spans > 0


def test_unruled_flag_and_span_evaluation(merged_tables, tmp_path):
    rep = evaluate_table_structure(merged_tables, "test")
    assert rep["tables"] > 0 and rep["gt_span_cells"] > 0
    for key in ("cell_structure_accuracy", "span_cell_recall", "table_structure_exact_accuracy", "breakdown"):
        assert key in rep
    assert set(rep["breakdown"]) >= {"ruled", "with_spans"}
    assert rep["breakdown"]["with_spans"]["span_cell_recall"] == rep["span_cell_recall"]
    unruled = generate_pages(
        _pages_cfg(
            tmp_path / "unruled",
            seed=12,
            layouts={"table": 1},
            splits={"test": 1},
            table_merge_probability=1.0,
            table_unruled_probability=1.0,
        ),
        overwrite=True,
    )
    _, recs = load_page_records(unruled, "test")
    for t in recs[0].meta["tables"]:
        assert t["ruling"] in ("header", "none") and t["spans"] == 0  # spans are only drawn in ruled tables
    rep = evaluate_table_structure(unruled, "test")
    assert set(rep["breakdown"]) & {"ruled", "with_spans"} == set()
    assert rep["breakdown"]["unruled"]["tables"] == rep["tables"]


# --- T-038: learned reader (StrataTableNet) wiring -----------------------------------------------------------

from strataocr.tables.learned import (  # noqa: E402
    StrataTableNet,
    TableNetConfig,
    TableStructureModel,
    crop_geometry,
    gt_cell_boxes,
    prepare_crop,
    separator_targets,
    structure_from_maps,
)


def _oracle(gray, box, word_boxes, word_texts, *, record, table_id, matrix):
    """GT separator maps through the learned postprocessing: bounds what a perfect network could score."""
    crop, med_h = crop_geometry(gray.shape[:2], box, word_boxes)
    img, scale = prepare_crop(gray, crop, 512)
    t = separator_targets(gt_cell_boxes(record, table_id, matrix), crop, scale, img.shape, 4.0)
    return structure_from_maps(t, crop, scale, word_boxes, word_texts, med_h)


_oracle.wants_record = True  # type: ignore[attr-defined]


def test_learned_postprocessing_reproduces_generated_spans_from_oracle_maps(merged_tables):
    rep = evaluate_table_structure(merged_tables, "test", structure_fn=_oracle)
    assert rep["tables"] > 0 and rep["gt_span_cells"] > 0 and rep["recognition_failures"] == 0
    assert rep["table_structure_exact_accuracy"] == 1.0 and rep["span_cell_recall"] == 1.0


def test_hybrid_reader_routes_ruled_grids_to_rules_and_the_rest_to_the_model():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = StrataTableNet(TableNetConfig(channels=[8, 16, 24, 32, 40], fpn_channels=16, input_long_side=256))
    model = TableStructureModel(net, None, "cpu")
    img, words, texts = _page()
    ruled = model.recognize_hybrid(img, (30, 32, 310, 126), words, texts)
    assert ruled.ruled and "hybrid_unruled_route" not in ruled.warnings
    img, words, texts = _page(ruled=False)
    learned = model.recognize_hybrid(img, (30, 32, 310, 126), words, texts)
    assert {"learned_structure", "hybrid_unruled_route"} <= set(learned.warnings) and not learned.ruled
    assert sum(len(c.word_indices) for c in learned.cells) <= len(words)


# --- T-047: varied unruled tables --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def varied_unruled(tmp_path_factory):
    out = tmp_path_factory.mktemp("tables") / "varied"
    cfg = _pages_cfg(
        out,
        seed=47,
        layouts={"table": 1, "invoice": 1},
        languages={"en": 1, "hi": 1},
        splits={"test": 6},
        emit_blocks=True,
        table_merge_probability=0.4,
        table_unruled_probability=1.0,
        table_unruled_variety=True,
        degradation_probability=0.0,
        geometric_probability=0.0,
    )
    return generate_pages(cfg, overwrite=True)


def test_varied_unruled_ground_truth_is_consistent(varied_unruled):
    from strataocr.tables.evaluate import UNRULED_STYLES

    _, recs = load_page_records(varied_unruled, "test")
    seen_styles, tags = set(), set()
    for r in recs:
        meta = {t["id"]: t for t in r.meta["tables"]}
        for tid, t in gt_tables(r).items():
            m = meta[tid]
            seen_styles.add(m["ruling"])
            assert m["ruling"] in UNRULED_STYLES and m["spans"] == 0
            assert (t["n_rows"], t["n_cols"]) == (m["rows"], m["cols"])
            assert len(t["cells"]) == m["rows"] * m["cols"] and all(v == (1, 1) for v in t["cells"].values())
            rows_with_text = {row for row, _, _ in t["words"]}
            cols_with_text = {col for _, col, _ in t["words"]}
            assert rows_with_text == set(range(m["rows"])) and cols_with_text == set(range(m["cols"]))
            boxes = gt_cell_boxes(r, tid)
            for row, col, g in t["words"]:  # the gutter-midpoint cell box contains each of its words' centres
                p = np.asarray(g.polygon)
                cx, cy = p[:, 0].mean(), p[:, 1].mean()
                x0, y0, x1, y1, _, _ = boxes[(row, col)]
                assert x0 <= cx <= x1 and y0 <= cy <= y1
            tags.update(t["variety"])
    assert len(seen_styles) >= 3 and tags >= {"aligned"}


def test_varied_unruled_oracle_maps_are_recoverable_and_reported(varied_unruled):
    rep = evaluate_table_structure(varied_unruled, "test", structure_fn=_oracle)
    assert rep["tables"] > 0 and rep["recognition_failures"] == 0
    assert rep["table_structure_exact_accuracy"] == 1.0  # a perfect network could get every table right
    assert rep["breakdown"]["unruled"]["tables"] == rep["tables"]
    assert any(k.startswith("unruled_") and k not in ("unruled_header", "unruled_none") for k in rep["breakdown"])


def test_variety_flag_needs_unruled_tables_to_change_output():
    """``table_unruled_variety`` only changes tables that are drawn unruled."""
    base = _pages_cfg("unused", seed=9, layouts={"table": 1}, splits={"train": 1}, table_merge_probability=0.5)
    off = base.model_dump()
    on = {**off, "table_unruled_variety": True}  # unruled probability is 0, so no table takes the new path
    img_a, reg_a, meta_a = render_page(off, 0, 0)
    img_b, reg_b, meta_b = render_page(on, 0, 0)
    assert np.array_equal(img_a, img_b) and reg_a == reg_b and meta_a == meta_b
