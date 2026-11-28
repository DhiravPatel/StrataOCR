"""StrataTableNet (T-038): shapes, gradients, span-aware targets and the target -> structure round trip."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from strataocr.tables.learned import (
    OUTPUT_STRIDE,
    StrataTableNet,
    TableNetConfig,
    crop_geometry,
    prepare_crop,
    separator_loss,
    separator_targets,
    structure_from_maps,
)

# 3x3 table, 300x150 px; header cell (0,0) spans two columns, cell (1,2) spans two rows.
CELLS = {
    (0, 0): (0, 0, 200, 50, 1, 2), (0, 2): (200, 0, 300, 50, 1, 1),
    (1, 0): (0, 50, 100, 100, 1, 1), (1, 1): (100, 50, 200, 100, 1, 1), (1, 2): (200, 50, 300, 150, 2, 1),
    (2, 0): (0, 100, 100, 150, 1, 1), (2, 1): (100, 100, 200, 150, 1, 1),
}
CROP = (0, 0, 300, 150)
SHAPE = (160, 320)  # padded to /32


def _words():
    boxes, texts = [], []
    for (r, c), (x0, y0, x1, y1, _, _) in sorted(CELLS.items()):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        boxes.append((cx - 15, cy - 6, cx + 15, cy + 6))
        texts.append(f"r{r}c{c}")
    return boxes, texts


def test_forward_shape_and_gradients():
    torch.manual_seed(0)
    net = StrataTableNet(TableNetConfig(channels=[8, 16, 24, 32, 40], fpn_channels=16))
    x = torch.rand(2, 1, 64, 96, requires_grad=False)
    y = net(x)
    assert y.shape == (2, 2, 64 // OUTPUT_STRIDE, 96 // OUTPUT_STRIDE)
    loss = separator_loss(y, torch.zeros_like(y))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    with pytest.raises(ValueError):
        net(torch.rand(1, 1, 50, 96))


def test_config_round_trip_rejects_other_architecture():
    cfg = TableNetConfig(fpn_channels=32)
    assert TableNetConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        TableNetConfig.from_dict({**cfg.to_dict(), "architecture": "other"})
    with pytest.raises(ValueError):
        TableNetConfig.from_dict({**cfg.to_dict(), "architecture_version": "9.0.0"})


def test_targets_exclude_frame_and_merged_cell_interiors():
    t = separator_targets(CELLS, CROP, 1.0, SHAPE, band_px=4.0)
    assert t.shape == (2, SHAPE[0] // 2, SHAPE[1] // 2)
    row, col = t[0], t[1]
    # Column separator at x=100 exists in rows 1-2 but not inside the spanning header (y < 50).
    assert col[35:45, 50].max() == 1 and col[5:20, 50].max() == 0
    # Row separator at y=100 exists under columns 0-1 but not inside the row-spanning cell (x > 200).
    assert row[50, 10:90].max() == 1 and row[50, 110:145].max() == 0
    # No separators on the table frame (right edge x=300 -> 150, bottom y=150 -> 75).
    assert col[:, 148:].max() == 0 and row[74:, :].max() == 0


def test_oracle_targets_reconstruct_structure_with_spans():
    probs = separator_targets(CELLS, CROP, 1.0, SHAPE, band_px=4.0)
    boxes, texts = _words()
    s = structure_from_maps(probs, CROP, 1.0, boxes, texts, med_h=12.0)
    assert (s.n_rows, s.n_cols) == (3, 3)
    got = {(c.row, c.col): (c.row_span, c.col_span, c.text) for c in s.cells}
    want = {k: (v[4], v[5], f"r{k[0]}c{k[1]}") for k, v in CELLS.items()}
    assert got == want
    assert "merged_cells_present" in s.warnings and not s.csv_valid
    assert not any(w.endswith("_words_outside_cells") for w in s.warnings)


def test_empty_maps_give_single_cell_and_never_invent_structure():
    boxes, texts = _words()
    s = structure_from_maps(np.zeros((2, 80, 160), np.float32), CROP, 1.0, boxes, texts, med_h=12.0)
    assert (s.n_rows, s.n_cols) == (1, 1) and len(s.cells) == 1
    assert len(s.cells[0].word_indices) == len(boxes)


def test_crop_geometry_and_prepare_crop():
    gray = np.full((200, 400), 255, np.uint8)
    crop, med_h = crop_geometry(gray.shape, (50, 40, 350, 160), [(0, 0, 10, 12), (0, 0, 10, 14)])
    assert med_h == 13.0 and crop == (37, 27, 363, 173)
    img, scale = prepare_crop(gray, crop, 256)
    assert img.shape[0] % 32 == 0 and img.shape[1] % 32 == 0 and img.max() <= 1.0
    assert abs(scale - 256 / 326) < 1e-9


def test_frame_response_does_not_open_an_empty_edge_row():
    """Regression (v0.1 over-counted rows by one): a separator on the table frame must not create an empty row."""
    probs = separator_targets(CELLS, CROP, 1.0, SHAPE, band_px=4.0)
    probs[0, 1:3, :150] = 1.0  # spurious horizontal response on the top frame line
    probs[0, 72:74, :150] = 1.0  # and on the bottom frame line
    boxes, texts = _words()
    s = structure_from_maps(probs, CROP, 1.0, boxes, texts, med_h=12.0)
    assert (s.n_rows, s.n_cols) == (3, 3)
    assert {(c.row, c.col): (c.row_span, c.col_span) for c in s.cells} == {k: (v[4], v[5]) for k, v in CELLS.items()}
