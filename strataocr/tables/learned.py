"""StrataTableNet: StrataOCR's learned, span-aware table structure model (Track A, random init) — T-038.

Idea (split-and-merge, implemented from scratch): for a table crop the network predicts two separator maps:
  channel 0 — horizontal row separators, channel 1 — vertical column separators.
Separators are drawn only where they really separate cells: they are *absent inside merged cells*, so the same
maps give the grid (projection peaks) and the spans (missing separator inside a cell band).
Unlike the ruling-line baseline (ADR-0016) it can learn whitespace separators of unruled tables.

Geometry: crop = table box + margin (≈ one median text height, as the baseline), resized so the long side is
``input_long_side`` and padded to /32. Output stride 2.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from strataocr.core.device import detect_device
from strataocr.core.errors import ProvenanceError, ValidationFailed
from strataocr.detection.model import ResBlock, _conv_bn
from strataocr.registry.checkpoint import load_artifact
from strataocr.tables.structure import Cell, TableStructure

ARCHITECTURE_NAME = "strata-table-split"
ARCHITECTURE_VERSION = "0.1.0"
INIT_METHOD = "random"
INIT_DETAIL = "kaiming_normal(conv, fan_out, relu); BN gamma=1 beta=0; head normal(0.01), bias -2"
STRUCTURE_VERSION = "table-structure-learned-v0.2"  # v0.2: empty-edge-band removal, present_thr 0.5 (validation sweep)
OUTPUT_STRIDE = 2
INPUT_MULTIPLE = 32
EDGE_BAND_MED_H = 1.5  # max width (in median text heights) of an empty edge band treated as frame response


@dataclass
class TableNetConfig:
    channels: list[int] = field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    input_long_side: int = 512
    separator_px: float = 4.0  # target band thickness in resized-input pixels

    def to_dict(self) -> dict:
        return {"architecture": ARCHITECTURE_NAME, "architecture_version": ARCHITECTURE_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> TableNetConfig:
        d = dict(d)
        if d.pop("architecture", ARCHITECTURE_NAME) != ARCHITECTURE_NAME:
            raise ValueError("unsupported table architecture")
        ver = d.pop("architecture_version", ARCHITECTURE_VERSION)
        if ver.split(".")[0] != ARCHITECTURE_VERSION.split(".")[0]:
            raise ValueError(f"incompatible table architecture version {ver}")
        return cls(**d)


class StrataTableNet(nn.Module):
    def __init__(self, cfg: TableNetConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or TableNetConfig()
        c1, c2, c3, c4, c5 = cfg.channels
        self.stem = nn.Sequential(_conv_bn(1, c1, 3, 2), _conv_bn(c1, c1))
        self.s2 = nn.Sequential(ResBlock(c1, c2, 2), ResBlock(c2, c2))
        self.s3 = nn.Sequential(ResBlock(c2, c3, 2), ResBlock(c3, c3))
        self.s4 = nn.Sequential(ResBlock(c3, c4, 2), ResBlock(c4, c4))
        self.s5 = nn.Sequential(ResBlock(c4, c5, 2), ResBlock(c5, c5))
        f = cfg.fpn_channels
        self.lat = nn.ModuleList([nn.Conv2d(c, f, 1) for c in (c2, c3, c4, c5)])
        self.smooth = nn.ModuleList([_conv_bn(f, f) for _ in range(4)])
        self.fuse = _conv_bn(4 * f, f)
        # Long, thin context matters for separators: add row-wise and column-wise strip pooling.
        self.row_ctx = nn.Conv2d(f, f, (1, 9), padding=(0, 4))
        self.col_ctx = nn.Conv2d(f, f, (9, 1), padding=(4, 0))
        self.up = nn.Sequential(nn.ConvTranspose2d(f, f // 2, 2, 2), nn.BatchNorm2d(f // 2), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(f // 2, 2, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        assert self.head.bias is not None
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits (B, 2, H/2, W/2): channel 0 = row separators, channel 1 = column separators."""
        if x.shape[-1] % INPUT_MULTIPLE or x.shape[-2] % INPUT_MULTIPLE:
            raise ValueError(f"input H and W must be multiples of {INPUT_MULTIPLE}")
        c2 = self.s2(self.stem(x))
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        feats = [lat(c) for lat, c in zip(self.lat, (c2, c3, c4, c5), strict=True)]
        for i in range(3, 0, -1):
            feats[i - 1] = feats[i - 1] + F.interpolate(feats[i], size=feats[i - 1].shape[-2:], mode="nearest")
        size = feats[0].shape[-2:]
        outs = [F.interpolate(s(p), size=size, mode="bilinear", align_corners=False) if i else s(p)
                for i, (s, p) in enumerate(zip(self.smooth, feats, strict=True))]
        x = self.fuse(torch.cat(outs, dim=1))
        row = self.row_ctx(x.mean(dim=3, keepdim=True).expand_as(x)) + self.row_ctx(x)
        col = self.col_ctx(x.mean(dim=2, keepdim=True).expand_as(x)) + self.col_ctx(x)
        return self.head(self.up(F.relu(x + row + col)))


# ------------------------------------------------------------------ geometry shared by training and inference
def crop_geometry(gray_shape: tuple[int, int], box, word_boxes) -> tuple[tuple[int, int, int, int], float]:
    """Crop box (x0, y0, x1, y1) with the baseline's margin, and the median word height."""
    med_h = float(np.median([b[3] - b[1] for b in word_boxes])) if len(word_boxes) else 10.0
    margin = max(3, int(round(med_h)))
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = gray_shape
    return (max(0, x0 - margin), max(0, y0 - margin), min(w, x1 + margin), min(h, y1 + margin)), med_h


def prepare_crop(gray: np.ndarray, crop: tuple[int, int, int, int], long_side: int) -> tuple[np.ndarray, float]:
    x0, y0, x1, y1 = crop
    img = gray[y0:y1, x0:x1]
    if img.size == 0 or min(img.shape) < 8:
        raise ValidationFailed("table region too small")
    s = long_side / max(img.shape)
    nw, nh = max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    ph, pw = math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE, math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE
    out = np.ones((ph, pw), np.float32)
    out[:nh, :nw] = img.astype(np.float32) / 255.0
    return out, s


def separator_targets(cells: dict[tuple[int, int], tuple[float, float, float, float, int, int]],
                      crop: tuple[int, int, int, int], scale: float, out_shape: tuple[int, int],
                      band_px: float) -> np.ndarray:
    """cells: (row, col) -> (x0, y0, x1, y1, row_span, col_span) in page pixels.
    Returns (2, H/2, W/2) float targets: row separators (horizontal bands) and column separators."""
    h, w = out_shape[0] // OUTPUT_STRIDE, out_shape[1] // OUTPUT_STRIDE
    t = np.zeros((2, h, w), np.uint8)
    f = scale / OUTPUT_STRIDE
    half = max(1, int(round(band_px / OUTPUT_STRIDE / 2)))
    cx0, cy0 = crop[0], crop[1]
    n_rows = max(rr + rrs for (rr, _), (_, _, _, _, rrs, _) in cells.items())
    n_cols = max(cc + ccs for (_, cc), (_, _, _, _, _, ccs) in cells.items())
    for (r, c), (x0, y0, x1, y1, rs, cs) in cells.items():
        # A cell's bottom edge separates it from the next row; its right edge from the next column. Edges of the
        # table frame (last row / column) are not separators. Drawing per cell edge keeps separators out of
        # merged cells automatically.
        X0, X1 = (x0 - cx0) * f, (x1 - cx0) * f
        Y0, Y1 = (y0 - cy0) * f, (y1 - cy0) * f
        if r + rs < n_rows:
            yy = int(round(Y1))
            cv2.rectangle(t[0], (int(X0), yy - half), (int(X1), yy + half), 1, -1)
        if c + cs < n_cols:
            xx = int(round(X1))
            cv2.rectangle(t[1], (xx - half, int(Y0)), (xx + half, int(Y1)), 1, -1)
    return t.astype(np.float32)


def separator_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pos = target.sum()
    neg = target.numel() - pos
    w = torch.where(target > 0.5, (neg / pos.clamp(min=1.0)).clamp(max=50.0), torch.ones_like(target))
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=w)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum(dim=(0, 2, 3)) + 1) / (p.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3)) + 1)
    return bce + dice.mean()


# ------------------------------------------------------------------ postprocessing
def _peaks(profile: np.ndarray, thr: float, min_gap: int) -> list[float]:
    on = profile > thr
    out, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            seg = profile[start:i]
            out.append(start + float(np.argmax(seg)))
            start = None
    merged: list[float] = []
    for p in out:
        if merged and p - merged[-1] < min_gap:
            continue
        merged.append(p)
    return merged


def _drop_empty_edges(seps: list[float], centres: list[float], max_band: float) -> list[float]:
    """seps = [start, inner..., end]; remove the inner separator next to a *narrow* (< max_band) edge band without
    any word centre. Wide empty edge bands are real empty rows/columns and are kept."""
    if not centres:
        return seps
    seps = list(seps)
    while len(seps) > 2 and seps[1] - seps[0] < max_band and not any(seps[0] <= c < seps[1] for c in centres):
        del seps[1]
    while len(seps) > 2 and seps[-1] - seps[-2] < max_band and not any(seps[-2] <= c < seps[-1] for c in centres):
        del seps[-2]
    return seps


def structure_from_maps(probs: np.ndarray, crop: tuple[int, int, int, int], scale: float, word_boxes, word_texts,
                        med_h: float, thr: float = 0.35, present_thr: float = 0.5) -> TableStructure:
    """probs: (2, h, w) sigmoid maps at OUTPUT_STRIDE of the resized crop."""
    from strataocr.pipeline.reading_order import Box, group_lines

    f = OUTPUT_STRIDE / scale  # output px -> page px
    cx0, cy0, cx1, cy1 = crop
    h_out = int(math.ceil((cy1 - cy0) * scale / OUTPUT_STRIDE))
    w_out = int(math.ceil((cx1 - cx0) * scale / OUTPUT_STRIDE))
    rowm, colm = probs[0, :h_out, :w_out], probs[1, :h_out, :w_out]
    # 90th percentile across the other axis: robust to separators interrupted by merged cells.
    row_prof = np.percentile(rowm, 90, axis=1)
    col_prof = np.percentile(colm, 90, axis=0)
    min_gap = max(2, int(0.6 * med_h * scale / OUTPUT_STRIDE))
    rows = [0.0, *_peaks(row_prof, thr, min_gap), float(h_out)]
    cols = [0.0, *_peaks(col_prof, thr, min_gap), float(w_out)]
    # A separator response on the table frame (outer ruling line) would open an empty edge row/column; an edge
    # band that contains no word centre is not a row/column (found on validation: rows over-counted by exactly 1).
    ycs = [((b[1] + b[3]) / 2 - cy0) / f for b in word_boxes]
    xcs = [((b[0] + b[2]) / 2 - cx0) / f for b in word_boxes]
    edge = EDGE_BAND_MED_H * med_h * scale / OUTPUT_STRIDE  # crop margin is ~1 median text height
    rows, cols = _drop_empty_edges(rows, ycs, edge), _drop_empty_edges(cols, xcs, edge)
    n_rows, n_cols = len(rows) - 1, len(cols) - 1
    # Union-find merge of grid cells where the separator between them is absent inside the shared band.
    parent = list(range(n_rows * n_cols))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    band = 2
    for r in range(n_rows):
        ya, yb = int(rows[r]) + band, max(int(rows[r]) + band + 1, int(rows[r + 1]) - band)
        for c in range(n_cols - 1):
            x = int(round(cols[c + 1]))
            seg = colm[ya:yb, max(0, x - 2) : x + 3]
            if seg.size and float(seg.max(axis=1).mean()) < present_thr:
                union(r * n_cols + c, r * n_cols + c + 1)
    for c in range(n_cols):
        xa, xb = int(cols[c]) + band, max(int(cols[c]) + band + 1, int(cols[c + 1]) - band)
        for r in range(n_rows - 1):
            y = int(round(rows[r + 1]))
            seg = rowm[max(0, y - 2) : y + 3, xa:xb]
            if seg.size and float(seg.max(axis=0).mean()) < present_thr:
                union(r * n_cols + c, (r + 1) * n_cols + c)
    groups: dict[int, list[tuple[int, int]]] = {}
    for r in range(n_rows):
        for c in range(n_cols):
            groups.setdefault(find(r * n_cols + c), []).append((r, c))
    warnings: list[str] = ["learned_structure"]
    cells: list[Cell] = []
    for members in groups.values():
        rs_, cs_ = [m[0] for m in members], [m[1] for m in members]
        r0, r1, c0, c1 = min(rs_), max(rs_), min(cs_), max(cs_)
        if len(members) != (r1 - r0 + 1) * (c1 - c0 + 1):  # non-rectangular merge: keep atomic cells
            warnings.append("non_rectangular_merge_split")
            for r, c in members:
                cells.append(Cell(r, c, 1, 1, (cx0 + cols[c] * f, cy0 + rows[r] * f, cx0 + cols[c + 1] * f,
                                               cy0 + rows[r + 1] * f)))
            continue
        cells.append(Cell(r0, c0, r1 - r0 + 1, c1 - c0 + 1,
                          (cx0 + cols[c0] * f, cy0 + rows[r0] * f, cx0 + cols[c1 + 1] * f, cy0 + rows[r1 + 1] * f)))
    unassigned = 0
    for wi, (bx0, by0, bx1, by1) in enumerate(word_boxes):
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        hit = next((cl for cl in cells if cl.box[0] <= cx < cl.box[2] and cl.box[1] <= cy < cl.box[3]), None)
        if hit is None:
            unassigned += 1
        else:
            hit.word_indices.append(wi)
    for cl in cells:
        idx = cl.word_indices
        lines = group_lines([Box(*word_boxes[i]) for i in idx])
        lines.sort(key=lambda ln: ln.box.cy if ln.box else 0.0)
        cl.word_indices = [idx[k] for ln in lines for k in ln.word_indices]
        cl.text = " ".join(word_texts[i] for i in cl.word_indices)
    cells.sort(key=lambda cl: (cl.row, cl.col))
    if unassigned:
        warnings.append(f"{unassigned}_words_outside_cells")
    spans = any(cl.col_span > 1 or cl.row_span > 1 for cl in cells)
    if spans:
        warnings.append("merged_cells_present")
    return TableStructure((float(cx0), float(cy0), float(cx1), float(cy1)), n_rows, n_cols, cells, ruled=False,
                          csv_valid=not spans and unassigned == 0, warnings=warnings)


class TableStructureModel:
    def __init__(self, model: StrataTableNet, prov, device: str):
        self.model = model.eval()
        self.provenance = prov
        self.device = device

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> TableStructureModel:
        state, cfg, prov = load_artifact(artifact_dir)
        if prov.task != "table":
            raise ProvenanceError(f"artifact task is {prov.task}, expected table")
        model = StrataTableNet(TableNetConfig.from_dict(cfg))
        model.load_state_dict(state, strict=True)
        dev = detect_device(device).selected
        return cls(model.to(dev), prov, dev)

    @torch.no_grad()
    def recognize(self, gray, box, word_boxes, word_texts) -> TableStructure:
        crop, med_h = crop_geometry(gray.shape[:2], box, word_boxes)
        img, scale = prepare_crop(gray, crop, self.model.cfg.input_long_side)
        probs = torch.sigmoid(self.model(torch.from_numpy(img)[None, None].to(self.device)))[0].cpu().numpy()
        return structure_from_maps(probs, crop, scale, word_boxes, word_texts, med_h)

    def recognize_hybrid(self, gray, box, word_boxes, word_texts) -> TableStructure:
        """Rule-based reader when it finds a full ruling grid (its strongest case); learned model otherwise."""
        from strataocr.tables.structure import recognize_table

        try:
            s = recognize_table(gray, box, word_boxes, word_texts)
            if s.ruled:
                return s
        except ValidationFailed:
            pass
        s = self.recognize(gray, box, word_boxes, word_texts)
        s.warnings.append("hybrid_unruled_route")
        return s


_CELL_RE = __import__("re").compile(r"^(t\d+)-r(\d+)-c(\d+)-rs(\d+)-cs(\d+)$")


def gt_cell_boxes(record, table_id: str, matrix=None) -> dict:
    """(row, col) -> (x0, y0, x1, y1, row_span, col_span) from ``table_cell`` regions (page px, optionally deskewed)."""
    out = {}
    for g in record.regions:
        if g.level != "block" or g.category != "table_cell" or not g.group:
            continue
        m = _CELL_RE.match(g.group)
        if not m or m[1] != table_id:
            continue
        pts = np.asarray(g.polygon, np.float64)
        if matrix is not None:
            pts = cv2.transform(pts.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        out[(int(m[2]), int(m[3]))] = (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
                                       float(pts[:, 1].max()), int(m[4]), int(m[5]))
    return out
