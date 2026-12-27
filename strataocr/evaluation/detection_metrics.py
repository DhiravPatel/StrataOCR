"""Detection metrics: one-to-one greedy IoU matching, precision / recall / F-score.

Protocol (docs/evaluation/detection-metrics.md): a prediction matches a ground-truth word if their
convex-polygon IoU >= threshold (default 0.5); pairs are matched greedily by descending IoU, each GT and
prediction at most once. Ground-truth regions marked ``ignore`` do not count as misses, and a prediction that lies
mostly (>= the same threshold) in them is not counted as wrong: one word may be covered by several ignore regions
(data/page_boxes.py). A "small" breakdown uses GT words with shorter side < 16 px.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from strataocr.detection.geometry import covered_share, polygon_iou, rect_of

SMALL_SIDE_PX = 16


@dataclass
class DetectionAccumulator:
    iou_threshold: float = 0.5
    tp: int = 0
    fp: int = 0
    fn: int = 0
    small_tp: int = 0
    small_gt: int = 0
    ious: list[float] = field(default_factory=list)

    def add(self, gts: list[np.ndarray], preds: list[np.ndarray], ignore: list[np.ndarray] | None = None) -> dict:
        """Accumulate one page; returns that page's counts (for per-sample results)."""
        pairs = []
        for i, g in enumerate(gts):
            gx0, gy0 = np.min(g, axis=0)
            gx1, gy1 = np.max(g, axis=0)
            for j, p in enumerate(preds):
                px0, py0 = np.min(p, axis=0)
                px1, py1 = np.max(p, axis=0)
                if px0 > gx1 or px1 < gx0 or py0 > gy1 or py1 < gy0:
                    continue
                iou = polygon_iou(g, p)
                if iou >= self.iou_threshold:
                    pairs.append((iou, i, j))
        pairs.sort(reverse=True)
        used_g, used_p = set(), set()
        for iou, i, j in pairs:
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            self.ious.append(iou)
        unmatched_preds = [j for j in range(len(preds)) if j not in used_p]
        if ignore:
            low, high = np.array([g.min(axis=0) for g in ignore]), np.array([g.max(axis=0) for g in ignore])
            unmatched_preds = [j for j in unmatched_preds if covered_share(preds[j], [
                ignore[k] for k in np.flatnonzero((low < preds[j].max(axis=0)).all(axis=1)
                                                  & (high > preds[j].min(axis=0)).all(axis=1))]) < self.iou_threshold]
        tp, fn, fp = len(used_g), len(gts) - len(used_g), len(unmatched_preds)
        small_gt = small_tp = 0
        for i, g in enumerate(gts):
            (_, _), (w, h), _ = rect_of(g)
            if min(w, h) < SMALL_SIDE_PX:
                small_gt += 1
                small_tp += int(i in used_g)
        self.tp += tp
        self.fn += fn
        self.fp += fp
        self.small_gt += small_gt
        self.small_tp += small_tp
        return {"tp": tp, "fp": fp, "fn": fn, "small_tp": small_tp, "small_gt": small_gt}

    def result(self) -> dict:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {
            "iou_threshold": self.iou_threshold,
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f_score": round(f, 6),
            "true_positives": self.tp,
            "false_positives": self.fp,
            "false_negatives": self.fn,
            "mean_matched_iou": round(float(np.mean(self.ious)), 6) if self.ious else None,
            "small_text_recall": round(self.small_tp / self.small_gt, 6) if self.small_gt else None,
            "small_text_gt": self.small_gt,
        }
