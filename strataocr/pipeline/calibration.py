"""Word confidence calibration (spec v2 §7.7, §14.4, ADR-0029).

Raw recognizer scores (mean max CTC posterior) are not probabilities. A calibration maps a word's raw score to the
probability that the word is read correctly, with logistic (Platt) scaling on the score's logit:
``p = sigmoid(a * logit(score) + b)``. Plain temperature scaling is the special case ``b = 0``; the bias is needed
because the scores are systematically over-confident on real pages (ADR-0029).

A calibration is only valid for the exact served configuration it was fitted on: the detector, recognizer, partners and
layout checkpoints and the pipeline settings (:func:`config_fingerprint`). The pipeline fills ``calibrated_confidence``
only when all of them match; otherwise the field stays ``null`` (never a guess).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_DIR = "calibration"
CALIBRATION_FILE = "word-calibration.json"
CALIBRATION_VERSION = "word-platt-v1"
_EPS = 1e-4
# Settings that do not change what is read or how it is scored: they never invalidate a calibration.
# The layout, column and region settings are not among them (they were until ADR-0045): they decide what a line and a
# table is, and with it which noise lines and edge marks are dropped and which words get a danda.
# tests/unit/test_calibration.py makes every new PipelineConfig field choose a side, because a forgotten one silently
# turns calibrated_confidence off in the served pipeline.
_FINGERPRINT_IGNORE = ("limits", "document_timeout_s", "rec_batch_size",
                       "join_line_ends",  # changes the running text only: words, lines and scores stay as printed
                       "use_partner", "max_partners")  # the partners used are compared by their checksums instead

# Optional stages added after a calibration was fitted: switched off (None or "") they read exactly as before, so they
# are left out and the stored calibration stays valid. Switched on, they count. A running pipeline has replaced
# word_counts "active" by the name of the set (or "" without one), so "active" only occurs in unused settings.
# join_line_ends and max_partners never count for a calibration. They are here as well for label-pages, which compares
# stored settings too.
_FINGERPRINT_OMIT_UNSET = ("vertical_min_aspect", "lm_weight", "word_counts", "lm_letters", "second_look_pad",
                           "second_look_max_score", "dark_ground_area", "strip_words", "join_line_ends",
                           "max_partners", "stray_mark_score", "loose_marks", "word_spaces", "drawn_rule_height",
                           "row_tall_words", "row_hole_white", "row_box_height")


def settings_in_use(settings: dict[str, Any]) -> dict[str, Any]:
    """Pipeline settings (``asdict`` of a PipelineConfig) without the optional stages above that are switched off, and
    without settings that only concern such a stage. What is left decides how pages are read."""
    d = {k: v for k, v in settings.items() if not (k in _FINGERPRINT_OMIT_UNSET and v in (None, "", "active"))}
    if "word_counts" not in d:
        d.pop("lm_letters", None)  # it only concerns words that are looked up in the counts
    if "lm_weight" not in d:
        d.pop("second_look_pad", None)  # only words the language model decides get a second look
        d.pop("strip_words", None)  # and only they are read from strips
    if "second_look_pad" not in d:
        d.pop("second_look_max_score", None)
    return d


def config_fingerprint(cfg: Any) -> str:
    """SHA-256 of the pipeline settings that affect recognition output and scores."""
    d = {k: v for k, v in settings_in_use(asdict(cfg)).items() if k not in _FINGERPRINT_IGNORE}
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _logit(s: np.ndarray) -> np.ndarray:
    s = np.clip(np.asarray(s, dtype=np.float64), _EPS, 1 - _EPS)
    return np.log(s / (1 - s))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))  # overflow-free


def _log_loss(feats: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> float:
    z = feats @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * float(w @ w))


def fit_platt(scores: np.ndarray, correct: np.ndarray, iters: int = 100) -> tuple[float, float]:
    """(a, b) minimising the log loss of ``sigmoid(a * logit(score) + b)`` against 0/1 labels.

    Real raw scores pile up near 1.0, which makes logit(score) nearly constant and the plain Newton system almost
    singular (a first fit diverged to a ~ 4e10, ADR-0029). So the feature is standardised, a small ridge is added, and
    every Newton step is damped by a backtracking line search that must lower the loss."""
    x = _logit(scores)
    y = np.asarray(correct, dtype=np.float64)
    if x.size == 0:
        raise ValueError("no samples to fit")
    mu, sd = float(x.mean()), float(x.std())
    sd = sd if sd > 1e-6 else 1.0
    feats = np.stack([(x - mu) / sd, np.ones_like(x)], axis=1)
    lam = 1e-4
    w = np.zeros(2)
    loss = _log_loss(feats, y, w, lam)
    n = len(y)
    for _ in range(iters):
        p = _sigmoid(feats @ w)
        grad = feats.T @ (p - y) / n + lam * w
        hess = (feats * (p * (1 - p))[:, None]).T @ feats / n + lam * np.eye(2)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while t > 1e-6:
            cand = w - t * step
            new = _log_loss(feats, y, cand, lam)
            if new <= loss:
                break
            t *= 0.5
        else:
            break
        w, improved = cand, loss - new
        loss = new
        if improved < 1e-12:
            break
    a_std, b_std = float(w[0]), float(w[1])
    return a_std / sd, b_std - a_std * mu / sd


def calibration_acceptable(a: float, b: float, raw_ece: float, calibrated_ece: float) -> list[str]:
    """Reasons a fitted calibration must NOT be installed (empty = acceptable). A calibration that does not reduce the
    calibration error on its own fit split, or whose parameters are not finite and moderate, is refused."""
    problems = []
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a) > 20 or abs(b) > 50:
        problems.append(f"parameters out of range (a={a:.4g}, b={b:.4g})")
    if a <= 0:
        problems.append("non-positive slope: higher raw scores would mean lower confidence")
    if not calibrated_ece < raw_ece:
        problems.append(f"does not reduce ECE on the fit split ({raw_ece:.4f} -> {calibrated_ece:.4f})")
    return problems


def apply_platt(scores: np.ndarray | float, a: float, b: float) -> np.ndarray:
    return _sigmoid(a * _logit(np.atleast_1d(scores)) + b)


def ece(probs: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins (weighted mean |accuracy - confidence|)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            total += m.sum() * abs(float(y[m].mean()) - float(p[m].mean()))
    return total / max(len(p), 1)


def brier(probs: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((np.asarray(probs, float) - np.asarray(correct, float)) ** 2))


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    detector_sha256: str
    recognizer_sha256: str
    config_fingerprint: str
    report_id: str

    def __call__(self, score: float) -> float:
        return round(float(apply_platt(score, self.a, self.b)[0]), 4)


def calibration_path(recognizer_dir: Path) -> Path:
    return Path(recognizer_dir) / CALIBRATION_DIR / CALIBRATION_FILE


def load_calibration(recognizer_dir: Path | None, detector_sha256: str, recognizer_sha256: str,
                     fingerprint: str, partner_sha256: str | None = None,
                     layout_sha256: str | None = None) -> Calibration | None:
    """The recognizer's calibration if it was fitted on exactly this detector, recognizer, partner
    recognizer, layout model (None: not used) and configuration. ``partner_sha256``: ``OCRPipeline.partners_sha256``,
    the checksum of the partner, or of all of them. Files written before the layout model was recorded
    do not say which one they were fitted with, so they are never used."""
    if recognizer_dir is None:
        return None
    path = calibration_path(recognizer_dir)
    if not path.is_file():
        return None
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
        fit = rep["fitted_on"]
        if (rep.get("version") != CALIBRATION_VERSION or fit["detector_sha256"] != detector_sha256
                or fit["recognizer_sha256"] != recognizer_sha256 or fit["config_fingerprint"] != fingerprint
                or fit.get("partner_sha256") != partner_sha256 or fit["layout_sha256"] != layout_sha256):
            return None
        return Calibration(float(rep["params"]["a"]), float(rep["params"]["b"]), detector_sha256, recognizer_sha256,
                           fingerprint, str(rep["report_id"]))
    except (KeyError, TypeError, ValueError):
        return None  # a damaged or foreign file never produces numbers
