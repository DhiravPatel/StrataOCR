"""Word boxes taller than wide: stretched into a wide crop (as RC6 was trained) or cut upright (T-096, T-099)."""

import numpy as np
import pytest

from strataocr.pipeline.ocr import _check_config, crop_word, pipeline_config_with, turned_by_crop

TALL = np.array([[50, 40], [80, 40], [80, 90], [50, 90]], np.float32)
WIDE = np.array([[50, 40], [110, 40], [110, 70], [50, 70]], np.float32)


def _tilted(poly: np.ndarray, deg: float) -> np.ndarray:
    import cv2

    c = poly.mean(axis=0)
    m = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), deg, 1.0)
    return cv2.transform(poly[None], m)[0].astype(np.float32)


def test_default_crop_is_unchanged_and_widens_tall_words():
    img = np.random.default_rng(0).integers(0, 255, (200, 200), dtype=np.uint8)
    assert crop_word(img, TALL, 0.15).shape[1] > crop_word(img, TALL, 0.15).shape[0]
    np.testing.assert_array_equal(crop_word(img, WIDE, 0.15), crop_word(img, WIDE, 0.15, upright=True))


def test_default_crop_stretches_tall_words_and_does_not_turn_them():
    """Pins what "rotate" really does (ADR-0034): the word's top stays on top, distorted into a wide image."""
    img = np.full((200, 200), 255, np.uint8)
    img[40:65, 50:80] = 0  # top half of TALL
    c = crop_word(img, TALL, 0.0, 0.0)
    assert c.shape == (30, 50) and c[:12].mean() < 20 and c[-12:].mean() > 235


def test_upright_crop_keeps_the_page_orientation():
    img = np.full((200, 200), 255, np.uint8)
    img[40:50, 50:60] = 0  # mark the word's top-left corner
    c = crop_word(img, TALL, 0.0, 0.0, upright=True)
    assert c.shape[0] > c.shape[1]
    assert c[:8, :8].mean() < 100 and c[-8:, -8:].mean() > 200


@pytest.mark.parametrize("deg", [-20.0, -5.0, 0.0, 5.0, 20.0])
def test_turned_only_for_tall_boxes_at_any_small_tilt(deg):
    assert turned_by_crop(_tilted(TALL, deg))
    assert not turned_by_crop(_tilted(WIDE, deg))


def test_setting_values():
    assert pipeline_config_with({}).tall_words == "upright"
    for mode in ("rotate", "upright", "best"):
        _check_config(pipeline_config_with({"tall_words": mode}))
    with pytest.raises(ValueError, match="tall_words"):
        _check_config(pipeline_config_with({"tall_words": "sideways"}))
