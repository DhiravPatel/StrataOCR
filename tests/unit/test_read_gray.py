"""Reading dataset images while the computer has no open files left (R-93)."""

import builtins
import errno

import cv2
import numpy as np
import pytest

from strataocr.core.errors import InputRejected
from strataocr.preprocessing import input as reading


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "line-7.png"
    pixels = np.arange(600, dtype=np.uint8).reshape(20, 30)
    cv2.imwrite(str(path), pixels)
    return path, pixels


@pytest.fixture
def waits(monkeypatch):
    done = []
    monkeypatch.setattr(reading.time, "sleep", done.append)
    return done


def shortage(monkeypatch, code, failures):
    """``cv2.imread`` fails as it does then, and the next ``failures`` attempts to open a file too."""
    left, tries, real_open = [failures], [0], builtins.open
    monkeypatch.setattr(cv2, "imread", lambda *a: None)

    def busy(*args, **kwargs):
        tries[0] += 1
        if left[0] > 0:
            left[0] -= 1
            raise OSError(code, "Too many open files in system")
        return real_open(*args, **kwargs)

    monkeypatch.setattr(reading, "open", busy, raising=False)
    return tries


@pytest.mark.parametrize("code", [errno.ENFILE, errno.EMFILE])
def test_waits_until_files_can_be_opened_again(monkeypatch, image, waits, code):
    path, pixels = image
    shortage(monkeypatch, code, 3)
    assert np.array_equal(reading.read_gray(path), pixels)
    assert waits == [0.5, 1, 2]


def test_gives_up_after_about_two_minutes_and_says_why(monkeypatch, image, waits):
    tries = shortage(monkeypatch, errno.ENFILE, 1000)
    with pytest.raises(InputRejected, match=r"cannot read image line-7\.png: Too many open files"):
        reading.read_gray(image[0])
    assert 100 < sum(waits) < 180 and tries[0] == len(waits) + 1


def test_other_faults_are_not_waited_for(monkeypatch, image, waits, tmp_path):
    with pytest.raises(InputRejected, match=r"cannot read image gone\.png: No such file"):
        reading.read_gray(tmp_path / "gone.png")
    for name, data in (("empty.png", b""), ("damaged.png", image[0].read_bytes()[:40])):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(InputRejected, match=f"cannot decode image {name}"):
            reading.read_gray(tmp_path / name)
    shortage(monkeypatch, errno.EACCES, 1)
    with pytest.raises(InputRejected, match="cannot read image"):
        reading.read_gray(image[0])
    assert waits == []


def test_reads_the_same_pixels_as_before(image, waits):
    assert np.array_equal(reading.read_gray(image[0]), cv2.imread(str(image[0]), cv2.IMREAD_GRAYSCALE))
    assert np.array_equal(reading.read_gray(str(image[0])), image[1]) and waits == []
