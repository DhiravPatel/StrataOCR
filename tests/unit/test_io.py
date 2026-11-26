import pytest

from strataocr.core.errors import InputRejected
from strataocr.core.io import atomic_write_json, atomic_write_text, safe_join


@pytest.mark.parametrize("rel", ["../x", "a/../../x", "/etc/passwd", "a/../../../etc"])
def test_safe_join_rejects_traversal(tmp_path, rel):
    with pytest.raises(InputRejected):
        safe_join(tmp_path, rel)


def test_safe_join_allows_inside(tmp_path):
    assert safe_join(tmp_path, "a/b.png") == (tmp_path / "a" / "b.png").resolve()


def test_safe_join_rejects_symlink_escape(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "link").symlink_to(outside)
    with pytest.raises(InputRejected):
        safe_join(root, "link/file")


def test_atomic_write_leaves_no_temp(tmp_path):
    atomic_write_text(tmp_path / "f.txt", "héllo")
    atomic_write_json(tmp_path / "f.json", {"b": 1, "a": "ગ"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["f.json", "f.txt"]
    assert (tmp_path / "f.txt").read_text("utf-8") == "héllo"
