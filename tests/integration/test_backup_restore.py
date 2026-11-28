import io
import sqlite3
import tarfile

import pytest

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.ops.backup import create_backup, restore_backup


@pytest.fixture()
def state(tmp_path):
    art = tmp_path / "artifacts"
    (art / "models" / "m").mkdir(parents=True)
    (art / "models" / "m" / "model.safetensors").write_bytes(b"weights")
    with sqlite3.connect(art / "registry.sqlite") as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE t(x)")
        c.execute("INSERT INTO t VALUES (42)")
    data = tmp_path / "var"
    (data / "uploads" / "ws").mkdir(parents=True)
    (data / "uploads" / "ws" / "doc1").write_bytes(b"\x89PNG...")
    return {"artifacts": art, "data": data}


def test_round_trip(tmp_path, state):
    info = create_backup(state, tmp_path / "b.tar.gz")
    assert info["files"] == 3
    out = restore_backup(tmp_path / "b.tar.gz", tmp_path / "restored")
    assert out["restored_files"] == 3
    with sqlite3.connect(tmp_path / "restored" / "artifacts" / "registry.sqlite") as c:
        assert c.execute("SELECT x FROM t").fetchone() == (42,)
    assert (tmp_path / "restored" / "data" / "uploads" / "ws" / "doc1").read_bytes() == b"\x89PNG..."


def test_refuses_nonempty_target(tmp_path, state):
    create_backup(state, tmp_path / "b.tar.gz")
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "keep").write_text("x")
    with pytest.raises(ValidationFailed):
        restore_backup(tmp_path / "b.tar.gz", tmp_path / "t")


def test_rejects_traversal_and_tamper(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        info = tarfile.TarInfo("../../escape.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(IntegrityError):
        restore_backup(evil, tmp_path / "r1")
    nomanifest = tmp_path / "nm.tar.gz"
    with tarfile.open(nomanifest, "w:gz") as tar:
        info = tarfile.TarInfo("artifacts/x")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(IntegrityError):
        restore_backup(nomanifest, tmp_path / "r2")


def test_backup_never_contains_browser_sessions(tmp_path):
    from strataocr.api import accounts
    from strataocr.api.storage import Store

    data = tmp_path / "var"
    st = Store(data)
    ws = st.ensure_workspace("ws-a")
    user = st.create_user(ws["id"], "alice", "Alice", "admin", accounts.hash_password("correct horse battery staple"))
    token = accounts.new_token()
    st.create_session(user, accounts.token_hash(token), accounts.new_token(), __import__("datetime").timedelta(hours=1))
    create_backup({"data": data}, tmp_path / "b.tar.gz")
    with tarfile.open(tmp_path / "b.tar.gz") as tar:
        blob = tar.extractfile([m for m in tar.getmembers() if m.name.endswith("metadata.sqlite")][0]).read()
    assert accounts.token_hash(token).encode() not in blob  # not even in free pages
    restore_backup(tmp_path / "b.tar.gz", tmp_path / "restored")
    with sqlite3.connect(tmp_path / "restored" / "data" / "metadata.sqlite") as c:
        assert c.execute("SELECT COUNT(*) FROM sessions").fetchone() == (0,)
        assert c.execute("SELECT username FROM users").fetchone() == ("alice",)
