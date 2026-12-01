"""Generation must not depend on Python's per-process hash randomization (PYTHONHASHSEED)."""

import os
import subprocess
import sys
import textwrap

from tests.conftest import REPO

SCRIPT = textwrap.dedent("""
    import hashlib, sys
    from strataocr.synthetic.pages import PagesConfig, generate_pages
    cfg = PagesConfig.model_validate({"seed": 777, "dataset": {"id": "hs-test", "name": "h", "description": "h"},
        "output_dir": sys.argv[1], "languages": {"hi": 1}, "mix_prob": 0.2, "splits": {"train": 4},
        "workers": 1})
    m = generate_pages(cfg, overwrite=True)
    print(hashlib.sha256((m.parent / "train.jsonl").read_bytes()).hexdigest())
""")


def _run(seed: str, out) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    proc = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], cwd=REPO, env=env, capture_output=True,
                          text=True, check=True)
    return proc.stdout.strip().splitlines()[-1]


def test_pages_identical_across_hash_seeds(tmp_path):
    # Seeds 0 and 3 iterate {"Devanagari", "Latin"} in opposite orders (Devanagari has two regular fonts).
    assert _run("0", tmp_path / "a") == _run("3", tmp_path / "b")


TABLES_SCRIPT = textwrap.dedent("""
    import hashlib, sys
    from strataocr.synthetic.pages import PagesConfig, generate_pages
    cfg = PagesConfig.model_validate({"seed": 4747, "dataset": {"id": "hs-tables", "name": "h", "description": "h"},
        "output_dir": sys.argv[1], "languages": {"hi": 1, "en": 1}, "mix_prob": 0.2, "splits": {"train": 3},
        "layouts": {"table": 1, "invoice": 1}, "emit_blocks": True, "table_merge_probability": 0.4,
        "table_unruled_probability": 0.7, "table_unruled_variety": True, "workers": 1})
    m = generate_pages(cfg, overwrite=True)
    h = hashlib.sha256((m.parent / "train.jsonl").read_bytes())
    for p in sorted((m.parent / "images" / "train").iterdir()):
        h.update(p.read_bytes())
    print(h.hexdigest())
""")


def test_varied_unruled_tables_identical_across_hash_seeds(tmp_path):
    """T-047 tables (per-column alignment, multi-line and empty cells) must stay byte-reproducible too."""
    def run(seed: str, out) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        proc = subprocess.run([sys.executable, "-c", TABLES_SCRIPT, str(out)], cwd=REPO, env=env,
                              capture_output=True, text=True, check=True)
        return proc.stdout.strip().splitlines()[-1]

    assert run("0", tmp_path / "a") == run("3", tmp_path / "b")
