from strataocr.data.validate import validate_dataset
from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.synthetic.crops import CropsConfig, generate_crops
from strataocr.training.data import ConcatLineDataset, LineDataset


def test_crops_dataset_valid_and_deterministic(tmp_path):
    def make(out):
        return generate_crops(CropsConfig.model_validate({
            "seed": 9, "dataset": {"id": "crops-test", "name": "c", "description": "c"}, "output_dir": str(out),
            "languages": {"en": 1, "hi": 1}, "pages": {"train": 2, "test": 1}, "words_per_page": 6, "workers": 1,
        }), overwrite=True)

    m1, m2 = make(tmp_path / "a"), make(tmp_path / "b")
    rep = validate_dataset(m1)
    assert rep.passed, [i.to_dict() for i in rep.errors]
    assert (m1.parent / "train.jsonl").read_bytes() == (m2.parent / "train.jsonl").read_bytes()


def test_concat_dataset_indexes_and_epoch(tiny_lines_dataset):
    tok = build_standard_vocab()
    a = LineDataset(tiny_lines_dataset, "train", tok, 48, 512, max_samples=5)
    b = LineDataset(tiny_lines_dataset, "validation", tok, 48, 512, max_samples=3)
    c = ConcatLineDataset([a, b])
    assert len(c) == 8 and len(c.targets) == 8
    assert c[6].id == b[1].id and c.scaled_width(6) == b.scaled_width(1)
    c.epoch = 4
    assert a.epoch == b.epoch == 4


def test_upright_tall_words_changes_only_tall_crops(tmp_path):
    """T-096: the option cuts tall word boxes upright (as served); every other crop is byte-identical to the default,
    and the default leaves earlier datasets unchanged."""
    import json

    import cv2

    def make(out, upright):
        return generate_crops(CropsConfig.model_validate({
            "seed": 11, "dataset": {"id": "crops-up", "name": "c", "description": "c"}, "output_dir": str(out),
            "languages": {"hi": 1}, "pages": {"train": 2}, "words_per_page": 60, "workers": 1, "jitter": 0.0,
            "upright_tall_words": upright,
        }), overwrite=True)

    assert CropsConfig.model_fields["upright_tall_words"].default is False
    a, b = make(tmp_path / "a", False), make(tmp_path / "b", True)
    rows = [json.loads(line) for line in (a.parent / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    changed = 0
    for r in rows:
        ia = cv2.imread(str(a.parent / r["image"]), cv2.IMREAD_GRAYSCALE)
        ib = cv2.imread(str(b.parent / r["image"]), cv2.IMREAD_GRAYSCALE)
        if ia.shape != ib.shape or (ia != ib).any():
            changed += 1
            assert ib.shape[0] > ib.shape[1]  # a tall word, now cut upright
    assert 0 < changed < len(rows)
