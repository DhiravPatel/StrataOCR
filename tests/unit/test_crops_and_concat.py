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
