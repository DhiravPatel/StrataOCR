import numpy as np
from torch.utils.data import DataLoader

from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.training.data import EpochKeyedBatches, LineDataset


def _collate(samples):
    return [(s.id, s.image) for s in samples]


def test_persistent_workers_keep_per_epoch_augmentation(tiny_lines_dataset):
    ds = LineDataset(tiny_lines_dataset, "train", build_standard_vocab(), 48, 512, max_samples=8,
                     augment_probability=1.0, seed=3)
    order = lambda epoch: [[0, 1, 2, 3], [4, 5, 6, 7]]  # noqa: E731
    batches = EpochKeyedBatches(order)
    loader = DataLoader(ds, batch_sampler=batches, collate_fn=_collate, num_workers=2, persistent_workers=True)
    seen = {}
    for epoch in (0, 1):
        batches.set_epoch(epoch)
        seen[epoch] = {sid: img for batch in loader for sid, img in batch}
    # Same as computing each sample directly with the epoch passed in the key (no stale worker-side epoch).
    for epoch in (0, 1):
        for i in range(8):
            direct = ds[(i, epoch)]
            assert np.array_equal(seen[epoch][direct.id], direct.image)
    # Augmentation really changes between epochs for at least one sample.
    assert any(not np.array_equal(seen[0][k], seen[1][k]) for k in seen[0] if seen[0][k].shape == seen[1][k].shape)


def test_resume_skip_applies_once():
    b = EpochKeyedBatches(lambda e: [[0], [1], [2]])
    b.set_epoch(2, skip=2)
    assert list(b) == [[(2, 2)]]
    assert list(b) == [[(0, 2)], [(1, 2)], [(2, 2)]]
