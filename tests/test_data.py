from pathlib import Path

import numpy as np
import pytest

from covid_dnns import data

REPO = Path(__file__).resolve().parent.parent


def test_read_split_on_the_shipped_covidx_files():
    train = data.read_split(REPO / "train_split.txt")
    test = data.read_split(REPO / "test_split.txt")
    assert len(train) == 13925 and len(test) == 1579
    counts = {c: sum(r.label == c for r in test) for c in data.CLASSES}
    assert counts == {"normal": 885, "pneumonia": 594, "COVID-19": 100}


def test_crops_and_resize():
    img = np.zeros((200, 180, 3), dtype=np.uint8)
    assert data.crop_top(img, 0.1).shape == (180, 180, 3)
    assert data.central_crop(np.zeros((100, 60, 3))).shape == (60, 60, 3)


def test_random_ratio_resize_keeps_shape_at_any_size():
    rng = np.random.default_rng(0)
    img = np.full((96, 96, 3), 128, dtype=np.uint8)
    for _ in range(20):
        assert data.random_ratio_resize(img, prob=1.0, rng=rng).shape == (96, 96, 3)


def test_augmentation_keeps_shape_and_range():
    rng = np.random.default_rng(0)
    img = (np.random.default_rng(1).random((64, 64, 3)) * 255).astype(np.uint8)
    out = data.apply_augmentation(img, rng=rng)
    assert out.shape == img.shape and out.dtype == np.float32
    assert out.min() >= 0 and out.max() <= 255


def test_processed_generator_order_and_last_batch(synthetic):
    data_dir, _, test_split = synthetic
    records = data.read_split(test_split)
    gen = data.ProcessedGenerator(data_dir, records, folder="test", batch_size=8, input_size=64)
    assert len(gen) == 4  # 26 images
    x, y = gen[0]
    assert x.shape == (8, 64, 64, 3) and 0 <= x.min() and x.max() <= 1
    np.testing.assert_array_equal(y.argmax(1), gen.labels[:8])
    x_last, y_last = gen[3]
    assert x_last.shape[0] == 2 and y_last.shape == (2, 3)  # no blank padding rows


def test_balanced_generator_puts_covid_in_every_batch(synthetic):
    data_dir, train_split, _ = synthetic
    records = data.read_split(train_split)
    gen = data.BalancedGenerator(data_dir, records, batch_size=8, input_size=64, seed=0)
    assert len(gen) == 10  # 80 normal + pneumonia images / 8
    for idx in range(len(gen)):
        batch = gen.batch_records(idx)
        n_covid = sum(r.label == "COVID-19" for r in batch)
        assert n_covid == max(int(len(batch) * 0.3), 1)
    x, y = gen[0]
    assert x.shape == (8, 64, 64, 3) and y.shape == (8, 3)
    assert y.sum(axis=0)[2] == 2


def test_balanced_generator_needs_both_groups(synthetic):
    data_dir, train_split, _ = synthetic
    normal_only = [r for r in data.read_split(train_split) if r.label == "normal"]
    with pytest.raises(ValueError):
        data.BalancedGenerator(data_dir, normal_only)
