import dataclasses
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy import ndimage

from coviden import CLASSES, COVID, images

REPO = Path(__file__).resolve().parent.parent


def test_the_2020_image_lists():
    train = images.read_split(REPO / "data" / "01_raw" / "train_split.txt")
    test = images.read_split(REPO / "data" / "01_raw" / "test_split.txt")
    assert len(train) == 13925
    assert [sum(r.label == c for r in test) for c in CLASSES] == [885, 594, 100]
    assert not {r.patient_id for r in train} & {r.patient_id for r in test}


def test_crop_takes_the_top_then_the_central_square():
    img = np.arange(200)[:, None] * np.ones((1, 160), int)
    out = images.crop(img, 0.1)  # rows 20 to 199 are left, then the middle 160 of them
    assert out.shape == (160, 160)
    assert (out[0, 0], out[-1, 0]) == (30, 189)


def test_warp_matches_the_scipy_transform_keras_2_used():
    """Same geometry as Keras 2's apply_affine_transform, away from the border."""
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((96, 96, 3)) * 255).astype("float32"), (9, 9), 0)
    degrees, shift_y, shift_x, zoom_y, zoom_x = 7.0, 4.5, -6.0, 0.9, 1.1

    t = np.deg2rad(degrees)
    rotate = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    shift = np.array([[1, 0, shift_y], [0, 1, shift_x], [0, 0, 1]])
    zoom = np.diag([zoom_y, zoom_x, 1])
    centre = 96 / 2 - 0.5
    there = np.array([[1, 0, centre], [0, 1, centre], [0, 0, 1]])
    back = np.array([[1, 0, -centre], [0, 1, -centre], [0, 0, 1]])
    m = there @ rotate @ shift @ zoom @ back
    expected = np.stack(
        [ndimage.affine_transform(img[..., c], m[:2, :2], m[:2, 2], order=1) for c in range(3)], -1
    )
    actual = images.warp(img, degrees, shift_y, shift_x, zoom_y, zoom_x)
    assert np.abs(actual - expected)[16:-16, 16:-16].max() < 1.0


@pytest.mark.parametrize("size", [64, 97, 480])
def test_augmentation_keeps_the_shape_and_range(size):
    img = (np.random.default_rng(1).random((size, size, 3)) * 255).astype("uint8")
    for seed in range(12):
        out = images.augment(img, np.random.default_rng(seed))
        assert out.shape == img.shape and out.dtype == np.float32
        assert out.min() >= 0 and out.max() <= 255


def test_the_holdout_is_a_third_and_never_changes():
    records = images.read_split(REPO / "data" / "01_raw" / "train_split.txt")
    train, kept_back = images.split_holdout(records, {"fraction": 0.33, "seed": 42})
    assert (len(train), len(kept_back)) == (9329, 4596)
    assert not {r.filename for r in train} & {r.filename for r in kept_back}


def test_ordered_batches(made_up):
    records, folder = made_up["test"]
    batches = images.Batches(records, folder, size=64, batch_size=8)
    assert len(batches) == 4  # 26 images
    x, y = batches[0]
    assert x.shape == (8, 64, 64, 3) and x.min() >= 0 and x.max() <= 1
    assert y.argmax(axis=1).tolist() == [r.y for r in records[:8]]
    assert batches[3][0].shape[0] == 2  # the last batch is not padded


def test_every_training_batch_has_covid_images(made_up):
    batches = images.BalancedBatches(*made_up["train"], size=64, batch_size=8, seed=0)
    assert len(batches) == 10  # 80 normal and pneumonia images
    for idx in range(len(batches)):
        assert sum(r.y == COVID for r in batches.pick(idx, batches.rng(idx))) == 2
    assert batches[0][1].sum(axis=0)[COVID] == 2


def test_a_seed_gives_the_same_batches_in_any_order(made_up):
    first = images.BalancedBatches(*made_up["train"], size=64, batch_size=8, seed=0)
    second = images.BalancedBatches(*made_up["train"], size=64, batch_size=8, seed=0)
    forwards = {i: first[i][0] for i in (0, 1, 2)}
    backwards = {i: second[i][0] for i in (2, 1, 0)}
    for i in forwards:
        np.testing.assert_array_equal(forwards[i], backwards[i])
    second.on_epoch_end()
    assert not np.array_equal(second[0][0], forwards[0])


def test_training_needs_covid_and_other_images(made_up):
    records, folder = made_up["train"]
    others = [r for r in records if r.y != COVID]
    with pytest.raises(ValueError, match="COVID-19"):
        images.BalancedBatches(others, folder, size=64, batch_size=8)


def test_a_missing_image_is_named(made_up):
    records, folder = made_up["test"]
    lost = dataclasses.replace(records[0], filename="nope.png")
    with pytest.raises(FileNotFoundError, match=r"nope\.png"):
        images.Batches([lost], folder, size=64, batch_size=1)[0]
