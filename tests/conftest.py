import os

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from coviden.config import Config


@pytest.fixture(scope="session")
def cfg(tmp_path_factory) -> Config:
    """Settings that point at a small set of made-up images."""
    from coviden.synthetic import make_dataset

    out = tmp_path_factory.mktemp("synthetic")
    image_dir, train_split, test_split = make_dataset(out)
    return Config(
        image_dir=str(image_dir),
        train_split=str(train_split),
        test_split=str(test_split),
        run_dir=str(out / "run"),
        input_size=64,
        weights=None,
        seed=0,
    )
