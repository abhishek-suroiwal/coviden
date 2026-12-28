"""Draw a small set of made-up images, so the project runs without the X-rays."""

from ...images import Record
from ...synthetic import make_images


def draw_images(settings: dict) -> tuple[list[Record], dict, list[Record], dict]:
    shape = {k: settings[k] for k in ("height", "width", "seed")}
    train_list, train_images = make_images("train", settings["train"], **shape)
    test_list, test_images = make_images("test", settings["test"], **shape)
    return train_list, train_images, test_list, test_images
