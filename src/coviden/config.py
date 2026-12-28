"""Run settings. The defaults are the values the 2020 notebooks used."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # Images live in <image_dir>/train/ and <image_dir>/test/.
    image_dir: str = "data/images"
    train_split: str = "data/train_split.txt"
    test_split: str = "data/test_split.txt"
    run_dir: str = "runs/default"  # models, cached predictions and scores

    input_size: int = 480
    weights: str | None = "imagenet"  # None: random weights, nothing is downloaded
    l2: float = 1e-4

    epochs: int = 15
    batch_size: int | None = None  # None: 8, or the network's own 2020 value (VGG16: 32)
    learning_rate: float = 2e-4
    class_weight: tuple[float, ...] = (1.0, 1.0, 6.0)
    covid_percent: float = 0.3
    top_percent: float = 0.08
    augment: bool = True
    early_stopping_patience: int = 2
    val_fraction: float = 0.33
    split_seed: int = 42
    seed: int | None = None  # set it for repeatable runs

    predict_batch_size: int = 8
    workers: int = 4  # threads that load and augment images

    @property
    def model_dir(self) -> Path:
        return Path(self.run_dir) / "models"

    @property
    def prediction_dir(self) -> Path:
        return Path(self.run_dir) / "predictions"

    @property
    def score_dir(self) -> Path:
        return Path(self.run_dir) / "scores"

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    """Read a TOML file, then apply any override that is not None."""
    values: dict = {}
    if path:
        with open(path, "rb") as f:
            values.update(tomllib.load(f))
    values.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    if isinstance(values.get("weights"), str) and values["weights"].lower() in ("none", ""):
        values["weights"] = None
    if "class_weight" in values:
        values["class_weight"] = tuple(values["class_weight"])
    return Config(**values)
