"""Run settings. Defaults are the values the 2020 notebooks used."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # Paths. Images live in <data_dir>/train/ and <data_dir>/test/.
    data_dir: str = "data"
    train_split: str = "train_split.txt"
    test_split: str = "test_split.txt"
    model_dir: str = "saved_models"
    results_dir: str = "results"

    # Model
    input_size: int = 480
    weights: str | None = "imagenet"  # None: random weights, nothing downloaded
    l2: float = 1e-4

    # Training
    epochs: int = 15
    batch_size: int | None = None  # None: 8, or the member's own 2020 value (VGG16: 32)
    learning_rate: float = 2e-4
    class_weight: list[float] = field(default_factory=lambda: [1.0, 1.0, 6.0])
    covid_percent: float = 0.3
    top_percent: float = 0.08
    augment: bool = True
    early_stopping_patience: int = 2
    val_fraction: float = 0.33
    split_seed: int = 42
    seed: int | None = None  # set for repeatable runs
    predict_batch_size: int = 8

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: str | Path | None = None, **overrides) -> Config:
    values: dict = {}
    if path:
        with open(path, "rb") as f:
            values.update(tomllib.load(f))
    values.update({k: v for k, v in overrides.items() if v is not None})
    known = {f.name for f in fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(sorted(unknown))}")
    if isinstance(values.get("weights"), str) and values["weights"].lower() in ("none", ""):
        values["weights"] = None
    return Config(**values)
