"""Train one network, cache what each network predicts, and score ensembles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.model_selection import train_test_split

from . import ensemble, metrics, registry
from .config import Config
from .data import BalancedBatches, Batches, Record, read_split


def split_train_val(records: list[Record], cfg: Config) -> tuple[list[Record], list[Record]]:
    """The 2020 hold-out: a third of the training list, picked with a fixed seed."""
    train, val = train_test_split(records, test_size=cfg.val_fraction, random_state=cfg.split_seed)
    return train, val


def _labels(records: list[Record]) -> list[int]:
    return [r.y for r in records]


def _save_scores(cfg: Config, name: str, result: dict) -> dict:
    cfg.score_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**result, "config": cfg.to_dict()}, indent=2)
    (cfg.score_dir / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    return result


def model_path(name: str, cfg: Config) -> Path:
    return cfg.model_dir / f"{name}.keras"


def train_network(name: str, cfg: Config, verbose: int = 1) -> dict:
    """Train one network as in 2020 and score it on the test images.

    The best epoch by validation AUC is saved, and that file is what the
    ensembles load. The scores returned here come from the last epoch. The
    2020 notebooks did both, so both are kept.
    """
    if cfg.seed is not None:
        keras.utils.set_random_seed(cfg.seed)
    batch_size = cfg.batch_size or registry.batch_size(name)
    train, val = split_train_val(read_split(cfg.train_split), cfg)
    test = read_split(cfg.test_split)

    model = registry.build(name, input_size=cfg.input_size, weights=cfg.weights, l2=cfg.l2)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    cfg.model_dir.mkdir(parents=True, exist_ok=True)
    best = {"monitor": "val_auc", "mode": "max", "verbose": verbose}
    history = model.fit(
        BalancedBatches(train, cfg, batch_size),
        validation_data=Batches(val, cfg, "train", cfg.predict_batch_size),
        epochs=cfg.epochs,
        class_weight=dict(enumerate(cfg.class_weight)),
        callbacks=[
            keras.callbacks.ModelCheckpoint(model_path(name, cfg), save_best_only=True, **best),
            keras.callbacks.EarlyStopping(patience=cfg.early_stopping_patience, **best),
        ],
        verbose=verbose,
    )
    probs = model.predict(Batches(test, cfg, "test", cfg.predict_batch_size), verbose=0)
    result = {
        "network": name,
        "batch_size": batch_size,
        "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
        "test": metrics.score_predictions(_labels(test), probs.argmax(axis=1)),
    }
    return _save_scores(cfg, name, result)


class Predictions:
    """What each trained network says about each set of images, kept on disk.

    The slow part of an ensemble is running the networks. Each network runs
    once per set of images, and every ensemble size and both methods reuse the
    answer. The cache key covers the model file, the image list and the crop,
    so a retrained network is never mixed up with an old answer.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.runs = 0  # how many times a network really ran
        self._digests: dict[str, str] = {}

    def _digest(self, name: str) -> str:
        if name not in self._digests:
            path = model_path(name, self.cfg)
            if not path.exists():
                raise FileNotFoundError(f"{path} not found. Run `coviden train {name}` first.")
            with open(path, "rb") as f:
                self._digests[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return self._digests[name]

    def get(self, name: str, records: list[Record], folder: str) -> np.ndarray:
        key = hashlib.sha256(self._digest(name).encode())
        key.update(repr((folder, str(self.cfg.image_dir), self.cfg.top_percent)).encode())
        key.update(repr([r.filename for r in records]).encode())
        path = self.cfg.prediction_dir / f"{name}-{key.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
        model = keras.models.load_model(model_path(name, self.cfg), compile=False)
        batches = Batches(records, self.cfg, folder, self.cfg.predict_batch_size)
        probs = model.predict(batches, verbose=0)
        del model
        keras.backend.clear_session()  # one network in memory at a time
        self.runs += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, probs)
        return probs


def run_ensemble(
    method: str, names: list[str], cfg: Config, predictions: Predictions | None = None
) -> dict:
    """Score one ensemble on the test images.

    Stacking is fitted on the training part of the training list and is also
    scored on the part held out, as in 2020.
    """
    if method not in registry.METHODS:
        raise ValueError(f"method must be one of {', '.join(registry.METHODS)}, got {method!r}")
    predictions = predictions or Predictions(cfg)
    test = read_split(cfg.test_split)
    test_probs = [predictions.get(n, test, "test") for n in names]
    result: dict = {"method": method, "networks": names}

    if method == "voting":
        answer = ensemble.vote(test_probs)
    else:
        train, val = split_train_val(read_split(cfg.train_split), cfg)
        stacker = ensemble.fit_stacker(
            [predictions.get(n, train, "train") for n in names], _labels(train)
        )
        val_answer = ensemble.stacked_predict(
            stacker, [predictions.get(n, val, "train") for n in names]
        )
        result["validation"] = metrics.score_predictions(_labels(val), val_answer)
        answer = ensemble.stacked_predict(stacker, test_probs)
    result["test"] = metrics.score_predictions(_labels(test), answer)
    return _save_scores(cfg, f"{method}-{len(names)}", result)
