"""Train one ensemble member, and run the voting and stacking ensembles."""

from __future__ import annotations

import json
from pathlib import Path

import keras
import numpy as np
from sklearn.model_selection import train_test_split

from . import ensemble, metrics, registry
from .config import Config
from .data import BalancedGenerator, ProcessedGenerator, Record, read_split


def split_train_val(records: list[Record], cfg: Config) -> tuple[list[Record], list[Record]]:
    """The notebooks' hold-out: 33% of train_split.txt, random_state 42, not stratified."""
    trn, val = train_test_split(records, test_size=cfg.val_fraction, random_state=cfg.split_seed)
    return list(trn), list(val)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _predict(model: keras.Model, records: list[Record], folder: str, cfg: Config) -> np.ndarray:
    gen = ProcessedGenerator(cfg.data_dir, records, folder=folder, batch_size=cfg.predict_batch_size,
                             input_size=cfg.input_size, top_percent=cfg.top_percent)
    return model.predict(gen, verbose=0)


def train_member(name: str, cfg: Config, verbose: int = 1) -> dict:
    """Train one member as the 2020 notebooks did and score it on the test split.

    As in 2020, the best epoch by validation AUC is saved to
    <model_dir>/<name>.keras (that file is what the ensembles load), while the
    test scores come from the model in memory after the last epoch.
    """
    if cfg.seed is not None:
        keras.utils.set_random_seed(cfg.seed)
    member = registry.get_member(name)
    batch_size = cfg.batch_size or member.batch_size or 8

    trn, val = split_train_val(read_split(cfg.train_split), cfg)
    test = read_split(cfg.test_split)
    train_gen = BalancedGenerator(cfg.data_dir, trn, batch_size=batch_size, input_size=cfg.input_size,
                                  top_percent=cfg.top_percent, covid_percent=cfg.covid_percent,
                                  augment=cfg.augment, seed=cfg.seed)
    val_gen = ProcessedGenerator(cfg.data_dir, val, folder="train", batch_size=cfg.predict_batch_size,
                                 input_size=cfg.input_size, top_percent=cfg.top_percent)

    model = registry.build_member(name, input_size=cfg.input_size, weights=cfg.weights, l2=cfg.l2)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
                  loss="categorical_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc")])

    model_dir = Path(cfg.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        keras.callbacks.ModelCheckpoint(model_dir / f"{name}.keras", monitor="val_auc", mode="max",
                                        save_best_only=True, verbose=verbose),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                      patience=cfg.early_stopping_patience, verbose=verbose),
    ]
    history = model.fit(train_gen, validation_data=val_gen, epochs=cfg.epochs, callbacks=callbacks,
                        class_weight=dict(enumerate(cfg.class_weight)), verbose=verbose)

    probs = _predict(model, test, "test", cfg)
    summary = metrics.summarise([r.y for r in test], probs.argmax(axis=1))
    result = {"model": name, "batch_size": batch_size, "config": cfg.to_dict(),
              "history": {k: [float(v) for v in vs] for k, vs in history.history.items()},
              "test": summary}
    _write_json(Path(cfg.results_dir) / f"{name}.json", result)
    return result


def load_members(names: list[str], cfg: Config) -> list[keras.Model]:
    models = []
    for name in names:
        path = Path(cfg.model_dir) / f"{name}.keras"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train it first with "
                                    f"`python -m covid_dnns train --model {name}`")
        models.append(keras.models.load_model(path, compile=False))
    return models


def run_ensemble(method: str, names: list[str], cfg: Config) -> dict:
    """Voting: summed probabilities on the test split.
    Stacking: logistic regression fitted on member outputs for the training
    part of train_split.txt, scored on the held-out part and on the test split."""
    models = load_members(names, cfg)
    test = read_split(cfg.test_split)
    y_test = [r.y for r in test]
    test_probs = [_predict(m, test, "test", cfg) for m in models]
    result: dict = {"method": method, "members": names, "config": cfg.to_dict()}

    if method == "voting":
        result["test"] = metrics.summarise(y_test, ensemble.soft_vote(test_probs))
    elif method == "stacking":
        trn, val = split_train_val(read_split(cfg.train_split), cfg)
        trn_probs = [_predict(m, trn, "train", cfg) for m in models]
        val_probs = [_predict(m, val, "train", cfg) for m in models]
        stacker = ensemble.fit_stacker(trn_probs, [r.y for r in trn])
        result["validation"] = metrics.summarise([r.y for r in val],
                                                 ensemble.stacked_predict(stacker, val_probs))
        result["test"] = metrics.summarise(y_test, ensemble.stacked_predict(stacker, test_probs))
    else:
        raise ValueError(f"method must be 'voting' or 'stacking', got {method!r}")

    _write_json(Path(cfg.results_dir) / f"ensemble_{method}_{len(names)}.json", result)
    return result
