"""Train one network as in 2020."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import keras

from ... import metrics, networks
from ...images import BalancedBatches, Batches, Images, Record, split_holdout

log = logging.getLogger(__name__)


def train_network(
    name: str,
    train_list: list[Record],
    train_images: Images,
    test_list: list[Record],
    test_images: Images,
    training: dict,
    holdout: dict,
) -> tuple[keras.Model, dict, dict]:
    """Return the network from its best epoch, its history and its test scores.

    The best epoch by validation AUC is what the ensembles use. The scores come
    from the last epoch. The 2020 notebooks did both, so both are kept.
    """
    if training["seed"] is not None:
        keras.utils.set_random_seed(training["seed"])
    size, workers = training["input_size"], training["workers"]
    batch_size = training["batch_size"] or networks.batch_size(name)
    train, val = split_holdout(train_list, holdout)

    weights = None if str(training["weights"]).lower() == "none" else training["weights"]
    model = networks.build(name, size, weights, training["l2"])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=training["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    best = {"monitor": "val_auc", "mode": "max", "verbose": 0}
    with tempfile.TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "best.weights.h5"
        history = model.fit(
            BalancedBatches(
                train,
                train_images,
                size,
                batch_size,
                workers,
                covid_percent=training["covid_percent"],
                augment=training["augment"],
                seed=training["seed"],
            ),
            validation_data=Batches(val, train_images, size, batch_size, workers),
            epochs=training["epochs"],
            class_weight=dict(enumerate(training["class_weight"])),
            callbacks=[
                keras.callbacks.ModelCheckpoint(
                    checkpoint, save_best_only=True, save_weights_only=True, **best
                ),
                keras.callbacks.EarlyStopping(patience=training["early_stopping_patience"], **best),
            ],
            verbose=2,
        )
        test = Batches(test_list, test_images, size, batch_size, workers)
        answers = model.predict(test, verbose=0).argmax(axis=1)
        model.load_weights(checkpoint)

    scores = metrics.score_predictions([r.y for r in test_list], answers)
    log.info(metrics.as_text(f"{name}, test", scores))
    curves = {k: [float(v) for v in values] for k, values in history.history.items()}
    settings = {**training, "batch_size": batch_size}
    return model, curves, {"network": name, "test": scores, "settings": settings}
