import logging

import pytest
from conftest import REPO
from kedro.io import DatasetError
from omegaconf import OmegaConf

from coviden import networks
from coviden.pipeline_registry import DEMO_NETWORKS, register_pipelines


@pytest.fixture(scope="module")
def after_demo(project):
    project(pipeline_names=["demo"])
    return project


def ran(caplog) -> set[str]:
    lines = [r.getMessage() for r in caplog.records]
    return {m.removeprefix("Completed node: ") for m in lines if m.startswith("Completed node: ")}


def test_the_demo_runs_from_images_to_scores(after_demo):
    catalog = after_demo.catalog()
    for name in DEMO_NETWORKS:
        assert catalog.load(f"{name}.scores")["test"]["n"] == 26
        assert catalog.load(f"{name}.train_predictions").shape == (96, 3)
    assert catalog.load("voting_2.scores")["test"]["n"] == 26
    assert catalog.load("stacking_2.scores")["validation"]["n"] == 32


def test_a_changed_network_makes_only_its_own_predictions_stale(after_demo, caplog):
    catalog = after_demo.catalog()
    model = catalog.load("MobileNet.model")
    model.layers[-1].bias.assign([5.0, 0.0, 0.0])
    catalog.save("MobileNet.model", model)
    with pytest.raises(DatasetError, match="out of date"):
        catalog.load("MobileNet.test_predictions")

    caplog.set_level(logging.INFO)
    after_demo(
        pipeline_names=["predict"], namespaces=list(DEMO_NETWORKS), only_missing_outputs=True
    )
    assert ran(caplog) == {"MobileNet.predict_train", "MobileNet.predict_test"}
    assert after_demo.catalog().load("MobileNet.test_predictions").shape == (26, 3)


def test_the_full_run_covers_every_network_and_ensemble():
    pipelines = register_pipelines()
    assert {n.namespace for n in pipelines["train"].nodes} == set(networks.NETWORKS)
    assert len(pipelines["predict"].nodes) == 30
    assert {n.namespace for n in pipelines["ensemble"].nodes} == set(networks.recorded_ensembles())
    # Everything it needs from outside is the images, their lists and the settings.
    outside = {i for i in pipelines["__default__"].inputs() if not i.startswith("params:")}
    assert outside == {"train_list", "train_images", "test_list", "test_images"}


def test_the_base_settings_are_the_2020_values():
    settings = OmegaConf.load(REPO / "conf" / "base" / "parameters.yml")
    shared = OmegaConf.load(REPO / "conf" / "base" / "globals.yml")
    training = {k: settings.training[k] for k in settings.training if k != "workers"}
    assert training == {
        "input_size": 480,
        "weights": "imagenet",
        "l2": 1e-4,
        "epochs": 15,
        "batch_size": None,
        "learning_rate": 2e-4,
        "class_weight": [1.0, 1.0, 6.0],
        "covid_percent": 0.3,
        "augment": True,
        "early_stopping_patience": 2,
        "seed": None,
    }
    assert settings.holdout == {"fraction": 0.33, "seed": 42}
    assert settings.stacking.class_weight == [1.0, 2.5, 30.0]
    assert shared.top_percent == 0.08
