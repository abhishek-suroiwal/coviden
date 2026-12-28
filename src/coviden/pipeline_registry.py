"""The pipelines `kedro run` knows about."""

from kedro.pipeline import Pipeline

from . import networks
from .pipelines import demo_data, ensemble, predict, report, train

DEMO_NETWORKS = ("MobileNetV2", "MobileNet")


def register_pipelines() -> dict[str, Pipeline]:
    pipelines = {
        "train": train.create_pipeline(networks.NETWORKS),
        "predict": predict.create_pipeline(networks.NETWORKS),
        "ensemble": ensemble.create_pipeline(networks.recorded_ensembles()),
        "report": report.create_pipeline(),
        "demo": demo_data.create_pipeline()
        + train.create_pipeline(DEMO_NETWORKS)
        + predict.create_pipeline(DEMO_NETWORKS)
        + ensemble.create_pipeline(
            {f"{method}_2": (method, list(DEMO_NETWORKS)) for method in networks.METHODS}
        ),
    }
    everything = pipelines["train"] + pipelines["predict"] + pipelines["ensemble"]
    return {**pipelines, "__default__": everything}
