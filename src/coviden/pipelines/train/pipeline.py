from collections.abc import Iterable
from functools import partial, update_wrapper

from kedro.pipeline import Pipeline, node

from .nodes import train_network


def create_pipeline(names: Iterable[str]) -> Pipeline:
    """One training step per network, each in a namespace with the network's name."""
    return Pipeline(
        [
            node(
                update_wrapper(partial(train_network, name), train_network),
                inputs=[
                    "train_list",
                    "train_images",
                    "test_list",
                    "test_images",
                    "params:training",
                    "params:holdout",
                ],
                outputs=[f"{name}.model", f"{name}.history", f"{name}.scores"],
                name="train",
                namespace=name,
            )
            for name in names
        ]
    )
