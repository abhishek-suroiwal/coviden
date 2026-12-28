from collections.abc import Iterable

from kedro.pipeline import Pipeline, node

from .nodes import predict


def create_pipeline(names: Iterable[str]) -> Pipeline:
    """Two steps per network, one for each list of images."""
    return Pipeline(
        [
            node(
                predict,
                inputs=[f"{name}.model", f"{part}_list", f"{part}_images", "params:prediction"],
                outputs=f"{name}.{part}_predictions",
                name=f"predict_{part}",
                namespace=name,
            )
            for name in names
            for part in ("train", "test")
        ]
    )
