from kedro.pipeline import Pipeline, node

from .nodes import draw_images


def create_pipeline() -> Pipeline:
    return Pipeline(
        [
            node(
                draw_images,
                inputs="params:made_up_images",
                outputs=["train_list", "train_images", "test_list", "test_images"],
                name="draw_images",
            )
        ]
    )
