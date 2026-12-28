from kedro.pipeline import Pipeline, node

from .nodes import draw_charts, make_table


def create_pipeline() -> Pipeline:
    return Pipeline(
        [
            node(make_table, "recorded_2020", "results_table", name="make_table"),
            node(
                draw_charts,
                "recorded_2020",
                ["results_chart_light", "results_chart_dark"],
                name="draw_charts",
            ),
        ]
    )
