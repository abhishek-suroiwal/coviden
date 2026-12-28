from functools import partial, update_wrapper

from kedro.pipeline import Pipeline, node

from .nodes import stacking, voting


def create_pipeline(ensembles: dict[str, tuple[str, list[str]]]) -> Pipeline:
    """One step per ensemble: name -> (method, networks)."""
    steps = []
    for ensemble, (method, names) in ensembles.items():
        test = [f"{n}.test_predictions" for n in names]
        if method == "voting":
            function, inputs = voting, ["test_list", *test]
        else:
            train = [f"{n}.train_predictions" for n in names]
            function = stacking
            inputs = ["train_list", "test_list", "params:stacking", "params:holdout", *train, *test]
        steps.append(
            node(
                update_wrapper(partial(function, names), function),
                inputs=inputs,
                outputs=f"{ensemble}.scores",
                name=method,
                namespace=ensemble,
            )
        )
    return Pipeline(steps)
