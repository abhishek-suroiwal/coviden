import pytest

from coviden import registry


@pytest.mark.parametrize("name", registry.NETWORKS)
def test_every_network_builds_with_a_frozen_backbone(name):
    model = registry.build(name, input_size=96, weights=None)
    assert model.output_shape == (None, 3)
    # Only the two dense layers of the head learn: a kernel and a bias each.
    assert len(model.trainable_weights) == 4


def test_ensemble_orders_cover_every_network():
    for method in registry.METHODS:
        assert set(registry.ORDER[method]) == set(registry.NETWORKS)
        assert len(registry.ORDER[method]) == 15
    assert registry.ensemble_members("stacking", 5) == [
        "Xception",
        "VGG16",
        "VGG19",
        "ResNet50V2",
        "ResNet101V2",
    ]


@pytest.mark.parametrize(("method", "size"), [("bagging", 3), ("voting", 0), ("voting", 16)])
def test_wrong_ensembles_are_refused(method, size):
    with pytest.raises(ValueError):
        registry.ensemble_members(method, size)


def test_only_vgg16_has_its_own_batch_size():
    unusual = {n: registry.batch_size(n) for n in registry.NETWORKS if registry.batch_size(n) != 8}
    assert unusual == {"VGG16": 32}
