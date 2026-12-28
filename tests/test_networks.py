import os
import subprocess
import sys

import pytest

from coviden import networks


@pytest.mark.parametrize("name", networks.NETWORKS)
def test_every_network_builds_with_a_frozen_backbone(name):
    model = networks.build(name, input_size=96, weights=None)
    assert model.output_shape == (None, 3)
    # Only the two dense layers of the head learn: a kernel and a bias each.
    assert len(model.trainable_weights) == 4


def test_ensemble_orders_cover_every_network():
    for method in networks.METHODS:
        assert set(networks.ORDER[method]) == set(networks.NETWORKS)
        assert len(networks.ORDER[method]) == 15
    assert networks.ensemble_members("stacking", 5) == [
        "Xception",
        "VGG16",
        "VGG19",
        "ResNet50V2",
        "ResNet101V2",
    ]


@pytest.mark.parametrize(("method", "size"), [("bagging", 3), ("voting", 0), ("voting", 16)])
def test_wrong_ensembles_are_refused(method, size):
    with pytest.raises(ValueError):
        networks.ensemble_members(method, size)


def test_only_vgg16_has_its_own_batch_size():
    unusual = {n: networks.batch_size(n) for n in networks.NETWORKS if networks.batch_size(n) != 8}
    assert unusual == {"VGG16": 32}


def test_the_recorded_ensembles():
    ensembles = networks.recorded_ensembles()
    assert len(ensembles) == 10
    assert ensembles["stacking_5"] == ("stacking", networks.ensemble_members("stacking", 5))


def test_listing_the_networks_does_not_load_tensorflow():
    code = (
        "import sys; from coviden import networks, recorded; networks.recorded_ensembles();"
        "sys.exit('tensorflow' in sys.modules or 'keras' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], env=dict(os.environ)).returncode == 0
