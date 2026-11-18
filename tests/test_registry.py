import pytest

from covid_dnns import registry

ORIGINAL_FIFTEEN = {
    "DenseNet121", "DenseNet169", "DenseNet201", "InceptionResNetV2", "InceptionV3",
    "MobileNet", "MobileNetV2", "NASNetLarge", "NASNetMobile", "ResNet50V2",
    "ResNet101V2", "ResNet152V2", "VGG16", "VGG19", "Xception",
}


def test_registry_has_the_fifteen_members():
    assert set(registry.MEMBERS) == ORIGINAL_FIFTEEN
    assert set(registry.VOTING_ORDER) == ORIGINAL_FIFTEEN
    assert set(registry.STACKING_ORDER) == ORIGINAL_FIFTEEN


def test_ensemble_orders_match_the_notebooks():
    assert registry.ensemble_members("voting", 3) == ["VGG16", "DenseNet121", "Xception"]
    assert registry.ensemble_members("stacking", 5) == [
        "Xception", "VGG16", "VGG19", "ResNet50V2", "ResNet101V2"]
    with pytest.raises(ValueError):
        registry.ensemble_members("voting", 16)


def test_vgg16_keeps_its_2020_batch_size():
    assert registry.get_member("VGG16").batch_size == 32
    assert registry.get_member("MobileNetV2").batch_size is None


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        registry.get_member("ResNet9000")


def test_build_member_head_and_frozen_backbone():
    model = registry.build_member("MobileNetV2", input_size=128, weights=None)
    assert model.output_shape == (None, 3)
    names = [layer.name for layer in model.layers]
    assert "flatten" in names
    trainable = [w for w in model.trainable_weights]
    # only the two head Dense layers (kernel + bias each) train
    assert len(trainable) == 4
    assert all(getattr(layer, "kernel_regularizer", None) is not None
               for layer in model.layers[-3:] if layer.__class__.__name__ == "Dense")


def test_pool_is_capped_for_small_inputs():
    # InceptionV3 at 128 px gives a 2x2 feature map, smaller than the 4x4 pool
    model = registry.build_member("InceptionV3", input_size=128, weights=None)
    assert model.output_shape == (None, 3)
