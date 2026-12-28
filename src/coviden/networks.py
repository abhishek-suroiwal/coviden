"""The fifteen networks, and the one recipe they are all built with.

The 2020 notebooks repeated the same recipe with a different
`keras.applications` backbone each time: a frozen backbone without its top,
then AveragePooling2D(4x4), Flatten, Dense(64, relu), Dropout(0.5) and
Dense(3, softmax), with L2 on the two dense kernels.

Keras is imported only when a network is built, so listing them is instant.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import CLASSES

if TYPE_CHECKING:
    import keras

NETWORKS = (
    "DenseNet121", "DenseNet169", "DenseNet201",
    "InceptionResNetV2", "InceptionV3",
    "MobileNet", "MobileNetV2",
    "NASNetLarge", "NASNetMobile",
    "ResNet50V2", "ResNet101V2", "ResNet152V2",
    "VGG16", "VGG19", "Xception",
)  # fmt: skip

DEFAULT_BATCH_SIZE = 8
BATCH_SIZES = {"VGG16": 32}  # the one notebook that used another value

# An ensemble of n took the first n names of these lists in 2020.
ORDER = {
    "voting": (
        "VGG16", "DenseNet121", "Xception", "VGG19", "MobileNet",
        "InceptionV3", "ResNet101V2", "DenseNet201", "ResNet50V2", "ResNet152V2",
        # Ensemble_15 listed all fifteen in another order. Adding
        # probabilities does not depend on order, so the last five follow here.
        "InceptionResNetV2", "MobileNetV2", "DenseNet169", "NASNetMobile", "NASNetLarge",
    ),
    "stacking": (
        "Xception", "VGG16", "VGG19", "ResNet50V2", "ResNet101V2",
        "ResNet152V2", "InceptionV3", "InceptionResNetV2", "MobileNet", "MobileNetV2",
        "DenseNet121", "DenseNet169", "DenseNet201", "NASNetMobile", "NASNetLarge",
    ),
}  # fmt: skip
METHODS = tuple(ORDER)
ENSEMBLE_SIZES = (3, 5, 7, 10, 15)


def check_name(name: str) -> str:
    if name not in NETWORKS:
        raise ValueError(f"Unknown network {name!r}. Known networks: {', '.join(NETWORKS)}")
    return name


def batch_size(name: str) -> int:
    return BATCH_SIZES.get(check_name(name), DEFAULT_BATCH_SIZE)


def ensemble_members(method: str, size: int) -> list[str]:
    """The first `size` networks in the order the 2020 notebooks used."""
    if method not in ORDER:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, got {method!r}")
    if not 1 <= size <= len(NETWORKS):
        raise ValueError(f"size must be between 1 and {len(NETWORKS)}, got {size}")
    return list(ORDER[method][:size])


def recorded_ensembles() -> dict[str, tuple[str, list[str]]]:
    """The ten ensembles of 2020: name -> (method, networks). COVIDEn is stacking_5."""
    return {
        f"{method}_{size}": (method, ensemble_members(method, size))
        for method in METHODS
        for size in ENSEMBLE_SIZES
    }


def build(
    name: str,
    input_size: int = 480,
    weights: str | None = "imagenet",
    l2: float = 1e-4,
    head_units: int = 64,
    dropout: float = 0.5,
    pool_size: int = 4,
) -> keras.Model:
    """Build one network with a frozen backbone and the 2020 head.

    `weights="imagenet"` downloads the ImageNet weights on first use.
    `weights=None` uses random weights and downloads nothing.
    """
    import keras
    from keras import layers, regularizers

    backbone = getattr(keras.applications, check_name(name))
    inputs = keras.Input(shape=(input_size, input_size, 3))
    base = backbone(weights=weights, include_top=False, input_tensor=inputs)
    base.trainable = False

    x = base.output
    # At small input sizes the feature map can be smaller than the 4x4 pool.
    pool = tuple(min(pool_size, side) for side in x.shape[1:3])
    x = layers.AveragePooling2D(pool_size=pool)(x)
    x = layers.Flatten(name="flatten")(x)
    penalty = regularizers.l2(l2) if l2 else None
    x = layers.Dense(head_units, activation="relu", kernel_regularizer=penalty)(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", kernel_regularizer=penalty)(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)
