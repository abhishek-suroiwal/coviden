"""The fifteen ensemble members and how each one is built.

Every member in the 2020 notebooks was the same recipe with a different
`tf.keras.applications` backbone: a frozen backbone without its top, then
AveragePooling2D(4x4) -> Flatten -> Dense(64, relu) -> Dropout(0.5) ->
Dense(3, softmax), with L2(1e-4) on the kernels. This module holds that
recipe once.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import keras
from keras import layers, regularizers

NUM_CLASSES = 3


@dataclass(frozen=True)
class Member:
    name: str
    constructor: Callable[..., keras.Model]
    # Batch size the 2020 notebook used for this network, when it differed
    # from the default of 8.
    batch_size: int | None = None


_A = keras.applications

MEMBERS: dict[str, Member] = {
    m.name: m
    for m in [
        Member("DenseNet121", _A.DenseNet121),
        Member("DenseNet169", _A.DenseNet169),
        Member("DenseNet201", _A.DenseNet201),
        Member("InceptionResNetV2", _A.InceptionResNetV2),
        Member("InceptionV3", _A.InceptionV3),
        Member("MobileNet", _A.MobileNet),
        Member("MobileNetV2", _A.MobileNetV2),
        Member("NASNetLarge", _A.NASNetLarge),
        Member("NASNetMobile", _A.NASNetMobile),
        Member("ResNet50V2", _A.ResNet50V2),
        Member("ResNet101V2", _A.ResNet101V2),
        Member("ResNet152V2", _A.ResNet152V2),
        Member("VGG16", _A.VGG16, batch_size=32),
        Member("VGG19", _A.VGG19),
        Member("Xception", _A.Xception),
    ]
}

# Member order used by the 2020 ensemble notebooks: an ensemble of n members
# took the first n names of the list.
VOTING_ORDER = [
    "VGG16", "DenseNet121", "Xception", "VGG19", "MobileNet",
    "InceptionV3", "ResNet101V2", "DenseNet201", "ResNet50V2", "ResNet152V2",
    # Ensemble_15 listed all fifteen in a different order; summing
    # probabilities does not depend on order, so the remaining five follow.
    "InceptionResNetV2", "MobileNetV2", "DenseNet169", "NASNetMobile", "NASNetLarge",
]
STACKING_ORDER = [
    "Xception", "VGG16", "VGG19", "ResNet50V2", "ResNet101V2",
    "ResNet152V2", "InceptionV3", "InceptionResNetV2", "MobileNet", "MobileNetV2",
    "DenseNet121", "DenseNet169", "DenseNet201", "NASNetMobile", "NASNetLarge",
]
ENSEMBLE_SIZES = (3, 5, 7, 10, 15)


def get_member(name: str) -> Member:
    try:
        return MEMBERS[name]
    except KeyError:
        known = ", ".join(sorted(MEMBERS))
        raise ValueError(f"Unknown model {name!r}. Known models: {known}") from None


def ensemble_members(method: str, n: int) -> list[str]:
    """The first `n` members in the order the 2020 notebooks used."""
    order = {"voting": VOTING_ORDER, "stacking": STACKING_ORDER}[method]
    if not 1 <= n <= len(order):
        raise ValueError(f"n must be between 1 and {len(order)}, got {n}")
    return order[:n]


def build_member(
    name: str,
    input_size: int = 480,
    weights: str | None = "imagenet",
    l2: float = 1e-4,
    head_units: int = 64,
    dropout: float = 0.5,
    pool_size: int = 4,
) -> keras.Model:
    """Build one ensemble member with a frozen backbone and the 2020 head.

    `weights=None` builds the backbone with random weights and downloads
    nothing. `weights="imagenet"` fetches the ImageNet weights from Google's
    Keras storage on first use (as the 2020 notebooks did).
    """
    member = get_member(name)
    inputs = keras.Input(shape=(input_size, input_size, 3))
    base = member.constructor(weights=weights, include_top=False, input_tensor=inputs)
    base.trainable = False

    x = base.output
    # The notebooks pooled 4x4. At reduced input sizes the backbone's feature
    # map can be smaller than that, so the pool is capped at the map size.
    pool = (min(pool_size, x.shape[1]), min(pool_size, x.shape[2]))
    x = layers.AveragePooling2D(pool_size=pool)(x)
    x = layers.Flatten(name="flatten")(x)
    reg = regularizers.l2(l2) if l2 else None
    x = layers.Dense(head_units, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", kernel_regularizer=reg)(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=name)
