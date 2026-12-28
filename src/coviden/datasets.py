"""How the data catalog loads and saves the files Kedro has no type for."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from kedro.io import AbstractDataset, DatasetError

from .images import Images, Record, read_split, write_split


class _File(AbstractDataset):
    """A dataset kept in one file or folder on this computer."""

    def __init__(self, filepath: str, metadata: dict | None = None):
        self._path = Path(filepath)
        self.metadata = metadata

    def _exists(self) -> bool:
        return self._path.exists()

    def _describe(self) -> dict[str, Any]:
        return {"filepath": str(self._path)}


class ImageList(_File):
    """A COVIDx split file."""

    def load(self) -> list[Record]:
        return read_split(self._path)

    def save(self, records: list[Record]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_split(self._path, records)


class ImageFolder(_File):
    """A folder of images. Loading it gives an `Images`, which reads one at a time."""

    def __init__(self, filepath: str, top_percent: float, metadata: dict | None = None):
        super().__init__(filepath, metadata)
        self._top_percent = top_percent

    def load(self) -> Images:
        return Images(self._path, self._top_percent)

    def save(self, images: dict[str, np.ndarray]) -> None:
        self._path.mkdir(parents=True, exist_ok=True)
        for name, image in images.items():
            cv2.imwrite(str(self._path / name), image)


class KerasModel(_File):
    """A trained network."""

    def load(self):
        import keras

        return keras.models.load_model(self._path, compile=False)

    def save(self, model) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        model.save(self._path)


class Predictions(_File):
    """What one network says about one list of images.

    The file remembers the exact model, image list and settings it was made
    from. If any of them changes, the file no longer counts as existing, so
    `kedro run --only-missing-outputs` makes it again. Loading it is an error,
    so an ensemble can never use the answers of an older network.
    """

    def __init__(
        self,
        filepath: str,
        made_from: dict[str, dict[str, str]],
        settings: dict[str, Any] | None = None,
        metadata: dict | None = None,
    ):
        super().__init__(filepath, metadata)
        self._sources = {name: Path(entry["filepath"]) for name, entry in made_from.items()}
        self._settings = settings or {}

    def _fingerprint(self) -> str:
        parts: dict[str, Any] = dict(self._settings)
        for name, path in self._sources.items():
            with open(path, "rb") as f:
                parts[name] = hashlib.file_digest(f, "sha256").hexdigest()
        return json.dumps(parts, sort_keys=True)

    def _exists(self) -> bool:
        if not self._path.exists() or not all(p.exists() for p in self._sources.values()):
            return False
        with np.load(self._path) as saved:
            return str(saved["made_from"]) == self._fingerprint()

    def load(self) -> np.ndarray:
        if not self._path.exists():
            raise DatasetError(f"{self._path} is missing. Run the predict pipeline first.")
        if not self._exists():
            raise DatasetError(
                f"{self._path} is out of date: the network, the image list or the crop has "
                "changed since. Run the predict pipeline again."
            )
        with np.load(self._path) as saved:
            return saved["probabilities"]

    def save(self, probabilities: np.ndarray) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self._path, probabilities=probabilities, made_from=self._fingerprint())
