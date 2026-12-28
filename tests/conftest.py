import os
import shutil
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("DO_NOT_TRACK", "1")

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def made_up(tmp_path_factory):
    """Made-up images on disk: {"train": (records, images), "test": (records, images)}."""
    from coviden.datasets import ImageFolder
    from coviden.synthetic import make_images

    out = {}
    for part, counts in (("train", [40, 40, 16]), ("test", [10, 10, 6])):
        records, pictures = make_images(part, counts, height=200, width=180, seed=0)
        folder = ImageFolder(str(tmp_path_factory.mktemp(part)), top_percent=0.08)
        folder.save(pictures)
        out[part] = (records, folder.load())
    return out


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    """Run Kedro on the demo settings, writing to a temporary folder."""
    from kedro.framework.session import KedroSession
    from kedro.framework.startup import bootstrap_project

    bootstrap_project(REPO)
    base = tmp_path_factory.mktemp("project")
    shutil.copytree(REPO / "conf", base / "conf")
    settings = base / "conf" / "demo" / "globals.yml"
    settings.write_text(settings.read_text().replace("data/demo", str(base / "data")))
    parameters = base / "conf" / "demo" / "parameters.yml"
    parameters.write_text(parameters.read_text().replace("input_size: 128", "input_size: 64"))

    def run(env="demo", **options):
        with KedroSession.create(REPO, env=env, conf_source=str(base / "conf")) as session:
            session.run(**options)

    def catalog(env="demo"):
        with KedroSession.create(REPO, env=env, conf_source=str(base / "conf")) as session:
            return session.load_context().catalog

    run.catalog = catalog
    run.data = base / "data"
    return run
