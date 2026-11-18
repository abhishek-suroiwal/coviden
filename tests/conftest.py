import os

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    from covid_dnns.synthetic import make_dataset
    return make_dataset(tmp_path_factory.mktemp("synthetic"))
