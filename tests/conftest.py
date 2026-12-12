import warnings
from dataclasses import replace

import pytest

from demandops.config import Config
from demandops.data import toy
from demandops.pipeline import run

warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def data():
    return toy(300)


@pytest.fixture(scope="session")
def config():
    return Config(max_iter=15, n_bootstrap=100, sensitivity_windows=(3,))


@pytest.fixture(scope="session")
def project(tmp_path_factory, data, config):
    """A full pipeline run in a temporary folder, with its own MLflow store."""
    root = tmp_path_factory.mktemp("project")
    cfg = replace(config, results_dir=str(root / "results"), tracking_uri=f"sqlite:///{root}/mlflow.db")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        payload = run(cfg, data)
    return root, cfg, payload
