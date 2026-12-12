"""Download the data if needed, replay the retraining policies and register the production model."""

import argparse
import logging
import os
from dataclasses import replace

from demandops.config import load_config
from demandops.data import download, load
from demandops.pipeline import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipeline.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config(args.config)
    if os.environ.get("MLFLOW_TRACKING_URI"):
        config = replace(config, tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    run(config, load(download(config.data_path)))
