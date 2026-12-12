"""Whole pipeline, MLflow included, on invented data: no download."""

import logging
import shutil
from pathlib import Path

from demandops.config import load_config
from demandops.data import toy
from demandops.pipeline import run
from demandops.report import build_report

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config("configs/smoke.yaml")
    shutil.rmtree(config.results_dir, ignore_errors=True)
    Path(config.results_dir).mkdir(parents=True)
    run(config, toy(300))
    build_report(config, readme=None)
    print("smoke run complete")
