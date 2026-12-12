"""Rebuild tables, figures and the README results block from results/results.json."""

import argparse

from demandops.config import load_config
from demandops.report import build_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()
    build_report(load_config(args.config), args.readme)
