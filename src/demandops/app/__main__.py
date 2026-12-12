"""python -m demandops.app  ->  http://127.0.0.1:8000"""

import argparse
from pathlib import Path

import uvicorn

from .server import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DemandOps: retraining policies, registry and forecasts")
    parser.add_argument("--root", default=".", help="project folder with results/ and configs/")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(Path(args.root)), host=args.host, port=args.port, log_level="info")
