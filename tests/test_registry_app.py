import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from demandops import tracking
from demandops.app.server import create_app
from demandops.app.service import rows_for_day, season_of
from demandops.report import build_report


def test_registry_holds_the_champion(project):
    _, config, payload = project
    model, version = tracking.load_champion(config)
    champions = [v for v in payload["versions"] if v["champion"]]
    assert len(champions) == 1 and champions[0]["version"] == int(version.version)
    assert len(model.predict(rows_for_day(date(2011, 8, 1), 1, 20, 50, 10, False))) == 24


def test_report_fills_the_readme(project):
    root, config, _ = project
    readme = root / "README.md"
    readme.write_text("a\n<!-- RESULTS:START -->\nSTALE\n<!-- RESULTS:END -->\nz\n")
    r = build_report(config, readme)
    text = readme.read_text()
    assert "STALE" not in text and r["findings"][0] in text and (Path(config.results_dir) / "policies.png").exists()


@pytest.fixture(scope="module")
def client(project):
    root, config, _ = project
    path = root / "pipeline.yaml"
    path.write_text(yaml.safe_dump({"results_dir": config.results_dir, "tracking_uri": config.tracking_uri}))
    return TestClient(create_app(root, path))


def test_api_serves_the_champion(client):
    assert client.get("/health").json()["alias"] == "champion"
    forecast = client.post("/api/predict", json={"day": "2011-09-05"}).json()
    assert len(forecast["hours"]) == 24 and forecast["total"] == pytest.approx(sum(forecast["hours"]))
    assert client.post("/api/reload").status_code == 200
    json.dumps(client.get("/api/results").json())
    assert client.get("/").status_code == 200


@pytest.mark.parametrize("bad", [{"day": "yesterday"}, {"day": "2030-01-01"}, {"weather": 7}, {"temperature": 80}])
def test_api_rejects_bad_requests(client, bad):
    response = client.post("/api/predict", json=bad)
    assert response.status_code == 400 and response.json()["detail"]


def test_api_without_a_model_explains_why(tmp_path):
    (tmp_path / "c.yaml").write_text("seed: 0\n")

    def broken(config):
        raise RuntimeError("no registry")

    client = TestClient(create_app(tmp_path, tmp_path / "c.yaml", factory=broken))
    assert "make pipeline" in client.post("/api/predict", json={}).json()["detail"]


def test_calendar_matches_the_dataset():
    assert [season_of(date(2011, m, 25)) for m in (1, 4, 7, 10)] == [1, 2, 3, 4]
    row = rows_for_day(date(2011, 1, 1), 2, 8.0, 81, 0, False).iloc[0]
    assert (row["weekday"], row["workingday"], row["season"]) == (6, 0, 1)  # as in hour.csv
