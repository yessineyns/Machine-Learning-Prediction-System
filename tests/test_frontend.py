"""The dashboard is served by FastAPI; check the static files and figures load."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_DB_PATH", str(tmp_path / "test.db"))
    from api.main import app
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("path", ["/", "/app.js", "/styles.css"])
def test_frontend_files_are_served(client, path):
    assert client.get(path).status_code == 200


def test_index_references_every_figure_that_exists(client):
    import re
    html = client.get("/").text
    for src in re.findall(r'src="(/figures/[^"]+)"', html):
        assert client.get(src).status_code == 200, src
