"""Integration tests for the FastAPI interactive WordleNet live viewer."""

from fastapi.testclient import TestClient

from wordlenet.data.vocab import load_vocab
from wordlenet.models import build_model
from wordlenet.viewer.server import create_app


def _make_test_client() -> TestClient:
    vocab = load_vocab()
    model = build_model(
        "wordlenet",
        vocab,
        head_type="gated_compositional",
        d_stream=64,
        d_model=96,
        n_transformer_layers=1,
        n_constraint_blocks=1,
    )
    app = create_app(vocab=vocab, model=model)
    return TestClient(app)


def test_viewer_html_and_info_endpoints() -> None:
    client = _make_test_client()
    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "WordleNet Live Viewer" in r_html.text

    r_info = client.get("/api/info")
    assert r_info.status_code == 200
    data = r_info.json()
    assert data["vocab_size"] == 12953
    assert data["num_answers"] == 2309
    assert len(data["challenges"]) > 0


def test_viewer_validate_and_solve_endpoints() -> None:
    client = _make_test_client()
    assert client.get("/api/validate/crane").json()["valid"] is True
    assert client.get("/api/validate/zzzzz").json()["valid"] is False

    r_solve = client.post("/api/solve", json={"secret": "crane", "temperature": 0.0, "allow_repeats": True})
    assert r_solve.status_code == 200
    body = r_solve.json()
    assert body["secret"] == "crane"
    assert 1 <= len(body["steps"]) <= 6
    for step in body["steps"]:
        assert len(step["guess"]) == 5
        assert len(step["tiles"]) == 5
        assert len(step["top_predictions"]) == 10

    r_bad = client.post("/api/solve", json={"secret": "zzzzz"})
    assert r_bad.status_code == 400


def test_viewer_mystery_next_move_endpoint() -> None:
    client = _make_test_client()
    r = client.post(
        "/api/next-move",
        json={"history": [{"guess": "soare", "tiles": [0, 0, 1, 2, 1]}], "allow_repeats": False},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["turn"] == 2
    assert len(body["guess"]) == 5
    assert body["guess"] != "soare"
