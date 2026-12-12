"""Integration tests for the hosted /projects site and its run analytics."""

import base64
import json

import torch
from fastapi.testclient import TestClient

from wordlenet.data.vocab import load_vocab
from wordlenet.models import build_model
from wordlenet.web import create_web_app

GAME = "/projects/wordlenet"


def _make_client(**kwargs) -> TestClient:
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
    app = create_web_app(analytics_db=":memory:", vocab=vocab, model=model, **kwargs)
    return TestClient(app)


def _solve(client: TestClient, secret: str, **extra) -> dict:
    r = client.post(f"{GAME}/api/solve", json={"secret": secret, "session_id": "sess-a", **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_pages_render_without_leftover_placeholders() -> None:
    client = _make_client()
    for path, marker in (("/projects", "WordleNet"), (GAME, "Watch it play")):
        r = client.get(path)
        assert r.status_code == 200
        assert marker in r.text
        assert "{{" not in r.text
    projects = client.get("/projects").text
    assert f'href="{GAME}"' in projects
    assert 'href="/projects/chess/"' in projects
    for repo in ("Chess-Engine", "Better-Youtube", "Regex-Engine", "Malware-Classification", "BrainTumorDetection"):
        assert f"github.com/Luka98122/{repo}" in projects
    assert client.get("/projects/healthz").text == "ok"


def test_validate_and_random() -> None:
    client = _make_client()
    assert client.get(f"{GAME}/api/validate/CRANE").json()["valid"] is True
    assert client.get(f"{GAME}/api/validate/zzzzz").json()["valid"] is False
    word = client.get(f"{GAME}/api/random").json()["word"]
    assert client.get(f"{GAME}/api/validate/{word}").json()["is_answer"] is True


def test_solve_logs_word_guesses_timestamp_and_ip() -> None:
    client = _make_client()
    body = _solve(client, "Crane")
    assert body["secret"] == "crane"
    assert 1 <= len(body["steps"]) <= 6

    run = client.app.state.store.get_run(body["run_id"])
    assert run["secret"] == "crane"
    assert json.loads(run["guesses"]) == [s["guess"] for s in body["steps"]]
    assert json.loads(run["tiles"]) == [s["tiles"] for s in body["steps"]]
    assert run["num_turns"] == len(body["steps"])
    assert bool(run["won"]) == body["won"]
    assert run["created_at"].endswith("Z") and "T" in run["created_at"]
    assert run["ip"] == "testclient"
    assert run["played_again"] == 0

    assert client.post(f"{GAME}/api/solve", json={"secret": "zzzzz"}).status_code == 400


def test_x_real_ip_only_trusted_from_local_proxy() -> None:
    client = _make_client()
    r = client.post(
        f"{GAME}/api/solve", json={"secret": "crane"}, headers={"X-Real-IP": "203.0.113.9"}
    )
    # The test client is not the local nginx, so a spoofed header must be ignored.
    assert client.app.state.store.get_run(r.json()["run_id"])["ip"] == "testclient"


def test_play_again_is_recorded_on_press_and_linked_to_next_run() -> None:
    client = _make_client()
    store = client.app.state.store
    first = _solve(client, "crane")["run_id"]

    # Another browser can't mark someone else's run.
    r = client.post(f"{GAME}/api/runs/{first}/play-again", json={"session_id": "sess-b"})
    assert r.json() == {"ok": False}
    assert store.get_run(first)["played_again"] == 0

    r = client.post(f"{GAME}/api/runs/{first}/play-again", json={"session_id": "sess-a"})
    assert r.json() == {"ok": True}
    run = store.get_run(first)
    assert run["played_again"] == 1 and run["played_again_at"]
    assert run["next_run_id"] is None  # pressed, but no new game started yet

    second = _solve(client, "pizza", previous_run_id=first)["run_id"]
    assert store.get_run(first)["next_run_id"] == second
    assert store.get_run(second)["previous_run_id"] == first
    assert store.get_run(second)["played_again"] == 0

    client.post(f"{GAME}/api/runs/{second}/replay", json={"session_id": "sess-a"})
    assert store.get_run(second)["replay_count"] == 1


def test_rate_limit() -> None:
    client = _make_client(solves_per_minute=2)
    _solve(client, "crane")
    _solve(client, "pizza")
    assert client.post(f"{GAME}/api/solve", json={"secret": "vivid"}).status_code == 429


def test_admin_requires_password() -> None:
    assert _make_client(admin_password="").get(f"{GAME}/admin").status_code == 404

    client = _make_client(admin_password="s3cret")
    _solve(client, "crane")
    assert client.get(f"{GAME}/admin").status_code == 401
    bad = {"Authorization": "Basic " + base64.b64encode(b"luka:nope").decode()}
    assert client.get(f"{GAME}/admin", headers=bad).status_code == 401

    ok = {"Authorization": "Basic " + base64.b64encode(b"luka:s3cret").decode()}
    page = client.get(f"{GAME}/admin", headers=ok)
    assert page.status_code == 200 and "CRANE" in page.text
    csv_text = client.get(f"{GAME}/admin/runs.csv", headers=ok).text
    assert csv_text.splitlines()[0].startswith("id,created_at,ip,")
    assert "crane" in csv_text


def test_layer_trace_matches_the_model_and_reaches_the_page() -> None:
    from wordlenet.engine.feedback import compute_feedback
    from wordlenet.models.encoding import encode_game_states
    from wordlenet.web.trace import forward_with_trace

    vocab = load_vocab()
    model = build_model(
        "wordlenet", vocab, head_type="gated_compositional",
        d_stream=64, d_model=96, n_transformer_layers=2, n_constraint_blocks=2,
    )
    model.eval()
    histories = [
        [],
        [("slate", compute_feedback("slate", "fjord"))],
        [("slate", compute_feedback("slate", "vivid")), ("poind", compute_feedback("poind", "vivid"))],
    ]
    for history in histories:
        with torch.no_grad():
            expected, _ = model(encode_game_states([history]))
        got, raw = forward_with_trace(model, history)
        assert torch.allclose(got, expected[0], atol=1e-4), "traced pass must equal the real one"
        assert len(raw["attention"]) == 2 and raw["attention"][0].numel() == 5 * len(history)
        assert float(raw["gate"].min()) >= 0.0 and float(raw["gate"].max()) <= 1.0

    client = _make_client()
    steps = _solve(client, "crane")["steps"]
    for i, step in enumerate(steps):
        net = step["net"]
        assert len(base64.b64decode(net["history"][0])) == 64
        assert len(base64.b64decode(net["clues"][0])) == 64
        assert len(base64.b64decode(net["gate"])) == 64
        assert len(base64.b64decode(net["mixed"][1])) == 96
        assert len(net["attention"][0]) == 5 * i
        assert 0.0 <= net["history_share"] <= 1.0
        assert net["words"] and all(0 <= w < vocab.vocab_size and 1 <= q <= 255 for w, q in net["words"])


def test_word_list_matches_the_models_output_order() -> None:
    vocab = load_vocab()
    text = _make_client().get(f"{GAME}/api/words").text
    assert len(text) == 5 * vocab.vocab_size
    for i in (0, 1234, vocab.vocab_size - 1):
        assert text[5 * i : 5 * i + 5] == vocab.decode_word(i)
