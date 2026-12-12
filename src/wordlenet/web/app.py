"""Hosted FastAPI app mounted at /projects on luka98122.com.

Routes
------
GET  /projects                               Portfolio page (project cards)
GET  /projects/wordlenet                     Pick-a-word game page
GET  /projects/wordlenet/api/validate/{w}    Is `w` a valid 5-letter word?
GET  /projects/wordlenet/api/random          Random official Wordle answer
GET  /projects/wordlenet/api/words           Every word the model can output, concatenated
POST /projects/wordlenet/api/solve           Model plays against the picked word (logged as a run)
POST /projects/wordlenet/api/runs/{id}/play-again  Visitor pressed "Play again" (logged)
POST /projects/wordlenet/api/runs/{id}/replay  Visitor re-watched a run (logged)
GET  /projects/wordlenet/admin               Analytics dashboard (HTTP Basic auth)
GET  /projects/wordlenet/admin/runs.csv      Full analytics export (HTTP Basic auth)
GET  /projects/healthz                       Liveness check
"""

from __future__ import annotations

import html
import json
import os
import random
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from wordlenet.data.vocab import WordleVocab, load_vocab
from wordlenet.models.wordlenet import load_checkpoint
from wordlenet.training.evaluate import play_episode
from wordlenet.web.analytics import AnalyticsStore
from wordlenet.web.trace import trace_layers

ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "wordlenet_best.pt"
ASSETS_DIR = ROOT / "assets"
TRUSTED_PROXIES = {"127.0.0.1", "::1"}

BASE = "/projects"
GAME = f"{BASE}/wordlenet"


class SolveRequest(BaseModel):
    secret: str = Field(..., min_length=5, max_length=5)
    session_id: Optional[str] = Field(None, max_length=64)
    previous_run_id: Optional[str] = Field(None, max_length=64)


class ReplayRequest(BaseModel):
    session_id: Optional[str] = Field(None, max_length=64)


class RateLimiter:
    """Simple in-memory sliding-window limiter keyed by client IP."""

    def __init__(self, max_events: int, window_s: float) -> None:
        self.max_events = max_events
        self.window_s = window_s
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._events[key]
            while q and now - q[0] > self.window_s:
                q.popleft()
            if len(q) >= self.max_events:
                return False
            q.append(now)
            if len(self._events) > 10000:  # bound memory
                for k in [k for k, v in self._events.items() if not v][:5000]:
                    del self._events[k]
            return True


def client_ip(request: Request) -> str:
    """Real visitor IP. nginx sets X-Real-IP; only trust it when the peer is the local proxy."""
    peer = request.client.host if request.client else ""
    if peer in TRUSTED_PROXIES:
        real = request.headers.get("x-real-ip", "").strip()
        if real:
            return real
    return peer


def _render(name: str, replacements: Dict[str, str]) -> str:
    text = (STATIC_DIR / name).read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def create_web_app(
    analytics_db: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    vocab: Optional[WordleVocab] = None,
    model: Optional[torch.nn.Module] = None,
    admin_password: Optional[str] = None,
    torch_threads: int = 1,
    solves_per_minute: int = 30,
) -> FastAPI:
    torch.set_num_threads(max(1, torch_threads))
    v = vocab or load_vocab()
    splits = v.get_or_create_splits()
    test_set = set(splits.test_words)
    metrics: Dict[str, Any] = {}

    if model is None:
        model, ckpt = load_checkpoint(checkpoint_path or DEFAULT_CHECKPOINT, v, device="cpu")
        metrics = ckpt.get("metrics", {})
    model.eval()

    db_path = analytics_db or os.environ.get("WORDLENET_ANALYTICS_DB") or (ROOT / ".cache" / "analytics.db")
    store = AnalyticsStore(db_path)
    password = admin_password if admin_password is not None else os.environ.get("WORDLENET_ADMIN_PASSWORD", "")
    limiter = RateLimiter(solves_per_minute, 60.0)
    infer_lock = threading.Lock()

    app = FastAPI(title="luka98122 projects", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store = store
    if ASSETS_DIR.exists():
        app.mount(f"{GAME}/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

    def pct(x: Any, default: str) -> str:
        return f"{float(x) * 100:.1f}%" if isinstance(x, (int, float)) else default

    page_vars = {
        "TEST_WIN": pct(metrics.get("test_win_rate"), "95.2%"),
        "ALL_WIN": pct(metrics.get("all_win_rate"), "98.7%"),
        "ALL_AVG": f"{metrics['all_avg_guesses']:.2f}" if "all_avg_guesses" in metrics else "3.66",
        "NUM_PARAMS": f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M",
        "VOCAB": f"{v.vocab_size:,}",
        "NUM_TEST": str(len(splits.test_words)),
        "NUM_ANSWERS": f"{v.num_answers:,}",
        "VOCAB_N": str(v.vocab_size),
        "D_STREAM": str(getattr(model, "d_stream", 192)),
        "D_MODEL": str(getattr(model, "d_model", 256)),
        "N_HISTORY": str(len(model.transformer.layers)) if hasattr(model, "transformer") else "3",
        "N_CLUES": str(len(model.con_blocks) + 1) if hasattr(model, "con_blocks") else "4",
    }

    # ---------------- pages ----------------
    @app.get(BASE, response_class=HTMLResponse)
    def projects_page() -> HTMLResponse:
        return HTMLResponse(_render("projects.html", page_vars))

    @app.get(f"{BASE}/", include_in_schema=False)
    def projects_slash() -> RedirectResponse:
        return RedirectResponse(BASE, status_code=301)

    @app.get(GAME, response_class=HTMLResponse)
    def game_page() -> HTMLResponse:
        return HTMLResponse(_render("wordlenet.html", page_vars))

    @app.get(f"{GAME}/", include_in_schema=False)
    def game_slash() -> RedirectResponse:
        return RedirectResponse(GAME, status_code=301)

    @app.get(f"{BASE}/healthz", response_class=PlainTextResponse)
    def healthz() -> str:
        return "ok"

    # ---------------- game API ----------------
    @app.get(f"{GAME}/api/validate/{{word}}")
    def validate(word: str) -> Dict[str, Any]:
        w = word.strip().lower()
        return {"word": w, "valid": len(w) == 5 and w in v, "is_answer": w in v.answer_to_ans_id}

    all_words = "".join(v.decode_word(i) for i in range(v.vocab_size))

    @app.get(f"{GAME}/api/words", response_class=PlainTextResponse)
    def words() -> PlainTextResponse:
        """Every word the model can say, in output order, five letters each with no separator."""
        return PlainTextResponse(all_words, headers={"Cache-Control": "public, max-age=86400"})

    @app.get(f"{GAME}/api/random")
    def random_word() -> Dict[str, str]:
        return {"word": random.choice(v.answers)}

    @app.post(f"{GAME}/api/solve")
    def solve(req: SolveRequest, request: Request) -> Dict[str, Any]:
        ip = client_ip(request)
        if not limiter.allow(ip):
            raise HTTPException(status_code=429, detail="Too many games in a minute. Take a breather and try again.")
        secret = req.secret.strip().lower()
        if secret not in v:
            raise HTTPException(status_code=400, detail=f"'{secret.upper()}' isn't in the 5-letter word list.")

        with infer_lock:
            trace = play_episode(model, v, secret, device="cpu", top_k=5, allow_repeats=True)
            # What each layer computed before every guess, for the "watch it think" view.
            layers = [
                trace_layers(model, [(p.guess, p.pattern) for p in trace.steps[:i]])
                for i in range(len(trace.steps))
            ]

        guesses = [s.guess for s in trace.steps]
        tiles = [list(s.tiles) for s in trace.steps]
        run_id = store.record_run(
            secret=secret,
            guesses=guesses,
            tiles=tiles,
            won=trace.won,
            ip=ip,
            user_agent=request.headers.get("user-agent"),
            session_id=req.session_id,
            previous_run_id=req.previous_run_id,
        )
        return {
            "run_id": run_id,
            "secret": secret,
            "won": trace.won,
            "num_turns": trace.num_turns,
            "seen_in_training": (secret in v.answer_to_ans_id) and (secret not in test_set) and (secret not in set(splits.val_words)),
            "steps": [
                {
                    "turn": s.turn,
                    "guess": s.guess,
                    "tiles": list(s.tiles),
                    "top": [{"word": w, "prob": round(p, 4)} for w, p in s.top_predictions[:5]],
                    "entropy_bits": round(s.policy_entropy_bits, 3),
                    "consistent": s.is_consistent_guess,
                    "net": net,
                }
                for s, net in zip(trace.steps, layers)
            ],
        }

    @app.post(f"{GAME}/api/runs/{{run_id}}/play-again")
    def play_again(run_id: str, req: ReplayRequest) -> Dict[str, bool]:
        return {"ok": store.record_play_again(run_id, req.session_id)}

    @app.post(f"{GAME}/api/runs/{{run_id}}/replay")
    def replay(run_id: str, req: ReplayRequest) -> Dict[str, bool]:
        return {"ok": store.record_replay(run_id, req.session_id)}

    # ---------------- admin ----------------
    security = HTTPBasic(auto_error=False)

    def require_admin(creds: Optional[HTTPBasicCredentials] = Depends(security)) -> None:
        if not password:
            raise HTTPException(status_code=404)
        ok = creds is not None and secrets.compare_digest(creds.username, "luka") and secrets.compare_digest(
            creds.password, password
        )
        if not ok:
            raise HTTPException(status_code=401, headers={"WWW-Authenticate": 'Basic realm="wordlenet-admin"'})

    @app.get(f"{GAME}/admin", response_class=HTMLResponse, dependencies=[Depends(require_admin)])
    def admin() -> HTMLResponse:
        return HTMLResponse(_admin_html(store.summary(), store.recent_runs(300)))

    @app.get(f"{GAME}/admin/runs.csv", dependencies=[Depends(require_admin)])
    def admin_csv() -> Response:
        return Response(
            store.export_csv(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="wordlenet_runs.csv"'},
        )

    return app


def _admin_html(summary: Dict[str, Any], runs: List[Dict[str, Any]]) -> str:
    e = html.escape
    n = summary["runs"] or 0
    win_rate = f"{summary['wins'] / n * 100:.1f}%" if n else "—"
    again_rate = f"{summary['played_again'] / n * 100:.1f}%" if n else "—"
    avg_won = f"{summary['avg_turns_won']:.2f}" if summary["avg_turns_won"] else "—"
    tile_color = {0: "#3a3a3c", 1: "#b59f3b", 2: "#538d4e"}

    def board(guesses_json: str, tiles_json: str) -> str:
        out = []
        for g, t in zip(json.loads(guesses_json), json.loads(tiles_json)):
            cells = "".join(
                f'<span style="background:{tile_color[c]}">{e(ch.upper())}</span>' for ch, c in zip(g, t)
            )
            out.append(f'<div class="w">{cells}</div>')
        return "".join(out)

    rows = "".join(
        f"""<tr>
          <td class="mono">{e(r['created_at'].replace('T', ' ').replace('Z', ''))}</td>
          <td class="mono">{e(r['ip'] or '')}</td>
          <td class="mono big">{e(r['secret'].upper())}</td>
          <td>{board(r['guesses'], r['tiles'])}</td>
          <td>{'✅' if r['won'] else '❌'} {r['num_turns']}/6</td>
          <td>{'yes' if r['played_again'] else ''}</td>
          <td>{r['replay_count'] or ''}</td>
          <td class="ua" title="{e(r['user_agent'] or '')}">{e((r['user_agent'] or '')[:60])}</td>
        </tr>"""
        for r in runs
    )
    top = ", ".join(f"{e(t['secret'].upper())} ({t['n']})" for t in summary["top_words"]) or "—"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>WordleNet analytics</title>
<meta name="robots" content="noindex">
<style>
body{{background:#0b0b0c;color:#f4f4f1;font:14px/1.45 system-ui,sans-serif;margin:0;padding:24px}}
h1{{margin:0 0 16px;font-size:22px}} .stats{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}}
.s{{background:#141416;border:1px solid #242428;border-radius:12px;padding:10px 14px}} .s b{{display:block;font-size:20px;color:#c8f43c}}
table{{width:100%;border-collapse:collapse;margin-top:14px}} th,td{{border-bottom:1px solid #242428;padding:6px 8px;text-align:left;vertical-align:top}}
th{{color:#8d8d93;font-weight:500;position:sticky;top:0;background:#0b0b0c}} .mono{{font-family:ui-monospace,Menlo,monospace}} .big{{font-weight:700}}
.w{{display:flex;gap:2px;margin-bottom:2px}} .w span{{width:18px;height:18px;display:grid;place-items:center;font:700 11px ui-monospace,monospace;border-radius:3px}}
.ua{{color:#8d8d93;font-size:12px;max-width:260px}} a{{color:#c8f43c}}
</style></head><body>
<h1>WordleNet · analytics</h1>
<div class="stats">
 <div class="s"><b>{n}</b>runs</div><div class="s"><b>{summary['unique_ips']}</b>unique IPs</div>
 <div class="s"><b>{summary['unique_sessions']}</b>browsers</div><div class="s"><b>{win_rate}</b>model win rate</div>
 <div class="s"><b>{avg_won}</b>avg guesses (wins)</div><div class="s"><b>{again_rate}</b>pressed play again</div>
 <div class="s"><b>{summary['replays']}</b>replays</div>
</div>
<div>Top words: {top} · <a href="runs.csv">Download all runs (CSV)</a> · times are UTC · showing latest {len(runs)}</div>
<table><thead><tr><th>Time (UTC)</th><th>IP</th><th>Word</th><th>Model guesses</th><th>Result</th><th>Play again</th><th>Replays</th><th>User agent</th></tr></thead>
<tbody>{rows}</tbody></table></body></html>"""
