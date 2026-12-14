"""FastAPI app: static UI, race control, live WebSocket events, stats.

Run: uvicorn server:app --port 8000
"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import CAPS, CLAUDE_MODEL, ROOT, TOTAL_CAP, Settings, load_settings
from engine import cube, optimal
from lineup import build_lineup, lineup_spec
from logging_setup import setup_logging
from models.budget import BudgetGuard
from models.cache import ResponseCache
from results import load_results
from runner import run_race
from stats import summarize

log = logging.getLogger("rubik.server")
MODES = ("mock", "ollama", "openrouter")


class RaceRequest(BaseModel):
    mode: Literal["mock", "ollama", "openrouter"] = "mock"
    seed: int = Field(1, ge=0, le=1_000_000)
    confirm: bool = False
    concurrent: bool = True


class Hub:
    """Fan-out of race events to every connected WebSocket."""

    def __init__(self) -> None:
        self._subs: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    async def publish(self, event: dict) -> None:
        for q in list(self._subs):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                log.warning("dropping event for a slow client")


def create_app(settings: Settings | None = None, configure_logging: bool = False) -> FastAPI:
    settings = settings or load_settings()
    if configure_logging:
        setup_logging(settings.data_dir / "requests.log")
    app = FastAPI(title="Rubik's Cube Race")
    hub = Hub()

    @app.middleware("http")
    async def no_cache_for_pages(request, call_next):
        # Stale cached JS/HTML mismatches (new page + old script) are a nasty failure mode,
        # so the page files are always re-fetched.
        response = await call_next(request)
        if not request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response
    race: dict = {"task": None, "run_id": None}

    def running() -> bool:
        return race["task"] is not None and not race["task"].done()

    def budget_snapshot() -> dict:
        guard = BudgetGuard(settings.budget_path, CAPS, TOTAL_CAP)
        return {
            "total_used": guard.total_used, "total_cap": TOTAL_CAP,
            "remaining": guard.total_remaining,
            "per_model": {m: {"used": guard.used(m), "cap": cap} for m, cap in CAPS.items()},
        }

    @app.get("/api/config")
    async def config() -> dict:
        return {
            "student": {"name": settings.student_name, "roll_no": settings.roll_no},
            "live_openrouter": settings.live_openrouter,
            "modes": list(MODES),
            "lineups": {m: [{"model": a, "kind": b, "move_limit": c}
                            for a, b, c in lineup_spec(m)] for m in MODES},
            "budget": budget_snapshot(),
        }

    @app.get("/api/geometry")
    async def geometry() -> dict:
        return {"solved": cube.SOLVED, "stickers": cube.sticker_geometry()}

    @app.get("/api/start")
    async def start(seed: int = Query(1, ge=0, le=1_000_000)) -> dict:
        state, moves = optimal.start_position(seed)
        return {"start": state, "scramble": moves,
                "shortest_distance": optimal.shortest_distance(state)}

    @app.post("/api/race", status_code=202)
    async def start_race(req: RaceRequest) -> dict:
        if running():
            raise HTTPException(409, "a race is already running")
        guard = cache = None
        if req.mode == "ollama" and settings.ollama_is_cloud and not settings.ollama_api_key:
            raise HTTPException(403, "OLLAMA_API_KEY is not set (OLLAMA_URL points at Ollama Cloud)")
        if req.mode == "openrouter":
            if not settings.live_openrouter:
                raise HTTPException(403, "live OpenRouter is off: set LIVE_OPENROUTER=true")
            if not settings.openrouter_api_key:
                raise HTTPException(403, "OPENROUTER_API_KEY is not set")
            if not req.confirm:
                raise HTTPException(400, "OpenRouter runs need explicit confirmation")
            guard = BudgetGuard(settings.budget_path, CAPS, TOTAL_CAP)
            cache = ResponseCache(settings.cache_path)
            log.info("OPENROUTER LIVE RACE requested: seed=%d total_remaining=%d/%d claude_remaining=%d "
                     "cached_responses=%d", req.seed, guard.total_remaining, TOTAL_CAP,
                     guard.remaining(CLAUDE_MODEL), len(cache))
        lineup = build_lineup(req.mode, seed=req.seed, settings=settings, guard=guard, cache=cache)
        run_id = uuid.uuid4().hex[:8]

        async def go() -> None:
            try:
                await run_race(lineup, seed=req.seed, mode=req.mode, emit=hub.publish,
                               results_path=settings.results_path,
                               concurrent=req.concurrent, warm_up=req.mode == "ollama",
                               run_id=run_id)
            except Exception as exc:
                log.exception("race failed")
                await hub.publish({"type": "race_error", "run_id": run_id,
                                   "error": type(exc).__name__})

        race["run_id"] = run_id
        race["task"] = asyncio.create_task(go())
        return {"run_id": run_id, "mode": req.mode, "seed": req.seed}

    @app.get("/api/stats")
    async def stats(mode: Literal["mock", "ollama", "openrouter"] | None = Query(None)) -> dict:
        return summarize(load_results(settings.results_path), mode)

    @app.websocket("/ws")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        q = hub.subscribe()
        try:
            await ws.send_json({"type": "hello", "run_id": race["run_id"], "running": running()})
            while True:
                await ws.send_json(await q.get())
        except Exception:  # client went away
            pass
        finally:
            hub.unsubscribe(q)

    app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
    return app


app = create_app(configure_logging=True)
