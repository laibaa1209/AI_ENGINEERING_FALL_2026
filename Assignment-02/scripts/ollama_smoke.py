"""One-off Ollama (cloud or local) smoke test. Never prints the API key.

Usage: python scripts/ollama_smoke.py [model ...]
Lists the models the server offers, then makes ONE chat call per model given
(default: the first model in config.OLLAMA_MODELS) to check that JSON-schema
`format` is honoured and to see raw latency. Uses your free Ollama usage only.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx  # noqa: E402

from config import OLLAMA_MODELS, OLLAMA_THINK, load_settings  # noqa: E402
from engine import optimal  # noqa: E402
from models.ollama import OllamaAdapter  # noqa: E402


async def main(models: list[str]) -> None:
    s = load_settings()
    print(f"server={s.ollama_url} cloud={s.ollama_is_cloud} key_set={bool(s.ollama_api_key)}")
    if s.ollama_is_cloud and not s.ollama_api_key:
        sys.exit("OLLAMA_API_KEY is not set in .env")
    headers = {"Authorization": f"Bearer {s.ollama_api_key}"} if s.ollama_api_key else {}
    async with httpx.AsyncClient(base_url=s.ollama_url, headers=headers, timeout=30) as c:
        resp = await c.get("/api/tags")
        print("GET /api/tags ->", resp.status_code)
        if resp.is_success:
            offered = sorted(m["name"] for m in resp.json().get("models", []))
            print("offered:", ", ".join(offered))
            for m in models:
                print(f"  {m}: {'offered' if m in offered else 'NOT in /api/tags'}")
    start, _ = optimal.start_position(1)
    for model in models:
        adapter = OllamaAdapter(model, base_url=s.ollama_url, api_key=s.ollama_api_key,
                               think=OLLAMA_THINK.get(model))
        r = await adapter.choose_move(start, [])
        await adapter.aclose()
        print(f"{model}: valid={r.valid} move={r.move} error={r.error} "
              f"latency_ms={r.live_latency_ms and round(r.live_latency_ms)} raw={r.raw!r}")


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1:] or [next(iter(OLLAMA_MODELS))]))
    except httpx.ConnectError:
        sys.exit("Cannot reach the Ollama server. For Ollama Cloud, set "
                 "OLLAMA_URL=https://ollama.com in .env (a local URL needs Ollama installed).")
