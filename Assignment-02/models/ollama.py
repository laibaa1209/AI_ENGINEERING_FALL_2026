"""Ollama adapter (local, no budget). JSON-constrained output, final answer only."""

import logging
import time

import httpx

from config import MOVE_HISTORY_N, TIMEOUT_S
from engine import optimal
from engine.cube import validate_state

from .base import MOVE_SCHEMA, SYSTEM_PROMPT, MoveAdapter, MoveResult, build_user_prompt, extract_final_answer, parse_move_json

log = logging.getLogger("rubik.ollama")


class OllamaAdapter(MoveAdapter):
    def __init__(self, model_id: str, *, base_url: str = "https://ollama.com",
                 api_key: str | None = None, think: str | bool | None = None,
                 num_predict: int = 2048,
                 transport: httpx.AsyncBaseTransport | None = None,
                 timeout_s: float = TIMEOUT_S):
        self.model_id = model_id
        self._think = think
        self._num_predict = num_predict
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout_s,
                                         transport=transport, headers=headers)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def warm_up(self) -> None:
        """Cloud models load on first use (a first call can take ~30 s). Discard this call."""
        start, _ = optimal.start_position(0)
        result = await self.choose_move(start, [])
        log.info("model=%s warm_up valid=%s live_ms=%s", self.model_id, result.valid,
                 result.live_latency_ms and round(result.live_latency_ms))

    async def choose_move(self, state: str, recent_moves: list[str]) -> MoveResult:
        validate_state(state)
        recent = list(recent_moves[-MOVE_HISTORY_N:])
        payload = {
            "model": self.model_id,
            "stream": False,
            "format": MOVE_SCHEMA,
            # Reasoning models spend num_predict on message.thinking before the answer,
            # so leave room; an empty final answer is recorded as an invalid output.
            "options": {"temperature": 0, "num_predict": self._num_predict},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(state, recent)},
            ],
        }
        if self._think is not None:
            payload["think"] = self._think
        log.info("model=%s ollama_call", self.model_id)
        t0 = time.perf_counter()
        try:
            resp = await self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
        except httpx.TimeoutException:
            return MoveResult(model_id=self.model_id, valid=False, error="timeout",
                              api_call_made=True, live_latency_ms=_ms(t0), cost_usd=0.0)
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            log.warning("model=%s ollama_http_error status=%d", self.model_id, code)
            return MoveResult(model_id=self.model_id, valid=False, error=f"http_{code}",
                              api_call_made=True, live_latency_ms=_ms(t0), cost_usd=0.0)
        except httpx.HTTPError as exc:
            log.warning("model=%s ollama_error %s", self.model_id, type(exc).__name__)
            return MoveResult(model_id=self.model_id, valid=False, error="transport",
                              api_call_made=True, live_latency_ms=_ms(t0), cost_usd=0.0)
        except (KeyError, TypeError, ValueError):
            return MoveResult(model_id=self.model_id, valid=False, error="malformed_response",
                              api_call_made=True, live_latency_ms=_ms(t0), cost_usd=0.0)

        live_ms = _ms(t0)
        final = extract_final_answer(content)
        move, error = parse_move_json(final)
        log.info("model=%s ollama_done live_ms=%.0f valid=%s", self.model_id, live_ms, move is not None)
        return MoveResult(model_id=self.model_id, move=move, raw=final, valid=move is not None,
                          error=error, api_call_made=True, live_latency_ms=live_ms, cost_usd=0.0)


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
