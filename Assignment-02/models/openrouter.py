"""OpenRouter adapters, wrapped by BudgetGuard and ResponseCache.

Request path for every call:
  1. Cache hit  -> return it. No budget used. cache_hit=true is logged. Every response is
     cached, valid or not; transport errors and timeouts (no response) are not.
  2. Cache miss -> LIVE_OPENROUTER must be true (else refuse, no budget used).
  3. For each attempt (bounded): BudgetGuard.reserve() BEFORE the network call.
     Retries only on timeouts / transport errors / 5xx, never on invalid output.
     Decision models: at most 1 retry. Claude: 0 retries.
"""

import logging
import time
from dataclasses import dataclass

import httpx

from config import CLAUDE_MAX_TOKENS, CLAUDE_REASONING_EFFORT, MOVE_HISTORY_N, TIMEOUT_S
from engine.cube import MOVES, validate_state

from .base import (
    MOVE_DESCRIPTIONS, MOVE_SCHEMA, SYSTEM_PROMPT, MoveAdapter, MoveResult,
    build_user_prompt, parse_move_json,
)
from .budget import BudgetGuard
from .cache import ResponseCache, cache_key

log = logging.getLogger("rubik.openrouter")

BASE_URL = "https://openrouter.ai"
DECISIONS_URL = f"{BASE_URL}/api/alpha/decisions"
CHAT_URL = f"{BASE_URL}/api/v1/chat/completions"
QUESTION = "next_move"


class LiveDisabled(RuntimeError):
    """A cache miss needs a live call but LIVE_OPENROUTER is not enabled."""


@dataclass
class _Reply:
    raw: str
    confidence: float | None
    cost: float | None
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class OpenRouterAdapter(MoveAdapter):
    max_retries = 0
    cache_variant = ""  # names the request configuration; part of the cache key

    def __init__(self, model_id: str, *, api_key: str | None, guard: BudgetGuard,
                 cache: ResponseCache, live_enabled: bool,
                 transport: httpx.AsyncBaseTransport | None = None,
                 timeout_s: float = TIMEOUT_S):
        self.model_id = model_id
        self._api_key = api_key
        self.guard = guard
        self.cache = cache
        self.live_enabled = live_enabled
        self._client = httpx.AsyncClient(timeout=timeout_s, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self._api_key:
            raise LiveDisabled("OPENROUTER_API_KEY is not set")
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    async def _send(self, state: str, recent: list[str]) -> _Reply:
        raise NotImplementedError

    def _to_move(self, raw: str) -> tuple[str | None, str | None]:
        raise NotImplementedError

    async def choose_move(self, state: str, recent_moves: list[str]) -> MoveResult:
        validate_state(state)
        recent = list(recent_moves[-MOVE_HISTORY_N:])
        key = cache_key(self.model_id, state, recent, self.cache_variant)

        start = time.perf_counter()
        hit = self.cache.get(key)
        if hit is not None:
            log.info("model=%s cache_hit=true key=%s", self.model_id, key[:12])
            valid = hit.get("valid", True)
            return MoveResult(
                model_id=self.model_id, move=hit.get("move"), raw=hit.get("raw"), valid=valid,
                error=None if valid else hit.get("error"),
                cache_hit=True, cache_latency_ms=_ms(start), cost_usd=0.0,
                confidence=hit.get("confidence"),
            )

        if not self.live_enabled:
            raise LiveDisabled("live OpenRouter calls are off (set LIVE_OPENROUTER=true)")

        last_error = "no_attempt"
        for attempt in range(1 + self.max_retries):
            self.guard.reserve(self.model_id)  # raises BudgetExceeded; counted BEFORE the call
            log.info("model=%s cache_hit=false live_call attempt=%d key=%s budget_total=%d/%d",
                     self.model_id, attempt + 1, key[:12],
                     self.guard.total_used, self.guard.total_cap)
            t0 = time.perf_counter()
            try:
                reply = await self._send(state, recent)
            except httpx.TimeoutException:
                last_error = "timeout"
                log.warning("model=%s live_timeout live_ms=%.0f", self.model_id, _ms(t0))
                continue
            except httpx.HTTPStatusError as exc:
                last_error = f"http_{exc.response.status_code}"
                log.warning("model=%s live_error status=%d", self.model_id, exc.response.status_code)
                if exc.response.status_code < 500:
                    break  # 4xx is not retried
                continue
            except httpx.HTTPError:
                last_error = "transport"
                log.warning("model=%s live_transport_error", self.model_id)
                continue
            except (KeyError, IndexError, TypeError, ValueError):
                last_error = "malformed_response"
                log.warning("model=%s malformed_response", self.model_id)
                return MoveResult(model_id=self.model_id, valid=False, error=last_error,
                                  api_call_made=True, live_latency_ms=_ms(t0))

            live_ms = _ms(t0)
            move, error = self._to_move(reply.raw)
            if move is None and not reply.raw:
                # Say what actually happened, e.g. "empty_response:length" = ran out of tokens.
                error = f"empty_response:{reply.finish_reason or 'unknown'}"
            log.info("model=%s live_done live_ms=%.0f cost_usd=%s tokens=%s/%s valid=%s "
                     "finish=%s reasoning_tokens=%s error=%s",
                     self.model_id, live_ms, reply.cost, reply.input_tokens,
                     reply.output_tokens, move is not None, reply.finish_reason,
                     reply.reasoning_tokens, error)
            if move is None:
                # An invalid answer is still the model's answer: cache it so a replay is free.
                self.cache.put(key, {"move": None, "raw": reply.raw, "valid": False, "error": error,
                                     "confidence": reply.confidence, "cost_usd": reply.cost,
                                     "model_id": self.model_id})
                return MoveResult(model_id=self.model_id, raw=reply.raw, valid=False,
                                  error=error, api_call_made=True, live_latency_ms=live_ms,
                                  cost_usd=reply.cost, confidence=reply.confidence,
                                  input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
            self.cache.put(key, {"move": move, "raw": reply.raw, "confidence": reply.confidence,
                                 "cost_usd": reply.cost, "model_id": self.model_id})
            return MoveResult(model_id=self.model_id, move=move, raw=reply.raw, valid=True,
                              api_call_made=True, live_latency_ms=live_ms, cost_usd=reply.cost,
                              confidence=reply.confidence, input_tokens=reply.input_tokens,
                              output_tokens=reply.output_tokens)

        return MoveResult(model_id=self.model_id, valid=False, error=last_error,
                          api_call_made=True, live_latency_ms=_ms(start))


class DecisionsAdapter(OpenRouterAdapter):
    """POST /api/alpha/decisions with one `choice` question over the 18 moves."""

    max_retries = 1

    async def _send(self, state: str, recent: list[str]) -> _Reply:
        payload = {
            "model": self.model_id,
            "state": {"facelets": state, "recent_moves": recent},
            "questions": {
                QUESTION: {
                    "type": "choice",
                    "instructions": build_user_prompt(state, recent),
                    "criteria": dict(MOVE_DESCRIPTIONS),
                }
            },
        }
        resp = await self._client.post(DECISIONS_URL, json=payload, headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        answer = data["answers"][QUESTION]
        usage = data.get("usage") or {}
        return _Reply(raw=str(answer["choice"]), confidence=answer.get("confidence"),
                      cost=usage.get("cost"), input_tokens=usage.get("input_tokens"),
                      output_tokens=usage.get("output_tokens"))

    def _to_move(self, raw: str) -> tuple[str | None, str | None]:
        if raw not in MOVES:
            return None, f"invalid_move:{raw!r}"
        return raw, None


class ChatAdapter(OpenRouterAdapter):
    """POST /api/v1/chat/completions with JSON-schema constrained output."""

    max_retries = 0  # Claude: zero retries, by design
    # Part of the cache key: answers cached under a different request configuration (such as
    # the original 32-token cap that produced only empty answers) are never reused.
    cache_variant = f"chat-mt{CLAUDE_MAX_TOKENS}-r{CLAUDE_REASONING_EFFORT}"

    async def _send(self, state: str, recent: list[str]) -> _Reply:
        payload = {
            "model": self.model_id,
            "temperature": 0,
            # Reasoning is mandatory for Claude Opus 5.5 and its tokens count against max_tokens.
            "max_tokens": CLAUDE_MAX_TOKENS,
            "reasoning": {"effort": CLAUDE_REASONING_EFFORT},
            "usage": {"include": True},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(state, recent)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "move", "strict": True, "schema": MOVE_SCHEMA},
            },
        }
        resp = await self._client.post(CHAT_URL, json=payload, headers=self._headers())
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return _Reply(raw=content, confidence=None, cost=usage.get("cost"),
                      input_tokens=usage.get("prompt_tokens"),
                      output_tokens=usage.get("completion_tokens"),
                      finish_reason=choice.get("finish_reason"),
                      reasoning_tokens=details.get("reasoning_tokens"))

    def _to_move(self, raw: str) -> tuple[str | None, str | None]:
        return parse_move_json(raw)
