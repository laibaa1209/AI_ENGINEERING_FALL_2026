"""Budget guard, cache, validation and the OpenRouter/Ollama adapters.

No test touches the network: httpx.MockTransport stands in for OpenRouter/Ollama.
"""

import asyncio
import json
import logging

import httpx
import pytest

from config import CLAUDE_MODEL, DECISION_MODELS
from engine import cube, optimal
from models.base import parse_move_json, strip_thinking
from models.budget import BudgetExceeded, BudgetGuard
from models.cache import ResponseCache, cache_key
from models.ollama import OllamaAdapter
from models.openrouter import ChatAdapter, DecisionsAdapter, LiveDisabled
from models.storage import StorageCorrupt

API_KEY = "sk-or-test-SECRET-123"
DECISION = DECISION_MODELS[0]
CAPS = {CLAUDE_MODEL: 5, **{m: 20 for m in DECISION_MODELS}}


def make_guard(tmp_path, caps=CAPS, total=65):
    return BudgetGuard(tmp_path / "budget.json", caps, total)


def make_cache(tmp_path):
    return ResponseCache(tmp_path / "cache.json")


START, _ = optimal.start_position(1)


# ---------- budget guard ----------

def test_budget_blocks_sixth_claude_request(tmp_path):
    guard = make_guard(tmp_path)
    for _ in range(5):
        guard.reserve(CLAUDE_MODEL)
    with pytest.raises(BudgetExceeded):
        guard.reserve(CLAUDE_MODEL)
    assert guard.used(CLAUDE_MODEL) == 5


def test_budget_blocks_66th_total_request(tmp_path):
    # Per-model caps alone cannot reach 66 (3x20 + 5 = 65), so use wider caps here
    # to prove the total cap is enforced on its own.
    guard = make_guard(tmp_path, caps={m: 100 for m in CAPS}, total=65)
    for _ in range(65):
        guard.reserve(DECISION)
    assert guard.total_used == 65
    with pytest.raises(BudgetExceeded):
        guard.reserve(DECISION)
    assert guard.total_used == 65


def test_budget_default_caps_fit_under_total(tmp_path):
    assert sum(CAPS.values()) == 65
    guard = make_guard(tmp_path)
    assert guard.total_remaining == 65


def test_unknown_model_is_refused(tmp_path):
    with pytest.raises(BudgetExceeded):
        make_guard(tmp_path).reserve("not/a-model")


def test_budget_survives_restart(tmp_path):
    guard = make_guard(tmp_path)
    guard.reserve(CLAUDE_MODEL)
    guard.reserve(DECISION)
    again = make_guard(tmp_path)
    assert again.used(CLAUDE_MODEL) == 1
    assert again.used(DECISION) == 1
    assert again.total_used == 2


def test_corrupt_budget_file_is_not_reset(tmp_path):
    (tmp_path / "budget.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StorageCorrupt):
        make_guard(tmp_path)


# ---------- cache ----------

def test_cache_key_is_canonical_and_model_specific():
    a = cache_key(DECISION, START, ["U", "R"])
    assert a == cache_key(DECISION, START, ["U", "R"])
    assert a != cache_key(CLAUDE_MODEL, START, ["U", "R"])
    assert a != cache_key(DECISION, START, ["R", "U"])


def test_cache_survives_restart(tmp_path):
    cache = make_cache(tmp_path)
    key = cache_key(DECISION, START, [])
    cache.put(key, {"move": "U", "raw": "U"})
    assert make_cache(tmp_path).get(key)["move"] == "U"


# ---------- validation ----------

@pytest.mark.parametrize("text,expected", [
    ('{"move": "R\'"}', "R'"),
    ('{"move": "U2"}', "U2"),
])
def test_valid_move_json_parses(text, expected):
    assert parse_move_json(text) == (expected, None)


@pytest.mark.parametrize("text", [
    '{"move": "M"}', '{"move": "r"}', '{"move": " U"}', '{"move": null}',
    "not json", "[1,2]", '{"move": ["U"]}',
])
def test_invalid_output_is_never_converted(text):
    move, error = parse_move_json(text)
    assert move is None and error is not None


def test_think_block_is_stripped_before_parsing():
    text = '<think>maybe R, maybe U</think>\n{"move": "U"}'
    assert parse_move_json(strip_thinking(text)) == ("U", None)


def test_unclosed_think_block_has_no_final_answer():
    assert strip_thinking('<think>still thinking {"move": "U"}') == ""


# ---------- OpenRouter adapters with a fake transport ----------

def run(coro):
    return asyncio.run(coro)


def decisions_handler(choices, counter):
    def handler(request):
        counter.append(request)
        choice = choices[min(len(counter) - 1, len(choices) - 1)]
        if isinstance(choice, Exception):
            raise choice
        if isinstance(choice, int):
            return httpx.Response(choice, json={"error": "x"})
        return httpx.Response(200, json={
            "id": "r", "model": DECISION, "provider": "p",
            "answers": {"next_move": {"type": "choice", "choice": choice, "confidence": 0.9}},
            "usage": {"input_tokens": 10, "output_tokens": 2, "cost": 0.0001},
        })
    return handler


def test_decision_adapter_live_call_is_counted_and_cached(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler(["U"], calls)))
    result = run(adapter.choose_move(START, []))
    assert result.valid and result.move == "U" and result.api_call_made
    assert result.live_latency_ms is not None and result.cache_latency_ms is None
    assert guard.used(DECISION) == 1 and len(calls) == 1
    assert result.cost_usd == pytest.approx(0.0001)


def test_cache_hit_does_not_consume_budget_or_call_network(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler(["U"], calls)))
    run(adapter.choose_move(START, []))
    before = guard.total_used
    again = run(adapter.choose_move(START, []))
    assert again.cache_hit and not again.api_call_made and again.move == "U"
    assert again.live_latency_ms is None and again.cache_latency_ms is not None
    assert guard.total_used == before and len(calls) == 1


def test_cache_hit_logs_cache_hit_true(tmp_path, caplog):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler(["U"], calls)))
    run(adapter.choose_move(START, []))
    with caplog.at_level(logging.INFO, logger="rubik.openrouter"):
        run(adapter.choose_move(START, []))
    assert any("cache_hit=true" in r.getMessage() for r in caplog.records)


def test_decisions_retry_is_bounded_to_one(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler([503, 503, "U"], calls)))
    result = run(adapter.choose_move(START, []))
    assert len(calls) == 2  # one attempt + one retry, no more
    assert guard.used(DECISION) == 2
    assert not result.valid and result.error == "http_503"


def test_client_error_is_not_retried(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler([401], calls)))
    run(adapter.choose_move(START, []))
    assert len(calls) == 1


def test_timeout_is_counted_and_retried_once_for_decisions(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(
                                   decisions_handler([httpx.ReadTimeout("slow"), "U"], calls)))
    result = run(adapter.choose_move(START, []))
    assert len(calls) == 2 and result.valid and result.move == "U"
    assert guard.used(DECISION) == 2


def test_claude_gets_zero_retries(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    calls = []
    adapter = ChatAdapter(CLAUDE_MODEL, api_key=API_KEY, guard=guard, cache=cache,
                          live_enabled=True,
                          transport=httpx.MockTransport(decisions_handler([503, "U"], calls)))
    result = run(adapter.choose_move(START, []))
    assert len(calls) == 1 and guard.used(CLAUDE_MODEL) == 1
    assert not result.valid


def test_invalid_model_output_is_counted_not_fixed(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)

    def handler(request):
        return httpx.Response(200, json={"id": "r", "answers": {"next_move": {
            "type": "choice", "choice": "M2"}}, "usage": {"cost": 0.0}})

    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True, transport=httpx.MockTransport(handler))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error.startswith("invalid_move")
    assert guard.used(DECISION) == 1
    assert len(cache) == 1  # the invalid answer IS cached, so a replay costs nothing
    again = run(adapter.choose_move(START, []))
    assert again.cache_hit and not again.valid and again.error.startswith("invalid_move")
    assert not again.api_call_made and guard.used(DECISION) == 1


def test_live_disabled_refuses_before_budget_is_spent(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=False, transport=httpx.MockTransport(lambda r: None))
    with pytest.raises(LiveDisabled):
        run(adapter.choose_move(START, []))
    assert guard.total_used == 0


def test_api_key_never_appears_in_logs(tmp_path, caplog):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(decisions_handler(["U"], [])))
    with caplog.at_level(logging.DEBUG):
        run(adapter.choose_move(START, []))
    assert all(API_KEY not in r.getMessage() for r in caplog.records)


# ---------- Ollama ----------

def test_ollama_parses_final_answer_after_thinking(tmp_path):
    content = '<think>R or U?</think>{"move": "R2"}'

    def handler(request):
        body = json.loads(request.content)
        assert body["format"]["properties"]["move"]["enum"]
        return httpx.Response(200, json={"message": {"content": content}})

    adapter = OllamaAdapter("deepseek-r1", base_url="http://test",
                            transport=httpx.MockTransport(handler))
    result = run(adapter.choose_move(START, []))
    assert result.valid and result.move == "R2" and result.api_call_made
    assert result.cost_usd == 0.0


def test_ollama_cloud_key_is_sent_as_bearer_and_never_logged(tmp_path, caplog):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"message": {"content": '{"move": "U"}',
                                                     "thinking": "hmm"}})

    adapter = OllamaAdapter("gpt-oss:20b", base_url="https://ollama.com", api_key=API_KEY,
                            transport=httpx.MockTransport(handler))
    with caplog.at_level(logging.DEBUG):
        result = run(adapter.choose_move(START, []))
    assert result.valid and seen["auth"] == f"Bearer {API_KEY}"
    assert all(API_KEY not in r.getMessage() for r in caplog.records)


def test_ollama_without_key_sends_no_auth_header():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"message": {"content": '{"move": "U"}'}})

    adapter = OllamaAdapter("gemma3", base_url="http://localhost:11434",
                            transport=httpx.MockTransport(handler))
    run(adapter.choose_move(START, []))
    assert seen["auth"] is None


def test_empty_answer_after_thinking_is_invalid(tmp_path):
    def handler(request):  # reasoning used up the token budget: empty content
        return httpx.Response(200, json={"message": {"content": "", "thinking": "long..."}})

    adapter = OllamaAdapter("gpt-oss:120b", base_url="https://ollama.com", api_key=API_KEY,
                            transport=httpx.MockTransport(handler))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error == "malformed_json"


def test_markdown_code_fence_around_the_answer_is_tolerated_but_move_is_not_edited(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"message": {"content": '```json\n{"move": "F"}\n```'}})

    adapter = OllamaAdapter("gemma4:31b", base_url="https://ollama.com",
                            transport=httpx.MockTransport(handler))
    assert run(adapter.choose_move(START, [])).move == "F"

    def bad(request):  # a fenced but invalid move must still be rejected
        return httpx.Response(200, json={"message": {"content": '```json\n{"move": "f"}\n```'}})

    adapter = OllamaAdapter("gemma4:31b", base_url="https://ollama.com",
                            transport=httpx.MockTransport(bad))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error.startswith("invalid_move")


def test_think_setting_is_sent_only_when_configured():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"move": "U"}'}})

    for think in ("low", None):
        adapter = OllamaAdapter("m", base_url="http://t", think=think,
                                transport=httpx.MockTransport(handler))
        run(adapter.choose_move(START, []))
    assert sent[0]["think"] == "low" and "think" not in sent[1]


def test_ollama_invalid_output_is_recorded(tmp_path):
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "I think you should move"}})

    adapter = OllamaAdapter("gemma3", base_url="http://test", transport=httpx.MockTransport(handler))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error


def test_timeouts_are_not_cached(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                               live_enabled=True,
                               transport=httpx.MockTransport(
                                   decisions_handler([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow")], [])))
    assert not run(adapter.choose_move(START, [])).valid
    assert len(cache) == 0  # no response arrived, nothing to replay


def test_request_log_goes_to_console_and_file_without_the_key(tmp_path, monkeypatch, capsys):
    import logging

    from logging_setup import setup_logging

    monkeypatch.delenv("RUBIK_NO_FILE_LOG", raising=False)
    logger = logging.getLogger("rubik")
    monkeypatch.setattr(logger, "_rubik_configured", False, raising=False)
    before = list(logger.handlers)
    log_file = tmp_path / "requests.log"
    try:
        setup_logging(log_file)
        setup_logging(log_file)  # idempotent: no duplicate handlers
        assert len(logger.handlers) == len(before) + 2
        guard, cache = make_guard(tmp_path), make_cache(tmp_path)
        adapter = DecisionsAdapter(DECISION, api_key=API_KEY, guard=guard, cache=cache,
                                   live_enabled=True,
                                   transport=httpx.MockTransport(decisions_handler(["U"], [])))
        run(adapter.choose_move(START, []))
        for handler in logger.handlers:
            handler.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "live_call" in text and "budget_total=1/65" in text and "live_done" in text
        assert API_KEY not in text and API_KEY not in capsys.readouterr().err
    finally:
        for handler in list(logger.handlers):
            if handler not in before:
                logger.removeHandler(handler)
                handler.close()


def test_ollama_reports_the_http_status_code():
    def handler(request):
        return httpx.Response(403, json={"error": "this model requires a subscription"})

    adapter = OllamaAdapter("clef:27b", base_url="https://ollama.com", api_key=API_KEY,
                            transport=httpx.MockTransport(handler))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error == "http_403"


def claude_handler(content, finish="stop", calls=None):
    def handler(request):
        if calls is not None:
            calls.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 958, "completion_tokens": 40, "cost": 0.004,
                      "completion_tokens_details": {"reasoning_tokens": 30}}})
    return handler


def test_claude_request_leaves_room_for_mandatory_reasoning(tmp_path):
    from config import CLAUDE_MAX_TOKENS, CLAUDE_REASONING_EFFORT

    sent = []
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    adapter = ChatAdapter(CLAUDE_MODEL, api_key=API_KEY, guard=guard, cache=cache, live_enabled=True,
                          transport=httpx.MockTransport(claude_handler('{"move":"R"}', calls=sent)))
    assert run(adapter.choose_move(START, [])).move == "R"
    body = sent[0]
    assert body["reasoning"] == {"effort": CLAUDE_REASONING_EFFORT}
    # Anthropic needs max_tokens strictly above its reasoning budget (floor 1024 tokens).
    assert body["max_tokens"] == CLAUDE_MAX_TOKENS and body["max_tokens"] > 1024


def test_empty_claude_answer_is_reported_as_what_it_is(tmp_path):
    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    adapter = ChatAdapter(CLAUDE_MODEL, api_key=API_KEY, guard=guard, cache=cache, live_enabled=True,
                          transport=httpx.MockTransport(claude_handler(None, finish="length")))
    result = run(adapter.choose_move(START, []))
    assert not result.valid and result.error == "empty_response:length"
    assert guard.used(CLAUDE_MODEL) == 1


def test_cache_entries_from_a_different_request_config_are_ignored(tmp_path):
    from models.cache import cache_key

    # Decision models keep the original key formula, so existing cached answers stay valid.
    import hashlib
    canonical = json.dumps({"state": START, "recent_moves": [], "options": list(cube.MOVES)},
                           sort_keys=True, separators=(",", ":"))
    assert cache_key(DECISION, START, []) == hashlib.sha256((DECISION + canonical).encode()).hexdigest()
    assert cache_key(CLAUDE_MODEL, START, [], "chat-mt32-rlow") != cache_key(CLAUDE_MODEL, START, [], "chat-mt2048-rlow")

    guard, cache = make_guard(tmp_path), make_cache(tmp_path)
    old_key = cache_key(CLAUDE_MODEL, START, [])  # entry written by the old 32-token request
    cache.put(old_key, {"move": None, "raw": None, "valid": False, "error": "malformed_json"})
    adapter = ChatAdapter(CLAUDE_MODEL, api_key=API_KEY, guard=guard, cache=cache, live_enabled=True,
                          transport=httpx.MockTransport(claude_handler('{"move":"R"}')))
    result = run(adapter.choose_move(START, []))
    assert result.valid and not result.cache_hit and result.api_call_made
