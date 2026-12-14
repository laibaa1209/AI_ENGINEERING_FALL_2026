"""Settings and budget design. Secrets come only from the environment or .env."""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# All four IDs checked against OpenRouter docs / public model list on 2026-10-19.
# (Decisions models live on /api/alpha/decisions, so they are not in /api/v1/models.)
CLAUDE_MODEL = "anthropic/claude-opus-5.5"
DECISION_MODELS = (
    "typesafe/jev-1.13",
    "openai/gpt-6-luna-decisions",
    "cloudflare/clef",
)

# Live OpenRouter budget. Claude 5 + 3 decision models x 20 = 65 total, hard stop below 100.
CAPS = {CLAUDE_MODEL: 5, **{m: 20 for m in DECISION_MODELS}}
TOTAL_CAP = 65

# Claude Opus 5.5 has MANDATORY reasoning (default effort "high", cannot be disabled). Reasoning
# tokens count against max_tokens, so a tiny cap leaves nothing for the answer (finish_reason
# "length", empty content). Use the lowest effort and enough room for reasoning plus the answer.
CLAUDE_REASONING_EFFORT = "low"
CLAUDE_MAX_TOKENS = 2048

MOVE_HISTORY_N = 5
TIMEOUT_S = 60.0

MOVE_LIMIT = 20
CLAUDE_MOVE_LIMIT = 5
TRIAL_TIME_LIMIT_S = 300.0

# Ollama Cloud models on the free plan -> kind shown in the UI.
# gpt-oss:20b is the small/fast "System-1" PROXY for a decision model; the other three
# are the frontier-style LLMs. Edit freely; names come from https://ollama.com/api/tags.
OLLAMA_MODELS = {
    "gpt-oss:20b": "DECISION MODEL",
    "gpt-oss:120b": "LLM",
    "gemma4:31b": "LLM",
    "nemotron-3-super": "LLM",
}

# Ollama `think` setting per model, to keep reasoning models from burning their whole token
# budget before answering. gpt-oss takes "low"/"medium"/"high"; others take true/false.
# Models not listed use the server default. Document these in the report: it is a
# per-model setting, not a hidden advantage.
OLLAMA_THINK = {
    "gpt-oss:20b": "low",
    "gpt-oss:120b": "low",
    "nemotron-3-super": False,  # with thinking on it timed out / returned empty after ~50 s
}


def load_dotenv(path: Path) -> None:
    """Minimal .env reader. Existing environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str | None = field(default=None, repr=False)
    live_openrouter: bool = False
    ollama_url: str = "https://ollama.com"
    ollama_api_key: str | None = field(default=None, repr=False)
    data_dir: Path = ROOT / "data"
    student_name: str = "Laiba Bint-e-Zia"
    roll_no: str = "23K-0006"
    mock_delay_s: tuple[float, float] = (0.5, 1.5)

    @property
    def ollama_is_cloud(self) -> bool:
        return self.ollama_url.rstrip("/").startswith("https://ollama.com")

    @property
    def results_path(self) -> Path:
        return self.data_dir / "results.jsonl"

    @property
    def budget_path(self) -> Path:
        return self.data_dir / "budget.json"

    @property
    def cache_path(self) -> Path:
        return self.data_dir / "cache.json"


def load_settings(env: dict | None = None) -> Settings:
    if env is None:
        load_dotenv(ROOT / ".env")
        env = os.environ
    return Settings(
        openrouter_api_key=env.get("OPENROUTER_API_KEY") or None,
        live_openrouter=str(env.get("LIVE_OPENROUTER", "false")).lower() == "true",
        ollama_url=env.get("OLLAMA_URL", "https://ollama.com"),
        ollama_api_key=env.get("OLLAMA_API_KEY") or None,
        data_dir=ROOT / env.get("DATA_DIR", "data"),
        student_name=env.get("STUDENT_NAME", "Laiba Bint-e-Zia"),
        roll_no=env.get("ROLL_NO", "23K-0006"),
        mock_delay_s=_parse_delay(env.get("MOCK_DELAY", "0.5,1.5")),
    )


def _parse_delay(text: str) -> tuple[float, float]:
    low, high = (float(x) for x in text.split(","))
    return (low, high)
