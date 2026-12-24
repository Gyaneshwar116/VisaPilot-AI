"""Lightweight daily API token & request budget guard for Groq free-tier limits."""

from datetime import date
import json
import os
from pathlib import Path

USAGE_FILE = Path("database/token_usage.json")

# Safe buffer under Groq Free Tier (200K TPD / 100 RPD per model)
DAILY_TOKEN_LIMIT = int(os.getenv("DAILY_TOKEN_LIMIT", "180000"))
DAILY_REQUEST_LIMIT = int(os.getenv("DAILY_REQUEST_LIMIT", "90"))


def _today() -> str:
    return date.today().isoformat()


def _load_usage() -> dict:
    today = _today()
    if USAGE_FILE.exists():
        try:
            data = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
            if data.get("date") == today:
                return data
        except Exception:
            pass
    return {"date": today, "tokens_used": 0, "requests_used": 0}


def _save_usage(data: dict) -> None:
    USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    USAGE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def estimate_tokens(text: str) -> int:
    """Fast ~4 chars/token estimate for prompt + completion accounting."""
    return max(1, len((text or "").strip()) // 4)


def get_budget_status() -> dict:
    """Return current daily usage, remaining allowance, and limit flags."""
    data = _load_usage()
    tokens_used = int(data.get("tokens_used", 0))
    requests_used = int(data.get("requests_used", 0))
    tokens_left = max(0, DAILY_TOKEN_LIMIT - tokens_used)
    requests_left = max(0, DAILY_REQUEST_LIMIT - requests_used)

    return {
        "date": data["date"],
        "tokens_used": tokens_used,
        "tokens_left": tokens_left,
        "token_limit": DAILY_TOKEN_LIMIT,
        "requests_used": requests_used,
        "requests_left": requests_left,
        "request_limit": DAILY_REQUEST_LIMIT,
        "exhausted": tokens_left < 800 or requests_left <= 0,
    }


def record_usage(
    query: str,
    answer: str,
    sources_count: int = 5,
    abstained: bool = False,
) -> dict:
    """Record estimated tokens for one completed turn (0 LLM gen tokens if abstained)."""
    data = _load_usage()

    if abstained:
        # Only lightweight query-rewrite tokens (~180 tokens)
        turn_tokens = 180 + estimate_tokens(query)
        req_inc = 1
    else:
        # Rewrite (~200) + system prompt (~350) + retrieved chunks (~260 each) + query + answer
        turn_tokens = (
            550
            + (sources_count * 260)
            + estimate_tokens(query)
            + estimate_tokens(answer)
        )
        req_inc = 2  # 1 rewrite call + 1 generation call

    data["tokens_used"] = int(data.get("tokens_used", 0)) + turn_tokens
    data["requests_used"] = int(data.get("requests_used", 0)) + req_inc
    _save_usage(data)
    return get_budget_status()


def format_token_count(n: int) -> str:
    """Format 180000 -> '180k', 174200 -> '174.2k'."""
    if n >= 1000:
        val = n / 1000
        return f"{val:.0f}k" if val >= 100 else f"{val:.1f}k"
    return str(n)