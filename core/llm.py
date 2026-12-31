import json
import os
import threading
from datetime import UTC, datetime

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

MODEL = "gpt-5.4-mini"
# OpenAI's free daily allowance starts again at midnight UTC, so this does too
DAILY_TOKEN_LIMIT = int(os.getenv("OPENAI_DAILY_TOKEN_LIMIT") or 2_000_000)
USAGE_FILE = os.path.join("data", "usage.json")
# Set aside for each answer until OpenAI reports its real size
ANSWER_RESERVE = 4_000

_lock = threading.Lock()


class TokenLimitError(RuntimeError):
    """Raised instead of calling OpenAI when the daily limit would be passed."""


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def tokens_used_today() -> int:
    try:
        with open(USAGE_FILE, encoding="utf-8") as f:
            usage = json.load(f)
    except FileNotFoundError:
        return 0
    return usage["tokens"] if usage["day"] == _today() else 0


def _add_tokens(amount: int) -> None:
    used = max(0, tokens_used_today() + amount)
    os.makedirs(os.path.dirname(USAGE_FILE), exist_ok=True)
    with open(USAGE_FILE + ".tmp", "w", encoding="utf-8") as f:
        json.dump({"day": _today(), "tokens": used}, f)
    os.replace(USAGE_FILE + ".tmp", USAGE_FILE)


class TokenBudget(BaseCallbackHandler):
    """Counts the tokens of every OpenAI call and blocks calls over the limit.

    Several calls run at once, so each one reserves a high estimate before it
    starts. The estimate is replaced by the real number when the call ends.
    """

    raise_error = True  # without this LangChain would only log the block

    def __init__(self):
        self._reserved = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        # A token is at least about one character, so this never guesses too low
        text = sum(len(str(m.content)) for batch in messages for m in batch)
        estimate = text + ANSWER_RESERVE
        with _lock:
            if tokens_used_today() + estimate > DAILY_TOKEN_LIMIT:
                raise TokenLimitError(
                    f"The daily limit of {DAILY_TOKEN_LIMIT:,} OpenAI tokens is "
                    "reached. It starts again at midnight UTC."
                )
            _add_tokens(estimate)
            self._reserved[run_id] = estimate

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = response.generations[0][0].message.usage_metadata
        with _lock:
            estimate = self._reserved.pop(run_id, 0)
            if usage:  # if OpenAI reports nothing, the high estimate stays
                _add_tokens(usage["total_tokens"] - estimate)

    def on_llm_error(self, error, *, run_id, **kwargs):
        # The estimate stays counted: a call that broke off may still be billed
        with _lock:
            self._reserved.pop(run_id, None)


_budget = TokenBudget()


def get_llm(**options) -> ChatOpenAI:
    """Return the chat model. All OpenAI calls must use it to be counted."""
    return ChatOpenAI(
        model=MODEL,
        api_key=os.getenv("OPENAI_API_KEY"),
        callbacks=[_budget],
        **options,
    )
