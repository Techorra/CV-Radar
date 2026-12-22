"""Thread-safe OpenRouter key pool with cooldowns, rotation and model fallback."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)
T = TypeVar("T")

KEY_ENV_VARS = (
    "OPENROUTER_API_KEY_1",
    "OPENROUTER_API_KEY_2",
    "OPENROUTER_API_KEY_3",
    "OPENROUTER_API_KEY",
)
RATE_LIMIT_COOLDOWN = 60.0
TRANSIENT_COOLDOWN = 10.0
#: A limit that resets later than this is treated as used up for the session.
SESSION_LIMIT_SECONDS = 600.0

_KEY_PATTERN = re.compile(r"sk-or-[A-Za-z0-9_\-]+")


class KeyConfigurationError(ValueError):
    """No usable API keys were supplied."""


class AllKeysUnavailableError(RuntimeError):
    """Every key is exhausted, or retries ran out while keys were cooling down."""


class ModelUnavailableError(RuntimeError):
    """None of the configured models can serve the request."""


def mask_key(key: str) -> str:
    """Return a loggable form of a key, such as ``sk-or-...abcd``."""
    if len(key) < 16:
        return "***"
    return f"{'sk-or-' if key.startswith('sk-or-') else ''}...{key[-4:]}"


def redact(text: object) -> str:
    """Mask every OpenRouter key that appears in ``text``."""
    return _KEY_PATTERN.sub(lambda match: mask_key(match.group()), str(text))


def describe_error(error: object) -> str:
    """Summarise an error, adding the provider's own message, with keys masked."""
    text = str(error)
    try:
        raw = json.loads(getattr(error, "body", ""))["error"]["metadata"]["raw"]
        text = f"{text}: {raw}"
    except (KeyError, TypeError, ValueError):
        pass  # no provider details
    return redact(text)[:400]


def load_api_keys(
    cli_keys: str | None = None, env: Mapping[str, str] | None = None
) -> list[str]:
    """Collect unique keys from ``--api-keys`` or, without it, the environment."""
    env = os.environ if env is None else env
    raw = cli_keys.split(",") if cli_keys else [env.get(name, "") for name in KEY_ENV_VARS]
    keys = list(dict.fromkeys(key.strip() for key in raw if key and key.strip()))
    if not keys:
        raise KeyConfigurationError(
            "No OpenRouter API keys found. Set OPENROUTER_API_KEY_1, _2 and _3 in .env."
        )
    malformed = [mask_key(key) for key in keys if not key.startswith("sk-or-")]
    if malformed:
        raise KeyConfigurationError(
            f"OpenRouter keys start with 'sk-or-'. Check: {', '.join(malformed)}"
        )
    if len(keys) < 3:
        logger.warning("Only %d unique API key(s) configured; 3 are recommended.", len(keys))
    return keys


class FailureKind(Enum):
    RATE_LIMIT = "rate limit"  # this key, for a while
    EXHAUSTED = "key rejected or out of quota"  # this key, for the session
    TRANSIENT = "temporary upstream failure"  # this key and model, briefly
    MODEL = "model unavailable"  # this model, with any key
    FATAL = "request error"  # not something failover can fix


@dataclass(frozen=True)
class Failure:
    kind: FailureKind
    retry_after: float | None = None


def _status_code(error: BaseException) -> int | None:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    # langchain-openrouter reports errors inside a 200 response as "... (code: 429)".
    match = re.search(r"\(code: (\d{3})\)", str(error))
    return int(match.group(1)) if match else None


def _retry_after(error: BaseException, now: float) -> float | None:
    """Seconds until the limit resets, from response headers."""
    headers = getattr(error, "headers", None) or {}
    try:
        if value := headers.get("retry-after"):
            seconds = float(value)
        elif value := headers.get("x-ratelimit-reset"):
            reset = float(value)
            seconds = (reset / 1000 if reset > 1e11 else reset) - now
        else:
            return None
    except (TypeError, ValueError):
        return None
    return max(seconds, 1.0) if math.isfinite(seconds) else None


def classify_failure(error: BaseException, now: float | None = None) -> Failure:
    """Decide how the pool should react to an exception."""
    if isinstance(error, (httpx.TransportError, ConnectionError, TimeoutError)):
        return Failure(FailureKind.TRANSIENT)
    if type(error).__name__ == "NoResponseError":
        return Failure(FailureKind.TRANSIENT)

    status = _status_code(error)
    text = f"{error} {getattr(error, 'body', '')}".lower()
    if status == 429:
        retry_after = _retry_after(error, time.time() if now is None else now)
        if re.search(r"per[- ]day|daily", text) or (retry_after or 0) > SESSION_LIMIT_SECONDS:
            return Failure(FailureKind.EXHAUSTED)
        if "upstream" in text:  # the provider is busy, not this key
            return Failure(FailureKind.TRANSIENT, retry_after)
        return Failure(FailureKind.RATE_LIMIT, retry_after)
    if status in (401, 402):
        return Failure(FailureKind.EXHAUSTED)
    if status == 403 and re.search(r"limit|budget|credit|quota", text):
        return Failure(FailureKind.EXHAUSTED)
    if status == 404:
        return Failure(FailureKind.MODEL)
    if status == 400 and re.search(r"model|provider|not support|image|tool", text):
        return Failure(FailureKind.MODEL)
    if status is not None and (status == 408 or status >= 500):
        return Failure(FailureKind.TRANSIENT)
    return Failure(FailureKind.FATAL)


@dataclass
class _KeyState:
    key: str = field(repr=False)
    exhausted: bool = False
    cooldown_until: float = 0.0
    model_cooldowns: dict[str, float] = field(default_factory=dict)

    def ready_at(self, model: str) -> float:
        return max(self.cooldown_until, self.model_cooldowns.get(model, 0.0))


class KeyRotator:
    """Hands out keys in order, skipping any that are cooling down or exhausted."""

    def __init__(
        self, keys: Iterable[str], *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._states = [_KeyState(key) for key in dict.fromkeys(keys)]
        if not self._states:
            raise KeyConfigurationError("At least one API key is required.")
        self._clock = clock
        self._current = 0
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._states)

    def acquire(self, model: str) -> str | None:
        """Return the current key if usable, else the next usable one, else ``None``."""
        with self._lock:
            now = self._clock()
            for offset in range(len(self._states)):
                index = (self._current + offset) % len(self._states)
                state = self._states[index]
                if not state.exhausted and state.ready_at(model) <= now:
                    self._current = index
                    return state.key
            return None

    def report(self, key: str, model: str, failure: Failure) -> None:
        """Record a failure so later calls avoid the key for as long as needed."""
        with self._lock:
            state = next(state for state in self._states if state.key == key)
            now = self._clock()
            if failure.kind is FailureKind.EXHAUSTED:
                state.exhausted = True
            elif failure.kind is FailureKind.RATE_LIMIT:
                until = now + (failure.retry_after or RATE_LIMIT_COOLDOWN)
                state.cooldown_until = max(state.cooldown_until, until)
            elif failure.kind is FailureKind.TRANSIENT:
                until = now + (failure.retry_after or TRANSIENT_COOLDOWN)
                state.model_cooldowns[model] = max(state.model_cooldowns.get(model, 0), until)

    def seconds_until_ready(self, models: Sequence[str]) -> float | None:
        """Time until some key works for some model, or ``None`` if all are exhausted."""
        with self._lock:
            now = self._clock()
            waits = [
                max(0.0, state.ready_at(model) - now)
                for state in self._states
                if not state.exhausted
                for model in models
            ]
            return min(waits, default=None)


class FailoverRunner:
    """Runs a call across every key, then every fallback model, before giving up."""

    def __init__(
        self,
        rotator: KeyRotator,
        models: Sequence[str],
        *,
        max_waits: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rotator = rotator
        self.models = list(dict.fromkeys(models))
        if not self.models:
            raise ValueError("At least one model is required.")
        self._max_waits = max_waits
        self._sleep = sleep

    def run(self, call: Callable[[str, str], T], models: Sequence[str] | None = None) -> T:
        """Return ``call(model, key)`` from the first combination that succeeds."""
        candidates = list(models or self.models)
        last_error: Exception | None = None
        waits = 0
        while True:
            for model in list(candidates):
                while (key := self.rotator.acquire(model)) is not None:
                    try:
                        return call(model, key)
                    except Exception as error:
                        failure = classify_failure(error)
                        if failure.kind is FailureKind.FATAL:
                            raise
                        last_error = error
                        logger.warning(
                            "%s on key %s, model %s: %s",
                            failure.kind.value.capitalize(),
                            mask_key(key),
                            model,
                            describe_error(error),
                        )
                        if failure.kind is FailureKind.MODEL:
                            candidates.remove(model)
                            break
                        self.rotator.report(key, model, failure)

            if not candidates:
                raise ModelUnavailableError(
                    f"No configured model could serve this request: {describe_error(last_error)}"
                ) from last_error
            delay = self.rotator.seconds_until_ready(candidates)
            if delay is None:
                raise AllKeysUnavailableError(
                    "All API keys are invalid or have reached their limit for this session."
                ) from last_error
            if waits >= self._max_waits:
                raise AllKeysUnavailableError(
                    f"All API keys are still unavailable after {waits} waits. "
                    f"Last error: {describe_error(last_error)}"
                ) from last_error
            waits += 1
            logger.info("All keys are cooling down; waiting %.0fs.", delay)
            self._sleep(delay + 0.1)
