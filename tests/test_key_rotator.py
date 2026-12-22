import logging
import threading

import httpx
import pytest

from cv_radar.key_rotator import (
    AllKeysUnavailableError,
    Failure,
    FailoverRunner,
    FailureKind,
    KeyConfigurationError,
    KeyRotator,
    ModelUnavailableError,
    classify_failure,
    describe_error,
    load_api_keys,
    mask_key,
    redact,
)

K1, K2, K3 = (f"sk-or-v1-{c * 24}{n}" for c, n in (("a", "1111"), ("b", "2222"), ("c", "3333")))
MODEL = "openrouter/free"


class ApiError(Exception):
    def __init__(self, status, message="error", headers=None):
        super().__init__(message)
        self.status_code, self.headers, self.body = status, headers or {}, ""


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def make_runner(models=(MODEL,), keys=(K1, K2, K3), **kwargs):
    clock = Clock()
    rotator = KeyRotator(keys, clock=clock)
    return FailoverRunner(rotator, models, sleep=clock.sleep, **kwargs), clock


def scripted(failures, calls):
    """A call that raises the error scripted for a key, else returns the key."""

    def call(model, key):
        calls.append((model, key))
        if key in failures:
            raise failures[key]
        return key

    return call


@pytest.mark.parametrize(
    "error",
    [
        ApiError(429, "Rate limit exceeded"),
        ApiError(429, "Rate limit exceeded: free-models-per-day"),
        ApiError(402, "Insufficient credits"),
        ApiError(403, "Key limit exceeded"),
        ApiError(503),
        httpx.ConnectError("no network"),
    ],
)
def test_key_1_failure_switches_to_key_2(error):
    runner, _ = make_runner()
    calls = []
    assert runner.run(scripted({K1: error}, calls)) == K2
    assert [key for _, key in calls] == [K1, K2]


def test_keys_1_and_2_failing_switches_to_key_3_and_stays_there():
    runner, _ = make_runner()
    calls = []
    call = scripted({K1: ApiError(429), K2: ApiError(402)}, calls)
    assert runner.run(call) == K3
    assert runner.run(call) == K3
    assert [key for _, key in calls] == [K1, K2, K3, K3]


def test_waits_for_cooldown_then_recovers():
    runner, clock = make_runner()
    attempts = []

    def call(model, key):
        attempts.append(key)
        if len(attempts) <= 3:
            raise ApiError(429, headers={"retry-after": "30"})
        return key

    assert runner.run(call) in (K1, K2, K3)
    assert clock.now == pytest.approx(30.1)


def test_all_exhausted_gives_up_without_waiting():
    runner, clock = make_runner()
    with pytest.raises(AllKeysUnavailableError):
        runner.run(scripted(dict.fromkeys((K1, K2, K3), ApiError(402)), []))
    assert clock.now == 0


def test_gives_up_after_max_waits():
    runner, _ = make_runner(max_waits=2)
    calls = []
    with pytest.raises(AllKeysUnavailableError):
        runner.run(scripted(dict.fromkeys((K1, K2, K3), ApiError(429)), calls))
    assert len(calls) == 9


def test_missing_model_uses_fallback_with_same_key():
    runner, _ = make_runner(models=("gone:free", "ok:free"))
    calls = []

    def call(model, key):
        calls.append((model, key))
        if model == "gone:free":
            raise ApiError(404, "No endpoints found")
        return model

    assert runner.run(call) == "ok:free"
    assert calls == [("gone:free", K1), ("ok:free", K1)]


def test_busy_upstream_model_does_not_block_keys_for_fallback():
    runner, clock = make_runner(models=("busy:free", "ok:free"))

    def call(model, key):
        if model == "busy:free":
            raise ApiError(429, "busy:free is temporarily rate-limited upstream")
        return model

    assert runner.run(call) == "ok:free"
    assert clock.now == 0


def test_no_usable_model():
    runner, _ = make_runner()
    with pytest.raises(ModelUnavailableError):
        runner.run(scripted({K1: ApiError(404)}, []))


def test_request_errors_are_not_retried():
    runner, _ = make_runner()
    calls = []
    with pytest.raises(KeyError):
        runner.run(scripted({K1: KeyError("bug")}, calls))
    assert len(calls) == 1


def test_classification_details():
    reset_soon = ApiError(429, headers={"x-ratelimit-reset": "1700000030000"})
    assert classify_failure(reset_soon, now=1_700_000_000) == Failure(FailureKind.RATE_LIMIT, 30)
    reset_late = ApiError(429, headers={"x-ratelimit-reset": "1700009000000"})
    assert classify_failure(reset_late, now=1_700_000_000).kind is FailureKind.EXHAUSTED
    embedded = ValueError("OpenRouter API returned an error: slow down (code: 429)")
    assert classify_failure(embedded).kind is FailureKind.RATE_LIMIT


def test_provider_details_are_shown_with_keys_masked():
    error = ApiError(429, "Provider returned error")
    error.body = '{"error": {"metadata": {"raw": "busy for %s"}}}' % K1
    assert describe_error(error) == "Provider returned error: busy for sk-or-...1111"
    assert describe_error(ApiError(500, "plain")) == "plain"


def test_rotator_is_thread_safe():
    rotator = KeyRotator([K1, K2, K3])
    errors = []

    def work():
        try:
            for _ in range(200):
                if key := rotator.acquire(MODEL):
                    rotator.report(key, MODEL, Failure(FailureKind.TRANSIENT, 0.0001))
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


def test_loading_keys(caplog):
    env = {"OPENROUTER_API_KEY_1": K1, "OPENROUTER_API_KEY_2": f" {K2} ", "OPENROUTER_API_KEY": K1}
    assert load_api_keys(env=env) == [K1, K2]
    assert "Only 2" in caplog.text
    assert load_api_keys(f"{K3},{K1}", env) == [K3, K1]
    with pytest.raises(KeyConfigurationError):
        load_api_keys(env={})
    with pytest.raises(KeyConfigurationError) as error:
        load_api_keys(env={"OPENROUTER_API_KEY_1": "not-an-openrouter-key"})
    assert "not-an-openrouter-key" not in str(error.value)


def test_keys_are_never_logged(caplog):
    assert mask_key(K1) == "sk-or-...1111"
    assert redact(f"bad key {K1}") == "bad key sk-or-...1111"
    runner, _ = make_runner()
    with caplog.at_level(logging.DEBUG):
        runner.run(scripted({K1: ApiError(429, f"limit for {K1}")}, []))
    assert "sk-or-...1111" in caplog.text
    assert K1 not in caplog.text
    assert K1 not in repr(vars(runner.rotator))
