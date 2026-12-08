from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from backend.core.model_availability import ModelAvailability
from backend.providers.base import ProviderError, ProviderResponse


def test_only_one_recovery_probe_and_rate_limit_reopens_breaker():
    now = 0.0
    breaker = ModelAvailability(lambda: now, 1, 4, 10)
    probe_started = Event()
    release = Event()

    def generate(prompt, *, model_name):
        if model_name == "flash":
            return ProviderResponse("ok", "fixture", model_name, 0)
        if prompt == "trip":
            raise ProviderError("unavailable", "server_error", True)
        if prompt == "probe":
            probe_started.set()
            assert release.wait(5)
            raise ProviderError("rate limit", "rate_limit", True)
        raise AssertionError("Unexpected provider dispatch")

    provider = SimpleNamespace(provider_name="fixture", generate=generate)
    with pytest.raises(ProviderError, match="unavailable"):
        breaker.generate(provider, "trip", model_name="hydrogen")
    now = 4.0
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(breaker.generate, provider, "probe", model_name="hydrogen")
        try:
            assert probe_started.wait(5)
            with pytest.raises(ProviderError) as skipped:
                breaker.generate(provider, "blocked", model_name="hydrogen")
            assert skipped.value.dispatched is False
            assert skipped.value.availability["before"]["state"] == "probe_in_flight"
            assert breaker.generate(provider, "independent", model_name="flash").text == "ok"
        finally:
            release.set()
        with pytest.raises(ProviderError, match="rate limit"):
            pending.result(timeout=5)
    assert breaker.snapshot("fixture", "hydrogen") == {
        "state": "open", "consecutive_failures": 2, "cooldown_remaining_seconds": 10.0,
    }


def test_local_failure_releases_probe_without_extending_cooldown():
    now = 0.0
    breaker = ModelAvailability(lambda: now, 1, 4, 10)

    def generate(prompt, *, model_name):
        if prompt == "trip":
            raise ProviderError("unavailable", "server_error", True)
        if prompt == "local failure":
            error = ProviderError("local pool timeout", "local_pool_timeout")
            error.dispatched = False
            raise error
        return ProviderResponse("ok", "fixture", model_name, 0)

    provider = SimpleNamespace(provider_name="fixture", generate=generate)
    with pytest.raises(ProviderError, match="unavailable"):
        breaker.generate(provider, "trip", model_name="fast")
    now = 4.0
    with pytest.raises(ProviderError, match="local pool timeout"):
        breaker.generate(provider, "local failure", model_name="fast")
    assert breaker.snapshot("fixture", "fast") == {
        "state": "probe_ready", "consecutive_failures": 1, "cooldown_remaining_seconds": 0.0,
    }
    assert breaker.generate(provider, "recovery", model_name="fast").text == "ok"
    assert breaker.snapshot("fixture", "fast")["state"] == "closed"
