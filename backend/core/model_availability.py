"""Process-local breaker for provider/model pairs."""

from dataclasses import dataclass
from threading import Lock
from typing import Callable

from backend.providers.base import ProviderError, ProviderResponse

_TRANSIENT = {"server_error", "rate_limit", "timeout", "connection_error", "api_error", "empty_response"}


@dataclass
class _State:
    failures: int = 0
    until: float | None = None
    probing: bool = False
    generation: int = 0


class ModelAvailability:
    def __init__(self, clock: Callable[[], float], threshold: int, cooldown: float, rate_cooldown: float):
        self._clock = clock
        self._threshold = max(1, threshold)
        self._cooldown = max(0.0, cooldown)
        self._rate_cooldown = max(0.0, rate_cooldown)
        self._lock = Lock()
        self._states: dict[tuple[str, str], _State] = {}

    def _snapshot(self, state: _State) -> dict:
        remaining = max(0.0, state.until - self._clock()) if state.until is not None else 0.0
        phase = ("probe_in_flight" if state.probing else "open" if remaining > 0 else
                 "probe_ready" if state.until is not None else "closed")
        return {"state": phase, "consecutive_failures": state.failures,
                "cooldown_remaining_seconds": round(remaining, 4)}

    def snapshot(self, provider: str, model: str) -> dict:
        with self._lock:
            return self._snapshot(self._states.get((provider, model), _State()))

    def generate(self, provider, prompt: str, *, model_name: str, **kwargs) -> ProviderResponse:
        with self._lock:
            state = self._states.setdefault((provider.provider_name, model_name), _State())
            before = self._snapshot(state)
            event = {"provider": provider.provider_name, "model": model_name, "before": before}
            if before["state"] in {"open", "probe_in_flight"}:
                error = ProviderError("Model is cooling down or already being probed.", "model_cooldown", True)
                error.availability = {**event, "decision": "skip", "after": before}
                error.dispatched = False
                raise error
            probe = before["state"] == "probe_ready"
            state.probing = probe
            generation = state.generation

        try:
            response = provider.generate(prompt, model_name=model_name, **kwargs)
        except ProviderError as error:
            after = self._finish(state, generation, probe, error.error_code, error.retryable, error.dispatched)
            decision = "probe" if probe else "dispatch"
            error.availability = {**event, "decision": decision if error.dispatched else "skip", "after": after}
            raise
        except BaseException:
            # Release a probe even when the provider raises outside its normal error contract.
            self._finish(state, generation, probe, "unexpected_error", False)
            raise

        code = None if (response.text or "").strip() else "empty_response"
        after = self._finish(state, generation, probe, code, code is not None)
        response.raw_metadata = {**(response.raw_metadata or {}), "model_availability": {
            **event, "decision": "probe" if probe else "dispatch", "after": after,
        }}
        return response

    def _finish(self, state: _State, generation: int, probe: bool, code: str | None, retryable: bool,
                dispatched: bool = True) -> dict:
        with self._lock:
            # Calls admitted before a trip cannot overwrite the newer cooldown or probe.
            if generation != state.generation:
                return self._snapshot(state)
            if not dispatched:
                if probe:
                    state.probing = False
            elif code is None:
                state.failures = 0
                state.until = None
                state.probing = False
            elif probe or (retryable and code in _TRANSIENT):
                state.failures += 1
                if probe or state.failures >= self._threshold:
                    cooldown = self._rate_cooldown if code == "rate_limit" else self._cooldown
                    state.until = self._clock() + cooldown
                    state.probing = False
                    state.generation += 1
            return self._snapshot(state)
