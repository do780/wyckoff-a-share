"""Redis-backed runtime state with an in-memory implementation for tests."""

from __future__ import annotations

import json
from typing import Any

from trading.models import RuntimeParams, RuntimeStatus, utc_now_iso


class RedisStateError(RuntimeError):
    pass


class RedisRuntimeState:
    """Thin Redis wrapper for mutable runtime state.

    Redis stores process state and controls only. Durable trading facts belong
    in SQLiteStore.
    """

    def __init__(self, redis_url: str, namespace: str = "wyckoff") -> None:
        self.redis_url = redis_url
        self.namespace = namespace
        self._client = None

    def connect(self):
        if self._client is None:
            try:
                import redis
            except ImportError as exc:
                raise RedisStateError("redis package is not installed") from exc
            self._client = redis.Redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
        return self._client

    def ping(self) -> bool:
        return bool(self.connect().ping())

    def set_paused(self, paused: bool, reason: str = "") -> None:
        client = self.connect()
        client.set(self._key("paused"), "1" if paused else "0")
        client.set(self._key("pause_reason"), reason)

    def is_paused(self) -> bool:
        return self.connect().get(self._key("paused")) == "1"

    def set_status(self, status: RuntimeStatus) -> None:
        self.connect().set(self._key("status"), status.value)

    def get_status(self) -> RuntimeStatus:
        value = self.connect().get(self._key("status")) or RuntimeStatus.STOPPED.value
        return RuntimeStatus(value)

    def heartbeat(self, component: str) -> str:
        ts = utc_now_iso()
        self.connect().set(self._key(f"heartbeat:{component}"), ts)
        return ts

    def update_params(self, params: RuntimeParams) -> None:
        self.connect().set(self._key("active_params"), json.dumps(params.to_dict(), sort_keys=True))

    def get_params(self) -> RuntimeParams | None:
        raw = self.connect().get(self._key("active_params"))
        if not raw:
            return None
        return RuntimeParams(**json.loads(raw))

    def set_preflight_summary(self, summary: dict[str, Any]) -> None:
        self.connect().set(self._key("last_preflight"), json.dumps(summary, ensure_ascii=False))

    def acquire_lock(self, name: str, ttl_seconds: int = 60) -> bool:
        return bool(self.connect().set(self._key(f"lock:{name}"), "1", nx=True, ex=ttl_seconds))

    def release_lock(self, name: str) -> None:
        self.connect().delete(self._key(f"lock:{name}"))

    def _key(self, key: str) -> str:
        return f"{self.namespace}:runtime:{key}"


class InMemoryRuntimeState:
    """In-memory state store with the same surface used by RuntimeOrchestrator."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.locks: set[str] = set()

    def ping(self) -> bool:
        return True

    def set_paused(self, paused: bool, reason: str = "") -> None:
        self.values["paused"] = "1" if paused else "0"
        self.values["pause_reason"] = reason

    def is_paused(self) -> bool:
        return self.values.get("paused") == "1"

    def set_status(self, status: RuntimeStatus) -> None:
        self.values["status"] = status.value

    def get_status(self) -> RuntimeStatus:
        return RuntimeStatus(self.values.get("status", RuntimeStatus.STOPPED.value))

    def heartbeat(self, component: str) -> str:
        ts = utc_now_iso()
        self.values[f"heartbeat:{component}"] = ts
        return ts

    def update_params(self, params: RuntimeParams) -> None:
        self.values["active_params"] = json.dumps(params.to_dict(), sort_keys=True)

    def get_params(self) -> RuntimeParams | None:
        raw = self.values.get("active_params")
        return RuntimeParams(**json.loads(raw)) if raw else None

    def set_preflight_summary(self, summary: dict[str, Any]) -> None:
        self.values["last_preflight"] = json.dumps(summary, ensure_ascii=False)

    def acquire_lock(self, name: str, ttl_seconds: int = 60) -> bool:
        if name in self.locks:
            return False
        self.locks.add(name)
        return True

    def release_lock(self, name: str) -> None:
        self.locks.discard(name)

