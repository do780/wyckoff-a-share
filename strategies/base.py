"""Strategy interfaces used by the trading runtime."""

from __future__ import annotations

from typing import Protocol

from trading.models import OrderIntent, Signal


class SignalProvider(Protocol):
    name: str

    def scan(self) -> list[Signal]: ...


class IntentBuilder(Protocol):
    name: str

    def build_intents(self, signals: list[Signal]) -> list[OrderIntent]: ...

