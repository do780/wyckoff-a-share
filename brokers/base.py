"""Broker protocol used by the trading runtime."""

from __future__ import annotations

from typing import Protocol

from trading.models import AccountEquity, Order, OrderIntent, PositionSnapshot


class BrokerClient(Protocol):
    name: str

    def ping(self) -> bool: ...

    def fetch_account_equity(self) -> AccountEquity: ...

    def fetch_positions(self) -> list[PositionSnapshot]: ...

    def fetch_open_orders(self) -> list[Order]: ...

    def submit_order(self, intent: OrderIntent) -> Order: ...

    def cancel_order(self, order_id: str) -> Order: ...

