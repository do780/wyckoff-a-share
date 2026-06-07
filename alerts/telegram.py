"""Telegram command and alert adapter."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from hashlib import sha1
from typing import Any

from trading.models import AlertLevel, AlertRecord, RuntimeParams
from trading.redis_state import InMemoryRuntimeState, RedisRuntimeState
from trading.sqlite_store import SQLiteStore


class TelegramControlBot:
    """Small command handler for Telegram bot integrations.

    The class is transport-light: handle_command can be tested without network,
    and send_message is the only method that calls Telegram HTTP APIs.
    """

    def __init__(
        self,
        token: str,
        allowed_user_ids: list[str],
        store: SQLiteStore,
        state: RedisRuntimeState | InMemoryRuntimeState,
    ) -> None:
        self.token = token
        self.allowed_user_ids = {str(user_id) for user_id in allowed_user_ids}
        self.store = store
        self.state = state

    def handle_command(self, user_id: str, text: str) -> str:
        user_id = str(user_id)
        command = text.strip()
        accepted = self._authorized(user_id)
        self.store.record_bot_command(
            command_id=_command_id(user_id, command),
            user_id=user_id,
            command=command,
            accepted=accepted,
        )
        if not accepted:
            return "unauthorized"

        parts = command.split()
        verb = parts[0].lower() if parts else "/help"
        if verb == "/status":
            return self.status_text()
        if verb == "/positions":
            return self.positions_text()
        if verb == "/orders":
            return self.orders_text()
        if verb == "/equity":
            return self.equity_text()
        if verb == "/pause":
            reason = " ".join(parts[1:]) or "telegram"
            self.state.set_paused(True, reason)
            return f"paused: {reason}"
        if verb == "/resume":
            self.state.set_paused(False)
            return "resumed"
        if verb == "/set":
            return self._set_param(parts[1:])
        if verb == "/risk":
            return self.risk_text()
        if verb == "/logs":
            return self.logs_text()
        return self.help_text()

    def status_text(self) -> str:
        return f"status={self.state.get_status().value} paused={self.state.is_paused()}"

    def positions_text(self) -> str:
        positions = self.store.latest_positions()
        if not positions:
            return "no positions"
        return "\n".join(
            f"{p['symbol']} qty={p['quantity']} pnl={p['unrealized_pnl']:.2f}"
            for p in positions
        )

    def orders_text(self) -> str:
        orders = self.store.list_open_orders()
        if not orders:
            return "no open orders"
        return "\n".join(
            f"{o['symbol']} {o['side']} {o['quantity']} {o['status']}"
            for o in orders[:10]
        )

    def equity_text(self) -> str:
        equity = self.store.latest_equity()
        if equity is None:
            return "no equity snapshot"
        return (
            f"equity={equity['equity']:.2f} available={equity['available_balance']:.2f} "
            f"unrealized={equity['unrealized_pnl']:.2f}"
        )

    def risk_text(self) -> str:
        events = self.store.recent_risk_events(limit=5)
        if not events:
            return "no recent risk events"
        return "\n".join(f"{e['level']} {e['code']}: {e['message']}" for e in events)

    def logs_text(self) -> str:
        alerts = self.store.recent_alerts(limit=5)
        if not alerts:
            return "no recent alerts"
        return "\n".join(f"{a['level']} {a['channel']}: {a['message']}" for a in alerts)

    def help_text(self) -> str:
        return "/status /positions /orders /equity /pause /resume /set /risk /logs"

    def send_alert(self, chat_id: str, level: AlertLevel, message: str) -> AlertRecord:
        alert = AlertRecord(
            alert_id=_alert_id(chat_id, level.value, message),
            level=level,
            channel="telegram",
            message=message,
            delivered=False,
        )
        if self.token:
            self.send_message(chat_id, f"[{level.value.upper()}] {message}")
            alert = AlertRecord(**{**alert.to_dict(), "level": level, "delivered": True})
        self.store.record_alert(alert)
        return alert

    def send_message(self, chat_id: str, text: str) -> dict[str, Any]:
        if not self.token:
            raise RuntimeError("telegram token is not configured")
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
        request = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))

    def _set_param(self, args: list[str]) -> str:
        if len(args) != 2:
            return "usage: /set <param> <value>"
        key, raw_value = args
        editable = {
            "max_position_pct",
            "max_order_value",
            "max_daily_loss_pct",
            "order_rate_limit_per_minute",
        }
        if key not in editable:
            return f"param not editable: {key}"
        params = self.state.get_params() or RuntimeParams()
        data = params.to_dict()
        try:
            value = int(raw_value) if key == "order_rate_limit_per_minute" else float(raw_value)
        except ValueError:
            return f"invalid value: {raw_value}"
        data[key] = value
        self.state.update_params(RuntimeParams(**data))
        return f"updated {key}={value}"

    def _authorized(self, user_id: str) -> bool:
        return not self.allowed_user_ids or user_id in self.allowed_user_ids


def _command_id(user_id: str, command: str) -> str:
    raw = f"{user_id}:{command}"
    return f"cmd-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"


def _alert_id(chat_id: str, level: str, message: str) -> str:
    raw = f"{chat_id}:{level}:{message}"
    return f"alert-{sha1(raw.encode('utf-8')).hexdigest()[:16]}"

