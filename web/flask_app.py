"""Flask monitoring panel for trading runtime state."""

from __future__ import annotations

import json
from typing import Any

from trading.redis_state import InMemoryRuntimeState, RedisRuntimeState
from trading.sqlite_store import SQLiteStore


def create_app(store: SQLiteStore, state: RedisRuntimeState | InMemoryRuntimeState):
    from flask import Flask, jsonify, render_template_string

    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template_string(
            """
            <!doctype html>
            <title>Trading Runtime</title>
            <h1>Trading Runtime</h1>
            <pre id="data">{{ snapshot }}</pre>
            """,
            snapshot=json.dumps(_snapshot(store, state), ensure_ascii=False, indent=2),
        )

    @app.get("/api/status")
    def api_status():
        return jsonify(_snapshot(store, state))

    @app.get("/api/positions")
    def api_positions():
        return jsonify([_row(p) for p in store.latest_positions()])

    @app.get("/api/orders")
    def api_orders():
        return jsonify([_row(o) for o in store.list_open_orders()])

    @app.get("/api/logs")
    def api_logs():
        return jsonify({
            "risk_events": [_row(e) for e in store.recent_risk_events()],
            "alerts": [_row(a) for a in store.recent_alerts()],
            "signals": [_row(s) for s in store.recent_signals()],
        })

    return app


def _snapshot(store: SQLiteStore, state: RedisRuntimeState | InMemoryRuntimeState) -> dict[str, Any]:
    equity = store.latest_equity()
    return {
        "status": state.get_status().value,
        "paused": state.is_paused(),
        "equity": _row(equity) if equity else None,
        "positions": [_row(p) for p in store.latest_positions()],
        "open_orders": [_row(o) for o in store.list_open_orders()],
        "recent_risk_events": [_row(e) for e in store.recent_risk_events(limit=10)],
    }


def _row(row) -> dict[str, Any]:
    return dict(row)

