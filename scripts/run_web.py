"""Run the Flask trading monitor."""

from __future__ import annotations

from trading.config import load_trading_config
from trading.redis_state import RedisRuntimeState
from trading.sqlite_store import SQLiteStore
from web.flask_app import create_app


def main() -> None:
    config = load_trading_config()
    store = SQLiteStore(config.sqlite_path)
    store.initialize()
    app = create_app(store, RedisRuntimeState(config.redis_url))
    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    main()
