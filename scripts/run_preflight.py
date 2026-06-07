"""Run trading preflight checks from the command line."""

from __future__ import annotations

import json

from trading.config import load_trading_config
from trading.preflight import PreflightRunner


def main() -> int:
    config = load_trading_config()
    report = PreflightRunner(config).run()
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
