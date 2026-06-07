# AGENTS.md

## Project

Wyckoff Structure Analyzer for A-shares. Streamlit dashboard with Plotly charts, 10-step analysis pipeline, optional LLM reasoning.

## Architecture

```
Data Layer (data/)          → Provider protocol + failover (Ashare primary, AShareHub backup)
Engine Pipeline (engine/)   → 10-step: Weekly → Trend → Environment Gate → TR → Events → Phase → Cause → Effect → Invalidation → L1 Features
Analysis Layer (analysis/)  → L2 Context → L3 Context Document → L4 LLM (optional)
Presentation (charts/+app)  → Plotly K-line + Streamlit dashboard
Trading Runtime (trading/)  → Config, preflight, Redis state, SQLite store, risk, scanner, execution
Adapters                    → brokers/, strategies/, alerts/, web/, scripts/
```

Pipeline flow: `engine/workflow.py` orchestrates all steps. `engine/steps/` has individual step implementations. Gates skip analysis for VOLATILE_NOISY or strong TRENDING stocks.

## File Map

```
wyckoff-a-share/
├── app.py                          # Streamlit entry point
├── Ashare.py                       # Legacy stock data (Sina/Tencent APIs)
├── engine/
│   ├── types.py                    # All dataclasses/enums (42 types)
│   ├── workflow.py                 # Pipeline orchestrator
│   ├── context.py                  # L2: structural context synthesis
│   ├── cache.py                    # Same-day JSON cache (.cache/)
│   └── steps/
│       ├── trend.py                # Step 1: SMA60/EMA trend
│       ├── environment.py          # Step 1b: ADX/ATR environment gate
│       ├── trading_range.py        # Step 2: ATR-based trading range
│       ├── events.py               # Step 3: Wyckoff events (SC/AR/SPRING/SOS...)
│       ├── phase.py                # Step 4: Phase + evidence scoring
│       ├── cause.py                # Step 5: Cause estimation
│       ├── effect.py               # Step 6: Price targets
│       ├── invalidation.py         # Step 7: Invalidation rules
│       ├── volume.py               # L1: volume features
│       ├── structure.py            # L1: swing structure features
│       ├── follow_through.py       # L1: breakout follow-through
│       └── weekly.py               # Weekly timeframe analysis
├── analysis/
│   ├── interpreter.py              # L2/L3: narrative + context doc generation
│   └── llm.py                      # L4: Codex API reasoning
├── data/
│   ├── models.py                   # Symbol, Bar, DataFrequency
│   ├── provider.py                 # DataProvider protocol + registry + failover
│   ├── fetcher.py                  # MarketData facade
│   └── providers/
│       ├── ashare_provider.py      # Primary: Sina/Tencent (free, unlimited)
│       └── asharehub_provider.py   # Backup: AShareHub SDK (API key, 100/day)
├── charts/
│   └── plot.py                     # Plotly chart builder
├── trading/
│   ├── models.py                   # Trading runtime dataclasses/enums
│   ├── config.py                   # .env-driven testnet/live config
│   ├── preflight.py                # Startup checks
│   ├── redis_state.py              # Redis runtime controls/state
│   ├── sqlite_store.py             # Durable orders/fills/positions/equity/logs
│   ├── risk.py                     # Order risk gate
│   ├── execution.py                # Broker execution bridge
│   ├── scanner.py                  # Strategy signal to execution cycle
│   └── runtime.py                  # Runtime orchestration/recovery
├── brokers/                        # Broker protocol + simulated testnet
├── strategies/                     # Signal providers and intent builders
├── alerts/                         # Telegram control/alert adapter
├── web/                            # Flask monitoring adapter
├── scripts/                        # Preflight/trader/web runners
└── test_e2e.py                     # E2E regression test
```

## Conventions

- Paths use `pathlib.Path(__file__)` relative resolution — no hardcoded absolute paths
- Data providers use structural typing protocol (`data/provider.py`) — no ABC inheritance
- Engine steps are pure functions: input dataclass → output dataclass, no side effects
- Chinese UI text in `analysis/interpreter.py`; English code/identifiers throughout
- Cache: `.cache/` directory, keyed by symbol, date, lookback window, LLM mode, and cache schema version
- LLM config: `llm_config.json` (gitignored, auto-created by app sidebar)
- Trading runtime defaults to testnet. Live mode requires explicit `LIVE_TRADING_ACK`
- Redis stores mutable runtime state only; SQLite is the durable source for trading facts
