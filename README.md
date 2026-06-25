# Regime Trader

Python trading system that detects volatility regimes with a Hidden Markov Model (HMM), allocates capital by regime, and executes via Alpaca.

## Project structure

```
regime-trader/
├── config/           # settings.yaml, credentials template
├── core/             # HMM, strategies, risk, signals
├── broker/           # Alpaca client, orders, positions
├── data/             # Market data and features
├── monitoring/       # Logging, dashboard, alerts
├── backtest/         # Walk-forward backtest and stress tests
├── tests/
└── main.py           # CLI entry point
```

## Setup

```bash
cd regime-trader
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your Alpaca API keys
```

Optional: copy `config/credentials.yaml.example` to `config/credentials.yaml` for email/webhook alerts.

## Configuration

All tunable parameters live in `config/settings.yaml`:

- **broker** — paper trading, symbols, timeframe
- **hmm** — state counts, training bars, flicker/stability filters
- **strategy** — allocation weights by vol regime
- **risk** — exposure, leverage, drawdown halts
- **backtest** — walk-forward windows, slippage, capital
- **monitoring** — dashboard refresh, alert rate limits

Secrets go in `.env` (see `.env.example`). Never commit `.env` or `config/credentials.yaml`.

## Usage

```bash
# Walk-forward backtest (requires Alpaca data or extend with CSV loading)
python main.py backtest --symbol SPY

# Live trading (paper by default; daily top-5 scoring from broker.symbols)
python main.py live --symbols SPY QQQ AAPL --dry-run --wait-market-open

# Terminal dashboard
python main.py dashboard
```

## Tests

```bash
pytest tests/ -v
```

Key checks:

- `test_look_ahead.py` — features and backtester use only past data at each bar
- `test_hmm.py` — HMM fit/predict pipeline
- `test_strategies.py` — regime allocation rules
- `test_risk.py` — drawdown and exposure limits
- `test_orders.py` — order sizing logic (mocked)

## Design notes

1. **No look-ahead** — Features are rolling; HMM is fit on train windows only; live signals use `features.iloc[:t+1]`.
2. **Regimes** — HMM states are mapped to low/mid/high volatility by within-state variance.
3. **Risk** — Daily/weekly drawdown reduces size or halts trading; exposure and position caps apply before orders.

## License

MIT (add your own license if needed).
