#!/usr/bin/env python3
"""Pre-flight checks before starting live combined portfolio trading."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.hmm_engine import resolve_hmm_model_path
from core.portfolio_universe import combined_universe, etf_symbols_from_config


def main() -> int:
    cfg_path = ROOT / "config" / "settings.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    symbols = combined_universe(cfg)
    etfs = sorted(etf_symbols_from_config(cfg))
    paper = cfg.get("broker", {}).get("paper_trading", True)
    pf = cfg.get("portfolio", {})

    print("=== Live preflight ===")
    print(f"Config: {cfg_path}")
    print(f"Paper trading: {paper}")
    print(f"Universe ({len(symbols)}): {', '.join(symbols)}")
    print(f"ETF ballast: {', '.join(etfs)}")
    print(
        f"Portfolio: max_exposure={pf.get('max_exposure', 0.8):.0%} "
        f"realloc={pf.get('reallocation_threshold', 0.03)} "
        f"etf_cap={pf.get('etf_mode', {}).get('max_etf_exposure', 0.25):.0%}"
    )

    missing = []
    for sym in symbols:
        path = resolve_hmm_model_path(sym, cfg, root=ROOT)
        ok = path.exists()
        print(f"  HMM {sym}: {'OK' if ok else 'MISSING'} ({path})")
        if not ok:
            missing.append(sym)

    if missing:
        print(f"\nFAIL — train models first:")
        print(f"  python main.py train-only --symbols {' '.join(symbols)}")
        return 1

    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        from broker.alpaca_client import AlpacaClient

        client = AlpacaClient.from_config(cfg)
        acct = client.get_account()
        clock = client.get_clock()
        print(f"\nAlpaca: connected | equity=${acct.get('equity', 0):,.2f} | market_open={clock.get('is_open')}")
    except Exception as exc:
        print(f"\nWARN — Alpaca check failed: {exc}")
        print("Ensure .env has APCA_API_KEY_ID and APCA_API_SECRET_KEY")

    print("\nReady. Start with dry-run:")
    print("  python main.py live --dry-run --wait-market-open")
    print("\nThen paper live:")
    print("  python main.py live --wait-market-open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
