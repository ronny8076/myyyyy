"""Yahoo Finance market-data adapter for the Trading Intelligence AI dashboard.

Returns the same {market_name: pandas.DataFrame} structure expected by the app.
Yahoo Finance availability and quote latency are not guaranteed.
"""

from __future__ import annotations

import logging
from typing import Dict

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

MARKETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/JPY": "GBPJPY=X",
    # Yahoo symbol GC=F is a gold futures contract, not spot XAU/USD.
    "XAU/USD": "GC=F",
}

PERIOD = "5d"
INTERVAL = "15m"


def get_market_data() -> Dict[str, pd.DataFrame]:
    """Fetch the latest available 15-minute candles for each configured market.

    A failed symbol is skipped while successful symbols are still returned,
    preserving the dashboard's existing data contract.
    """
    market_results: Dict[str, pd.DataFrame] = {}

    for market_name, symbol in MARKETS.items():
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(
                period=PERIOD,
                interval=INTERVAL,
                auto_adjust=False,
                actions=False,
                prepost=False,
                timeout=20,
            )

            if data is None or data.empty:
                logger.warning("No Yahoo Finance data available for %s (%s)", market_name, symbol)
                continue

            data = data.copy()
            data = data[~data.index.duplicated(keep="last")]
            data = data.dropna(subset=["Open", "High", "Low", "Close"])
            data = data.sort_index()

            if data.empty:
                logger.warning("No valid candles remained for %s (%s)", market_name, symbol)
                continue

            market_results[market_name] = data
            logger.info("Fetched %s candles for %s", len(data), market_name)

        except Exception:
            logger.exception("Yahoo Finance fetch failed for %s (%s)", market_name, symbol)
            continue

    return market_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    results = get_market_data()
    print("\nMarket data collection completed.")
    for market_name, frame in results.items():
        print(f"\n{market_name}: {len(frame)} candles")
        print(frame.tail(3))
