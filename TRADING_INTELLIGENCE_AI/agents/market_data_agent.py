
import yfinance as yf
import pandas as pd

# Market symbols

MARKETS = {
    "EUR/USD": "EURUSD=X",
    "GBP/JPY": "GBPJPY=X",
    "XAU/USD": "GC=F"
}


def get_market_data():

    market_results = {}

    for name, symbol in MARKETS.items():

        print(f"\nFetching {name} data...")

        try:

            ticker = yf.Ticker(symbol)

            data = ticker.history(
                period="5d",
                interval="15m"
            )

            if data.empty:
                print("No data available:", name)
                continue

            data = data.dropna()

            market_results[name] = data

            print("Data received successfully!")

            print(data.tail(3))

        except Exception as error:

            print("Error:", error)

    return market_results


if __name__ == "__main__":

    results = get_market_data()

    print("\nMarket data collection completed.")
