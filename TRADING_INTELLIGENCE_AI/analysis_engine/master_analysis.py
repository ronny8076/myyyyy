
from analysis_engine.market_structure import detect_market_structure
from analysis_engine.order_block import detect_order_blocks
from analysis_engine.supply_demand import detect_supply_demand


def run_full_analysis(df):

    if df is None or df.empty:
        return {
            "bos": [],
            "order_blocks": [],
            "supply_demand": []
        }

    required = ["Open", "High", "Low", "Close"]

    if not all(column in df.columns for column in required):
        raise ValueError("OHLC columns missing from market data")

    data = df.dropna(subset=required).copy()

    # Ensure datetime index becomes a Date column
    data = data.reset_index()

    if "Date" not in data.columns:
        data.rename(columns={data.columns[0]: "Date"}, inplace=True)

    bos = detect_market_structure(data)
    order_blocks = detect_order_blocks(data, bos)
    zones = detect_supply_demand(data)

    return {
        "bos": bos,
        "order_blocks": order_blocks,
        "supply_demand": zones
    }
