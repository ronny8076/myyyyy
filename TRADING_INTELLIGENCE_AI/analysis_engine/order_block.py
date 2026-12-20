
def detect_order_blocks(df, bos_events, lookback=20):
    """
    Simplified OB detection:
    Bullish BOS -> previous bearish candle.
    Bearish BOS -> previous bullish candle.
    """

    df = df.copy().reset_index()
    blocks = []

    for event in bos_events:

        bos_index = event["index"]
        start = max(0, bos_index - lookback)

        for i in range(bos_index - 1, start - 1, -1):

            candle = df.iloc[i]

            bullish_candle = candle["Close"] > candle["Open"]
            bearish_candle = candle["Close"] < candle["Open"]

            if (
                event["type"] == "BULLISH BOS"
                and bearish_candle
            ):
                blocks.append({
                    "type": "BULLISH OB",
                    "time": candle["Date"],
                    "top": float(candle["High"]),
                    "bottom": float(candle["Low"]),
                    "bos_time": event["time"]
                })
                break

            if (
                event["type"] == "BEARISH BOS"
                and bullish_candle
            ):
                blocks.append({
                    "type": "BEARISH OB",
                    "time": candle["Date"],
                    "top": float(candle["High"]),
                    "bottom": float(candle["Low"]),
                    "bos_time": event["time"]
                })
                break

    return blocks
