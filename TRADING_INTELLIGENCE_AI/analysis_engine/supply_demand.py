
def detect_supply_demand(df, left=3, right=3):
    """
    Confirmed pivot candles ko simple supply/demand zones
    ke roop mein mark karta hai.
    """

    df = df.copy().reset_index()
    zones = []

    for i in range(left, len(df) - right):

        window = df.iloc[i-left:i+right+1]
        candle = df.iloc[i]

        # Supply zone: confirmed swing high
        if (
            candle["High"] == window["High"].max()
            and (window["High"] == candle["High"]).sum() == 1
        ):
            zones.append({
                "type": "SUPPLY",
                "time": candle["Date"],
                "top": float(candle["High"]),
                "bottom": float(candle["Low"])
            })

        # Demand zone: confirmed swing low
        if (
            candle["Low"] == window["Low"].min()
            and (window["Low"] == candle["Low"]).sum() == 1
        ):
            zones.append({
                "type": "DEMAND",
                "time": candle["Date"],
                "top": float(candle["High"]),
                "bottom": float(candle["Low"])
            })

    return zones
