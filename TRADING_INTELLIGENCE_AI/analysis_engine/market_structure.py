
def detect_market_structure(df, left=3, right=3):
    """
    Confirmed swing points aur BOS detect karta hai.
    Input DataFrame mein High, Low, Close columns hone chahiye.
    """

    df = df.copy().reset_index()
    events = []

    last_high = None
    last_low = None
    high_broken = False
    low_broken = False

    for i in range(left + right, len(df)):

        pivot_index = i - right
        start = pivot_index - left
        end = pivot_index + right + 1

        window = df.iloc[start:end]

        pivot_high = df.loc[pivot_index, "High"]
        pivot_low = df.loc[pivot_index, "Low"]

        # Confirm swing high
        if pivot_high == window["High"].max():
            if (window["High"] == pivot_high).sum() == 1:
                last_high = pivot_high
                high_broken = False

        # Confirm swing low
        if pivot_low == window["Low"].min():
            if (window["Low"] == pivot_low).sum() == 1:
                last_low = pivot_low
                low_broken = False

        close = df.loc[i, "Close"]

        # Bullish BOS
        if (
            last_high is not None
            and not high_broken
            and close > last_high
        ):
            events.append({
                "type": "BULLISH BOS",
                "time": df.loc[i, "Date"],
                "level": float(last_high),
                "index": i
            })
            high_broken = True

        # Bearish BOS
        if (
            last_low is not None
            and not low_broken
            and close < last_low
        ):
            events.append({
                "type": "BEARISH BOS",
                "time": df.loc[i, "Date"],
                "level": float(last_low),
                "index": i
            })
            low_broken = True

    return events
