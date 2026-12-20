
# TECHNICAL ANALYSIS AGENT

import pandas as pd


def technical_agent(data):

    # Remove missing prices
    data = data.dropna().copy()

    # Need enough candles
    if len(data) < 55:
        return {"error": "Not enough candle data"}

    # -------------------------
    # 1. EMA CALCULATION
    # -------------------------

    data["EMA20"] = data["Close"].ewm(
        span=20, adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50, adjust=False
    ).mean()

    latest = data.iloc[-1]

    if latest["EMA20"] > latest["EMA50"]:
        trend = "BULLISH"
    elif latest["EMA20"] < latest["EMA50"]:
        trend = "BEARISH"
    else:
        trend = "NEUTRAL"

    # -------------------------
    # 2. CANDLE ANATOMY
    # -------------------------

    candle_body = abs(
        latest["Close"] - latest["Open"]
    )

    upper_wick = (
        latest["High"] -
        max(latest["Open"], latest["Close"])
    )

    lower_wick = (
        min(latest["Open"], latest["Close"]) -
        latest["Low"]
    )

    # -------------------------
    # 3. SWING HIGH / LOW
    # -------------------------

    recent = data.iloc[-20:-1]

    swing_high = recent["High"].max()
    swing_low = recent["Low"].min()

    # -------------------------
    # 4. FVG DETECTION
    # -------------------------

    candle_1 = data.iloc[-3]
    candle_3 = data.iloc[-1]

    fvg = "NO FVG"

    if candle_3["Low"] > candle_1["High"]:
        fvg = "BULLISH FVG"

    elif candle_3["High"] < candle_1["Low"]:
        fvg = "BEARISH FVG"

    # -------------------------
    # 5. LIQUIDITY SWEEP
    # -------------------------

    previous = data.iloc[-11:-1]

    previous_high = previous["High"].max()
    previous_low = previous["Low"].min()

    liquidity = "NO SWEEP DETECTED"

    if (
        latest["High"] > previous_high
        and latest["Close"] < previous_high
    ):
        liquidity = "POTENTIAL HIGH SWEEP"

    elif (
        latest["Low"] < previous_low
        and latest["Close"] > previous_low
    ):
        liquidity = "POTENTIAL LOW SWEEP"

    # -------------------------
    # 6. RETURN ANALYSIS
    # -------------------------

    return {

        "trend": trend,

        "price": round(
            float(latest["Close"]), 5
        ),

        "ema20": round(
            float(latest["EMA20"]), 5
        ),

        "ema50": round(
            float(latest["EMA50"]), 5
        ),

        "candle_body": round(
            float(candle_body), 5
        ),

        "upper_wick": round(
            float(upper_wick), 5
        ),

        "lower_wick": round(
            float(lower_wick), 5
        ),

        "swing_high": round(
            float(swing_high), 5
        ),

        "swing_low": round(
            float(swing_low), 5
        ),

        "fvg": fvg,

        "liquidity": liquidity
    }
