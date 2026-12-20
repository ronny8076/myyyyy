
# RISK MANAGEMENT AGENT
# Educational market risk analysis

import pandas as pd


def risk_agent(data):

    data = data.dropna().copy()

    if len(data) < 30:
        return {
            "status": "INSUFFICIENT DATA"
        }

    # 1. TRUE RANGE

    previous_close = data["Close"].shift(1)

    tr1 = data["High"] - data["Low"]

    tr2 = abs(data["High"] - previous_close)

    tr3 = abs(data["Low"] - previous_close)

    data["TR"] = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    # 2. ATR

    data["ATR"] = data["TR"].rolling(14).mean()

    data = data.dropna()

    latest = data.iloc[-1]

    price = float(latest["Close"])

    atr = float(latest["ATR"])

    atr_percent = (atr / price) * 100

    # 3. Historical volatility

    returns = data["Close"].pct_change().dropna()

    volatility = float(returns.std() * 100)

    # 4. Maximum historical price drawdown

    running_peak = data["Close"].cummax()

    drawdown = (
        (data["Close"] - running_peak)
        / running_peak
    ) * 100

    max_drawdown = abs(float(drawdown.min()))

    # 5. Relative volatility

    atr_history = data["ATR"].dropna()

    median_atr = float(atr_history.median())

    if median_atr == 0:
        return {"status": "INVALID ATR DATA"}

    volatility_ratio = atr / median_atr

    if volatility_ratio >= 1.5:
        risk_level = "HIGH"

    elif volatility_ratio >= 1.2:
        risk_level = "MODERATE"

    else:
        risk_level = "NORMAL"

    # 6. Return report

    return {

        "status": "OK",

        "atr": round(atr, 5),

        "atr_percent": round(
            atr_percent, 4
        ),

        "volatility": round(
            volatility, 5
        ),

        "max_drawdown": round(
            max_drawdown, 4
        ),

        "volatility_ratio": round(
            volatility_ratio, 2
        ),

        "risk_level": risk_level
    }
