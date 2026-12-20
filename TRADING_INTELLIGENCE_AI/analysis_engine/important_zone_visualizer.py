
import pandas as pd
import numpy as np
import plotly.graph_objects as go


def prepare_chart_data(df):
    data = df.copy()

    if data.empty:
        return pd.DataFrame()

    if not isinstance(data.index, pd.RangeIndex):
        data = data.reset_index()

    if "Date" not in data.columns:
        possible = ["Datetime", "date", "datetime", "index"]
        for col in possible:
            if col in data.columns:
                data = data.rename(columns={col: "Date"})
                break

    required = ["Open", "High", "Low", "Close"]

    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    if "Date" not in data.columns:
        return pd.DataFrame()

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Date"] + required)

    return data.reset_index(drop=True)


def get_value(zone, possible_keys):
    for key in possible_keys:
        if key in zone and zone[key] is not None:
            return zone[key]
    return None


def calculate_atr(df):
    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.rolling(14).mean().iloc[-1]

    if pd.isna(atr) or atr <= 0:
        return float((df["High"] - df["Low"]).mean())

    return float(atr)


def calculate_zone_score(df, zone, atr):
    """
    Educational historical relevance score.
    This is NOT a probability of price reversal.
    """

    top = zone["top"]
    bottom = zone["bottom"]
    zone_time = zone["time"]

    if top <= bottom:
        return 0, 0

    later = df[df["Date"] > zone_time]

    if later.empty:
        return 0, 0

    # Historical price interactions with zone
    touches = (
        (later["Low"] <= top) &
        (later["High"] >= bottom)
    ).sum()

    # Recency score
    age = max(
        0,
        (df["Date"].iloc[-1] - zone_time).total_seconds()
    )

    total_age = max(
        1,
        (df["Date"].iloc[-1] - df["Date"].iloc[0]).total_seconds()
    )

    recency = max(0, 1 - age / total_age) * 30

    # Retest score: too many interactions can weaken a zone
    if touches == 1:
        touch_score = 25
    elif touches == 2:
        touch_score = 20
    elif touches == 3:
        touch_score = 12
    elif touches > 3:
        touch_score = 5
    else:
        touch_score = 0

    # Zone width relative to ATR
    width = top - bottom
    width_ratio = width / atr if atr > 0 else 1

    if 0.15 <= width_ratio <= 1.5:
        width_score = 20
    elif width_ratio <= 2:
        width_score = 12
    else:
        width_score = 5

    # Available historical volume context
    volume_score = 0

    if "Volume" in later.columns:
        volume = pd.to_numeric(later["Volume"], errors="coerce")
        average_volume = volume.mean()

        if pd.notna(average_volume) and average_volume > 0:
            volume_score = 10

    score = min(
        100,
        round(recency + touch_score + width_score + volume_score)
    )

    return score, int(touches)


def collect_zones(analysis):
    zones = []

    zone_groups = [
        ("supply_demand", "SUPPLY/DEMAND"),
        ("zones", "SUPPLY/DEMAND"),
        ("order_blocks", "ORDER BLOCK")
    ]

    processed = set()

    for key, group_type in zone_groups:

        items = analysis.get(key, [])

        if not isinstance(items, list):
            continue

        for item in items:

            if not isinstance(item, dict):
                continue

            top = get_value(item, ["top", "high", "upper"])
            bottom = get_value(item, ["bottom", "low", "lower"])
            zone_time = get_value(item, ["time", "date", "timestamp"])

            if top is None or bottom is None or zone_time is None:
                continue

            try:
                top = float(top)
                bottom = float(bottom)
                zone_time = pd.to_datetime(zone_time)
            except (ValueError, TypeError):
                continue

            if pd.isna(zone_time) or top <= bottom:
                continue

            zone_type = str(
                get_value(item, ["type", "direction", "side"])
                or group_type
            ).upper()

            if "BULL" in zone_type:
                label = "BULLISH ORDER BLOCK"
                category = "ORDER BLOCK"
            elif "BEAR" in zone_type:
                label = "BEARISH ORDER BLOCK"
                category = "ORDER BLOCK"
            elif "SUPPLY" in zone_type:
                label = "SUPPLY"
                category = "SUPPLY"
            elif "DEMAND" in zone_type:
                label = "DEMAND"
                category = "DEMAND"
            elif "ORDER" in group_type:
                label = "ORDER BLOCK"
                category = "ORDER BLOCK"
            else:
                continue

            identity = (
                label,
                round(top, 8),
                round(bottom, 8),
                str(zone_time)
            )

            if identity in processed:
                continue

            processed.add(identity)

            zones.append({
                "type": label,
                "category": category,
                "time": zone_time,
                "top": top,
                "bottom": bottom
            })

    return zones


def create_important_zone_chart(
    df,
    analysis,
    market="Market",
    max_zones=8
):

    data = prepare_chart_data(df)

    if data.empty:
        return None, pd.DataFrame()

    atr = calculate_atr(data)

    zones = collect_zones(analysis)

    scored_zones = []

    for zone in zones:

        score, touches = calculate_zone_score(
            data,
            zone,
            atr
        )

        zone["importance_score"] = score
        zone["historical_retests"] = touches

        scored_zones.append(zone)

    # Highest relevance first
    scored_zones.sort(
        key=lambda x: x["importance_score"],
        reverse=True
    )

    # Keep only selected zones
    important_zones = scored_zones[:max_zones]

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=data["Date"],
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        name="Price",
        increasing_line_color="#22C55E",
        decreasing_line_color="#EF4444"
    ))

    last_date = data["Date"].iloc[-1]

    colors = {
        "SUPPLY": "rgba(239,68,68,0.18)",
        "DEMAND": "rgba(59,130,246,0.18)",
        "ORDER BLOCK": "rgba(168,85,247,0.18)"
    }

    line_colors = {
        "SUPPLY": "#EF4444",
        "DEMAND": "#3B82F6",
        "ORDER BLOCK": "#A78BFA"
    }

    for zone in important_zones:

        category = zone["category"]

        fig.add_shape(
            type="rect",
            x0=zone["time"],
            x1=last_date,
            y0=zone["bottom"],
            y1=zone["top"],
            fillcolor=colors[category],
            line=dict(
                color=line_colors[category],
                width=1.5
            ),
            layer="below"
        )

        fig.add_annotation(
            x=last_date,
            y=(zone["top"] + zone["bottom"]) / 2,
            text=(
                f"{zone['type']} | "
                f"Score {zone['importance_score']}"
            ),
            showarrow=False,
            xanchor="right",
            font=dict(
                color=line_colors[category],
                size=10
            )
        )

    fig.update_layout(
        title=f"{market} | IMPORTANT ZONE RESEARCH",
        template="plotly_dark",
        height=700,
        paper_bgcolor="#101A2D",
        plot_bgcolor="#101A2D",
        font=dict(color="#E8EDF7"),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h"),
        margin=dict(l=15, r=15, t=60, b=20)
    )

    table = pd.DataFrame(important_zones)

    if not table.empty:

        table = table[[
            "type",
            "top",
            "bottom",
            "importance_score",
            "historical_retests",
            "time"
        ]]

        table.columns = [
            "Zone Type",
            "Upper Price",
            "Lower Price",
            "Research Score",
            "Historical Retests",
            "Created At"
        ]

    return fig, table
