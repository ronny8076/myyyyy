
import plotly.graph_objects as go


def create_analysis_chart(df, analysis):

    data = df.copy().reset_index()

    if "Date" not in data.columns:
        data.rename(columns={data.columns[0]: "Date"}, inplace=True)

    fig = go.Figure()

    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=data["Date"],
        open=data["Open"],
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        name="Price"
    ))

    # BOS labels
    for event in analysis["bos"]:

        color = (
            "lime"
            if event["type"] == "BULLISH BOS"
            else "red"
        )

        fig.add_annotation(
            x=event["time"],
            y=event["level"],
            text=event["type"],
            showarrow=True,
            arrowhead=2,
            font=dict(color=color),
            bgcolor="rgba(20,20,20,0.8)"
        )

    # Order Block zones
    for block in analysis["order_blocks"]:

        color = (
            "rgba(0,200,100,0.18)"
            if block["type"] == "BULLISH OB"
            else "rgba(255,60,60,0.18)"
        )

        fig.add_shape(
            type="rect",
            x0=block["time"],
            x1=data["Date"].iloc[-1],
            y0=block["bottom"],
            y1=block["top"],
            fillcolor=color,
            line=dict(width=1),
            layer="below"
        )

    # Supply and Demand zones
    for zone in analysis["supply_demand"]:

        color = (
            "rgba(255,0,0,0.12)"
            if zone["type"] == "SUPPLY"
            else "rgba(0,100,255,0.12)"
        )

        fig.add_shape(
            type="rect",
            x0=zone["time"],
            x1=data["Date"].iloc[-1],
            y0=zone["bottom"],
            y1=zone["top"],
            fillcolor=color,
            line=dict(width=1),
            layer="below"
        )

    fig.update_layout(
        title="TRADING INTELLIGENCE AI — SMC CHART",
        template="plotly_dark",
        height=700,
        xaxis_rangeslider_visible=False,
        hovermode="x unified"
    )

    return fig
