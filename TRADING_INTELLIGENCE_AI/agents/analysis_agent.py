
# CENTRAL ANALYSIS AGENT

def analysis_agent(market, technical, news, risk):

    print("\n==============================")
    print("AI MARKET ANALYSIS:", market)
    print("==============================")

    if "error" in technical:
        print("Technical data unavailable.")
        return

    trend = technical["trend"]
    fvg = technical["fvg"]
    liquidity = technical["liquidity"]

    print("\n1. TECHNICAL ANALYSIS")

    print("Trend:", trend)
    print("Price:", technical["price"])
    print("EMA20:", technical["ema20"])
    print("EMA50:", technical["ema50"])
    print("FVG:", fvg)
    print("Liquidity:", liquidity)

    # Technical conclusion

    technical_bias = trend

    print("\n2. NEWS ANALYSIS")

    if news:

        for article in news[:5]:

            print("\nHeadline:", article["headline"])
            print("Classification:",
                  article["classification"])

    else:
        print("No news available.")

    # Do not treat keyword classification
    # as confirmed market direction.

    print("\n3. FINAL RESEARCH")

    print("Technical Bias:", technical_bias)

    print("News Confirmation: NOT VERIFIED")

    print("Overall Conclusion:", technical_bias)

    print("Confidence: NOT CALCULATED")

    print("\n4. RESEARCH LIMITATIONS")

    print("- News sentiment requires contextual verification.")
    print("- Technical signals can produce false positives.")
    print("- No trade recommendation generated.")

    print("\nEducational research completed.")

    print("\n3. RISK ANALYSIS")

    if risk.get("status") == "OK":

        print("Risk Level:", risk["risk_level"])

        print("ATR:", risk["atr"])

        print("ATR %:", risk["atr_percent"])

        print("Volatility:", risk["volatility"])

        print("Historical Drawdown:", risk["max_drawdown"], "%")

        print(
            "Volatility Ratio:",
            risk["volatility_ratio"]
        )

    else:
        print("Risk data unavailable:", risk.get("status"))
