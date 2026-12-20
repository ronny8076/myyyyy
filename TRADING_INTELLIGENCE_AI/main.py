
# TRADING INTELLIGENCE AI
# Educational Multi-Agent Trading Research System

# Sample market data (not live prices)

market_data = {
    "EUR/USD": [1.1700, 1.1710, 1.1720, 1.1715, 1.1730],
    "GBP/JPY": [208.10, 208.20, 208.00, 208.30, 208.50],
    "XAU/USD": [4300, 4310, 4320, 4315, 4340]
}


# AGENT 1: TECHNICAL ANALYSIS

def technical_agent(prices):

    first_price = prices[0]
    last_price = prices[-1]

    change = ((last_price - first_price) / first_price) * 100

    if change > 0.15:
        trend = "UPWARD"
    elif change < -0.15:
        trend = "DOWNWARD"
    else:
        trend = "SIDEWAYS"

    return {
        "trend": trend,
        "change": round(change, 3)
    }


# AGENT 2: NEWS ANALYSIS

def news_agent():

    return {
        "status": "NO LIVE NEWS DATA",
        "impact": "UNKNOWN"
    }


# AGENT 3: RISK ANALYSIS

def risk_agent(prices):

    highest = max(prices)
    lowest = min(prices)

    volatility = ((highest - lowest) / prices[0]) * 100

    if volatility > 1:
        risk = "HIGH VOLATILITY"
    else:
        risk = "NORMAL VOLATILITY"

    return {
        "volatility": round(volatility, 3),
        "risk": risk
    }


# AGENT 4: AI ANALYSIS

def analysis_agent(technical, news, risk):

    print("\n--- AI ANALYSIS ---")

    print("Market Trend:", technical["trend"])
    print("Price Change:", technical["change"], "%")

    print("News Status:", news["status"])
    print("News Impact:", news["impact"])

    print("Risk:", risk["risk"])
    print("Volatility:", risk["volatility"], "%")


# MAIN ORCHESTRATOR

def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    for pair, prices in market_data.items():

        print("\nAnalyzing:", pair)

        technical = technical_agent(prices)
        news = news_agent()
        risk = risk_agent(prices)

        analysis_agent(technical, news, risk)

    print("\nResearch completed.")
    print("Educational analysis only.")



from agents.market_data_agent import get_market_data


def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    market_data = get_market_data()

    print("\n--- MARKET SUMMARY ---")

    for market, data in market_data.items():

        latest_price = data["Close"].iloc[-1]

        print(market, ":", latest_price)

    print("\nData collection completed.")





from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent


def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    market_data = get_market_data()

    print("\n===== TECHNICAL REPORT =====")

    for market, data in market_data.items():

        result = technical_agent(data)

        print("\nMARKET:", market)

        if "error" in result:
            print(result["error"])
            continue

        for key, value in result.items():

            print(key.upper(), ":", value)

    print("\nAnalysis completed.")



from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.news_agent import news_agent


def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    # Market data
    market_data = get_market_data()

    # Technical analysis
    print("\n===== TECHNICAL REPORT =====")

    technical_results = {}

    for market, data in market_data.items():

        result = technical_agent(data)

        technical_results[market] = result

        print("\nMARKET:", market)

        for key, value in result.items():
            print(key.upper(), ":", value)

    # News analysis
    print("\n===== NEWS INTELLIGENCE =====")

    news_results = news_agent()

    for market, articles in news_results.items():

        print("\nMARKET:", market)

        if not articles:
            print("No news available")
            continue

        for article in articles:

            print("\nHeadline:", article["headline"])

            print(
                "Classification:",
                article["classification"]
            )

            print("Date:", article["date"])

    print("\nResearch completed.")
    print("Educational use only.")



from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.news_agent import news_agent
from agents.analysis_agent import analysis_agent


def main():

    print("TRADING INTELLIGENCE AI")

    # 1. Market data
    market_data = get_market_data()

    # 2. News data
    news_results = news_agent()

    # 3. Analysis
    for market, data in market_data.items():

        technical = technical_agent(data)

        news = news_results.get(market, [])

        # Risk agent will be connected in Phase 6
        risk = {}

        analysis_agent(
            market,
            technical,
            news,
            risk
        )

    print("\nALL RESEARCH COMPLETED")



from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.news_agent import news_agent
from agents.analysis_agent import analysis_agent
from agents.risk_agent import risk_agent


def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    # 1. Collect market data

    market_data = get_market_data()

    # 2. Collect news

    news_results = news_agent()

    # 3. Analyze all markets

    for market, data in market_data.items():

        print("\nProcessing:", market)

        technical = technical_agent(data)

        news = news_results.get(market, [])

        risk = risk_agent(data)

        # 4. Central AI analysis

        analysis_agent(
            market,
            technical,
            news,
            risk
        )

    print("\n==============================")
    print("ALL RESEARCH COMPLETED")
    print("==============================")



from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.news_agent import news_agent
from agents.analysis_agent import analysis_agent
from agents.risk_agent import risk_agent
from agents.paper_trading_agent import PaperTradingAgent


def main():

    print("==============================")
    print(" TRADING INTELLIGENCE AI")
    print("==============================")

    simulator = PaperTradingAgent(starting_balance=10000)

    market_data = get_market_data()
    news_results = news_agent()

    for market, data in market_data.items():

        print("\nProcessing:", market)

        technical = technical_agent(data)
        news = news_results.get(market, [])
        risk = risk_agent(data)

        analysis_agent(market, technical, news, risk)

        # Educational paper-trading research only
        if "error" not in technical and risk.get("status") == "OK":

            if technical["trend"] == "BULLISH":
                print("\nResearch observation: BULLISH")

            elif technical["trend"] == "BEARISH":
                print("\nResearch observation: BEARISH")

            else:
                print("\nResearch observation: NEUTRAL")

            print("No automatic trade opened.")

    simulator.show_account()

    print("\nALL RESEARCH COMPLETED")


if __name__ == "__main__":
    main()




