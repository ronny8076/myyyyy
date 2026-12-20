
# PAPER TRADING AGENT
# Educational simulation only

class PaperTradingAgent:

    def __init__(self, starting_balance=10000):
        self.balance = starting_balance
        self.trades = []

    def open_trade(self, market, direction, entry_price, quantity):
        if direction not in ["BUY", "SELL"]:
            print("Invalid direction")
            return

        if entry_price <= 0 or quantity <= 0:
            print("Invalid price or quantity")
            return

        trade = {
            "market": market,
            "direction": direction,
            "entry": entry_price,
            "quantity": quantity
        }

        self.trades.append(trade)
        print("\nVirtual trade opened!")
        print(trade)

    def close_trade(self, trade_index, exit_price):
        if trade_index < 0 or trade_index >= len(self.trades):
            print("Trade not found")
            return

        if exit_price <= 0:
            print("Invalid exit price")
            return

        trade = self.trades.pop(trade_index)

        if trade["direction"] == "BUY":
            profit_loss = (
                exit_price - trade["entry"]
            ) * trade["quantity"]
        else:
            profit_loss = (
                trade["entry"] - exit_price
            ) * trade["quantity"]

        self.balance += profit_loss

        print("\nVirtual trade closed!")
        print("Market:", trade["market"])
        print("Profit/Loss:", round(profit_loss, 2))
        print("Virtual Balance:", round(self.balance, 2))

    def show_account(self):
        print("\n========== PAPER ACCOUNT ==========")
        print("Virtual Balance:", round(self.balance, 2))
        print("Open Trades:", len(self.trades))
        print("===================================")


if __name__ == "__main__":

    simulator = PaperTradingAgent()

    simulator.open_trade(
        "EUR/USD",
        "BUY",
        1.0700,
        1000
    )

    simulator.show_account()

    simulator.close_trade(
        0,
        1.0720
    )

    simulator.show_account()

class PaperTradingAgent:

    def __init__(self, starting_balance=10000):
        self.balance = starting_balance
        self.trades = []

    def open_trade(self, market, direction, entry_price, quantity=1000):

        if direction not in ["BUY", "SELL"]:
            print("Invalid direction")
            return

        trade = {
            "market": market,
            "direction": direction,
            "entry": entry_price,
            "quantity": quantity
        }

        self.trades.append(trade)

        print("\nPAPER TRADE OPENED")
        print("Market:", market)
        print("Direction:", direction)
        print("Entry:", entry_price)

    def show_account(self):

        print("\n========== PAPER ACCOUNT ==========")
        print("Virtual Balance:", round(self.balance, 2))
        print("Open Trades:", len(self.trades))
        print("===================================")
