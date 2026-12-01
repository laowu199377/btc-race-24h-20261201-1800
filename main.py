"""Core-and-dip BTC bot for btc-race-24h-20261201-1800.

Strategy: most of the money rides the trend, a small sleeve trades the
pullbacks inside it. Two parts, both long-only, both decided from 1-minute
cbBTC closes:

- Core: on the first bar whose close sits above the 120-bar EMA (the slow
  trend), buy 70% of the cash and hold it to the end of the window. The
  core is never sold early: on a 24-hour window the trend, when it is up,
  pays more than any exit rule saves, and every exit rule tested on the
  dev window either whipsawed or never fired.
- Sleeve: up to three $100 lots. A lot is bought when the close dips at
  least 12 bps below the 30-bar EMA while still above the 120-bar EMA
  (a pullback inside an uptrend, not a falling knife). A lot is sold when
  it has gained 100 bps from its fill price or lost 60 bps, whichever
  comes first. Lots are tracked by their real fills, and a lot is only
  sold for the exact quantity that actually filled.

Why this shape: on the published dev window (BTC +2.87% over 24h) the
house baselines show the facts plainly. Buy-and-hold made +$25.26 and
the momentum baseline +$29.67, while every active rule lost money:
EMA-cross 8/21 lost $107.37 on 72 whipsawed trades, RSI-Bollinger
-$14.90, ADX-momentum -$40.00. A full-size round trip costs about
26 bps in fees, slippage and impact, so a trade has to catch a move
bigger than that; at 1-minute scale most signals do not. The sleeve
therefore only trades dips that are already inside an uptrend, with a
wide profit target, and the core does the heavy lifting. Sliced and
block-bootstrapped tests of this window show the sleeve has no edge of
its own in a trendless market -- it profits when dips recover inside a
rally -- so the design keeps it small (30% of capital at most) and lets
the core carry the result. This is a trend-riding entry with a capped
dip-trading kicker, not a claim of a proven intraday edge.

Determinism: no clock, no environment, no randomness. Every decision is
a pure function of the closes seen so far, and the EMAs are seeded from
the first close. Two runs on the same bars produce identical orders.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# Prices arrive as ints at price_scale 5 (1 unit = 0.00001 USD).
PRICE_SCALE = 100000
# Quote amounts arrive as ints at quote_scale 6 (1 unit = 0.000001 USDC).
LOT_USDC = 100_000_000  # $100 per sleeve lot, in micro-USDC
MIN_NOTIONAL = 1_000_000  # $1, the harness minimum for a buy

CORE_PCT_NUM = 70  # percent of cash the core buys
CORE_PCT_DEN = 100
MAX_LOTS = 3
DIP_BPS = 12  # buy a sleeve lot this far below the fast EMA, in bps
TARGET_BPS = 100  # sell a lot this far above its fill price, in bps
STOP_BPS = 60  # sell a lot this far below its fill price, in bps
EMA_FAST = 30
EMA_SLOW = 120
MAX_SLIPPAGE_BPS = 100  # 1%: far above any 1-minute move the fill can make
BPS = 10_000


class Ema:
    """A plain exponential moving average, seeded from the first value."""

    def __init__(self, length):
        self.alpha = 2.0 / (length + 1)
        self.value = None

    def update(self, price):
        if self.value is None:
            self.value = price
        else:
            self.value = price * self.alpha + self.value * (1.0 - self.alpha)
        return self.value


class Bot:
    """Holds the strategy state across batches."""

    def __init__(self):
        self.ema_fast = Ema(EMA_FAST)
        self.ema_slow = Ema(EMA_SLOW)
        self.core_bought = False
        # client_id -> "core" or "dip": buys waiting for their fill report.
        self.pending = {}
        # Open sleeve lots: {"qty": int, "buy_px": float USD}.
        self.lots = []
        self.next_dip = 1

    def _note_fills(self, batch):
        """Fold this batch's fills into the lots they belong to."""
        for fill in batch.get("fills", []):
            cid = fill.get("client_id")
            kind = self.pending.pop(cid, None)
            if kind is None or fill.get("status") != "filled":
                continue
            if kind == "dip":
                qty = int(fill["qty"])
                price = int(fill["price"]) / PRICE_SCALE
                if qty > 0:
                    self.lots.append({"qty": qty, "buy_px": price})

    def on_batch(self, state, batch):
        self._note_fills(batch)
        close_raw = state.close(SYMBOL)
        if close_raw is None:
            return []
        close = close_raw / PRICE_SCALE
        fast = self.ema_fast.update(close)
        slow = self.ema_slow.update(close)

        if state.warming_up:
            return []

        orders = []
        planned_spend = 0

        # Core: buy 70% of the cash the first time the close is above the
        # slow trend. Never sold early; the window-end flatten closes it.
        if not self.core_bought and close > slow:
            amount = state.cash * CORE_PCT_NUM // CORE_PCT_DEN
            if amount >= MIN_NOTIONAL:
                cid = "core"
                self.pending[cid] = "core"
                orders.append(
                    {
                        "side": "buy",
                        "client_id": cid,
                        "symbol": SYMBOL,
                        "notional_quote_units": amount,
                        "max_slippage_bps": MAX_SLIPPAGE_BPS,
                    }
                )
                planned_spend += amount
                self.core_bought = True

        # Sleeve exits: sell any lot at its target or its stop. A lot is
        # sold for exactly the quantity that filled.
        kept = []
        for lot in self.lots:
            gain_bps = (close / lot["buy_px"] - 1.0) * BPS
            if gain_bps >= TARGET_BPS or gain_bps <= -STOP_BPS:
                if lot["qty"] > 0:
                    orders.append(
                        {
                            "side": "sell",
                            "symbol": SYMBOL,
                            "qty": lot["qty"],
                            "max_slippage_bps": MAX_SLIPPAGE_BPS,
                        }
                    )
            else:
                kept.append(lot)
        self.lots = kept

        # Sleeve entries: a dip below the fast EMA while the close is still
        # above the slow EMA. Sized from the cash left after the core buy
        # planned in this same reply; a sell's proceeds never fund a buy
        # of the same reply, so only state.cash minus planned buys counts.
        # One entry per batch: a second lot would chase the same dip.
        dip_bps = (fast - close) / fast * BPS if fast > 0 else 0.0
        free_cash = state.cash - planned_spend
        open_dips = len([c for c in self.pending.values() if c == "dip"])
        if (
            len(self.lots) + open_dips < MAX_LOTS
            and dip_bps >= DIP_BPS
            and close > slow
            and free_cash >= LOT_USDC
        ):
            cid = "dip-%d" % self.next_dip
            self.next_dip += 1
            self.pending[cid] = "dip"
            orders.append(
                {
                    "side": "buy",
                    "client_id": cid,
                    "symbol": SYMBOL,
                    "notional_quote_units": LOT_USDC,
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                }
            )

        return orders


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
