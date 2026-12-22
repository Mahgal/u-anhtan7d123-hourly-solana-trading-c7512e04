"""Hourly Solana Trading Bot Challenge entry (paper only).

Seven hourly symbols (FARTCOIN, JITOSOL, POPCAT, RAY, SOL, WETH,
WIF), long only, 25% max weight per symbol, 10 bps fee plus
5 bps slippage, a decision on a close fills at the next open,
at least 8 trades, at most 25% drawdown, and a prize only for
net PnL above buy-and-hold on the 72 bars after entries close.

The benchmark is the strategy. Buy-and-hold owns the whole
universe through whatever the final three days do, so cash
already beats it in a flat or falling tape and every trade must
earn its round-trip cost against a standing-still bar. This bot
therefore sits in cash and spends only where the expected move
dwarfs the fees:

- Dip entry: a symbol down at least 3.5% over 6 bars, but not
  down more than 10% over 24 bars (never catch a collapse), is
  bought at 18% of equity, deepest dip first, at most four
  positions at once so a correlated sell-off cannot turn seven
  symbols into one 100% bet.
- Trend exception: a symbol up more than 6% over 24 bars is a
  tape cash cannot beat, so the bot joins at 15% instead of
  watching buy-and-hold walk away.
- Exits: take profit at +2.2%, stop at -4.5%, or leave after
  36 bars, whichever comes first. Bounces on hourly bars are
  fast and shallow; banking them beats marrying the position
  and slowly becoming the benchmark.
- Trade-count top-up: guardrails demand 8 trades and a quiet
  window may print no real dip. From scored bar 40 the bot
  accepts -1.5% dips at 10% with an 8-bar leash; from bar 56,
  still short, the deepest available dip at 5% with a 4-bar
  leash. Weaker signal, smaller stake, shorter leash, and only
  while the count is short.

Revision: the first draft bought every -2% dip at 24% across
all seven symbols. That is not diversification, it is the same
crypto beta bought seven times at the weight cap, and one bad
day would breach the drawdown guardrail. The second pass
deepened the trigger to -3.5%, cut the stake to 18%, capped
concurrent positions at four, and added the trend exception
for the one tape where cash is the losing position.

Deterministic throughout: integer basis-point arithmetic, no
clock, no randomness, no environment reads, history only from
bars the harness sent. The offline selftest replays a synthetic
seven-symbol tape twice and demands byte-identical order logs.
Paper trading only; no real funds, keys or network.
"""

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars  # noqa: E402

BPS = 10_000
DIP_BARS = 6
DIP_BPS = -350
WATERFALL_BPS = -1000
TREND_BPS = 600
TAKE_BPS = 220
STOP_BPS = -450
HOLD_BARS = 36
STAKE_BPS = 1800
TREND_STAKE_BPS = 1500
MAX_POSITIONS = 4  # revised down from seven-at-once
TOPUP_FROM = 40
TOPUP_DIP_BPS = -150
TOPUP_STAKE_BPS = 1000
TOPUP_TAKE_BPS = 120
TOPUP_HOLD = 8
FORCE_FROM = 56
FORCE_STAKE_BPS = 500
FORCE_HOLD = 4
MIN_TRADES = 8
SLIPPAGE_CAP = 10_000
SYMBOLS = ("FARTCOIN", "JITOSOL", "POPCAT", "RAY", "SOL", "WETH",
           "WIF")


class DipBot:
    """Cash-first dip buyer; all state lives on the instance.

    closes keeps every close the harness sent per symbol,
    held_meta remembers each position's entry bar and exit
    terms, pending_buy bridges the one-bar fill delay, and
    orders_sent drives the trade-count top-up. A fresh process
    starts clean, which is what makes the two harness runs
    byte-identical.
    """

    def __init__(self):
        self.closes = {}
        self.held_meta = {}
        self.orders_sent = 0
        self.pending_buy = {}

    def trailing_bps(self, symbol, seq, bars):
        """Return over the last `bars` closes, in basis points."""
        closes = self.closes.get(symbol) or []
        if seq - bars < 0 or seq >= len(closes):
            return None
        now, then = closes[seq], closes[seq - bars]
        if now is None or then is None or then == 0:
            return None
        return (now - then) * BPS // then

    def record(self, state, batch):
        """Store this batch's closes, padding gaps with None."""
        seq = batch["seq"]
        for symbol in state.symbols:
            hist = self.closes.setdefault(symbol, [])
            while len(hist) <= seq:
                hist.append(None)
        for bar in batch["bars"]:
            hist = self.closes.setdefault(bar["symbol"], [])
            while len(hist) <= seq:
                hist.append(None)
            hist[seq] = int(bar["c"])

    def settle_pending(self, state, seq):
        """Promote filled buys to held; forget refused ones."""
        for symbol in list(self.pending_buy):
            if symbol in state.positions:
                self.held_meta[symbol] = self.pending_buy.pop(symbol)
            elif seq - self.pending_buy[symbol][0] > 2:
                self.pending_buy.pop(symbol)

    def exit_orders(self, state, seq):
        """Sell anything at take-profit, stop or leash end."""
        orders = []
        held_after = set()
        for symbol in sorted(state.positions):
            holding = state.positions[symbol]
            value = state.value(symbol, holding.qty)
            entry_seq, take_bps, hold_bars = self.held_meta.get(
                symbol, (seq, TAKE_BPS, HOLD_BARS))
            pnl_bps = ((value - holding.cost) * BPS // holding.cost
                       if holding.cost else 0)
            if (pnl_bps >= take_bps or pnl_bps <= STOP_BPS
                    or seq - entry_seq >= hold_bars):
                orders.append({
                    "side": "sell",
                    "symbol": symbol,
                    "qty": holding.qty,
                    "max_slippage_bps": SLIPPAGE_CAP,
                })
                self.held_meta.pop(symbol, None)
                self.orders_sent += 1
            else:
                held_after.add(symbol)
        return orders, held_after

    def candidates(self, state, seq, held_after):
        """Rank buyable symbols by dip depth, deepest first."""
        ranked = []
        for symbol in sorted(state.symbols):
            if symbol in held_after or symbol in state.positions:
                continue
            if symbol in self.pending_buy:
                continue
            dip = self.trailing_bps(symbol, seq, DIP_BARS)
            if dip is None:
                continue
            trend = self.trailing_bps(symbol, seq, 24)
            if trend is not None and trend < WATERFALL_BPS:
                continue
            ranked.append((dip, trend if trend is not None else 0,
                           symbol))
        ranked.sort()
        return ranked

    def terms_for(self, dip, trend, scored_bar):
        """Stake/take/hold for a candidate, or None to pass."""
        if dip <= DIP_BPS:
            return STAKE_BPS, TAKE_BPS, HOLD_BARS
        if trend > TREND_BPS:
            return TREND_STAKE_BPS, TAKE_BPS, HOLD_BARS
        if (scored_bar >= TOPUP_FROM
                and self.orders_sent < MIN_TRADES
                and dip <= TOPUP_DIP_BPS):
            return TOPUP_STAKE_BPS, TOPUP_TAKE_BPS, TOPUP_HOLD
        if (scored_bar >= FORCE_FROM
                and self.orders_sent < MIN_TRADES):
            return FORCE_STAKE_BPS, TOPUP_TAKE_BPS, FORCE_HOLD
        return None

    def on_batch(self, state, batch):
        """One decision per hourly batch: exits first, then buys."""
        self.record(state, batch)
        if state.warming_up:
            return []
        seq = batch["seq"]
        scored_bar = seq - state.warmup_bars
        self.settle_pending(state, seq)
        orders, held_after = self.exit_orders(state, seq)
        cash = state.cash
        open_count = len(held_after) + len(self.pending_buy)
        min_notional = int(
            state.hello["fees"]["min_notional_quote_units"])
        for dip, trend, symbol in self.candidates(
                state, seq, held_after):
            if open_count >= MAX_POSITIONS:
                break
            terms = self.terms_for(dip, trend, scored_bar)
            if terms is None:
                continue
            stake_bps, take_bps, hold_bars = terms
            stake = min(state.equity * stake_bps // BPS, cash,
                        state.weight_room(symbol))
            if stake < min_notional or stake <= 0:
                continue
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": stake,
                "max_slippage_bps": SLIPPAGE_CAP,
            })
            self.pending_buy[symbol] = (seq + 1, take_bps, hold_bars)
            self.orders_sent += 1
            open_count += 1
            cash -= stake
        return orders[:state.hello["caps"]["max_orders_per_bar"]]


def synthetic_hello():
    """Kit-shaped hello for the offline selftest."""
    return {
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": "10000000000"},
        "symbols": [{"symbol": s, "qty_scale": 6, "price_scale": 7}
                    for s in SYMBOLS],
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "warmup_bars": 0,
        "seed": "1",
    }


def synthetic_run():
    """Replay a synthetic tape: SOL dips hard, then recovers."""
    hello = synthetic_hello()
    state = makefun_bars.BarsState(hello)
    bot = DipBot()
    log = []
    base = 1_000_000_000
    for seq in range(48):
        bars = []
        for i, symbol in enumerate(sorted(state.symbols)):
            if symbol == "SOL" and 6 <= seq <= 12:
                close = base * (100 - (seq - 5)) // 100
            elif symbol == "SOL" and seq > 12:
                close = base * min(100, 93 + (seq - 12)) // 100
            elif symbol == "WIF" and 20 <= seq <= 26:
                close = base * (100 - (seq - 19)) // 100
            elif symbol == "WIF" and seq > 26:
                close = base * min(100, 93 + (seq - 26)) // 100
            else:
                close = base + i * 1000
            bars.append({"symbol": symbol, "o": str(close),
                         "h": str(close), "l": str(close),
                         "c": str(close), "v": None,
                         "o_depth": ["9000000000000"],
                         "c_depth": ["9000000000000"]})
        batch = {"seq": seq, "t": seq * 3_600_000, "bars": bars,
                 "account": {
                     "cash_quote_units": str(state.cash),
                     "positions": [
                         {"symbol": s, "qty": str(h.qty),
                          "cost_quote_units": str(h.cost)}
                         for s, h in sorted(state.positions.items())],
                     "equity_quote_units": str(state.equity)}}
        state.apply_batch(batch)
        orders = bot.on_batch(state, batch)
        log.append({"seq": seq, "orders": orders})
        for order in orders:
            if order["side"] == "buy":
                qty = order["notional_quote_units"] * 10 ** 6 // 100
                state.positions[order["symbol"]] = \
                    makefun_bars.Holding(
                        qty, order["notional_quote_units"])
                state.cash -= order["notional_quote_units"]
            else:
                state.positions.pop(order["symbol"], None)
    return log


def selftest():
    """Two synthetic runs must agree byte for byte."""
    first = synthetic_run()
    second = synthetic_run()
    blob_a = json.dumps(first, sort_keys=True).encode("utf-8")
    blob_b = json.dumps(second, sort_keys=True).encode("utf-8")
    assert blob_a == blob_b, "synthetic runs disagree"
    buys = [o for row in first for o in row["orders"]
            if o["side"] == "buy"]
    sells = [o for row in first for o in row["orders"]
             if o["side"] == "sell"]
    assert buys, "the synthetic dip produced no buy"
    assert buys[0]["symbol"] == "SOL", "deepest dip bought first"
    report = {
        "batches": len(first),
        "buys": len(buys),
        "sells": len(sells),
        "digest": hashlib.sha256(blob_a).hexdigest()[:16],
        "long_digest": hashlib.sha256(blob_a).hexdigest(),
        "dip_bps": DIP_BPS,
        "take_profit_bps": TAKE_BPS,
        "stop_bps": STOP_BPS,
        "stake_bps": STAKE_BPS,
        "max_positions": MAX_POSITIONS,
        "min_trades": MIN_TRADES,
    }
    print("selftest ok:", json.dumps(report, sort_keys=True))
    return 0


def main(argv):
    """--selftest runs the audit; otherwise serve the harness."""
    if "--selftest" in argv:
        return selftest()
    bot = DipBot()
    makefun_bars.run(bot.on_batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
