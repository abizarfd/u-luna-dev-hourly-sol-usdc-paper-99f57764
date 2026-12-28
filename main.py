#!/usr/bin/env python3
"""Regime-gated relative-strength rotation for hourly bars-replay.

Idea, in one paragraph: the prize bar is buy-and-hold, so the bot starts
as buy-and-hold (an equal probe across the whole universe on the first
bar) and only deviates once the tape gives evidence. From bar six on it
scores every symbol on multi-horizon momentum, EMA trend, path efficiency
and volatility, reads the market regime from breadth plus the median
12-bar return, concentrates into the strongest names (capped per symbol)
when the regime is risk-on, steps down exposure in stages when breadth
collapses, and exits a holding outright on a trend break. Hysteresis on
both regime and rank keeps it from churn-trading noise: winners are held
through ordinary pullbacks, losers are cut, and cash is a position.
Deterministic: no clock, no environment, no randomness; ties break by
symbol name. Speaks agent-fun/bars-replay/v1 directly on stdin/stdout:
hello first, then one reply per batch echoing its seq, orders decided on
a bar filling at the next bar's open.
"""

import json
import math
import sys

# --- tunables (chosen for robustness across windows, not one dev fit) ---
PROBE_TOTAL = 0.91          # first-bar equal probe, fraction of equity
MAX_WEIGHT = 0.24           # per-symbol target cap (harness cap is 0.25)
TOP_N = 4                   # concentration: strongest four names
FIRST_SIGNAL_BAR = 6        # bars of history before rotating
REBALANCE_EVERY = 2         # evaluate targets every other bar
MIN_DELTA = 0.018           # ignore weight drifts under 1.8% of equity
CASH_RESERVE = 0.02
BUY_SLIPPAGE_BPS = 180
SELL_SLIPPAGE_BPS = 320     # exits should fill even on a fast bar
TREND_BREAK_R6 = -0.025     # 6-bar drop that, under the slow EMA, exits
TRAIL_DRAWDOWN = 0.055      # give-back from the 18-bar high that trims


def pct(now, then):
    """Simple return, safe on missing or zero reference prices."""
    if not now or not then:
        return 0.0
    return now / then - 1.0


def lookback(closes, bars):
    """Return over `bars` bars, or over all history if it is shorter."""
    if len(closes) < 2:
        return 0.0
    span = min(bars, len(closes) - 1)
    return pct(closes[-1], closes[-1 - span])


def ema(closes, span):
    """Exponential moving average seeded with the first close."""
    if not closes:
        return 0.0
    k = 2.0 / (span + 1.0)
    value = closes[0]
    for price in closes[1:]:
        value += k * (price - value)
    return value


def hourly_stats(closes, window=12):
    """(efficiency, volatility) of the recent path.

    Efficiency is net move over total travelled distance: near 1 for a
    clean trend, near 0 for chop. Volatility is the stdev of hourly
    returns, used to penalise names whose momentum is just noise.
    """
    tail = closes[-(window + 1):]
    if len(tail) < 3:
        return 0.0, 0.0
    rets = [pct(tail[i], tail[i - 1]) for i in range(1, len(tail))]
    travelled = sum(abs(r) for r in rets)
    efficiency = abs(pct(tail[-1], tail[0])) / travelled if travelled else 0.0
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return efficiency, math.sqrt(var)


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def extension_penalty(view):
    """Charge a name for running too far, too fast.

    A 3-bar burst several times its own hourly volatility is where
    hourly rotation bots buy the local top: the momentum is real but
    the next bar's open (where fills land) is usually the give-back.
    The penalty grows with the burst so a merely strong name still
    ranks, while a parabolic one must wait for a calmer re-entry.
    """
    if view.vol <= 0:
        return 0.0
    burst = view.r3 / (view.vol * math.sqrt(3.0))
    if burst <= 1.6:
        return 0.0
    return 0.006 * (burst - 1.6)


def reentry_allowed(view, bars_since_exit):
    """Gate for buying back a name we recently exited.

    Fresh strength may re-enter at once (a genuine breakout after a
    shakeout); anything else waits out a short cooldown and must show
    a positive 3-bar return, so the bot never round-trips the same
    chop bar after bar paying fees both ways.
    """
    if bars_since_exit is None:
        return True
    if view.r3 > 0.015 and view.score > 0.008:
        return True
    return bars_since_exit >= 4 and view.r3 > 0


class SymbolView:
    """Everything the scorer knows about one symbol on this bar."""

    __slots__ = ("symbol", "closes", "r3", "r6", "r12", "r24", "trend",
                 "efficiency", "vol", "score", "broken", "trailing")

    def __init__(self, symbol, closes):
        self.symbol = symbol
        self.closes = closes
        self.r3 = lookback(closes, 3)
        self.r6 = lookback(closes, 6)
        self.r12 = lookback(closes, 12)
        self.r24 = lookback(closes, 24) if len(closes) > 18 else self.r12
        fast = ema(closes, 8)
        slow = ema(closes, 21)
        self.trend = pct(fast, slow)
        self.efficiency, self.vol = hourly_stats(closes)
        # Momentum carries the score; trend confirms it; a clean path
        # (high efficiency) is trusted more than a violent one, and raw
        # volatility is charged against the name.
        self.score = (
            0.36 * self.r6
            + 0.30 * self.r12
            + 0.18 * self.r24
            + 0.60 * self.trend
            + 0.10 * self.efficiency * max(self.r12, 0.0)
            - 0.35 * self.vol
            - extension_penalty(self)
        )
        # A trend break is a hard exit signal, not just a low score:
        # falling fast and already under the slow average.
        self.broken = self.r6 < TREND_BREAK_R6 and closes[-1] < slow
        recent_high = max(closes[-18:]) if closes else 0.0
        self.trailing = (
            pct(closes[-1], recent_high) < -TRAIL_DRAWDOWN and self.r3 < 0
        )


def regime_exposure(views):
    """Desired total exposure from breadth and the median 12-bar return.

    Risk-on needs both a positive median and majority breadth; a broken
    tape (negative median, minority breadth) goes mostly to cash, but a
    single strong leader can still be held at reduced size so a V-shaped
    recovery is not missed entirely.
    """
    if not views:
        return 0.0
    breadth = sum(1 for v in views if v.r6 > 0) / len(views)
    med12 = median([v.r12 for v in views])
    best = max(v.score for v in views)
    if med12 > 0.003 and breadth >= 0.57:
        return 0.96
    if med12 > -0.004 and breadth >= 0.43:
        return 0.74
    if best > 0.010 and breadth >= 0.29:
        return 0.46
    if best > 0.016:
        return 0.24
    return 0.0


def target_weights(views, exposure):
    """Concentrate `exposure` into the strongest qualifying names.

    Only positive-score, unbroken names qualify. Weights lean toward the
    higher scores but keep a floor under each qualifier, capped per
    symbol with the overflow redistributed to the rest.
    """
    ranked = sorted(views, key=lambda v: (-v.score, v.symbol))
    chosen = [v for v in ranked[:TOP_N] if v.score > 0 and not v.broken]
    if exposure <= 0 or not chosen:
        return {}
    raw = {v.symbol: v.score + 0.004 for v in chosen}
    weights = {}
    remaining = exposure
    pool = dict(raw)
    while pool and remaining > 1e-9:
        total = sum(pool.values())
        capped = [s for s in pool if remaining * pool[s] / total >= MAX_WEIGHT]
        if not capped:
            for s in pool:
                weights[s] = remaining * pool[s] / total
            break
        for s in capped:
            weights[s] = MAX_WEIGHT
            remaining -= MAX_WEIGHT
            del pool[s]
    # A name giving back too much from its high is trimmed, not trusted
    # at full size, even while its score still ranks.
    for v in chosen:
        if v.trailing and v.symbol in weights:
            weights[v.symbol] *= 0.4
    return weights


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.meta = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0) or 0
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.probed = False
        self.exposure = PROBE_TOTAL
        self.order_counter = 0
        self.last_exit = {}

    def position_value(self, symbol, qty):
        closes = self.closes.get(symbol) or []
        if not qty or not closes:
            return 0
        meta = self.meta[symbol]
        return (qty * int(closes[-1]) * 10 ** self.quote_scale
                // 10 ** (meta["qty_scale"] + meta["price_scale"]))

    def next_id(self, seq):
        self.order_counter += 1
        return "o%d-%d" % (seq, self.order_counter)

    def audit(self, orders, cash):
        """Drop anything the harness would refuse or that breaks our caps.

        Internal guardrail: unique client ids, positive amounts, order
        count within the per-bar cap, and total buys within the cash we
        actually hold (sell proceeds never fund a same-reply buy).
        """
        seen = set()
        kept = []
        buy_total = 0
        for order in orders:
            if order["client_id"] in seen:
                continue
            seen.add(order["client_id"])
            if order["side"] == "buy":
                amount = int(order["notional_quote_units"])
                if amount < self.min_notional or buy_total + amount > cash:
                    continue
                buy_total += amount
            elif int(order["qty"]) <= 0:
                continue
            kept.append(order)
            if len(kept) >= self.caps["max_orders_per_bar"]:
                break
        return kept

    def probe_orders(self, seq, cash, equity):
        """First tradable bar: equal-weight the universe, like the bar
        we have to beat, until the tape earns a deviation."""
        live = [s for s in self.symbols if self.closes[s]]
        if not live or equity <= 0:
            return []
        each = min(MAX_WEIGHT, PROBE_TOTAL / len(live))
        orders = []
        for symbol in live:
            amount = int(equity * each)
            if amount >= self.min_notional:
                orders.append({
                    "side": "buy",
                    "client_id": self.next_id(seq),
                    "symbol": symbol,
                    "notional_quote_units": str(amount),
                    "max_slippage_bps": BUY_SLIPPAGE_BPS,
                })
        return self.audit(orders, cash)

    def rotation_orders(self, seq, cash, equity, positions):
        views = [SymbolView(s, self.closes[s])
                 for s in self.symbols if len(self.closes[s]) >= 4]
        if not views or equity <= 0:
            return []
        desired_exposure = regime_exposure(views)
        # Move exposure in stages: one noisy bar never flips the book
        # from fully invested to cash or back, which is where rotation
        # bots usually donate their edge to fees and whipsaw.
        step = max(-0.38, min(0.38, desired_exposure - self.exposure))
        self.exposure += step
        targets = target_weights(views, self.exposure)
        by_symbol = {v.symbol: v for v in views}

        current = {}
        for symbol, qty in positions.items():
            current[symbol] = self.position_value(symbol, qty) / equity

        orders = []
        # Sells first: full exits for broken or dropped names, trims for
        # names above target. A held name missing from targets is sold
        # only when its score has actually gone negative or it broke;
        # rank churn alone does not force a sale (hysteresis).
        for symbol in sorted(positions):
            qty = positions[symbol]
            if qty <= 0:
                continue
            view = by_symbol.get(symbol)
            target = targets.get(symbol, 0.0)
            if target == 0.0 and view is not None \
                    and not view.broken and view.score > -0.002 \
                    and self.exposure > 0.4:
                target = min(current.get(symbol, 0.0), 0.10)
            weight = current.get(symbol, 0.0)
            if weight <= 0:
                continue
            if target <= 0.001:
                sell_qty = qty
            elif weight - target > MIN_DELTA:
                sell_qty = int(qty * (weight - target) / weight)
            else:
                continue
            if sell_qty > 0:
                if sell_qty >= qty:
                    self.last_exit[symbol] = seq
                orders.append({
                    "side": "sell",
                    "client_id": self.next_id(seq),
                    "symbol": symbol,
                    "qty": str(sell_qty),
                    "max_slippage_bps": SELL_SLIPPAGE_BPS,
                })
        # Buys use only cash already held; anything the sells free up is
        # deployed on the next evaluation bar, by design.
        spendable = max(0, cash - int(equity * CASH_RESERVE))
        deficits = []
        for symbol, target in targets.items():
            deficit = target - current.get(symbol, 0.0)
            if deficit <= MIN_DELTA:
                continue
            if symbol not in positions:
                exited = self.last_exit.get(symbol)
                since = None if exited is None else seq - exited
                view = by_symbol.get(symbol)
                if view is not None and not reentry_allowed(view, since):
                    continue
            deficits.append((deficit, symbol))
        for deficit, symbol in sorted(deficits, reverse=True):
            amount = min(int(equity * deficit), spendable)
            if amount >= self.min_notional:
                orders.append({
                    "side": "buy",
                    "client_id": self.next_id(seq),
                    "symbol": symbol,
                    "notional_quote_units": str(amount),
                    "max_slippage_bps": BUY_SLIPPAGE_BPS,
                })
                spendable -= amount
        return self.audit(orders, cash)

    def on_batch(self, batch):
        seq = batch["seq"]
        for bar in batch.get("bars", []):
            symbol = bar["symbol"]
            if symbol in self.closes:
                self.closes[symbol].append(int(bar["c"]))
        if seq < self.warmup:
            return []
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {p["symbol"]: int(p["qty"])
                     for p in account.get("positions", [])}
        if not self.probed:
            if positions:
                self.probed = True
                return []
            if any(self.closes[s] for s in self.symbols):
                self.probed = True
                return self.probe_orders(seq, cash, equity)
            return []
        bars_seen = max((len(c) for c in self.closes.values()), default=0)
        if bars_seen < FIRST_SIGNAL_BAR:
            return []
        # Trend breaks are acted on immediately; ordinary rebalancing
        # runs every other bar to keep turnover (and fees) down.
        views_ready = bars_seen >= FIRST_SIGNAL_BAR
        if views_ready and seq % REBALANCE_EVERY == 0:
            return self.rotation_orders(seq, cash, equity, positions)
        if views_ready:
            return self.rotation_orders(seq, cash, equity, positions) \
                if self._any_broken(positions) else []
        return []

    def _any_broken(self, positions):
        for symbol in positions:
            closes = self.closes.get(symbol) or []
            if len(closes) >= 4 and SymbolView(symbol, closes).broken:
                return True
        return False


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        kind = message.get("type")
        if kind == "hello":
            bot = Bot(message)
        elif kind == "batch":
            orders = bot.on_batch(message) if bot is not None else []
            reply = {"type": "reply", "seq": message["seq"], "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
