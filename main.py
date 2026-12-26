#!/usr/bin/env python3
"""Breadth-gated, volatility-scaled momentum rotation for agent-fun/bars-replay/v1.

Idea (72 hourly bars, long-only, ~30 bps round-trip cost, beat equal-weight
buy-and-hold): start fully invested like buy-and-hold so no drift is missed,
then every few bars concentrate into the few symbols whose multi-horizon
momentum is strongest *per unit of their own volatility*, scale total
exposure by market breadth (how many symbols trend up together), and let
volatility-sized trailing stops cut positions whose run has rolled over.
Hysteresis bands and a minimum holding period keep churn -- and therefore
fees -- well below the edge being chased.  Pure stdlib, deterministic:
no clock, no environment, no randomness; ties break on symbol name.
"""

import json
import math
import sys

PROTOCOL = "agent-fun/bars-replay/v1"

# --- strategy constants -----------------------------------------------------
TOP_K = 3                # concentrate: hold at most this many after warmup
REBALANCE_EVERY = 6      # bars between rotation decisions
MIN_HOLD_BARS = 12        # fee-aware churn limit (stops override it)
BAND = 0.10              # ignore target-vs-current gaps under 10% of equity
HORIZONS = ((6, 0.25), (12, 0.30), (24, 0.30), (48, 0.15))
BUY_SLIP_BPS = 250       # fill at next open unless it gapped >2.5% away
SELL_SLIP_BPS = 400      # exits matter more; still refuse a liquidity cliff
HARD_STOP = 0.92         # sell if worth <= 92% of cost
COOLDOWN_BARS = 6        # no re-entry right after a stop-out
DEFENSIVE = ("SOL", "JITOSOL", "WETH")  # preferred when breadth collapses


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.symbols = [s["symbol"] for s in hello.get("symbols", [])]
        self.meta = {s["symbol"]: s for s in hello.get("symbols", [])}
        self.quote_scale = int(hello.get("capital", {}).get("quote_scale", 6))
        caps = hello.get("caps", {})
        self.max_open = int(caps.get("max_open_positions", 10))
        self.max_orders = int(caps.get("max_orders_per_bar", 16))
        self.max_weight = int(caps.get("max_weight_bps", 2500)) / 10000.0
        fees = hello.get("fees", {})
        self.min_notional = int(fees.get("min_notional_quote_units", 0))
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        self.closes = {s: [] for s in self.symbols}   # float closes, own bars
        self.latest = {}                              # symbol -> raw close int
        self.cash = int(hello.get("capital", {}).get("quote_units", 0))
        self.equity = self.cash
        self.positions = {}                           # symbol -> (qty, cost)
        self.peak = {}
        self.armed = set()                                # symbol -> peak close
        self.first_held = {}                          # symbol -> seq first seen
        self.last_trade = {}                          # symbol -> seq of last order
        self.cooldown_until = {}
        self.filled = 0
        self.sent = 0
        self.deployed = False
        self.pending_target = None                    # buys queued after sells
        self.next_id = 1

    # -- accounting helpers --------------------------------------------------
    def value(self, symbol, qty):
        price = self.latest.get(symbol)
        meta = self.meta.get(symbol)
        if price is None or meta is None or qty <= 0:
            return 0
        return qty * price * 10 ** self.quote_scale // 10 ** (
            int(meta.get("qty_scale", 6)) + int(meta.get("price_scale", 6)))

    def weight(self, symbol):
        if self.equity <= 0 or symbol not in self.positions:
            return 0.0
        return self.value(symbol, self.positions[symbol][0]) / self.equity

    def order(self, side, symbol, amount):
        self.sent += 1
        self.last_trade[symbol] = self.seq
        cid = "o%d" % self.next_id
        self.next_id += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": cid, "symbol": symbol,
                key: str(int(amount)),
                "max_slippage_bps": BUY_SLIP_BPS if side == "buy" else SELL_SLIP_BPS}

    # -- indicators ----------------------------------------------------------
    def ema(self, symbol, span):
        closes = self.closes.get(symbol, [])
        if not closes:
            return None
        k = 2.0 / (span + 1.0)
        v = closes[0]
        for c in closes[1:]:
            v += k * (c - v)
        return v

    def ret(self, symbol, bars):
        closes = self.closes.get(symbol, [])
        if len(closes) <= bars or closes[-1 - bars] <= 0:
            return None
        return closes[-1] / closes[-1 - bars] - 1.0

    def vol(self, symbol):
        """Hourly realised vol (stdev of log returns, last 24 bars)."""
        closes = self.closes.get(symbol, [])[-25:]
        if len(closes) < 4:
            return 0.01
        rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
        if len(rets) < 3:
            return 0.01
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return max(math.sqrt(var), 0.0015)

    def score(self, symbol):
        """Momentum per unit vol, plus trend, minus over-extension."""
        closes = self.closes.get(symbol, [])
        if len(closes) < 7:
            return None
        mom = 0.0
        wsum = 0.0
        for bars, w in HORIZONS:
            r = self.ret(symbol, bars)
            if r is not None:
                mom += w * r
                wsum += w
        if wsum == 0:
            return None
        mom /= wsum
        v = self.vol(symbol)
        s = mom / (v * math.sqrt(6.0))
        e12 = self.ema(symbol, 12)
        if e12:
            s += 0.35 * (closes[-1] / e12 - 1.0) / (v * math.sqrt(12.0))
        e6 = self.ema(symbol, 6)
        if e6 and closes[-1] > e6 * (1.0 + 3.0 * v):
            s -= 0.5  # stretched far above its fast mean: chase less
        return s

    # -- target portfolio ----------------------------------------------------
    def target(self):
        scored = []
        for sym in self.symbols:
            if sym in self.latest and self.seq >= self.cooldown_until.get(sym, -1):
                sc = self.score(sym)
                if sc is not None:
                    if sym in self.positions:
                        sc += 0.35  # incumbent hysteresis: challengers must win clearly
                    scored.append((sc, sym))
        if not scored:
            return {}
        # Breadth: share of symbols with positive 6h momentum above EMA12.
        up = 0
        counted = 0
        med12 = []
        for sym in self.symbols:
            r6, r12, e12 = self.ret(sym, 6), self.ret(sym, 12), self.ema(sym, 12)
            if r6 is not None and e12:
                counted += 1
                if r6 > 0 and self.closes[sym][-1] > e12:
                    up += 1
            if r12 is not None:
                med12.append(r12)
        breadth = up / counted if counted else 0.5
        med12.sort()
        median12 = med12[len(med12) // 2] if med12 else 0.0
        if breadth >= 0.7:
            exposure = 0.98
        elif breadth >= 0.5:
            exposure = 0.90
        elif breadth >= 0.3:
            exposure = 0.65
        else:
            exposure = 0.20
        if median12 < -0.03:
            exposure = min(exposure, 0.35)
        scored.sort(key=lambda x: (-x[0], x[1]))
        k = max(1, min(TOP_K, self.max_open, len(scored)))
        if breadth < 0.3:
            k = min(k, 2)
            scored.sort(key=lambda x: (-(x[0] + (0.25 if x[1] in DEFENSIVE else 0.0)), x[1]))
        picks = [(sc, sym) for sc, sym in scored[:k] if sc > -0.15]
        if not picks:
            picks = scored[:1]
            exposure = min(exposure, 0.25)
        # Inverse-vol tilt inside the picks, capped per name, redistributed.
        raw = {}
        for sc, sym in picks:
            raw[sym] = max(sc + 0.6, 0.15) / max(self.vol(sym), 0.004)
        cap = self.max_weight * 0.97
        weights = {sym: 0.0 for sym in raw}
        remaining = exposure
        pool = dict(raw)
        while pool and remaining > 1e-9:
            total = sum(pool.values())
            capped = []
            for sym, r in pool.items():
                share = remaining * r / total
                if weights[sym] + share >= cap:
                    remaining -= cap - weights[sym]
                    weights[sym] = cap
                    capped.append(sym)
            if not capped:
                for sym, r in pool.items():
                    weights[sym] += remaining * r / total
                break
            for sym in capped:
                del pool[sym]
        return {s: w for s, w in weights.items() if w > 0.01}

    # -- order generation ----------------------------------------------------
    def buys_toward(self, target, orders):
        cash = self.cash
        room = self.max_open - len(self.positions)
        for sym in sorted(target, key=lambda s: (-target[s], s)):
            if len(orders) >= self.max_orders or cash <= 0:
                break
            gap = target[sym] - self.weight(sym)
            if gap < BAND:
                continue
            if sym not in self.positions and room <= 0:
                continue
            if self.seq < self.cooldown_until.get(sym, -1):
                continue
            amount = int(min(gap * self.equity, cash,
                             self.max_weight * 0.98 * self.equity
                             - self.value(sym, self.positions.get(sym, (0, 0))[0])))
            if amount < max(self.min_notional * 3 // 2, 1):
                continue
            orders.append(self.order("buy", sym, amount))
            cash -= amount
            if sym not in self.positions:
                room -= 1
        return orders

    def sells_toward(self, target, orders, force=False):
        for sym in sorted(list(self.positions)):
            if len(orders) >= self.max_orders:
                break
            qty, cost = self.positions[sym]
            cur = self.weight(sym)
            want = target.get(sym, 0.0)
            held_for = self.seq - self.first_held.get(sym, self.seq)
            if want <= 0.01:
                if not force and held_for < MIN_HOLD_BARS and (self.score(sym) or 0) > -1.0:
                    continue
                orders.append(self.order("sell", sym, qty))
            elif cur - want > BAND + 0.01 and held_for >= MIN_HOLD_BARS:
                frac = (cur - want) / cur if cur > 0 else 0
                sell_qty = int(qty * frac)
                if sell_qty > 0 and self.value(sym, sell_qty) >= self.min_notional:
                    orders.append(self.order("sell", sym, sell_qty))
        return orders

    def stop_orders(self, orders):
        stopped = set()
        for sym in sorted(list(self.positions)):
            if len(orders) >= self.max_orders:
                break
            qty, cost = self.positions[sym]
            val = self.value(sym, qty)
            closes = self.closes.get(sym, [])
            reason = False
            if cost > 0 and val <= HARD_STOP * cost:
                reason = True
            if cost > 0 and val >= 1.03 * cost:
                self.armed.add(sym)
            peak = self.peak.get(sym)
            if sym in self.armed and peak and closes:
                trail = max(0.045, 6.0 * self.vol(sym))
                if closes[-1] <= peak * (1.0 - trail) and peak > closes[0]:
                    reason = True
            if reason:
                orders.append(self.order("sell", sym, qty))
                stopped.add(sym)
                self.cooldown_until[sym] = self.seq + COOLDOWN_BARS
        return stopped

    def initial_deploy(self):
        priced = [s for s in self.symbols if s in self.latest]
        if not priced:
            return []
        # With enough warmup history, go straight to the scored target.
        if priced and min(len(self.closes[s]) for s in priced) >= 13:
            self.deployed = True
            return self.buys_toward(self.target(), [])
        n = min(len(priced), self.max_open, self.max_orders)
        slice_amt = int(min(0.96 * self.cash / n, self.max_weight * 0.98 * self.equity))
        if slice_amt < max(self.min_notional, 1):
            return []
        self.deployed = True
        return [self.order("buy", sym, slice_amt) for sym in priced[:n]]

    def on_batch(self, batch):
        self.seq = int(batch.get("seq", 0))
        for bar in batch.get("bars", []) or []:
            sym = bar.get("symbol")
            if sym not in self.meta:
                continue
            try:
                close = int(bar.get("c", 0))
            except (TypeError, ValueError):
                continue
            if close > 0:
                self.latest[sym] = close
                self.closes.setdefault(sym, []).append(float(close))
                if sym in self.positions:
                    self.peak[sym] = max(self.peak.get(sym, float(close)), float(close))
        for fill in batch.get("fills", []) or []:
            if fill.get("status") == "filled":
                self.filled += 1
        account = batch.get("account", {}) or {}
        try:
            self.cash = int(account.get("cash_quote_units", self.cash))
            self.equity = int(account.get("equity_quote_units", self.equity))
        except (TypeError, ValueError):
            pass
        self.positions = {}
        for pos in account.get("positions", []) or []:
            try:
                qty = int(pos.get("qty", 0))
                cost = int(pos.get("cost_quote_units", 0))
            except (TypeError, ValueError):
                continue
            if qty > 0 and pos.get("symbol") in self.meta:
                self.positions[pos["symbol"]] = (qty, cost)
                self.first_held.setdefault(pos["symbol"], self.seq)
                closes = self.closes.get(pos["symbol"], [])
                if closes:
                    self.peak.setdefault(pos["symbol"], closes[-1])
        for sym in list(self.first_held):
            if sym not in self.positions:
                del self.first_held[sym]
                self.peak.pop(sym, None)
                self.armed.discard(sym)

        if self.seq < self.warmup:
            return []
        if not self.deployed and not self.positions:
            return self.initial_deploy()
        self.deployed = True

        orders = []
        stopped = self.stop_orders(orders)
        if stopped:
            self.pending_target = self.target()
            return orders[: self.max_orders]
        if self.pending_target is not None:
            target, self.pending_target = self.pending_target, None
            return self.buys_toward(target, orders)[: self.max_orders]
        if self.seq % REBALANCE_EVERY == 0 and self.seq >= 8:
            target = self.target()
            if target:
                before = len(orders)
                orders = self.sells_toward(target, orders)
                if len(orders) > before:
                    # Sell proceeds land next bar; queue the buys for then.
                    self.pending_target = target
                    return orders[: self.max_orders]
                return self.buys_toward(target, orders)[: self.max_orders]
        # Guardrail insurance: never finish under the minimum trade count.
        if self.seq >= 44 and self.filled + self.sent < 10 and self.positions:
            weakest = min(self.positions, key=lambda s: (self.score(s) or 0.0, s))
            qty = self.positions[weakest][0]
            sell_qty = max(int(qty * 0.25), 1)
            if self.value(weakest, sell_qty) >= self.min_notional:
                orders.append(self.order("sell", weakest, sell_qty))
                self.pending_target = self.target()
        return orders[: self.max_orders]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            try:
                orders = bot.on_batch(msg)
            except Exception:
                orders = []
            out.write(json.dumps({"type": "reply", "seq": int(msg.get("seq", 0)),
                                  "orders": orders}, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
