"""
Stage 3: CFR on RIVER SUBGAMES of heads-up limit deuce-to-seven hold'em.

Credit: same CFR idea as kuhn_cfr.py / leduc_cfr.py (after Neller & Lanctot 2013),
rewritten with numpy so that all 1,081 possible hands are updated at once.
Written with help from Claude (Anthropic).

THE SUBGAME
  The five board cards are fixed and face up. Each player holds 2 private cards.
  Both players have already put pot/2 in. One betting round with bet size 4 and a
  cap of `max_bets` bets (2 = a bet and one raise). Player 1 acts first.
  Starting ranges: every 2-card hand that doesn't use a board card (47 choose 2 =
  1,081 hands each), all equally likely; the two hands can't share a card.

WHY NUMPY ("vectorized" CFR)
  On the river, a player's information set is just (their hand, the betting so far).
  So at each betting spot we store a strategy for EVERY hand as a table of shape
  (1081 hands, number of actions). One walk down the betting tree updates all 1,081
  hands at once. The showdown is a 1081 x 1081 table W where
      W[i, j] = +1 if hand i beats hand j, -1 if it loses, 0 for a tie or if the
                two hands share a card (that deal is impossible).

COUNTERFACTUAL VALUE (what the vectors mean)
  v0[i] = expected chips for player 1 holding hand i, summed over player 2's hands j
          weighted by how likely player 2 is to hold j AND play to this spot.
  That is exactly the "counterfactual" value CFR uses for regrets.

USAGE
  python river_cfr.py --board "2c 4d 7s 9h Kc" --name dry --iters 10000
  python river_cfr.py --board "3s 4s 5d 8s Qh" --name wet --rule low
  python river_cfr.py --name dry --ranges realistic --iters 20000
"""
import argparse
import json
import os
import time
from itertools import combinations

import numpy as np

from evaluator import cards, low_value, high_value, RANKS, SUITS

DEFAULT_BOARDS = {
    "dry": "2c 4d 7s 9h Kc",        # few straights/flushes possible
    "wet": "3s 4s 5d 8s Qh",        # many low cards: straights and a spade flush possible
    "paired": "5c 5h 9d Js 2c",     # a pair on the board
    "broadway": "Th Jd Qc Ks 8h",   # all high cards: bad for lowball, straight on board for high
    "flush": "2h 6h 8h Jc 3d",      # three hearts: flushes possible
}


def card_str(c):
    return RANKS[c // 4] + SUITS[c % 4]


def realistic_weight(hand, rule):
    """
    Hand-picked 'realistic' starting range: how likely a player is to still hold
    this hand on the river (1 = always, 0.5 = half the time, 0 = folded earlier).
      lowball: unpaired hands with both cards 9 or lower -> 1;
               unpaired, one card T or J and the other 8 or lower -> 0.5.
      high:    pocket pairs, any ace, or two cards T or higher -> 1;
               K with an 8+, or Q with a 9+ -> 0.5.
    (A later stage replaces these with ranges produced by a full-game solver.)
    """
    r1, r2 = sorted((hand[0] // 4, hand[1] // 4), reverse=True)   # 0 = deuce ... 12 = ace
    nine, ten, jack, queen, king, ace = 7, 8, 9, 10, 11, 12
    if rule == "low":
        if r1 == r2:
            return 0.0
        if r1 <= nine:
            return 1.0
        if r1 in (ten, jack) and r2 <= 6:                           # other card 8 or lower
            return 0.5
        return 0.0
    if r1 == r2 or r1 == ace or r2 >= ten:
        return 1.0
    if (r1 == king and r2 >= 6) or (r1 == queen and r2 >= nine):
        return 0.5
    return 0.0


class RiverGame:
    def __init__(self, board, rule, pot=20, bet=4, max_bets=2, ranges="uniform", weights=None):
        self.board = cards(board)
        self.rule, self.pot, self.bet, self.max_bets = rule, pot, bet, max_bets
        self.ranges = ranges
        deck = [c for c in range(52) if c not in self.board]
        self.hands = list(combinations(deck, 2))
        n = self.n = len(self.hands)

        # Starting range weights. w0 = player 1 (big blind), w1 = player 2 (small blind).
        if weights is not None:                       # e.g. ranges from the full-game solver
            self.w0, self.w1 = (np.asarray(x, dtype=float) for x in weights)
        elif ranges == "uniform":
            self.w0 = self.w1 = np.ones(n)
        else:
            self.w0 = self.w1 = np.array([realistic_weight(h, rule) for h in self.hands])
        self.w = (self.w0 + self.w1) / 2              # combined, for plotting only

        # Which pairs of hands can both be dealt (no shared card)?
        onehot = np.zeros((n, 52))
        for i, (a, b) in enumerate(self.hands):
            onehot[i, a] = onehot[i, b] = 1
        self.valid = (onehot @ onehot.T == 0).astype(float)
        self.total_deals = self.w0 @ self.valid @ self.w1

        # Hand strength: a number where BIGGER = BETTER under this rule.
        if rule == "low":
            vals = [low_value(list(h) + self.board) for h in self.hands]
            order = sorted(set(vals))                     # best low first
            score = np.array([-order.index(v) for v in vals], dtype=float)
        else:
            vals = [high_value(list(h) + self.board) for h in self.hands]
            order = sorted(set(vals))                     # worst high first
            score = np.array([order.index(v) for v in vals], dtype=float)
        self.hand_values = vals
        self.score = score
        self.W = np.sign(score[:, None] - score[None, :]) * self.valid

        # Percentile of each hand's strength within the (weighted) ranges
        # (0 = worst, 1 = best), for plots. Hands outside both ranges get NaN.
        self.percentile = np.full(n, np.nan)
        inr = np.where(self.w > 0)[0]
        order_idx = inr[np.argsort(score[inr], kind="stable")]
        cum = np.cumsum(self.w[order_idx])
        self.percentile[order_idx] = (cum - self.w[order_idx] / 2) / cum[-1]

    # ------------------------------------------------ betting rules (same as Leduc)
    def legal_actions(self, h):
        if h and h[-1] in "br":
            bets = h.count("b") + h.count("r")
            return "fcr" if bets < self.max_bets else "fc"
        return "kb"

    @staticmethod
    def round_over(h):
        return h == "kk" or (h != "" and h[-1] in "cf")

    def apply(self, contrib, player, action):
        new = list(contrib)
        if action in "br":
            new[player] = contrib[1 - player] + self.bet
        elif action == "c":
            new[player] = contrib[1 - player]
        return new

    def histories(self):
        """Every betting spot where someone has to act, e.g. '', 'k', 'kb', 'b', 'br'."""
        out = []

        def walk(h):
            if (h and h[-1] == "f") or self.round_over(h):
                return
            out.append(h)
            for a in self.legal_actions(h):
                walk(h + a)
        walk("")
        return out


class RiverCFR:
    def __init__(self, game):
        self.g = game
        self.regret, self.strategy_sum, self.strategy = {}, {}, {}
        for h in game.histories():
            k = len(game.legal_actions(h))
            self.regret[h] = np.zeros((game.n, k))
            self.strategy_sum[h] = np.zeros((game.n, k))
            self.strategy[h] = np.full((game.n, k), 1.0 / k)

    def update_strategies(self):
        """Regret matching for every hand at every betting spot."""
        for h, R in self.regret.items():
            pos = np.maximum(R, 0)
            tot = pos.sum(axis=1, keepdims=True)
            k = R.shape[1]
            self.strategy[h] = np.where(tot > 0, pos / np.where(tot > 0, tot, 1), 1.0 / k)

    def average_policy(self):
        out = {}
        for h, S in self.strategy_sum.items():
            tot = S.sum(axis=1, keepdims=True)
            k = S.shape[1]
            out[h] = np.where(tot > 0, S / np.where(tot > 0, tot, 1), 1.0 / k)
        return out

    def walk(self, h, contrib, r0, r1, policy=None):
        """
        Returns (v0, v1): counterfactual values for every hand of each player.
        If policy is None this is a training pass (uses and updates the current
        strategy); otherwise it just evaluates `policy`.
        """
        g = self.g
        if h and h[-1] == "f":
            folder = (len(h) - 1) % 2
            pay0 = -contrib[0] if folder == 0 else contrib[1]
            return pay0 * (g.valid @ r1), -pay0 * (g.valid @ r0)
        if g.round_over(h):
            c = contrib[0]                                  # equal at a showdown
            return c * (g.W @ r1), c * (g.W @ r0)

        player = len(h) % 2
        strat = self.strategy[h] if policy is None else policy[h]
        if policy is None:
            own = r0 if player == 0 else r1
            self.strategy_sum[h] += own[:, None] * strat     # strategy averaging

        child_vals = []
        for i, a in enumerate(g.legal_actions(h)):
            c = g.apply(contrib, player, a)
            if player == 0:
                child_vals.append(self.walk(h + a, c, r0 * strat[:, i], r1, policy))
            else:
                child_vals.append(self.walk(h + a, c, r0, r1 * strat[:, i], policy))

        mine = np.stack([cv[player] for cv in child_vals], axis=1)   # (n, actions)
        my_value = (strat * mine).sum(axis=1)
        their_value = sum(cv[1 - player] for cv in child_vals)
        if policy is None:
            self.regret[h] += mine - my_value[:, None]                # regret update
        return (my_value, their_value) if player == 0 else (their_value, my_value)

    def iterate(self):
        self.update_strategies()
        g = self.g                        # starting ranges = starting reach probabilities
        self.walk("", [g.pot / 2] * 2, g.w0, g.w1)

    # ------------------------------------------------ measuring
    def game_value(self, policy):
        g = self.g
        v0, _ = self.walk("", [g.pot / 2] * 2, g.w0, g.w1, policy)
        return (g.w0 * v0).sum() / g.total_deals

    def best_response_value(self, policy, me):
        """Chips per hand a perfect opponent in seat `me` wins against `policy`."""
        g = self.g

        def br(h, contrib, opp_reach):
            if h and h[-1] == "f":
                folder = (len(h) - 1) % 2
                pay = -contrib[me] if folder == me else contrib[1 - me]
                return pay * (g.valid @ opp_reach)
            if g.round_over(h):
                return contrib[0] * (g.W @ opp_reach)
            player = len(h) % 2
            kids = []
            for i, a in enumerate(g.legal_actions(h)):
                c = g.apply(contrib, player, a)
                if player == me:
                    kids.append(br(h + a, c, opp_reach))
                else:
                    kids.append(br(h + a, c, opp_reach * policy[h][:, i]))
            if player == me:
                return np.max(np.stack(kids), axis=0)   # each hand picks its best action
            return sum(kids)

        mine, theirs = (g.w0, g.w1) if me == 0 else (g.w1, g.w0)
        return (mine * br("", [g.pot / 2] * 2, theirs)).sum() / g.total_deals

    def exploitability(self, policy):
        return (self.best_response_value(policy, 0) + self.best_response_value(policy, 1)) / 2


# ---------------------------------------------------------------- reporting

def reach(game, policy, h, seat):
    """How likely each hand of `seat` is to be held at spot h: starting range
    times that seat's own action probabilities along the way."""
    r = (game.w0 if seat == 0 else game.w1).copy()
    for k, a in enumerate(h):
        if k % 2 == seat:
            r = r * policy[h[:k]][:, game.legal_actions(h[:k]).index(a)]
    return r


def summarize(game, policy, bins=10):
    """
    Average action frequencies by hand-strength decile at each betting spot,
    using the hands the acting player ACTUALLY holds there (reach-weighted).
    Deciles are within that player's own range at that spot. Spots that are
    essentially never reached are left out (their strategy is meaningless).
    """
    rows = {}
    for h in policy:
        p = len(h) % 2
        own, opp = reach(game, policy, h, p), reach(game, policy, h, 1 - p)
        start_opp = (game.w1 if p == 0 else game.w0).sum()
        if own.sum() < 1e-6 or opp.sum() < 1e-3 * start_opp:
            continue                                     # never reached
        idx = np.where(own > 0)[0]
        idx = idx[np.argsort(game.score[idx], kind="stable")]
        cum = np.cumsum(own[idx])
        pct = (cum - own[idx] / 2) / cum[-1]             # weighted percentile, 0 = worst
        acts = game.legal_actions(h)
        table = []
        for b in range(bins):
            lo, hi = b / bins, (b + 1) / bins
            m = (pct >= lo) & ((pct < hi) if b < bins - 1 else (pct <= hi))
            wt = own[idx][m]
            table.append({a: (float((policy[h][idx[m], i] * wt).sum() / wt.sum()) if wt.sum() > 0
                              else float("nan")) for i, a in enumerate(acts)})
        rows[h] = table
    return rows


def print_summary(game, policy, rule):
    rows = summarize(game, policy)
    label = {"": "P1 opens", "k": "P2 after check", "b": "P2 facing bet",
             "kb": "P1 facing bet (after checking)", "br": "P1 facing raise",
             "kbr": "P2 facing check-raise"}
    print(f"  Strategy by hand-strength decile (worst 10% ... best 10%), rule = {rule}:")
    for h in ["", "k", "b", "kb", "br", "kbr"]:
        if h not in rows:
            continue
        acts = game.legal_actions(h)
        show = [a for a in acts if a != "k"] if "k" in acts else [a for a in acts if a != "f"]
        for a in show:
            line = " ".join(f"{r[a]:4.2f}" for r in rows[h])
            print(f"    {label.get(h, h):<32} {a}: {line}")


def plot_strategies(game, policy, rule, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summarize(game, policy, bins=20)
    x = [(b + 0.5) / 20 for b in range(20)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, sharey=True)
    panels = [("", "P1 opens: bet", ["b"]),
              ("k", "P2 after a check: bet", ["b"]),
              ("b", "P2 facing a bet", ["c", "r"]),
              ("kb", "P1 facing a bet after checking", ["c", "r"])]
    names = {"b": "bet", "c": "call", "r": "raise"}
    for ax, (h, title, acts) in zip(axes.flat, panels):
        if h not in rows:
            ax.set_title(title + " (never reached)", fontsize=10)
            ax.set_ylim(-0.03, 1.03)
            continue
        for a in acts:
            ax.plot(x, [r[a] for r in rows[h]], marker="o", ms=3, label=names[a])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("hand strength percentile (0 = worst, 1 = best)")
    for ax in axes[:, 0]:
        ax.set_ylabel("probability")
    board = " ".join(card_str(c) for c in game.board)
    fig.suptitle(f"River equilibrium, board {board}, {'lowball 2-7' if rule == 'low' else 'high'} ranking")
    fig.tight_layout()
    path = f"figures/river_{name}_{rule}_strategy.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_convergence(histories, name, board):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for rule, hist in histories.items():
        ts = [h[0] for h in hist]
        ax.loglog(ts, [h[2] for h in hist], marker="o", ms=3,
                  label="lowball 2-7" if rule == "low" else "high")
    first = next(iter(histories.values()))
    ts = [h[0] for h in first]
    c = first[0][2] * ts[0] ** 0.5
    ax.loglog(ts, [c / t ** 0.5 for t in ts], "--", color="gray", label=r"reference $\propto 1/\sqrt{T}$")
    ax.set_xlabel("iterations T")
    ax.set_ylabel("exploitability (chips per hand)")
    ax.set_title(f"River subgame ({board}): CFR convergence")
    ax.legend()
    fig.tight_layout()
    path = f"figures/river_{name}_exploitability.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def run(board, name, rule, iters, pot, bet, max_bets, ranges="uniform"):
    t0 = time.time()
    weights = None
    if ranges == "solver":
        d = np.load(f"results/ranges_{name}_solver_{rule}.npz")   # from derive_ranges.py
        weights = (d["w0"], d["w1"])
        if "pot" in d:
            pot = float(d["pot"])                                # pot implied by the line
    game = RiverGame(board, rule, pot, bet, max_bets, ranges, weights)
    if ranges != "uniform":
        name = f"{name}_{ranges}"
    if max_bets != 2:
        name = f"{name}_cap{max_bets}"
    solver = RiverCFR(game)
    print(f"[{name}/{rule}] effective range sizes P1 {game.w0.sum():.0f}, P2 {game.w1.sum():.0f} of {game.n} hands, {len(solver.regret)} betting spots, "
          f"{game.n * len(solver.regret)} information sets (setup {time.time() - t0:.1f}s)")
    checkpoints = {int(round(10 ** (k / 8))) for k in range(0, 8 * 7)} | {iters}
    hist = []
    start = time.time()
    for t in range(1, iters + 1):
        solver.iterate()
        if t in checkpoints:
            pol = solver.average_policy()
            v, e = solver.game_value(pol), solver.exploitability(pol)
            hist.append((t, v, e))
            print(f"[{name}/{rule}] iter {t:>7}  P1 value {v:+.4f}  exploitability {e:.5f}"
                  f" ({100 * e / pot:.3f}% of pot)  ({time.time() - start:.0f}s)")
    pol = solver.average_policy()
    print_summary(game, pol, rule)
    plot_strategies(game, pol, rule, name)

    os.makedirs("results", exist_ok=True)
    out = {
        "board": board, "rule": rule, "pot": pot, "bet": bet, "max_bets": max_bets,
        "iterations": iters, "history": hist, "ranges": ranges, "w0": game.w0.tolist(), "w1": game.w1.tolist(),
        "hands": [card_str(a) + card_str(b) for a, b in game.hands],
        "percentile": game.percentile.tolist(),
        "policy": {h: p.round(4).tolist() for h, p in pol.items()},
        "actions": {h: game.legal_actions(h) for h in pol},
    }
    with open(f"results/river_{name}_{rule}.json", "w") as f:
        json.dump(out, f)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default=None, help='e.g. "2c 4d 7s 9h Kc"')
    ap.add_argument("--name", default="dry", help="label for output files (dry/wet/...)")
    ap.add_argument("--rule", choices=["low", "high", "both"], default="both")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--pot", type=float, default=20)
    ap.add_argument("--bet", type=float, default=4)
    ap.add_argument("--max-bets", type=int, default=2)
    ap.add_argument("--ranges", choices=["uniform", "realistic", "solver"], default="uniform")
    args = ap.parse_args()
    board = args.board or DEFAULT_BOARDS[args.name]
    os.makedirs("figures", exist_ok=True)
    rules = ["low", "high"] if args.rule == "both" else [args.rule]
    histories = {r: run(board, args.name, r, args.iters, args.pot, args.bet, args.max_bets, args.ranges)
                 for r in rules}
    tag = args.name if args.ranges == "uniform" else f"{args.name}_{args.ranges}"
    if args.max_bets != 2:
        tag = f"{tag}_cap{args.max_bets}"
    plot_convergence(histories, tag, board)


if __name__ == "__main__":
    main()
