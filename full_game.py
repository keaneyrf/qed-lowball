"""
Stage 3b: an ABSTRACTED solve of the FULL game: heads-up limit hold'em, preflop to
river, under lowball 2-7 ranking (or high ranking, for comparison).

Credit: CFR idea after Neller & Lanctot (2013); the sampling variant ("external-
sampling Monte Carlo CFR") is from Lanctot et al., "Monte Carlo Sampling for Regret
Minimization in Extensive Games" (NIPS 2009); hand-strength bucketing follows the
approach used for limit hold'em by Zinkevich et al. (2007) and Johanson (2007).
Written with help from Claude (Anthropic).

RULES (fixed limit)
  Seat 0 = big blind (posts 2, acts FIRST after the flop, = "P1" in river_cfr.py).
  Seat 1 = small blind / button (posts 1, acts first PREFLOP).
  Bet/raise size: 2 preflop and on the flop, 4 on the turn and river.
  At most 4 bets per round (preflop the big blind counts as the first bet).
  Actions: f = fold, c = check/call, r = bet/raise.

WHY ABSTRACTION
  The real game has 3.19 x 10^14 information sets: far too many to store, let alone
  solve on a PC. So the solver doesn't see exact cards after the flop. It sees:
    - preflop: the exact starting-hand class (169 classes such as "72o", "AKs"),
      which loses nothing;
    - flop/turn/river: a BUCKET 0..B-1 of "hand strength" = estimated probability of
      beating a random opponent hand by showdown (higher bucket = stronger).
  Information set = (street, my bucket on this street, betting so far). Remembering
  only the current bucket ("imperfect recall") keeps the game small.

WHY SAMPLING (Monte Carlo CFR)
  Each iteration deals ONE random set of cards and, for the "traverser", tries every
  action at their own decision points but follows just one sampled action for the
  opponent. Each iteration is cheap; over millions of iterations the average
  strategy still converges (for the abstract game).

USAGE
  python full_game.py --rule low --hours 10        # run overnight
  python full_game.py --rule low --minutes 2       # quick test
"""
import argparse
import os
import pickle
import random
import time
from itertools import combinations
from math import comb

import numpy as np

from evaluator import high_rank5, RANKS

SIZES = (2, 2, 4, 4)
CAP = 4
STREETS = ("preflop", "flop", "turn", "river")
TABLE_PATH = os.path.join("cache", "tables.npz")

# ---------------------------------------------------------------- fast evaluation

BIN = np.array([[comb(n, k) for k in range(6)] for n in range(52)], dtype=np.int64)
COMBOS7 = np.array(list(combinations(range(7), 5)))     # the 21 ways to pick 5 of 7


def build_tables():
    """
    One-time precomputation: a strength number for every one of the 2,598,960
    five-card hands, indexed by the 'combinatorial number system'. BIGGER = BETTER
    under the given rule. Takes ~30 s, then it's cached in cache/tables.npz.
    """
    if os.path.exists(TABLE_PATH):
        d = np.load(TABLE_PATH)
        return {"low": d["low"], "high": d["high"]}
    print("Building 5-card lookup tables (one time, ~30 s)...")
    hands = np.array(list(combinations(range(52), 5)), dtype=np.int64)
    idx = sum(BIN[hands[:, k], k + 1] for k in range(5))
    out = {}
    for rule, wheel in (("high", True), ("low", False)):
        vals = [high_rank5(h, wheel=wheel) for h in hands.tolist()]
        order = {v: r for r, v in enumerate(sorted(set(vals)))}
        dense = np.array([order[v] for v in vals], dtype=np.int32)
        if rule == "low":
            dense = dense.max() - dense       # lowest high-rank = best low hand
        table = np.zeros(len(hands), dtype=np.int32)
        table[idx] = dense
        out[rule] = table
    os.makedirs("cache", exist_ok=True)
    np.savez(TABLE_PATH, **out)
    return out


def eval7(cards7, table):
    """Strength of each row of 7 cards (any order): best of its 21 five-card hands."""
    c = np.sort(cards7, axis=1)[:, COMBOS7]                       # (M, 21, 5)
    idx = sum(BIN[c[..., k], k + 1] for k in range(5))           # (M, 21)
    return table[idx].max(axis=1)


def hand_strength(hole, board, table, samples, rng):
    """
    Estimated probability that `hole` beats a random opponent hand by the river
    (ties count half), averaging over `samples` random opponent hands + runouts.
    """
    dead = set(hole) | set(board)
    live = np.array([c for c in range(52) if c not in dead])
    need = 2 + (5 - len(board))
    keys = rng.random((samples, len(live)))
    picks = live[np.argpartition(keys, need - 1, axis=1)[:, :need]]
    opp, extra = picks[:, :2], picks[:, 2:]
    base = np.array(list(hole) + list(board))
    me = np.concatenate([np.broadcast_to(base, (samples, len(base))), extra], axis=1)
    them = np.concatenate([opp, np.broadcast_to(np.array(board, dtype=np.int64),
                                                 (samples, len(board))), extra], axis=1)
    a, b = eval7(me, table), eval7(them, table)
    return float(((a > b) + 0.5 * (a == b)).mean())


def preflop_class(hole):
    """'72o', 'AKs', 'QQ' ... (169 classes; suits only matter as suited/offsuit)."""
    (r1, s1), (r2, s2) = sorted(((c // 4, c % 4) for c in hole), reverse=True)
    if r1 == r2:
        return RANKS[r1] * 2
    return RANKS[r1] + RANKS[r2] + ("s" if s1 == s2 else "o")


# ---------------------------------------------------------------- the solver

class FullGameMCCFR:
    def __init__(self, rule, buckets=10, samples=128, seed=0):
        self.rule, self.B, self.S = rule, buckets, samples
        self.table = build_tables()[rule]
        self.rng = np.random.default_rng(seed)
        self.py = random.Random(seed)
        self.nodes = {}          # (street, bucket, history) -> [regret list, strategy-sum list]
        self.iterations = 0
        self.thresholds = self.make_thresholds()

    def make_thresholds(self, n=3000):
        """Bucket boundaries = quantiles of hand strength on random deals, so each
        bucket holds about the same share of hands on each street."""
        th = {}
        for street, k in ((1, 3), (2, 4), (3, 5)):
            hs = []
            for _ in range(n):
                cards = self.py.sample(range(52), 2 + k)
                hs.append(hand_strength(cards[:2], cards[2:], self.table, self.S, self.rng))
            th[street] = np.quantile(hs, [j / self.B for j in range(1, self.B)])
        return th

    def bucket(self, hole, board, street):
        if street == 0:
            return preflop_class(hole)
        hs = hand_strength(hole, board[:2 + street], self.table, self.S, self.rng)
        return int(np.searchsorted(self.thresholds[street], hs))

    # -- one dealt hand ------------------------------------------------------
    def deal(self):
        cards = self.py.sample(range(52), 9)
        holes = (cards[0:2], cards[2:4])
        board = cards[4:9]
        self.bk = [[self.bucket(holes[p], board, s) for s in range(4)] for p in (0, 1)]
        full = np.array([holes[0] + board, holes[1] + board])
        s0, s1 = (int(x) for x in eval7(full, self.table))
        self.result0 = (s0 > s1) - (s0 < s1)          # +1 if seat 0 wins the showdown

    def walk(self, hist, street, c, bets, nact, p, i):
        """External-sampling MCCFR. Returns the value for traverser i."""
        o = 1 - p
        acts = ("f", "c", "r") if c[p] < c[o] else ("c", "r")
        if bets >= CAP:
            acts = acts[:-1]
        key = (street, self.bk[p][street], hist)
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = [[0.0] * len(acts), [0.0] * len(acts)]
        regret = node[0]
        pos = [r if r > 0 else 0.0 for r in regret]
        tot = sum(pos)
        strat = [x / tot for x in pos] if tot > 0 else [1.0 / len(acts)] * len(acts)

        if p == i:                                   # traverser: try every action
            vals = [self.step(hist, street, c, bets, nact, p, a, i) for a in acts]
            v = sum(s * x for s, x in zip(strat, vals))
            for k in range(len(acts)):
                regret[k] += vals[k] - v
            return v
        ssum = node[1]                               # opponent: average + sample one
        for k in range(len(acts)):
            ssum[k] += strat[k]
        x, k = self.py.random(), 0
        while k < len(acts) - 1 and x >= strat[k]:
            x -= strat[k]
            k += 1
        return self.step(hist, street, c, bets, nact, p, acts[k], i)

    def step(self, hist, street, c, bets, nact, p, a, i):
        o = 1 - p
        if a == "f":
            return -c[i] if p == i else c[p]
        c2 = [c[0], c[1]]
        if a == "r":
            c2[p] = c[o] + SIZES[street]
            return self.walk(hist + "r", street, c2, bets + 1, nact + 1, o, i)
        c2[p] = c[o]                                 # check or call
        if nact + 1 >= 2:                            # this closes the betting round
            if street == 3:
                r = self.result0 if i == 0 else -self.result0
                return r * c2[0]
            return self.walk(hist + "c/", street + 1, c2, 0, 0, 0, i)   # BB acts first
        return self.walk(hist + "c", street, c2, bets, nact + 1, o, i)

    def iterate(self):
        self.deal()
        for i in (0, 1):
            self.walk("", 0, [2, 1], 1, 0, 1, i)     # preflop: BB posted 2 (=1 bet), SB 1; SB acts
        self.iterations += 1

    # -- results -------------------------------------------------------------
    def average_policy(self):
        out = {}
        for key, (_, ssum) in self.nodes.items():
            t = sum(ssum)
            out[key] = [x / t for x in ssum] if t > 0 else [1.0 / len(ssum)] * len(ssum)
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"rule": self.rule, "buckets": self.B, "samples": self.S,
                         "iterations": self.iterations, "thresholds": self.thresholds,
                         "policy": self.average_policy()}, f)


def preflop_report(policy, hands=("72o", "75o", "32o", "T8o", "AA", "KK", "AKs", "Q7o")):
    """Small-blind first action at the start: fold / call / raise probabilities."""
    lines = []
    for h in hands:
        p = policy.get((0, h, ""))
        if p:
            lines.append(f"{h}: f{p[0]:.2f} c{p[1]:.2f} r{p[2]:.2f}")
    return " | ".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["low", "high"], default="low")
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--buckets", type=int, default=10)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=float, default=15, help="minutes between checkpoints")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. seed1")
    args = ap.parse_args()
    budget = args.hours * 3600 + args.minutes * 60 or 120

    solver = FullGameMCCFR(args.rule, args.buckets, args.samples, args.seed)
    os.makedirs("results", exist_ok=True)
    path = f"results/full_{args.rule}{'_' + args.tag if args.tag else ''}_policy.pkl"
    print(f"[{args.rule}] buckets={args.buckets}, samples={args.samples}, running {budget / 3600:.2f} h")
    start = last = time.time()
    prev = None
    while time.time() - start < budget:
        solver.iterate()
        if time.time() - last >= args.save_every * 60 or time.time() - start >= budget:
            last = time.time()
            pol = solver.average_policy()
            pre = {k: v for k, v in pol.items() if k[0] == 0}
            change = (np.mean([abs(a - b) for k in pre if prev and k in prev
                               for a, b in zip(pre[k], prev[k])]) if prev else float("nan"))
            prev = pre
            solver.save(path)
            el = time.time() - start
            print(f"[{args.rule}] {el / 60:6.1f} min  iter {solver.iterations:>9}  "
                  f"({solver.iterations / el:.0f}/s)  infosets {len(solver.nodes):>7}  "
                  f"preflop change {change:.4f}", flush=True)
            print(f"    SB opens  {preflop_report(pol)}", flush=True)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
