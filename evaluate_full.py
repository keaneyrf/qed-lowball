"""
Sanity check for the abstracted full-game strategy (full_game.py).

Written with help from Claude (Anthropic).

The full game is far too big to compute exact exploitability, so instead we PLAY
the solver's strategy against simple opponents over many simulated hands and
measure how much it wins. A real equilibrium strategy should:
  - beat bots that ignore their cards (always call / always raise / random);
  - break about even against a copy of itself (seats alternate every hand);
  - beat the OTHER game's solver at its own game (e.g. the high-poker strategy
    should lose badly when made to play lowball), which shows the strategies are
    specific to the ranking, not generic poker.

Results are in chips per hand and in big blinds per 100 hands (bb/100, the usual
poker unit; the big blind is 2 chips). The +/- is a 95% confidence interval.

USAGE
  python evaluate_full.py --game low --hands 20000
"""
import argparse
import pickle
import random

import numpy as np

from full_game import build_tables, eval7, hand_strength, preflop_class, SIZES, CAP


class SolverAgent:
    """Plays a saved full-game strategy. It computes its buckets with its OWN rule's
    hand strength (so a high-poker solver 'thinks' in high-poker terms)."""

    def __init__(self, rule, tables, rng, tag=""):
        with open(f"results/full_{rule}{'_' + tag if tag else ''}_policy.pkl", "rb") as f:
            d = pickle.load(f)
        self.name = f"{rule}-solver"
        self.policy, self.th, self.S = d["policy"], d["thresholds"], d["samples"]
        self.table, self.rng = tables[rule], rng

    def new_hand(self, hole, board):
        self.hole, self.board, self.bk = hole, board, {}

    def bucket(self, street):
        if street not in self.bk:
            if street == 0:
                self.bk[0] = preflop_class(self.hole)
            else:
                hs = hand_strength(self.hole, self.board[:2 + street], self.table, self.S, self.rng)
                self.bk[street] = int(np.searchsorted(self.th[street], hs))
        return self.bk[street]

    def act(self, street, hist, acts, py):
        probs = self.policy.get((street, self.bucket(street), hist))
        if probs is None:
            return py.choice(acts)
        return py.choices(acts, weights=probs)[0]


class BotAgent:
    def __init__(self, kind):
        self.name = kind

    def new_hand(self, hole, board):
        pass

    def act(self, street, hist, acts, py):
        if self.name == "always-call":
            return "c"
        if self.name == "always-raise":
            return "r" if "r" in acts else "c"
        return py.choice(acts)                                  # random


def play_hand(agents, game_table, py):
    """One hand; agents[0] is the big blind (seat 0). Returns seat 0's winnings."""
    dealt = py.sample(range(52), 9)
    holes, board = (dealt[0:2], dealt[2:4]), dealt[4:9]
    for p in (0, 1):
        agents[p].new_hand(holes[p], board)
    c, hist = [2, 1], ""
    for street in range(4):
        bets, p, nact = (1, 1, 0) if street == 0 else (0, 0, 0)
        while True:
            acts = ("f", "c", "r") if c[p] < c[1 - p] else ("c", "r")
            if bets >= CAP:
                acts = acts[:-1]
            a = agents[p].act(street, hist, acts, py)
            hist += a
            nact += 1
            if a == "f":
                return -c[0] if p == 0 else c[1]
            if a == "r":
                c[p] = c[1 - p] + SIZES[street]
                bets += 1
            else:
                c[p] = c[1 - p]
                if nact >= 2:
                    break
            p = 1 - p
        hist += "/"
    s = eval7(np.array([holes[0] + board, holes[1] + board]), game_table)
    s0, s1 = int(s[0]), int(s[1])
    return c[0] * ((s0 > s1) - (s0 < s1))


def match(hero, villain, game_table, hands, py):
    """Hero's average winnings per hand, alternating seats every hand."""
    results = []
    for k in range(hands):
        if k % 2 == 0:
            results.append(play_hand([hero, villain], game_table, py))
        else:
            results.append(-play_hand([villain, hero], game_table, py))
    r = np.array(results, dtype=float)
    return r.mean(), 1.96 * r.std() / np.sqrt(len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", choices=["low", "high"], default="low")
    ap.add_argument("--hands", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    tables = build_tables()
    rng, py = np.random.default_rng(args.seed), random.Random(args.seed)
    other = "high" if args.game == "low" else "low"
    hero = SolverAgent(args.game, tables, rng)
    opponents = [BotAgent("always-call"), BotAgent("always-raise"), BotAgent("random"),
                 SolverAgent(args.game, tables, rng), SolverAgent(other, tables, rng)]
    labels = ["always-call bot", "always-raise bot", "random bot",
              f"itself ({args.game}-solver)", f"the {other}-poker solver"]
    print(f"Game: {'lowball 2-7' if args.game == 'low' else 'high'}; hero = {args.game}-solver; "
          f"{args.hands} hands per match")
    for opp, label in zip(opponents, labels):
        mean, ci = match(hero, opp, tables[args.game], args.hands, py)
        print(f"  vs {label:<24} {mean:+.3f} +/- {ci:.3f} chips/hand   "
              f"({mean / 2 * 100:+.0f} +/- {ci / 2 * 100:.0f} bb/100)", flush=True)


if __name__ == "__main__":
    main()
