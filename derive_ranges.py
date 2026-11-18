"""
Turn the full-game solver's strategy into RIVER STARTING RANGES for river_cfr.py.

Written with help from Claude (Anthropic).

Step 1: find the betting line to study. By default we simulate thousands of
hands with the full-game strategy and take the MOST COMMON way the betting goes
(preflop, flop, turn) among hands that reach the river. Lowball and high poker
are played very differently, so each game gets its own most common line (e.g.
in lowball the small blind mostly limps; in high poker it mostly raises).
A line is written like the solver's histories: "rc/crc/crc/" means
    preflop: small blind raises (r), big blind calls (c)
    flop:    big blind checks (c), small blind bets (r), big blind calls (c)
    turn:    same as the flop.
(f = fold, c = check/call, r = bet/raise; "/" ends a betting round.)

Step 2: fix the five board cards. For each of the 1,081 possible hands, multiply
the probabilities that the full-game strategy takes each of THAT player's actions
on the line. That product is how likely the player is to arrive at the river
holding that hand along this line, i.e. their range. (The opponent's actions are
fixed by the line, so they don't change the weights.)

The full-game solver saw only a hand-strength BUCKET after the flop, estimated by
random sampling, so for each street we draw the bucket many times the same way
the solver did and average.

USAGE
  python derive_ranges.py --name wet                     # both rules, most common lines
  python derive_ranges.py --name dry --rule low --line "cc/cc/cc/"
"""
import argparse
import pickle
import random
from collections import Counter
from itertools import combinations

import numpy as np

from evaluator import cards, RANKS, SUITS
from full_game import build_tables, hand_strength, preflop_class, SIZES, CAP
from river_cfr import DEFAULT_BOARDS


def load(rule):
    with open(f"results/full_{rule}_policy.pkl", "rb") as f:
        return pickle.load(f)


def legal(c, p, bets):
    acts = ("f", "c", "r") if c[p] < c[1 - p] else ("c", "r")
    return acts[:-1] if bets >= CAP else acts


def replay(line):
    """Walk a line; return each seat's decisions [(street, history, legal acts, action)]
    and the pot when the river starts."""
    steps = {0: [], 1: []}
    c, hist = [2, 1], ""
    for street, rnd in enumerate(line.split("/")[:3]):
        bets, p = (1, 1) if street == 0 else (0, 0)
        for a in rnd:
            acts = legal(c, p, bets)
            if a not in acts:
                raise ValueError(f"illegal action {a!r} at {hist!r}")
            steps[p].append((street, hist, acts, a))
            if a == "r":
                c[p] = c[1 - p] + SIZES[street]
                bets += 1
            elif a == "c":
                c[p] = c[1 - p]
            hist += a
            p = 1 - p
        hist += "/"
    return steps, c[0] + c[1]


def most_common_lines(rule, hands=20000, seed=1, top=5):
    """Simulate hands with the full-game strategy; count the lines that reach the river."""
    saved = load(rule)
    policy, th, S = saved["policy"], saved["thresholds"], saved["samples"]
    table = build_tables()[rule]
    rng, py = np.random.default_rng(seed), random.Random(seed)
    counts = Counter()
    for _ in range(hands):
        dealt = py.sample(range(52), 9)
        holes, board = (dealt[0:2], dealt[2:4]), dealt[4:9]
        bk = [[preflop_class(holes[p])] +
              [int(np.searchsorted(th[s], hand_strength(holes[p], board[:2 + s], table, S, rng)))
               for s in (1, 2)] for p in (0, 1)]
        c, hist, folded = [2, 1], "", False
        for street in (0, 1, 2):
            bets, p, nact = (1, 1, 0) if street == 0 else (0, 0, 0)
            while True:
                acts = legal(c, p, bets)
                probs = policy.get((street, bk[p][street], hist), [1 / len(acts)] * len(acts))
                a = py.choices(acts, weights=probs)[0]
                hist += a
                nact += 1
                if a == "f":
                    folded = True
                    break
                if a == "r":
                    c[p] = c[1 - p] + SIZES[street]
                    bets += 1
                else:
                    c[p] = c[1 - p]
                    if nact >= 2:
                        break
                p = 1 - p
            if folded:
                break
            hist += "/"
        if not folded:
            counts[hist] += 1
    reached = sum(counts.values())
    return [(line, n / hands, n / reached) for line, n in counts.most_common(top)], reached / hands


def derive(board_text, rule, line, draws=32, seed=0):
    saved = load(rule)
    policy, th, S = saved["policy"], saved["thresholds"], saved["samples"]
    table = build_tables()[rule]
    rng = np.random.default_rng(seed)
    steps, pot = replay(line)

    board = cards(board_text)
    deck = [c for c in range(52) if c not in board]
    hands = list(combinations(deck, 2))
    missing = 0

    def prob(street, bucket, hist, acts, a):
        nonlocal missing
        p = policy.get((street, bucket, hist))
        if p is None:                        # never visited in training: treat as uniform
            missing += 1
            return 1.0 / len(acts)
        return p[acts.index(a)]

    weights = {0: np.zeros(len(hands)), 1: np.zeros(len(hands))}
    for i, hole in enumerate(hands):
        hole = list(hole)
        for seat in (0, 1):
            w = 1.0
            for street in (0, 1, 2):
                here = [s for s in steps[seat] if s[0] == street]
                if not here:
                    continue
                if street == 0:              # preflop bucket is exact: the 169-class name
                    b = preflop_class(hole)
                    for _, hist, acts, a in here:
                        w *= prob(0, b, hist, acts, a)
                    continue
                total = 0.0                  # same bucket for the whole street; average draws
                for _ in range(draws):
                    hs = hand_strength(hole, board[:2 + street], table, S, rng)
                    b = int(np.searchsorted(th[street], hs))
                    pr = 1.0
                    for _, hist, acts, a in here:
                        pr *= prob(street, b, hist, acts, a)
                    total += pr
                w *= total / draws
            weights[seat][i] = w
    return hands, weights[0], weights[1], pot, missing


def show_top(hands, w, label, k=10):
    order = np.argsort(-w)[:k]
    txt = ", ".join(f"{RANKS[a // 4]}{SUITS[a % 4]}{RANKS[b // 4]}{SUITS[b % 4]} {w[i]:.2f}"
                    for i in order for a, b in [hands[i]])
    print(f"  {label}: effective size {w.sum():.1f} hands; most likely: {txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="wet")
    ap.add_argument("--board", default=None)
    ap.add_argument("--rule", choices=["low", "high", "both"], default="both")
    ap.add_argument("--line", default="auto", help='"auto" = most common line, or e.g. "rc/crc/crc/"')
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--sim-hands", type=int, default=20000)
    args = ap.parse_args()
    board = args.board or DEFAULT_BOARDS[args.name]
    for rule in (["low", "high"] if args.rule == "both" else [args.rule]):
        line = args.line
        if line == "auto":
            lines, frac = most_common_lines(rule, args.sim_hands)
            print(f"[{rule}] {100 * frac:.1f}% of simulated hands reach the river. Most common lines:")
            for l, of_all, of_river in lines:
                print(f"    {l:<16} {100 * of_all:5.1f}% of all hands, {100 * of_river:5.1f}% of river hands")
            line = lines[0][0]
        hands, w0, w1, pot, missing = derive(board, rule, line, args.draws)
        path = f"results/ranges_{args.name}_solver_{rule}.npz"
        np.savez(path, w0=w0, w1=w1, pot=pot, line=line)
        print(f"[{args.name}/{rule}] board {board}, line {line}, river pot {pot}: saved {path} "
              f"(info sets never visited in training: {missing})")
        show_top(hands, w0, "P1 = big blind  ")
        show_top(hands, w1, "P2 = small blind")


if __name__ == "__main__":
    main()
