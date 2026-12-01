"""
Stage 1: CFR on Kuhn poker.
Written with the assistance of Claude Code (Anthropic).
The CFR structure follows Neller & Lanctot, "An Introduction to Counterfactual
Regret Minimization" (2013).

Actions: p = pass (check/fold), b = bet/call. Player 1's equilibrium value is -1/18.
Usage: python kuhn_cfr.py [iterations]
"""
import sys
from itertools import permutations, product

PASS, BET = 0, 1
ACTIONS = "pb"
CARD_NAMES = "JQK"
DEALS = list(permutations(range(3), 2))   # 6 equally likely (P1 card, P2 card) deals


class Node:
    """One information set: what a player knows (their card + the betting so far)."""

    def __init__(self):
        self.regret_sum = [0.0, 0.0]     # cumulative regret for pass, bet
        self.strategy_sum = [0.0, 0.0]   # reach-weighted sum of strategies (for the average)
        self.strategy = [0.5, 0.5]       # current strategy (fixed during one iteration)

    def update_strategy(self):
        """Regret matching: play actions in proportion to positive regret."""
        positive = [max(r, 0.0) for r in self.regret_sum]
        total = sum(positive)
        self.strategy = [x / total for x in positive] if total > 0 else [0.5, 0.5]

    def average_strategy(self):
        total = sum(self.strategy_sum)
        return [x / total for x in self.strategy_sum] if total > 0 else [0.5, 0.5]


node_map = {}   # info-set key, e.g. "Qpb", -> Node


def terminal_payoff(cards, history):
    """Payoff for the player whose turn it would be, or None if the hand isn't over."""
    plays = len(history)
    if plays < 2:
        return None
    player = plays % 2
    opponent = 1 - player
    i_have_higher = cards[player] > cards[opponent]
    if history[-1] == "p":
        if history == "pp":                      # check-check: showdown for 1
            return 1 if i_have_higher else -1
        if history[-2] == "b":                   # a bet was folded to
            return 1
    if history[-2:] == "bb":                     # bet-call: showdown for 2
        return 2 if i_have_higher else -2
    return None


def cfr(cards, history, p0, p1):
    """One CFR pass over a deal. p0, p1 = each player's reach probability.
    Returns the value for the player to act."""
    payoff = terminal_payoff(cards, history)
    if payoff is not None:
        return payoff

    player = len(history) % 2
    key = CARD_NAMES[cards[player]] + history
    node = node_map.get(key)
    if node is None:
        node = node_map[key] = Node()
    strategy = node.strategy

    # Average strategy, weighted by this player's reach.
    my_reach = p0 if player == 0 else p1
    for a in (PASS, BET):
        node.strategy_sum[a] += my_reach * strategy[a]

    # Children return the other player's value, hence the minus sign.
    util = [0.0, 0.0]
    node_util = 0.0
    for a in (PASS, BET):
        next_history = history + ACTIONS[a]
        if player == 0:
            util[a] = -cfr(cards, next_history, p0 * strategy[a], p1)
        else:
            util[a] = -cfr(cards, next_history, p0, p1 * strategy[a])
        node_util += strategy[a] * util[a]

    # Regret, weighted by the opponent's reach (counterfactual).
    opp_reach = p1 if player == 0 else p0
    for a in (PASS, BET):
        node.regret_sum[a] += opp_reach * (util[a] - node_util)

    return node_util


# ---------------------------------------------------------------- measuring results

def expected_value(strat_p1, strat_p2):
    """Exact value for player 1. Strategies map info-set key -> [P(pass), P(bet)]."""
    def walk(cards, history):
        payoff = terminal_payoff(cards, history)
        if payoff is not None:
            return payoff if len(history) % 2 == 0 else -payoff   # convert to P1's view
        player = len(history) % 2
        key = CARD_NAMES[cards[player]] + history
        probs = (strat_p1 if player == 0 else strat_p2)[key]
        return sum(probs[a] * walk(cards, history + ACTIONS[a]) for a in (PASS, BET))
    return sum(walk(c, "") for c in DEALS) / len(DEALS)


P1_INFOSETS = [c + h for c in CARD_NAMES for h in ("", "pb")]
P2_INFOSETS = [c + h for c in CARD_NAMES for h in ("p", "b")]


def pure_strategies(infosets):
    """All 64 pure strategies."""
    for choice in product((PASS, BET), repeat=len(infosets)):
        yield {k: ([1.0, 0.0] if a == PASS else [0.0, 1.0]) for k, a in zip(infosets, choice)}


def exploitability(avg):
    """Average best-response value over both seats (0 at a Nash equilibrium)."""
    best_vs_p2 = max(expected_value(br, avg) for br in pure_strategies(P1_INFOSETS))
    best_vs_p1 = max(-expected_value(avg, br) for br in pure_strategies(P2_INFOSETS))
    return (best_vs_p2 + best_vs_p1) / 2


def average_strategies():
    return {k: n.average_strategy() for k, n in node_map.items()}


# ---------------------------------------------------------------- training

def train(iterations, checkpoints):
    history = []   # (iteration, game value, exploitability)
    for t in range(1, iterations + 1):
        for node in node_map.values():
            node.update_strategy()          # regret matching, once per iteration
        for cards in DEALS:                 # every deal, each with chance 1/6
            cfr(cards, "", 1.0, 1.0)
        if t in checkpoints:
            avg = average_strategies()
            v = expected_value(avg, avg)
            e = exploitability(avg)
            history.append((t, v, e))
            print(f"iter {t:>8}   P1 value {v:+.5f}   exploitability {e:.6f}")
    return history


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    checkpoints = sorted({int(round(10 ** (k / 8))) for k in range(0, 8 * 6)} | {iterations})
    checkpoints = {c for c in checkpoints if c <= iterations}

    history = train(iterations, checkpoints)
    avg = average_strategies()

    print(f"\nTarget P1 value: -1/18 = {-1/18:+.5f}")
    print("\nAverage strategy  (probability of BET/CALL at each info set):")
    for key in sorted(avg, key=lambda k: (len(k), k)):
        who = "P1" if len(key) % 2 == 1 else "P2"
        print(f"  {who}  {key:<4} {avg[key][BET]:.3f}")

    alpha = avg["J"][BET]
    print("\nCheck against the known equilibrium family (alpha = P1's J bluff rate):")
    print(f"  alpha              = {alpha:.3f}   (must be between 0 and 1/3)")
    print(f"  P1 bets K          = {avg['K'][BET]:.3f}   (theory: 3*alpha = {3*alpha:.3f})")
    print(f"  P1 calls Q after pb= {avg['Qpb'][BET]:.3f}   (theory: alpha + 1/3 = {alpha + 1/3:.3f})")
    print(f"  P2 calls Q vs bet  = {avg['Qb'][BET]:.3f}   (theory: 1/3)")
    print(f"  P2 bluffs J after p= {avg['Jp'][BET]:.3f}   (theory: 1/3)")

    plot(history)


def plot(history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return
    import os
    os.makedirs("figures", exist_ok=True)
    ts = [h[0] for h in history]
    es = [h[2] for h in history]
    c = es[0] * ts[0] ** 0.5
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(ts, es, marker="o", ms=3, label="CFR average strategy")
    ax.loglog(ts, [c / t ** 0.5 for t in ts], "--", label=r"reference $\propto 1/\sqrt{T}$")
    ax.set_xlabel("iterations T")
    ax.set_ylabel("exploitability (chips per hand)")
    ax.set_title("Kuhn poker: CFR convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/kuhn_exploitability.png", dpi=200)
    print("\nSaved figures/kuhn_exploitability.png")


if __name__ == "__main__":
    main()
