"""
Stage 2: CFR on a Leduc-style LOWBALL game (and on standard Leduc, to validate).

Credit: same CFR structure as kuhn_cfr.py (after Neller & Lanctot 2013), extended
to two betting rounds and a chance node. Written with help from Claude (Anthropic).
Leduc hold'em was introduced by Southey et al. (2005).

THE GAME
  Deck: J J Q Q K K (three ranks, two of each). Each player antes 1.
  Round 1: each player gets 1 private card; betting, bet/raise size 2.
  Round 2: 1 public card is turned face up; betting, bet/raise size 4.
  At most 2 bets per round (a bet and one raise). Player 1 acts first each round.
  Actions: k = check, b = bet, f = fold, c = call, r = raise.

  Showdown, rule "low" (this project):  pairing the public card LOSES;
      otherwise the LOWER card wins (J is the lowest rank in this deck); same rank splits.
  Showdown, rule "high" (standard Leduc): pairing the public card WINS;
      otherwise the higher card wins; same rank splits.
  (Only one player can pair the board: there are just two cards of each rank.)

SIZE
  Suits never matter, so an information set is (my rank, public rank, betting so far).
  Round 1: 3 ranks x 6 betting spots = 18. Round 2: 3 x 3 x 5 ways round 1 can end
  x 6 betting spots = 270. Total 288 information sets.

USAGE
  python leduc_cfr.py                 # both rules, 1000 iterations
  python leduc_cfr.py --iters 10000 --rule low
"""
import argparse
import json
import os
import time

RANK_NAMES = "JQK"
BET_SIZE = (2, 4)      # round 1, round 2
MAX_BETS = 2           # a bet and one raise
DEALS = [(a, b) for a in range(6) for b in range(6) if a != b]   # 30 private deals


def rank(card):
    return card // 2   # cards 0,1 = J; 2,3 = Q; 4,5 = K


# ---------------------------------------------------------------- game rules

def legal_actions(seq):
    """Legal actions given this round's betting so far."""
    if seq and seq[-1] in "br":                      # facing a bet or raise
        bets = seq.count("b") + seq.count("r")
        return "fcr" if bets < MAX_BETS else "fc"
    return "kb"


def round_over(seq):
    return seq == "kk" or (seq != "" and seq[-1] in "cf")


def apply_action(contrib, player, action, size):
    """Chips each player has put in, after `player` takes `action`."""
    new = list(contrib)
    if action in "br":
        new[player] = contrib[1 - player] + size
    elif action == "c":
        new[player] = contrib[1 - player]
    return new


def showdown(c0, c1, pub, rule):
    """+1 if player 1 (index 0) wins, -1 if player 2 wins, 0 for a split."""
    r0, r1, rp = rank(c0), rank(c1), rank(pub)
    if rule == "low":
        if r0 == rp:
            return -1           # player 1 paired the board: loses
        if r1 == rp:
            return +1
        return (r0 < r1) - (r0 > r1)      # lower card wins
    else:
        if r0 == rp:
            return +1           # standard Leduc: a pair wins
        if r1 == rp:
            return -1
        return (r0 > r1) - (r0 < r1)      # higher card wins


def infoset_key(my_card, pub, h1, h2):
    """e.g. 'Q:kb' in round 1, 'QK:kbc/b' in round 2 (my Q, public K)."""
    if pub is None:
        return f"{RANK_NAMES[rank(my_card)]}:{h1}"
    return f"{RANK_NAMES[rank(my_card)]}{RANK_NAMES[rank(pub)]}:{h1}/{h2}"


# ---------------------------------------------------------------- CFR

class Node:
    def __init__(self, n_actions):
        self.n = n_actions
        self.regret_sum = [0.0] * n_actions
        self.strategy_sum = [0.0] * n_actions
        self.strategy = [1.0 / n_actions] * n_actions

    def update_strategy(self):
        """Regret matching."""
        positive = [max(r, 0.0) for r in self.regret_sum]
        total = sum(positive)
        self.strategy = [x / total for x in positive] if total > 0 else [1.0 / self.n] * self.n

    def average_strategy(self):
        total = sum(self.strategy_sum)
        return [x / total for x in self.strategy_sum] if total > 0 else [1.0 / self.n] * self.n


class LeducCFR:
    def __init__(self, rule):
        self.rule = rule
        self.nodes = {}

    def cfr(self, cards, pub, h1, h2, contrib, reach, chance):
        """
        Returns the expected value FOR PLAYER 1 (index 0) from this point.
        reach[p] = probability player p played to get here; chance = probability
        that the cards came out this way.
        """
        rnd = 0 if pub is None else 1
        seq = h1 if rnd == 0 else h2

        if seq and seq[-1] == "f":                       # someone folded
            folder = (len(seq) - 1) % 2
            return -contrib[0] if folder == 0 else contrib[1]

        if round_over(seq):
            if rnd == 0:                                 # chance node: turn the public card
                value = 0.0
                for p in range(6):
                    if p not in cards:
                        value += self.cfr(cards, p, h1, "", contrib, reach, chance / 4) / 4
                return value
            s = showdown(cards[0], cards[1], pub, self.rule)
            return contrib[1] if s > 0 else (-contrib[0] if s < 0 else 0.0)

        player = len(seq) % 2
        key = infoset_key(cards[player], pub, h1, h2)
        actions = legal_actions(seq)
        node = self.nodes.get(key)
        if node is None:
            node = self.nodes[key] = Node(len(actions))
        strat = node.strategy

        # Strategy averaging, weighted by this player's own reach.
        for i in range(node.n):
            node.strategy_sum[i] += reach[player] * strat[i]

        values = []
        for i, a in enumerate(actions):
            new_contrib = apply_action(contrib, player, a, BET_SIZE[rnd])
            new_reach = list(reach)
            new_reach[player] *= strat[i]
            if rnd == 0:
                values.append(self.cfr(cards, pub, h1 + a, h2, new_contrib, new_reach, chance))
            else:
                values.append(self.cfr(cards, pub, h1, h2 + a, new_contrib, new_reach, chance))
        node_value = sum(s * v for s, v in zip(strat, values))

        # Regret, from the acting player's point of view, weighted by the
        # probability that the OPPONENT and CHANCE brought us here.
        sign = 1 if player == 0 else -1
        cf_reach = reach[1 - player] * chance
        for i in range(node.n):
            node.regret_sum[i] += cf_reach * sign * (values[i] - node_value)
        return node_value

    def iterate(self):
        for node in self.nodes.values():
            node.update_strategy()
        for cards in DEALS:
            self.cfr(cards, None, "", "", [1, 1], [1.0, 1.0], 1.0 / len(DEALS))

    def average_policy(self):
        return {k: n.average_strategy() for k, n in self.nodes.items()}


# ---------------------------------------------------------------- measuring

def expected_value(policy, rule):
    """Exact value for player 1 when BOTH players use `policy`."""
    def walk(cards, pub, h1, h2, contrib):
        rnd = 0 if pub is None else 1
        seq = h1 if rnd == 0 else h2
        if seq and seq[-1] == "f":
            folder = (len(seq) - 1) % 2
            return -contrib[0] if folder == 0 else contrib[1]
        if round_over(seq):
            if rnd == 0:
                return sum(walk(cards, p, h1, "", contrib) for p in range(6) if p not in cards) / 4
            s = showdown(cards[0], cards[1], pub, rule)
            return contrib[1] if s > 0 else (-contrib[0] if s < 0 else 0.0)
        player = len(seq) % 2
        probs = policy[infoset_key(cards[player], pub, h1, h2)]
        total = 0.0
        for i, a in enumerate(legal_actions(seq)):
            c = apply_action(contrib, player, a, BET_SIZE[rnd])
            total += probs[i] * (walk(cards, pub, h1 + a, h2, c) if rnd == 0
                                 else walk(cards, pub, h1, h2 + a, c))
        return total
    return sum(walk(d, None, "", "", [1, 1]) for d in DEALS) / len(DEALS)


def best_response_value(policy, me, rule):
    """
    Value a PERFECT opponent ('me') gets against `policy`, knowing it exactly.
    'me' sees only their own card, the public card and the betting, so at each of
    their information sets they pick ONE action, the best one on average over
    the opponent cards still possible. We carry those possibilities as a
    weights dict {opponent card: probability they hold it AND played to here}.
    """
    def br(my_card, pub, h1, h2, contrib, opp_w):
        rnd = 0 if pub is None else 1
        seq = h1 if rnd == 0 else h2
        mass = sum(opp_w.values())
        if mass == 0:
            return 0.0
        if seq and seq[-1] == "f":
            folder = (len(seq) - 1) % 2
            return (-contrib[me] if folder == me else contrib[1 - me]) * mass
        if round_over(seq):
            if rnd == 0:
                total = 0.0
                for p in range(6):
                    if p == my_card:
                        continue
                    w2 = {o: w / 4 for o, w in opp_w.items() if o != p}
                    total += br(my_card, p, h1, "", contrib, w2)
                return total
            total = 0.0
            for o, w in opp_w.items():
                c0, c1 = (my_card, o) if me == 0 else (o, my_card)
                s = showdown(c0, c1, pub, rule) * (1 if me == 0 else -1)
                total += w * (contrib[1 - me] if s > 0 else (-contrib[me] if s < 0 else 0.0))
            return total

        player = len(seq) % 2
        actions = legal_actions(seq)
        children = []
        for i, a in enumerate(actions):
            c = apply_action(contrib, player, a, BET_SIZE[rnd])
            children.append((i, h1 + a if rnd == 0 else h1, h2 + a if rnd == 1 else h2, c))

        if player == me:                                   # pick the single best action
            return max(br(my_card, pub, nh1, nh2, c, opp_w) for i, nh1, nh2, c in children)
        total = 0.0                                        # opponent mixes by its policy
        for i, nh1, nh2, c in children:
            w2 = {o: w * policy[infoset_key(o, pub, h1, h2)][i] for o, w in opp_w.items()}
            total += br(my_card, pub, nh1, nh2, c, w2)
        return total

    total = 0.0
    for my_card in range(6):
        opp_w = {o: 1 / 5 for o in range(6) if o != my_card}
        total += br(my_card, None, "", "", [1, 1], opp_w) / 6
    return total


def exploitability(policy, rule):
    """Average over both seats of what a best response wins. 0 at a Nash equilibrium."""
    return (best_response_value(policy, 0, rule) + best_response_value(policy, 1, rule)) / 2


# ---------------------------------------------------------------- running

def run(rule, iterations):
    solver = LeducCFR(rule)
    checkpoints = {int(round(10 ** (k / 8))) for k in range(0, 8 * 7)} | {iterations}
    history = []
    start = time.time()
    for t in range(1, iterations + 1):
        solver.iterate()
        if t in checkpoints:
            policy = solver.average_policy()
            v = expected_value(policy, rule)
            e = exploitability(policy, rule)
            history.append((t, v, e))
            print(f"[{rule}] iter {t:>7}  P1 value {v:+.5f}  exploitability {e:.6f}"
                  f"  ({time.time() - start:.0f}s)")
    policy = solver.average_policy()
    print(f"[{rule}] information sets: {len(policy)}")
    return policy, history


def print_round1(policy):
    print("  Round 1 average strategy (action: probability):")
    for key in sorted((k for k in policy if "/" not in k), key=lambda k: (len(k), k)):
        hist = key.split(":")[1]
        acts = legal_actions(hist)
        who = "P1" if len(hist) % 2 == 0 else "P2"
        probs = "  ".join(f"{a}={p:.2f}" for a, p in zip(acts, policy[key]))
        print(f"    {who} {key:<8} {probs}")


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for rule, (_, hist) in results.items():
        ts = [h[0] for h in hist]
        es = [h[2] for h in hist]
        label = "lowball Leduc" if rule == "low" else "standard Leduc"
        ax.loglog(ts, es, marker="o", ms=3, label=label)
    first = next(iter(results.values()))[1]
    ts = [h[0] for h in first]
    c = first[0][2] * ts[0] ** 0.5
    ax.loglog(ts, [c / t ** 0.5 for t in ts], "--", color="gray", label=r"reference $\propto 1/\sqrt{T}$")
    ax.set_xlabel("iterations T")
    ax.set_ylabel("exploitability (chips per hand)")
    ax.set_title("Leduc-style games: CFR convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/leduc_exploitability.png", dpi=200)
    print("Saved figures/leduc_exploitability.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--rule", choices=["low", "high", "both"], default="both")
    args = ap.parse_args()
    rules = ["low", "high"] if args.rule == "both" else [args.rule]

    results = {}
    os.makedirs("results", exist_ok=True)
    for rule in rules:
        policy, hist = run(rule, args.iters)
        results[rule] = (policy, hist)
        with open(f"results/leduc_{rule}_strategy.json", "w") as f:
            json.dump({"rule": rule, "iterations": args.iters,
                       "history": hist, "policy": policy}, f, indent=1)
        print(f"\n[{rule}] final P1 value {hist[-1][1]:+.5f}, exploitability {hist[-1][2]:.6f}")
        if rule == "high":
            print("  (published value of standard Leduc for player 1: about -0.0856)")
        print_round1(policy)
        print()
    plot(results)


if __name__ == "__main__":
    main()
