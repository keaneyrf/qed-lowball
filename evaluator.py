"""
Hand evaluator for high poker and for this project's lowball variant.

Card encoding: a card is an int 0..51.
    rank = card // 4   (0 = deuce, 1 = trey, ..., 8 = ten, 9 = J, 10 = Q, 11 = K, 12 = A)
    suit = card % 4

Two rankings:
  HIGH poker (standard): A-2-3-4-5 is a straight (the "wheel"; the ace plays low).
  LOWBALL (casino deuce-to-seven): aces are ALWAYS high, so A-5-4-3-2 is NOT a
  straight; it is just "ace-high, no pair". Otherwise the lowball ranking is the
  high ranking turned upside down (pairs, straights and flushes all hurt you).

So for lowball we score 5 cards with the high-poker scorer but with wheel=False,
and the LOWER score is the better low hand.

Also NOT a simple reversal: from 7 cards, the high player keeps the BEST of the
21 five-card combinations, while the low player keeps the WORST (by high
ranking). Those are usually different 5 cards, so who wins can differ.
"""
from itertools import combinations

RANKS = "23456789TJQKA"
SUITS = "cdhs"

# Hand categories for HIGH poker, weakest to strongest.
HIGH_CARD, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ["high card", "pair", "two pair", "three of a kind", "straight",
                  "flush", "full house", "four of a kind", "straight flush"]


def card(text):
    """'7s' -> int. Ranks: 2-9,T,J,Q,K,A. Suits: c,d,h,s."""
    return RANKS.index(text[0].upper()) * 4 + SUITS.index(text[1].lower())


def cards(text):
    """'7s 5d 4c' -> [ints]."""
    return [card(t) for t in text.split()]


def high_rank5(hand, wheel=True):
    """
    Score exactly 5 cards under standard HIGH poker.
    wheel=True  -> A-5-4-3-2 counts as a straight (normal high poker).
    wheel=False -> it does not (aces always high, as in deuce-to-seven).
    Returns a tuple; a BIGGER tuple is a BETTER high hand.
    Python compares tuples left to right, so the category is compared first,
    then the tie-breaking ranks.
    """
    ranks = sorted((c // 4 for c in hand), reverse=True)
    suits = [c % 4 for c in hand]

    # Count how many of each rank, then order ranks by (count, rank):
    # e.g. K K 7 7 2 -> [K, 7, 2] with counts [2, 2, 1].
    counts = {r: ranks.count(r) for r in set(ranks)}
    order = sorted(counts, key=lambda r: (counts[r], r), reverse=True)
    shape = sorted(counts.values(), reverse=True)

    is_flush = len(set(suits)) == 1
    is_straight = False
    straight_top = None
    if len(counts) == 5:
        if ranks[0] - ranks[4] == 4:          # five consecutive ranks
            is_straight, straight_top = True, ranks[0]
        elif wheel and ranks == [12, 3, 2, 1, 0]:   # A-5-4-3-2, ace playing low
            is_straight, straight_top = True, 3   # its top card is the 5

    if is_straight and is_flush:
        return (STRAIGHT_FLUSH, straight_top)
    if shape == [4, 1]:
        return (QUADS, *order)
    if shape == [3, 2]:
        return (FULL_HOUSE, *order)
    if is_flush:
        return (FLUSH, *ranks)
    if is_straight:
        return (STRAIGHT, straight_top)
    if shape == [3, 1, 1]:
        return (TRIPS, *order)
    if shape == [2, 2, 1]:
        return (TWO_PAIR, *order)
    if shape == [2, 1, 1, 1]:
        return (PAIR, *order)
    return (HIGH_CARD, *ranks)


def high_value(seven):
    """Best high hand from 7 cards = the MAX over the 21 five-card combinations."""
    return max(high_rank5(c) for c in combinations(seven, 5))


def low_value(seven):
    """
    Lowball hand from 7 cards = the MIN (by high ranking) over the 21 combinations.
    Aces are always high (wheel=False). A SMALLER value is a BETTER low hand.
    """
    return min(high_rank5(c, wheel=False) for c in combinations(seven, 5))


def low_winner(hole1, hole2, board):
    """Lowball showdown: +1 if player 1 wins, -1 if player 2 wins, 0 for a split."""
    a, b = low_value(hole1 + board), low_value(hole2 + board)
    return (a < b) - (a > b)


def high_winner(hole1, hole2, board):
    """High-poker showdown: +1 if player 1 wins, -1 if player 2 wins, 0 for a split."""
    a, b = high_value(hole1 + board), high_value(hole2 + board)
    return (a > b) - (a < b)


def describe(value):
    """Human-readable name for a score tuple, e.g. 'high card 8-5-4-3-2'."""
    names = "-".join(RANKS[r] for r in value[1:])
    return f"{CATEGORY_NAMES[value[0]]} {names}"
