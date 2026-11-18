# QED Lowball Hold'em Solver — project notes

Keaney Robinson-Foley, Kaleidoscopes of Advanced Math (KAM). Class project (not entering the QED
competition; using its paper guidelines: ~10 pages incl. bibliography and figures).
**Rough draft of the whole paper due Thursday 2026-11-19 (night).**

## Research question
What does a game-theory-optimal (Nash equilibrium) strategy look like in heads-up fixed-limit
deuce-to-seven lowball Texas hold'em, and how closely can a laptop-scale CFR solver approximate it?

## Decisions
- **Hand ranking: casino deuce-to-seven.** Aces always high; A-5-4-3-2 is ace-high (not a straight).
  Straights/flushes/pairs count against you. Best hand 7-5-4-3-2 mixed suits. Low hand = the
  lowest of the 21 five-card combinations of 7 cards. (The *high* evaluator used for comparison
  does count A-5-4-3-2 as a straight.)
- **Mini game showdown:** pairing the public card loses; otherwise the lowest card wins (J is
  lowest in the J/Q/K deck); same rank splits.
- No solver libraries (OpenSpiel etc.). numpy + matplotlib are fine.
- CFR code credits Neller & Lanctot (2013) and Claude-assisted code in file headers.

## Files
| File | What |
|---|---|
| `evaluator.py` | 2-7 lowball + high-poker evaluator |
| `tests/test_evaluator.py` | `python -m unittest -v` (6 tests, all pass) |
| `kuhn_cfr.py` | Stage 1. `python kuhn_cfr.py [iters]` |
| `leduc_cfr.py` | Stage 2. `python leduc_cfr.py --iters 20000 --rule both` |
| `figures/` | plots; `results/` saved strategies (JSON) and run logs |

## Results so far
**Kuhn (100k iterations, ~6 s):** P1 value −0.05555 (theory −1/18 = −0.05556); exploitability
0.00068; all 12 info sets match the known equilibrium family (α ≈ 0.205). Slope ≈ −0.54 vs the
1/√T guarantee.

**Leduc-style (20k iterations, ~4.5 min each):** 288 info sets.
| | lowball | standard Leduc (validation) |
|---|---|---|
| P1 value | −0.0550 | −0.0870 (published ≈ −0.0856; gap < remaining exploitability) |
| exploitability @1k / @20k | 0.022 / 0.0031 | 0.040 / 0.0073 |

Both beat the 1/√T rate (lowball slope ≈ −0.65). Strategy differences (round 1, P1 opening bet
rate J/Q/K): lowball 33%/9%/10%, standard 8%/73%/76%. In lowball P1 slow-plays J (checks 67%,
then check-raises 82%); J is not a lock because the board can pair it (pair loses).
Treat probabilities < ~5% as noise.

## Stage 3 results (2026-11-17)
River subgames, 20k iterations each (~72 s), exploitability ~0.01-0.02% of pot.
- `river_cfr.py --ranges uniform`: low vs high strategies nearly identical once hands are sorted by
  strength (with uniform ranges only the ORDER of hands matters, plus ties/blockers). Paper point.
- `river_cfr.py --ranges realistic`: hand-picked ranges (`realistic_weight()`), 542/534 low hands vs
  352/359 high hands in range. Figures: `figures/river_*_realistic_*`.

## Abstracted full-game solver (`full_game.py`) — RUNNING OVERNIGHT
Started 2026-11-17 22:44 as detached Windows processes (10 h each, lowball + high).
External-sampling MCCFR; preflop = 169 exact hand classes; flop/turn/river = 10 hand-strength buckets
(imperfect recall). ~570 iterations/s, ~64k information sets. Checkpoints every 20 min to
`results/full_{low,high}_policy.pkl`; progress in `results/full_{low,high}_run.log`.
Lookup tables cached in `cache/tables.npz` (gitignored, rebuilt automatically, ~20 s); verified 0
mismatches vs `evaluator.py`. Early sanity: lowball SB folds AA/KK/AKs, raises 72o.

TODO next: `derive_ranges.py` — for a fixed board, each of the 1,081 hands' probability of following
the line SB raise/BB call, then check-bet-call on flop and turn (pot = 20, matches the river solver).
River ranges differ by seat, so `RiverGame` needs separate w0 (BB) and w1 (SB).

## Next steps
1. **Stage 3: river subgames** (numpy, vectorized). Proposed: pot 20, bet 4, bet + one raise,
   ranges = all 1,081 non-board hands. Board A (dry) 2c 4d 7s 9h Kc; Board B (wet) 3s 4s 5d 8s Qh.
   Solve under lowball AND high ranking; compare bet/bluff/call/fold.
2. Stage 4: analysis + proof that no relabeling turns lowball hold'em into regular hold'em.
3. Paper draft (abstract, intro/history, rules, game theory, methods, results, conclusion, bib).

## Known corrections for the status report
- Limit hold'em has **3.19 × 10^14** decision points (report says 3.9).
- Heads-up *limit* hold'em is essentially weakly solved (Cepheus); no-limit is not solved.
- Lowball isn't "rankings flip-flopped": A-5 exception, and players keep different 5 cards.
- 5-6 vs KK example: say "neither hand makes a flush" (use 2c 3d 4s 8h 9h, 5s 6d vs Kc Kd).
