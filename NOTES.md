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

## Abstracted full-game solver (`full_game.py`) — DONE
Ran 2026-11-17 22:44 → 2026-11-18 08:44 (10 h each). External-sampling MCCFR; preflop = 169 exact
classes; flop/turn/river = 10 hand-strength buckets (imperfect recall). Lowball 21.9M hands, high
19.9M; ~65k information sets each; preflop strategy change per 20 min ≈ 0.001 at the end.
Policies: `results/full_{low,high}_policy.pkl`. Fast lookup table checked:
0 mismatches vs `evaluator.py`.
Preflop (SB first action, averaged over all hands): lowball fold 19% / limp 65% / raise 16%;
high fold 19% / limp 5% / raise 76%. Lowball SB folds AA/KK/AKs, raises 72o ~77%, mostly limps 75o.

## Solver-derived river ranges (`derive_ranges.py`)
Simulates 20k hands with the full-game strategy, takes each game's MOST COMMON line to the river,
then weights each of the 1,081 hands by the probability of taking its own actions on that line.
- lowball: `cc/cc/cc/` (limp, check, checked down) = 44.5% of river hands; river pot 4.
- high: `rrc/rc/rc/` (raise, 3-bet, call; BB bets flop & turn, SB calls) = 17.7%; river pot 24.
(First attempt used `rc/crc/crc/` for both: rare in lowball, gave ~20-hand ranges; discarded.)

River results with these ranges (20k iterations, exploitability ≤ 0.04% of pot):
| board | rule | P1 (BB) value | pot |
|---|---|---|---|
| dry | low | −0.50 | 4 |
| dry | high | +2.87 | 24 |
| wet | low | −0.55 | 4 |
| wet | high | +1.35 | 24 |
Figures: `figures/river_{dry,wet}_solver_{low,high}_strategy.png`. Strategy summaries are
reach-weighted (hands actually held at each spot); unreached spots are omitted.
Caveat: everything from the full game is for the ABSTRACTED game.

## Final runs (2026-11-18) — all done
- River, 5 boards (dry, wet, paired, broadway, flush), solver ranges, cap 2 and cap 4.
  BB value low / high (cap 2): dry -0.50/+2.87, wet -0.55/+1.35, paired -0.57/+4.59,
  broadway -0.58/+8.90, flush -0.84/+1.88. Cap 4 changes values by <= 0.06. Exploitability <= 0.05% pot.
- Leduc 100k iters: low P1 -0.05505 (expl 0.0013); high P1 -0.08618 (expl 0.0028; published -0.0856).
- evaluate_full.py, 20,000 hands/match (bb/100, +/- 95% CI):
  low solver: vs call +50±4, vs raise +32±7, vs random +47±4, vs itself -3±4, vs high solver +59±5.
  high solver: vs call +56±7, vs raise +47±11, vs random +80±5, vs itself -1±7, vs low solver +123±5.
- Seed 1 (10 h each) vs seed 0, combo-weighted preflop aggregates:
  low SB open f/c/r .19/.65/.16 vs .20/.67/.13; high .19/.05/.76 vs .19/.06/.75.
  BB vs raise and BB after limp agree within ~1.5 points. Individual info sets differ more
  (median max-prob gap 0.04 preflop, 0.26 river): aggregates are stable, fine details are noisy.

## Next steps
1. Stage 3 code + runs are done (see above). Remaining: interpret the strategy plots for the paper.
2. Stage 4: analysis + proof that no relabeling turns lowball hold'em into regular hold'em.
3. Paper draft (abstract, intro/history, rules, game theory, methods, results, conclusion, bib).

## Known corrections for the status report
- Limit hold'em has **3.19 × 10^14** decision points (report says 3.9).
- Heads-up *limit* hold'em is essentially weakly solved (Cepheus); no-limit is not solved.
- Lowball isn't "rankings flip-flopped": A-5 exception, and players keep different 5 cards.
- 5-6 vs KK example: say "neither hand makes a flush" (use 2c 3d 4s 8h 9h, 5s 6d vs Kc Kd).
