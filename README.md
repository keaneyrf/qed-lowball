# Game Theory Optimality in Deuce-to-Seven Lowball Hold'em

Code for Keaney Robinson-Foley's QED paper. Python 3 with numpy and matplotlib.
Written with the assistance of Claude Code (Anthropic).

| File | Purpose | Example run |
|---|---|---|
| `evaluator.py` | High and deuce-to-seven hand evaluation | |
| `tests/test_evaluator.py` | Six tests of the evaluator | `python -m unittest -v` |
| `kuhn_cfr.py` | CFR and exact exploitability for Kuhn poker | `python kuhn_cfr.py 100000` |
| `leduc_cfr.py` | CFR and best response for Leduc poker, high and lowball | `python leduc_cfr.py --iters 100000` |
| `full_game.py` | Monte Carlo CFR on the abstracted full game | `python full_game.py --rule low --hours 10` |
| `derive_ranges.py` | River ranges from the full-game strategy | `python derive_ranges.py --name wet` |
| `river_cfr.py` | Vectorized CFR and best response on river subgames | `python river_cfr.py --name wet --ranges solver --iters 20000` |
| `evaluate_full.py` | Playing tests of the full-game strategy | `python evaluate_full.py --game low` |

`results/` holds saved strategies and run logs; `figures/` holds the plots.
