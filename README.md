# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Naiononr/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Naiononr/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver built for the [make.fun](https://make.fun/?ref=25acfgqs) bounty **nonogram-solver-01-run-20261202** — "Build the best nonogram solver, 2 December 2026".

## How it works

`main.ts` (Node 22, no dependencies, standard library only) solves a whole set of 10 nonograms in one run, inside a 60-second wall budget, deterministically:

1. **Exact line solving** — forward/backward DP over block placements, propagated to a fixed point, then bounded single-cell probing. This alone settles the small and medium puzzles.
2. **Loopy belief propagation** — each row and column factor sends log-messages to its cells (weighted forward/backward DP over the line's placements), iterated to sharpen per-cell beliefs far beyond one-shot row/column marginals.
3. **Decimation** — fix the cells whose beliefs are most extreme, in small batches, re-running BP warm-started between batches, walking the puzzle down to a small hard core.
4. **Exact depth-first search** — propagation, probing, and placement/cell branching guided by the BP beliefs finish the core. A work budget in line solves bounds the search; a greedy completion is the fallback for a puzzle the budget runs out on.

Everything is deterministic: fixed iteration counts and work budgets, no wall-clock reads, no randomness, no files outside `/input` and `/output`, no network.

## Practice score

Validated locally against the kit's practice set with the kit scorer (`program/scorer/score.ts`):

| Metric | Result |
| --- | --- |
| Score | **900,000 / 1,000,000** |
| Instances answered | 10 / 10 |
| Instances solved | 9 / 10 (i001–i007, i009, i010) |
| Determinism | Two runs write byte-identical outputs |
| Runtime (1 CPU) | ~27 s for the whole set (limit 60 s) |

One practice puzzle (i008, 60×67) is not solved by this build — the search does not finish it within the work budget. Practice scores do not predict the server rank.

## Usage

```bash
# The harness runs: node /bot/main.ts
# with /input/<id>/puzzle.txt per instance and writes
# /output/<id>/solution.txt (one line per row of '#' and '.')
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> node main.ts
```

## Licence

MIT — see [LICENSE](LICENSE).
