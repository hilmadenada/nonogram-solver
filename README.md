# Nonogram solver — make.fun bounty entry

A from-scratch nonogram solver for make.fun's "Build the best nonogram
solver, 2 December 2026" bounty (competition `nonogram-solver-01-run-20261202`).

## How it works

- **Line solving**: exact forward/backward DP per line (O(k·L)) that writes
  every cell all clue-consistent placements agree on.
- **Propagation**: dirty-line queue to a fixed point, seeded with only the
  lines a change touches (so trial propagation is cheap).
- **Root probing**: full probing passes over every unknown cell (sound
  inference only, no guessing) before any branching — this is what
  collapses the 40–50-size puzzles.
- **Search**: depth-first over whole-line placements of the most
  constrained line (fewest consistent placements); each placement is
  trial-propagated, contradictions are eliminated, and the cells all
  surviving placements agree on are forced. Falls back to single-cell
  branching when a line has too many placements.
- **Deterministic**: the budget is counted in line solves, never wall-clock
  time, so two runs on the same set write identical bytes. No `Date`, no
  `Math.random`.

## Results (practice set)

Score **600,000 / 1,000,000** (6 of 10 puzzles solved, all 10 answered in
the required format) in ~14 s on this machine, inside the 60 s wall.
House baseline `line-guess 1.0.0` scores 200,000 on the same set.

The same 600,000 was reproduced on two independently drawn sets from the
kit's generator (setA, setB). The four 60–70-size puzzles are not solved:
after propagation ~99% of their cells are still unknown and probing barely
moves, so the search tree stays too large for the work budget.

## Run

```
node main.ts            # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories, and
`MAKEFUN_DEBUG=1` prints per-puzzle work to stderr. Node 22+.

## License

MIT — see LICENSE.
