# Connect 4 Lab

Minimax, alpha-beta, Monte Carlo Tree Search and an exact solver for Connect 4, compared against perfect play.
CSE 352 (Artificial Intelligence) final project, Stony Brook University, Fall 2026.

**Live demo:** https://sahir-z.github.io/connect4/

![The web app mid-game: evaluation bar, exact value of each column, and the engine panel](docs/screenshot.png)

## The question

How do deterministic search and random sampling compare at Connect 4, and how close does each get to perfect play?
Most comparisons only play the agents against each other. This project also uses an exact solver as ground truth,
so every move can be graded: did it keep the game-theoretic result, and was it a best move?

## The players

| Player | Idea |
|---|---|
| Minimax | Look *d* moves ahead and score the leaves with a heuristic (69 four-cell windows plus a center bonus). |
| Alpha-beta | Same move as minimax, but skips branches that cannot change the result. Center columns are tried first. |
| MCTS | Select with UCT, expand, finish the game with random moves, back-propagate. No heuristic. |
| Solver: bitboards, negamax with null-window search, move ordering, transposition table. Uses a 12-disc opening book (4.2 million exact positions by Markus Thill, MIT license, `book_12ply_distances.dat`) so it is exact from the first move; without the book file it falls back to iterative-deepening search for the opening. |

All players share one interface, `agent(board, player) -> column`, so any two can play each other.

## Results

![Move quality against the exact solver](docs/accuracy.png)

- Alpha-beta with center-first ordering searches **19x fewer nodes** than minimax at depth 5 and picks the same move.
- Even depth-1 search keeps the game result in **93%** of positions (random play: 62.5%). Most blunders are one-move threats.
- MCTS goes from **4% to 83%** against alpha-beta depth 3 as rollouts grow from 50 to 4,000.
- In a round-robin of 8 players (448 games, Elo ratings) the Perfect player ranks first, and MCTS with 3,000 rollouts is about as strong as alpha-beta depth 4-6.
- Move ordering and the transposition table make the solver at least **97x** faster.

![Elo ratings from the round-robin tournament](docs/elo.png)

Full numbers are in `results/analysis.json` and `results/results.json`, and in the Analysis tab of the site.
Experiments are seeded, so reruns reproduce them.

## Run it

```
python play.py            # web app at http://localhost:8352, with the Python AIs available
python play.py --text     # play in the terminal
python experiments.py     # node counts, strength vs random, head-to-head, heuristic tweaks
python analysis.py        # accuracy vs the solver, tournament + Elo, MCTS sweeps, ablations (~10 min)
python build_frontend.py  # rebuild index.html with the latest results and engine
python test_connect4.py && python test_ai.py && python test_solver.py
```

Needs Python 3; matplotlib is needed for the charts. The C engine (`engine/solver.c`) is optional and makes the
Python solver about 100x faster; build instructions are in `engine/BUILD.md`. `index.html` already contains it
compiled to WebAssembly.

## Files

| File | What it is |
|---|---|
| `connect4.py` | Board, moves, win detection |
| `ai.py` | Heuristic, minimax, alpha-beta, MCTS |
| `solver.py`, `bitboard.py` | Exact solver in plain Python |
| `engine/solver.c` | The same solver in C, plus heuristic iterative deepening |
| `perfect.py`, `native.py` | Perfect player and the optional C bridge |
| `experiments.py`, `analysis.py` | Experiments and charts |
| `play.py` | Local server and text mode |
| `web/template.html`, `build_frontend.py` | Source of the web app; the build writes `index.html` |

## References

1. S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed., ch. 5.
2. D. Knuth and R. Moore, "An analysis of alpha-beta pruning," *Artificial Intelligence* 6(4), 1975.
3. L. Kocsis and C. Szepesvári, "Bandit based Monte-Carlo planning," ECML 2006.
4. V. Allis, *A Knowledge-based Approach of Connect-Four*, M.Sc. thesis, Vrije Universiteit Amsterdam, 1988.
5. P. Pons, [Solving Connect 4: how to build a perfect AI](http://blog.gamesolver.org/). The solver follows this tutorial's design.
6. J. Tromp, [John's Connect Four Playground](https://tromp.github.io/c4/c4.html).
7. A. Elo, *The Rating of Chessplayers, Past and Present*, 1978.

Built with help from Claude (Anthropic), an AI assistant, for parts of the code and the web page.


## Credits

Opening book: [bitbully-databases](https://github.com/MarkusThill/bitbully-databases) by Markus Thill, MIT license (see `LICENSE-bitbully-databases.txt`). I did not compute it. 
