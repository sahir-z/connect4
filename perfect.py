"""The Perfect player. Tries the exact solver first, and if the position is too
big to solve in time it falls back to a normal heuristic search (and says so).
"""
import time

import ai
import native
import solver
from bitboard import to_bitboards

CENTER = [3, 2, 4, 1, 5, 0, 6]
EXACT_BUDGET = 40_000_000       # max nodes for the C solver
HEUR_NODES = 3_000_000          # node limit for the fallback search
PY_EXACT_MIN_STONES = 28        # Python solver is only used late in the game


def pick_best(scores):
    """highest score, ties go to the column closest to the center"""
    best = None
    for col in scores:
        if best is None:
            best = col
        elif scores[col] > scores[best]:
            best = col
        elif scores[col] == scores[best] and CENTER.index(col) < CENTER.index(best):
            best = col
    return best


def analyse(board, player, budget=EXACT_BUDGET, heur_nodes=HEUR_NODES):
    """returns a dict: scores, exact, depth, nodes, seconds, best, stones"""
    start = time.time()
    stones = to_bitboards(board, player)[2]
    scores = None
    exact = False
    depth = None
    nodes = 0

    if native.available():
        scores = native.exact_scores(board, player, node_limit=budget)
        if scores is not None:
            exact = True
            nodes = native.nodes_searched()
        else:                                        # too many nodes, use heuristic search
            scores, depth, nodes = native.heuristic_scores(board, player, 42, node_limit=heur_nodes)
    elif stones >= PY_EXACT_MIN_STONES:              # no C library
        scores = solver.column_scores(board, player)
        exact = True

    if scores is None:                               # no C library and too early to solve
        scores = ai.column_scores(board, player, 5)
        depth = 5

    return {"scores": scores, "exact": exact, "depth": depth, "nodes": int(nodes),
            "seconds": round(time.time() - start, 3), "best": pick_best(scores),
            "stones": stones}


def perfect_agent(board, player):
    return analyse(board, player)["best"]


def describe(result):
    best = result["best"]
    if result["exact"]:
        meaning = solver.describe(result["scores"][best], result["stones"])
        return "Perfect: column %d, %s (exact, %d nodes, %.2fs)" % (
            best + 1, meaning, result["nodes"], result["seconds"])
    return "Perfect: column %d, heuristic search to depth %s (%d nodes, %.2fs)" % (
        best + 1, result["depth"], result["nodes"], result["seconds"])
