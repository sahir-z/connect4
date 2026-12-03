"""Experiments for the report.   python experiments.py          (full, a few minutes)
                                 python experiments.py --quick  (small, about a minute)

Writes everything to the results/ folder: results.json, summary.txt and PNG charts.
All randomness is seeded, so you get the same numbers every time you run it.
"""
import json
import os
import random
import statistics
import sys
import time

import ai
from ai import search_root, mcts, make_agent, landing_row, wins_from
from connect4 import (new_board, legal_moves, drop, is_full, other, random_agent, P1, P2)

QUICK = "--quick" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
SEED = 2026


# helpers
def random_position(plies, rng):
    """A random position after `plies` moves in which nobody has won yet."""
    while True:
        b, p, ok = new_board(), P1, True
        for _ in range(plies):
            col = rng.choice(legal_moves(b))
            r = landing_row(b, col)
            b = drop(b, col, p)
            if wins_from(b, r, col):
                ok = False
                break
            p = other(p)
        if ok:
            return b, p


def play_from(board, player, agent1, agent2):
    """Finish a game from a given position. agent1 plays P1, agent2 plays P2.
    Returns 1, 2 or 0 (draw)."""
    agents = {P1: agent1, P2: agent2}
    while True:
        col = agents[player](board, player)
        r = landing_row(board, col)
        board = drop(board, col, player)
        if wins_from(board, r, col):
            return player
        if is_full(board):
            return 0
        player = other(player)


def match(agent_a, agent_b, n_openings, seed):
    """agent_a vs agent_b. Each random 4-move opening is played twice, once with each
    agent going first, so neither side gets an unfair advantage. Returns (a_wins, b_wins, draws)."""
    rng = random.Random(seed)
    a = b = d = 0
    for _ in range(n_openings):
        board, player = random_position(4, rng)
        for a_is_p1 in (True, False):
            res = play_from(board, player, agent_a if a_is_p1 else agent_b,
                            agent_b if a_is_p1 else agent_a)
            if res == 0:
                d += 1
            elif (res == P1) == a_is_p1:
                a += 1
            else:
                b += 1
    return a, b, d


def mcts_agent(iterations, c=1.4):
    return lambda board, player: mcts(board, player, iterations, c)[0]


def with_weights(agent, weights):
    """Run `agent` with a different heuristic (temporarily swaps ai.HEURISTIC)."""
    def wrapped(board, player):
        saved = dict(ai.HEURISTIC)
        ai.HEURISTIC.update(weights)
        try:
            return agent(board, player)
        finally:
            ai.HEURISTIC.clear()
            ai.HEURISTIC.update(saved)
    return wrapped


results = {}
lines = []


def say(text=""):
    print(text)
    lines.append(text)


# Experiment 1: how many nodes does each search look at?
def exp_nodes():
    say("EXPERIMENT 1: nodes searched (average over %d random mid-game positions)" % N_POS)
    rng = random.Random(SEED)
    positions = [random_position(8, rng) for _ in range(N_POS)]
    methods = [("minimax", False, False), ("minimax + ordering", False, True),
               ("alpha-beta", True, False), ("alpha-beta + ordering", True, True)]
    depths = list(range(1, MAX_DEPTH_AB + 1))
    table = {name: {} for name, _, _ in methods}
    for depth in depths:
        for name, pruning, ordering in methods:
            if not pruning and depth > MAX_DEPTH_MM:
                continue
            nodes = []
            for board, player in positions:
                nodes.append(search_root(board, player, depth, pruning, ordering)[2])
            table[name][depth] = statistics.mean(nodes)
        # all four methods must agree on the best SCORE (pruning must not change the answer)
        for board, player in positions:
            scores = {search_root(board, player, depth, p, o)[1] for _, p, o in methods
                      if p or depth <= MAX_DEPTH_MM}
            assert len(scores) == 1, ("methods disagree!", depth, scores)
    say("(all methods returned the same best score on every position and depth)")
    header = "depth " + "".join("%24s" % name for name, _, _ in methods)
    say(header)
    for depth in depths:
        row = "%5d " % depth
        for name, _, _ in methods:
            v = table[name].get(depth)
            row += "%24s" % ("-" if v is None else "{:,.0f}".format(v))
        say(row)
    say()
    say("reduction in nodes vs plain minimax:")
    for depth in range(2, MAX_DEPTH_MM + 1):
        base = table["minimax"][depth]
        say("  depth %d: alpha-beta %.1fx fewer, alpha-beta + ordering %.1fx fewer" % (
            depth, base / table["alpha-beta"][depth], base / table["alpha-beta + ordering"][depth]))
    say()
    results["nodes"] = {n: {str(d): v for d, v in t.items()} for n, t in table.items()}


# Experiment 2: strength against a random player
def exp_vs_random():
    say("EXPERIMENT 2: win rate against a random player (%d games each, openings alternate sides)" % (2 * N_OPEN))
    out = {}
    for depth in (1, 2, 3, 4, 5):
        w, l, d = match(make_agent("alphabeta", depth=depth), random_agent, N_OPEN, SEED + depth)
        out["alpha-beta depth %d" % depth] = (w, l, d)
        say("  alpha-beta depth %d : %d won, %d lost, %d drawn" % (depth, w, l, d))
    for iters in (10, 50, 200, 1000, 3000):
        t = time.time()
        w, l, d = match(mcts_agent(iters), random_agent, N_OPEN, SEED + 100 + iters)
        out["MCTS %d rollouts" % iters] = (w, l, d)
        say("  MCTS %5d rollouts: %d won, %d lost, %d drawn   (%.0fs)" % (iters, w, l, d, time.time() - t))
    say()
    results["vs_random"] = out


# Experiment 3: head to head
def exp_head_to_head():
    say("EXPERIMENT 3: head to head (%d games each)" % (2 * N_OPEN))
    out = {}
    pairs = [("MCTS 1000 rollouts", mcts_agent(1000), "alpha-beta depth 2", make_agent("alphabeta", depth=2)),
             ("MCTS 1000 rollouts", mcts_agent(1000), "alpha-beta depth 4", make_agent("alphabeta", depth=4)),
             ("MCTS 3000 rollouts", mcts_agent(3000), "alpha-beta depth 4", make_agent("alphabeta", depth=4)),
             ("alpha-beta depth 4", make_agent("alphabeta", depth=4), "alpha-beta depth 2", make_agent("alphabeta", depth=2))]
    for i, (na, ag_a, nb, ag_b) in enumerate(pairs):
        w, l, d = match(ag_a, ag_b, N_OPEN, SEED + 200 + i)
        out["%s vs %s" % (na, nb)] = (w, l, d)
        say("  %s vs %s: %d - %d (draws %d)" % (na, nb, w, l, d))
    say()
    results["head_to_head"] = out


# Experiment 4: tweaks (heuristic weights, MCTS exploration constant)
def exp_tweaks():
    say("EXPERIMENT 4: tweaks, each against the default alpha-beta depth 4 (%d games each)" % (2 * N_OPEN))
    out = {}
    default = make_agent("alphabeta", depth=4)
    variants = {"no center bonus": {"center": 0}, "no 'two in a row' score": {"two": 0},
                "weak blocking (block=1)": {"block": 1}, "threats only (center=0, two=0)": {"center": 0, "two": 0}}
    for i, (name, weights) in enumerate(variants.items()):
        w, l, d = match(with_weights(make_agent("alphabeta", depth=4), weights), default, N_OPEN, SEED + 300 + i)
        out["heuristic: " + name] = (w, l, d)
        say("  heuristic '%s' vs default: %d - %d (draws %d)" % (name, w, l, d))
    say("  MCTS exploration constant c (500 rollouts each) vs alpha-beta depth 3:")
    for c in (0.3, 1.4, 3.0):
        w, l, d = match(mcts_agent(500, c), make_agent("alphabeta", depth=3), N_OPEN, SEED + 400)
        out["MCTS c=%.1f vs alpha-beta depth 3" % c] = (w, l, d)
        say("    c = %.1f: MCTS won %d, lost %d, drew %d" % (c, w, l, d))
    say()
    results["tweaks"] = out


# Charts
def charts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, series in results["nodes"].items():
        xs = sorted(int(d) for d in series)
        ax.plot(xs, [series[str(x)] for x in xs], marker="o", label=name)
    ax.set_yscale("log")
    ax.set_xlabel("search depth (moves looked ahead)")
    ax.set_ylabel("average nodes searched (log scale)")
    ax.set_title("Pruning and move ordering reduce the search")
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "nodes_vs_depth.png"), dpi=150)
    plt.close(fig)

    names = list(results["vs_random"])
    rates = [100 * (v[0] + 0.5 * v[2]) / sum(v) for v in results["vs_random"].values()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(range(len(names)), rates, color=["#2f5bd8"] * 5 + ["#e5484d"] * 5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel("score vs random player (%)  (win = 1, draw = 0.5)")
    ax.set_ylim(0, 105)
    ax.set_title("Strength against a random player")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "strength_vs_random.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    if QUICK:
        N_POS, MAX_DEPTH_MM, MAX_DEPTH_AB, N_OPEN = 4, 4, 6, 5
    else:
        N_POS, MAX_DEPTH_MM, MAX_DEPTH_AB, N_OPEN = 10, 5, 7, 20
    start = time.time()
    exp_nodes()
    exp_vs_random()
    exp_head_to_head()
    exp_tweaks()
    charts()
    say("finished in %.0f seconds" % (time.time() - start))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
