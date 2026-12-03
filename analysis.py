"""Deeper analysis for the report.   python analysis.py [--quick]

Uses the EXACT solver as ground truth, which the earlier experiments did not have:
  A. accuracy   - how often does each agent play a move that keeps the game-theoretic result?
  B. tournament - round-robin with random openings, ranked with Elo
  C. MCTS       - win rate vs rollouts and vs the exploration constant c
  D. heuristic  - are the evaluation weights any good? (vs variants)
  E. solver     - what do move ordering and the transposition table buy the exact solver?
Writes results/analysis.json and PNG charts. Seeded, so reruns give the same positions/openings.
"""
import json, math, os, random, sys, time
from multiprocessing import Pool

import ai, perfect, solver, native
import connect4 as c
from ai import landing_row, wins_from

QUICK = "--quick" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


def agent(name):
    kind, _, arg = name.partition(":")
    if kind == "random": return c.random_agent
    if kind == "ab": return ai.make_agent("alphabeta", depth=int(arg))
    if kind == "mcts": return ai.make_agent("mcts", iterations=int(arg))
    if kind == "perfect":
        return lambda b, p: perfect.analyse(b, p, budget=2_000_000, heur_nodes=200_000)["best"]
    raise ValueError(name)


def random_position(plies, rng):
    while True:
        b, p, ok = c.new_board(), c.P1, True
        for _ in range(plies):
            col = rng.choice(c.legal_moves(b)); r = landing_row(b, col); b = c.drop(b, col, p)
            if wins_from(b, r, col): ok = False; break
            p = c.other(p)
        if ok: return b, p


def play_from(board, player, a1, a2):
    ag = {c.P1: a1, c.P2: a2}
    while True:
        col = ag[player](board, player); r = landing_row(board, col); board = c.drop(board, col, player)
        if wins_from(board, r, col): return player
        if c.is_full(board): return 0
        player = c.other(player)


def game(job):
    """job = (nameA, nameB, opening_seed, a_first) -> score for A (1 win, .5 draw, 0 loss)."""
    na, nb, seed, a_first = job
    rng = random.Random(seed)
    b, p = random_position(4, rng)                       # same opening, played from both sides
    A, B = agent(na), agent(nb)
    a_is = c.P1 if (p == c.P1) == a_first else c.P2
    w = play_from(b, p, A if a_is == c.P1 else B, B if a_is == c.P1 else A)
    return 0.5 if w == 0 else (1.0 if w == a_is else 0.0)


def pair_score(pool, na, nb, openings, seed0):
    jobs = [(na, nb, seed0 + i, f) for i in range(openings) for f in (True, False)]
    r = pool.map(game, jobs)
    return sum(r), len(r)


# A. accuracy vs exact solver
def acc_job(args):
    names, plies, seed = args
    rng = random.Random(seed)
    b, p = random_position(plies, rng)
    truth = native.exact_scores(b, p, node_limit=30_000_000)
    if truth is None: return None
    best = max(truth.values()); sg = lambda v: (v > 0) - (v < 0)
    out = {}
    for n in names:
        col = agent(n)(b, p)
        out[n] = (sg(truth[col]) == sg(best), truth[col] == best)
    return out


def exp_accuracy(pool):
    names = ["random", "ab:1", "ab:2", "ab:3", "ab:4", "ab:6", "mcts:100", "mcts:1000", "mcts:5000", "perfect"]
    n = 40 if QUICK else 160
    jobs = [(names, 14 + (i * 17) % 19, 1000 + i) for i in range(n)]    # 14..32 stones
    rows = [r for r in pool.map(acc_job, jobs, chunksize=2) if r]
    res = {nm: {"keeps_result": round(100 * sum(r[nm][0] for r in rows) / len(rows), 1),
                "best_move": round(100 * sum(r[nm][1] for r in rows) / len(rows), 1)} for nm in names}
    return {"positions": len(rows), "agents": res}


# B. tournament + Elo
def fit_elo(names, results):
    """results[(i,j)] = (points_i, games). Logistic fit by gradient ascent, anchored at random = 0."""
    r = {n: 0.0 for n in names}
    for _ in range(4000):
        g = {n: 0.0 for n in names}
        for (a, b), (pts, k) in results.items():
            e = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
            g[a] += pts - k * e; g[b] -= pts - k * e
        for n in names: r[n] += 2.0 * g[n]
    base = r[names[0]]
    return {n: round(r[n] - base) for n in names}


def exp_tournament(pool):
    names = ["random", "ab:1", "ab:2", "ab:4", "ab:6", "mcts:300", "mcts:3000", "perfect"]
    openings = 3 if QUICK else 8
    results, table = {}, {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pts, k = pair_score(pool, a, b, openings, 5000 + 31 * i)
            results[(a, b)] = (pts, k); table[a + " vs " + b] = [pts, k]
    return {"games_per_pair": 2 * openings, "elo": fit_elo(names, results), "pairs": table}


# C. MCTS sweeps
def exp_mcts(pool):
    n = 6 if QUICK else 12
    rollouts = {}
    for it in (50, 200, 1000, 4000):
        pts, k = pair_score(pool, "mcts:%d" % it, "ab:3", n, 7000); rollouts[it] = round(100 * pts / k)
    cs = {}
    for cc in (0.3, 0.7, 1.4, 2.5):
        ai_mcts = ai.mcts
        wins = 0; k = 0
        for i in range(n):
            for f in (True, False):
                rng = random.Random(8000 + i); b, p = random_position(4, rng)
                M = lambda bb, pp, cc=cc: ai_mcts(bb, pp, 600, c=cc)[0]
                A = agent("ab:3")
                m_is = c.P1 if (p == c.P1) == f else c.P2
                w = play_from(b, p, M if m_is == c.P1 else A, A if m_is == c.P1 else M)
                wins += 0.5 if w == 0 else (w == m_is); k += 1
        cs[cc] = round(100 * wins / k)
    return {"vs_alphabeta_depth3_pct_rollouts": rollouts, "vs_alphabeta_depth3_pct_c_at_600": cs}


# D. heuristic weights
def exp_heuristic(_pool):
    base = dict(ai.HEURISTIC)
    variants = {"default": base, "no center": dict(base, center=0), "no twos": dict(base, two=0),
                "no block term": dict(base, block=0), "threes x3": dict(base, three=15),
                "only center": dict(center=3, three=0, two=0, block=0)}
    n = 6 if QUICK else 14
    out = {}
    for name, w in variants.items():
        if name == "default": continue
        pts = k = 0
        for i in range(n):
            for f in (True, False):
                rng = random.Random(9000 + i); b, p = random_position(4, rng)
                def mk(weights):
                    def fn(bb, pp):
                        ai.HEURISTIC.clear(); ai.HEURISTIC.update(weights)
                        return ai.search_root(bb, pp, 4)[0]
                    return fn
                V, D = mk(w), mk(base)
                v_is = c.P1 if (p == c.P1) == f else c.P2
                res = play_from(b, p, V if v_is == c.P1 else D, D if v_is == c.P1 else V)
                pts += 0.5 if res == 0 else (res == v_is); k += 1
        ai.HEURISTIC.clear(); ai.HEURISTIC.update(base)
        out[name] = round(100 * pts / k)
    return {"score_pct_vs_default_depth4": out}


# E. solver ablation
def exp_solver(_pool):
    from bitboard import to_bitboards
    stones = 20
    rng = random.Random(42); rows = {"full": [], "no ordering": [], "no table": [], "neither": []}
    CAP = 3_000_000; capped = {k: 0 for k in rows}
    for _ in range(3 if QUICK else 8):
        while True:                                   # skip positions with a win available right now
            b, p = random_position(stones, rng)
            cur, mask, moves = to_bitboards(b, p)
            if not (solver.winning_cells(cur, mask) | solver.winning_cells(cur ^ mask, mask)) & solver.playable_cells(mask):
                break
        ref = None
        for name, (t, o) in {"full": (1, 1), "no ordering": (1, 0), "no table": (0, 1), "neither": (0, 0)}.items():
            s = solver.Solver(use_table=bool(t), use_order=bool(o)); s.max_nodes = CAP; t0 = time.time()
            try:
                v = s.solve(cur, mask, moves); ref = v if ref is None else ref; assert v == ref
            except TimeoutError:                      # counted at the cap, so the mean is a LOWER bound
                capped[name] += 1
            rows[name].append((min(s.nodes, CAP), round(time.time() - t0, 2)))
    return {"stones": stones, "mean_nodes": {k: round(sum(n for n, _ in v) / len(v)) for k, v in rows.items()},
            "mean_seconds": {k: round(sum(t for _, t in v) / len(v), 2) for k, v in rows.items()},
            "node_cap": CAP, "positions_hitting_cap": capped}


def charts(R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    A = R["accuracy"]["agents"]; names = list(A)
    fig, ax = plt.subplots(figsize=(9, 4.6)); x = range(len(names))
    ax.bar([i - .2 for i in x], [A[n]["keeps_result"] for n in names], .4, label="keeps the game result", color="#2f6fed")
    ax.bar([i + .2 for i in x], [A[n]["best_move"] for n in names], .4, label="plays a best move", color="#f2a900")
    ax.set_xticks(list(x)); ax.set_xticklabels(names, rotation=30, ha="right"); ax.set_ylabel("% of positions"); ax.set_ylim(0, 105)
    ax.set_title("Move quality vs the exact solver (%d positions)" % R["accuracy"]["positions"]); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "accuracy.png"), dpi=150); plt.close(fig)
    E = R["tournament"]["elo"]; ns = sorted(E, key=E.get)
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.barh(ns, [E[n] for n in ns], color="#2f6fed")
    ax.set_xlabel("Elo (random = 0)"); ax.set_title("Round-robin tournament, %d games per pair" % R["tournament"]["games_per_pair"])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "elo.png"), dpi=150); plt.close(fig)
    M = R["mcts"]; fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    d = M["vs_alphabeta_depth3_pct_rollouts"]; axs[0].plot(list(map(int, d)), list(d.values()), "o-", color="#2f6fed"); axs[0].set_xscale("log")
    axs[0].set_xlabel("rollouts per move"); axs[0].set_ylabel("score vs alpha-beta depth 3 (%)"); axs[0].set_title("More rollouts, stronger")
    d = M["vs_alphabeta_depth3_pct_c_at_600"]; axs[1].plot(list(map(float, d)), list(d.values()), "o-", color="#f2a900")
    axs[1].set_xlabel("exploration constant c"); axs[1].set_title("Effect of c (600 rollouts)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mcts_sweeps.png"), dpi=150); plt.close(fig)
    S = R["solver"]["mean_nodes"]; fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(list(S), list(S.values()), color="#2f6fed")
    ax.set_yscale("log"); ax.set_ylabel("nodes searched (log)"); ax.set_title("Exact solver ablation (%d-stone positions)" % R["solver"]["stones"])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "solver_ablation.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    if "--only" in sys.argv:                          # rerun one experiment, keep the rest
        name = sys.argv[sys.argv.index("--only") + 1]
        R = json.load(open(os.path.join(OUT, "analysis.json")))
        with Pool(2) as pool:
            R[name] = globals()["exp_" + name](pool)
        json.dump(R, open(os.path.join(OUT, "analysis.json"), "w"), indent=1); charts(R); print(name, R[name]); sys.exit()
    R = {}
    with Pool(2) as pool:
        for name, fn in [("accuracy", exp_accuracy), ("heuristic", exp_heuristic), ("mcts", exp_mcts),
                         ("tournament", exp_tournament), ("solver", exp_solver)]:
            t = time.time(); R[name] = fn(pool); print(name, "done in %.0fs" % (time.time() - t), flush=True)
            json.dump(R, open(os.path.join(OUT, "analysis.json"), "w"), indent=1)
    charts(R); print("charts written")
