"""Tests for the exact solver: C == Python, and the sign agrees with brute-force alpha-beta."""
import random, sys
import connect4 as c, solver, native, perfect
from ai import WIN_SCORE

def random_position(stones, rng):
    while True:
        b, p = c.new_board(), c.P1
        ok = True
        for _ in range(stones):
            if c.is_terminal(b): ok = False; break
            m = rng.choice(c.legal_moves(b)); b = c.drop(b, m, p)
            if c.is_win(b, p): ok = False; break
            p = c.other(p)
        if ok and not c.is_terminal(b): return b, p

def brute(b, p, me):
    """Plain win/draw/loss by full search (small positions only)."""
    best = None
    for m in c.legal_moves(b):
        nb = c.drop(b, m, p)
        if c.is_win(nb, p): v = 1 if p == me else -1
        elif c.is_full(nb): v = 0
        else: v = brute(nb, c.other(p), me)
        if best is None or (p == me and v > best) or (p != me and v < best): best = v
        if (p == me and best == 1) or (p != me and best == -1): break
    return best

def main():
    rng = random.Random(7)
    n = 0
    for stones in (30, 32, 34):
        for _ in range(8):
            b, p = random_position(stones, rng)
            py = solver.column_scores(b, p)
            if native.available():
                assert native.exact_scores(b, p) == py, "C != Python"
            for col, s in py.items():
                nb = c.drop(b, col, p)
                v = 1 if c.is_win(nb, p) else (0 if c.is_full(nb) else brute(nb, c.other(p), p))
                assert (s > 0) - (s < 0) == v, "sign mismatch"
            n += 1
    r = perfect.analyse(c.new_board(), c.P1, budget=1000)
    assert not r["exact"] or native.available()
    print("test_solver: %d positions OK (C available: %s)" % (n, native.available()))

if __name__ == "__main__":
    main()
