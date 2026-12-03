"""Checks for ai.py. Run:  python test_ai.py"""
import random, time
from connect4 import *
from ai import *


def board_from(moves):
    """Build a board by playing the given columns alternately, P1 first."""
    b, p = new_board(), P1
    for col in moves:
        b = drop(b, col, p)
        p = other(p)
    return b


def random_position(plies, rng):
    """A random non-finished position after `plies` moves; returns (board, player_to_move)."""
    while True:
        b, p = new_board(), P1
        ok = True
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


def test_wins_from_matches_is_win():
    rng = random.Random(1)
    for _ in range(300):
        b, p = new_board(), P1
        while True:
            col = rng.choice(legal_moves(b))
            r = landing_row(b, col)
            b = drop(b, col, p)
            assert wins_from(b, r, col) == is_win(b, p)
            if is_win(b, p) or is_full(b):
                break
            p = other(p)


def test_evaluate_empty_is_zero():
    assert evaluate(new_board(), P1) == 0 and evaluate(new_board(), P2) == 0


def test_evaluate_prefers_more_threats():
    mine = board_from([3, 0, 4, 0])          # X has 3,4 in the bottom row, center piece
    assert evaluate(mine, P1) > evaluate(new_board(), P1)


def test_takes_immediate_win():
    # X has 0,1,2 in the bottom row; X to move should play column 3
    b = board_from([0, 0, 1, 1, 2, 2])
    for pruning in (False, True):
        col, score, _ = search_root(b, P1, 2, pruning=pruning)
        assert col == 3 and score >= WIN_SCORE


def test_blocks_immediate_loss():
    # O threatens 0,1,2 on the bottom row after X wastes a move; X must block at 3
    b = board_from([6, 0, 6, 1, 5, 2])       # O has 0,1,2; X to move
    for pruning in (False, True):
        col, score, _ = search_root(b, P1, 3, pruning=pruning)
        assert col == 3, (pruning, col)


def test_alphabeta_equals_minimax():
    rng = random.Random(7)
    for depth in (1, 2, 3, 4):
        for _ in range(12):
            b, p = random_position(rng.randint(2, 14), rng)
            for ordering in (False, True):
                m = search_root(b, p, depth, pruning=False, ordering=ordering)
                a = search_root(b, p, depth, pruning=True, ordering=ordering)
                assert m[0] == a[0] and m[1] == a[1], (depth, ordering, m, a)


def test_pruning_and_ordering_reduce_nodes():
    rng = random.Random(3)
    total = {"mm": 0, "ab": 0, "ab_ord": 0}
    for _ in range(8):
        b, p = random_position(8, rng)
        total["mm"] += search_root(b, p, 4, pruning=False, ordering=False)[2]
        total["ab"] += search_root(b, p, 4, pruning=True, ordering=False)[2]
        total["ab_ord"] += search_root(b, p, 4, pruning=True, ordering=True)[2]
    assert total["ab"] < total["mm"]
    assert total["ab_ord"] < total["ab"]


def test_mcts_takes_immediate_win():
    random.seed(0)
    b = board_from([0, 0, 1, 1, 2, 2])
    col, info = mcts(b, P1, iterations=600)
    assert col == 3


def test_mcts_blocks_immediate_loss():
    random.seed(0)
    b = board_from([6, 0, 6, 1, 5, 2])
    col, info = mcts(b, P1, iterations=2000)
    assert col == 3


def test_agents_beat_random():
    random.seed(5)
    for kind, kw in (("alphabeta", dict(depth=3)), ("mcts", dict(iterations=300))):
        wins = 0
        for g in range(6):
            agent = make_agent(kind, **kw)
            if g % 2 == 0:
                wins += play(agent, random_agent) == P1
            else:
                wins += play(random_agent, agent) == P2
        assert wins >= 5, (kind, wins)


def test_column_scores_cover_legal_moves():
    b = board_from([3, 3, 2])
    s = column_scores(b, P2, 3)
    assert set(s) == set(legal_moves(b))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print("ok  %-42s %.1fs" % (name, time.time() - t))
