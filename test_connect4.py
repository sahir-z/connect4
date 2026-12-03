from connect4 import *

def test_new_and_drop():
    b = new_board()
    assert legal_moves(b) == list(range(COLS))
    b = drop(b, 3, P1)
    assert b[ROWS - 1][3] == P1          # lands at the bottom
    b = drop(b, 3, P2)
    assert b[ROWS - 2][3] == P2          # stacks on top

def test_full_column():
    b = new_board()
    for i in range(ROWS):
        b = drop(b, 0, P1 if i % 2 == 0 else P2)
    assert 0 not in legal_moves(b)

def test_horizontal():
    b = new_board()
    for c in range(4): b = drop(b, c, P1)
    assert is_win(b, P1) and not is_win(b, P2)

def test_vertical():
    b = new_board()
    for _ in range(4): b = drop(b, 2, P2)
    assert is_win(b, P2)

def test_diagonal_both():
    b = new_board()
    # build a rising diagonal for P1: columns 0..3 with heights 0..3
    for c, h in enumerate([0, 1, 2, 3]):
        for _ in range(h): b = drop(b, c, P2)
        b = drop(b, c, P1)
    assert is_win(b, P1)
    b = new_board()
    for c, h in zip([3, 2, 1, 0], [3, 2, 1, 0][::-1]):
        pass
    b = new_board()
    for c, h in enumerate([3, 2, 1, 0]):
        for _ in range(h): b = drop(b, c, P2)
        b = drop(b, c, P1)
    assert is_win(b, P1)

def test_no_false_win():
    b = new_board()
    for c in range(3): b = drop(b, c, P1)
    assert not is_win(b, P1)

def test_games_finish():
    for _ in range(200):
        assert play(random_agent, random_agent) in (0, 1, 2)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
