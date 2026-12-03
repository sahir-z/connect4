"""Connect 4 game. The board is a list of 6 rows with 7 numbers each:
0 = empty, 1 = player 1, 2 = player 2. Row 0 is the top row.
"""
import random

ROWS = 6
COLS = 7
EMPTY = 0
P1 = 1
P2 = 2

# right, down, down-right, down-left (checking these 4 from every cell covers all 8)
DIRECTIONS = [(0, 1), (1, 0), (1, 1), (1, -1)]


def new_board():
    board = []
    for r in range(ROWS):
        board.append([EMPTY] * COLS)
    return board


def copy_board(board):
    new = []
    for row in board:
        new.append(row[:])
    return new


def legal_moves(board):
    """columns that are not full"""
    moves = []
    for col in range(COLS):
        if board[0][col] == EMPTY:
            moves.append(col)
    return moves


def drop(board, col, player):
    """returns a new board with the piece dropped in"""
    new = copy_board(board)
    for r in range(ROWS - 1, -1, -1):
        if new[r][col] == EMPTY:
            new[r][col] = player
            return new
    raise ValueError("column is full")


def line_cells(r, c, dr, dc):
    """the 4 cells going from (r, c) in direction (dr, dc), or None if it goes off the board"""
    end_r = r + 3 * dr
    end_c = c + 3 * dc
    if end_r < 0 or end_r >= ROWS or end_c < 0 or end_c >= COLS:
        return None
    cells = []
    for i in range(4):
        cells.append((r + i * dr, c + i * dc))
    return cells


def is_win(board, player):
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in DIRECTIONS:
                cells = line_cells(r, c, dr, dc)
                if cells is None:
                    continue
                if all(board[a][b] == player for a, b in cells):
                    return True
    return False


def is_full(board):
    return len(legal_moves(board)) == 0


def is_terminal(board):
    return is_win(board, P1) or is_win(board, P2) or is_full(board)


def other(player):
    if player == P1:
        return P2
    return P1


def show(board):
    symbols = {EMPTY: ".", P1: "X", P2: "O"}
    for row in board:
        print(" ".join(symbols[v] for v in row))
    print(" ".join(str(c) for c in range(COLS)))


def play(agent1, agent2, verbose=False):
    """plays one game, returns the winner (1 or 2) or 0 for a draw"""
    board = new_board()
    player = P1
    agents = {P1: agent1, P2: agent2}
    while True:
        col = agents[player](board, player)
        board = drop(board, col, player)
        if verbose:
            show(board)
            print()
        if is_win(board, player):
            return player
        if is_full(board):
            return 0
        player = other(player)


def random_agent(board, player):
    return random.choice(legal_moves(board))


if __name__ == "__main__":
    result = play(random_agent, random_agent, verbose=True)
    print("Winner:", result)
