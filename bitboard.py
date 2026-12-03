"""Converts the board (list of lists) into bitboards for the solver.
cur = the stones of the player to move, mask = all stones.
bit number = column * 7 + height (height 0 is the bottom).
"""
from connect4 import ROWS, COLS, EMPTY

H = ROWS            # 6
W = COLS            # 7


def to_bitboards(board, player):
    cur = mask = moves = 0
    for c in range(W):
        for h in range(H):                      # h = height above the bottom
            v = board[ROWS - 1 - h][c]
            if v != EMPTY:
                bit = 1 << (c * (H + 1) + h)
                mask |= bit
                moves += 1
                if v == player:
                    cur |= bit
    return cur, mask, moves


def play_sequence(columns):
    cur = mask = 0
    for c in columns:
        cur ^= mask                              # switch sides
        mask |= mask + (1 << (c * (H + 1)))      # drop a stone in column c
    return cur, mask, len(columns)
