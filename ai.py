"""The AIs: minimax, alpha-beta and MCTS.
Every AI is a function agent(board, player) -> column.
Scores are from the point of view of "me", the player picking the move.
"""
import math
import random

from connect4 import (ROWS, COLS, EMPTY, DIRECTIONS, legal_moves, drop, copy_board,
                      other, random_agent, line_cells)

WIN_SCORE = 100000                       # bigger than any heuristic score
CENTER_FIRST = [3, 2, 4, 1, 5, 0, 6]     # center first


# Small helpers
def landing_row(board, col):
    """which row a piece would land in"""
    for r in range(ROWS - 1, -1, -1):
        if board[r][col] == EMPTY:
            return r
    return None


def wins_from(board, r, c):
    """checks if the piece at (r, c) just made four in a row (only looks at its 4 lines)"""
    player = board[r][c]
    for dr, dc in DIRECTIONS:
        count = 1                                   # the piece itself
        for sign in (1, -1):                        # walk one way, then the other way
            rr = r + sign * dr
            cc = c + sign * dc
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr][cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count >= 4:
            return True
    return False


def try_move(board, col, player):
    """drops a piece, returns (new_board, row, did_it_win)"""
    row = landing_row(board, col)
    new_board = drop(board, col, player)
    return new_board, row, wins_from(new_board, row, col)


def winning_cells(board, player):
    """the 4 winning cells for this player, or None"""
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in DIRECTIONS:
                cells = line_cells(r, c, dr, dc)
                if cells is not None and all(board[a][b] == player for a, b in cells):
                    return cells
    return None


def ordered_moves(board, ordering):
    """legal columns, center first if ordering is True"""
    moves = legal_moves(board)
    if ordering:
        return [c for c in CENTER_FIRST if c in moves]
    return moves


class Stats:
    """counts nodes"""
    def __init__(self):
        self.nodes = 0


# heuristic
# a window is 4 cells in a line (69 of them on the board)
WINDOWS = []
for r in range(ROWS):
    for c in range(COLS):
        for dr, dc in DIRECTIONS:
            cells = line_cells(r, c, dr, dc)
            if cells is not None:
                WINDOWS.append(cells)

# weights for evaluate(), in a dict so the experiments can change them
HEURISTIC = {"center": 3,    # my pieces in the middle column
             "three": 5,     # 3 of mine + 1 empty
             "two": 2,       # 2 of mine + 2 empty
             "block": 6}     # 3 of theirs + 1 empty


def evaluate(board, me):
    """heuristic score of an unfinished board for me (higher = better for me)"""
    opp = other(me)
    weights = HEURISTIC
    score = 0

    # center column
    center = COLS // 2
    for r in range(ROWS):
        if board[r][center] == me:
            score += weights["center"]
        elif board[r][center] == opp:
            score -= weights["center"]

    # every window of 4
    for window in WINDOWS:
        mine = 0
        theirs = 0
        for r, c in window:
            if board[r][c] == me:
                mine += 1
            elif board[r][c] == opp:
                theirs += 1
        if theirs == 0 and mine == 3:
            score += weights["three"]
        elif theirs == 0 and mine == 2:
            score += weights["two"]
        elif mine == 0 and theirs == 3:
            score -= weights["block"]
    return score


# minimax
def minimax(board, depth, maximizing, me, ordering, stats):
    """value of the board for me, looking depth moves ahead"""
    stats.nodes += 1
    moves = ordered_moves(board, ordering)
    if len(moves) == 0:
        return 0                                    # draw
    if depth == 0:
        return evaluate(board, me)                  # out of depth

    if maximizing:
        player = me
        best = -math.inf
    else:
        player = other(me)
        best = math.inf

    for col in moves:
        child, row, won = try_move(board, col, player)
        if won:
            stats.nodes += 1
            # + depth so faster wins score higher
            if maximizing:
                value = WIN_SCORE + depth
            else:
                value = -(WIN_SCORE + depth)
        else:
            value = minimax(child, depth - 1, not maximizing, me, ordering, stats)

        if maximizing:
            best = max(best, value)
        else:
            best = min(best, value)
    return best


# alpha-beta
def alphabeta(board, depth, alpha, beta, maximizing, me, ordering, stats):
    """same as minimax but stops early when alpha >= beta (the rest cannot change the answer)"""
    stats.nodes += 1
    moves = ordered_moves(board, ordering)
    if len(moves) == 0:
        return 0
    if depth == 0:
        return evaluate(board, me)

    if maximizing:
        best = -math.inf
        for col in moves:
            child, row, won = try_move(board, col, me)
            if won:
                stats.nodes += 1
                value = WIN_SCORE + depth
            else:
                value = alphabeta(child, depth - 1, alpha, beta, False, me, ordering, stats)
            best = max(best, value)
            alpha = max(alpha, best)
            if alpha >= beta:
                break                               # prune
        return best
    else:
        best = math.inf
        for col in moves:
            child, row, won = try_move(board, col, other(me))
            if won:
                stats.nodes += 1
                value = -(WIN_SCORE + depth)
            else:
                value = alphabeta(child, depth - 1, alpha, beta, True, me, ordering, stats)
            best = min(best, value)
            beta = min(beta, best)
            if alpha >= beta:
                break                               # prune
        return best


def search_root(board, player, depth, pruning=True, ordering=True):
    """picks a move. Returns (best_column, score, nodes). pruning=False is minimax"""
    stats = Stats()
    stats.nodes += 1                                # count the root
    best_col = None
    best_score = -math.inf
    alpha = -math.inf
    beta = math.inf

    for col in ordered_moves(board, ordering):
        child, row, won = try_move(board, col, player)
        if won:
            stats.nodes += 1
            value = WIN_SCORE + depth
        elif pruning:
            value = alphabeta(child, depth - 1, alpha, beta, False, player, ordering, stats)
        else:
            value = minimax(child, depth - 1, False, player, ordering, stats)

        if value > best_score:
            best_col = col
            best_score = value
        if pruning:
            alpha = max(alpha, best_score)
    return best_col, best_score, stats.nodes


def column_scores(board, player, depth):
    """score of every legal column (for the hint button)"""
    scores = {}
    for col in legal_moves(board):
        child, row, won = try_move(board, col, player)
        if won:
            scores[col] = WIN_SCORE + depth
        else:
            stats = Stats()
            scores[col] = alphabeta(child, depth - 1, -math.inf, math.inf, False,
                                    player, True, stats)
    return scores


# MCTS
class MCTSNode:
    """one position in the tree. wins/visits are for the player who moved into it"""
    def __init__(self, board, to_move, parent=None, move=None, result=None):
        self.board = board
        self.to_move = to_move          # whose turn it is in this position
        self.parent = parent
        self.move = move                # the column that led here
        self.result = result            # None = not over, 1/2 = winner, 0 = draw
        self.children = []
        if result is None:
            self.untried = legal_moves(board)   # moves not in the tree yet
        else:
            self.untried = []
        self.wins = 0.0
        self.visits = 0

    def best_child_uct(self, c):
        """child with the highest win rate + c * sqrt(ln(parent visits) / visits)"""
        log_n = math.log(self.visits)
        best = None
        best_value = -math.inf
        for child in self.children:
            value = child.wins / child.visits + c * math.sqrt(log_n / child.visits)
            if value > best_value:
                best = child
                best_value = value
        return best


def rollout(board, to_move):
    """plays random moves until the game ends, returns the winner (or 0)"""
    board = copy_board(board)
    player = to_move
    while True:
        moves = legal_moves(board)
        if len(moves) == 0:
            return 0
        col = random.choice(moves)
        r = landing_row(board, col)
        board[r][col] = player
        if wins_from(board, r, col):
            return player
        player = other(player)


def mcts_select(node, c):
    """step 1: follow UCT down the tree"""
    while node.result is None and len(node.untried) == 0 and len(node.children) > 0:
        node = node.best_child_uct(c)
    return node


def mcts_expand(node):
    """step 2: add one new child"""
    col = node.untried.pop(random.randrange(len(node.untried)))
    child_board, row, won = try_move(node.board, col, node.to_move)
    if won:
        result = node.to_move
    elif len(legal_moves(child_board)) == 0:
        result = 0
    else:
        result = None
    child = MCTSNode(child_board, other(node.to_move), node, col, result)
    node.children.append(child)
    return child


def mcts_backpropagate(node, result):
    """step 4: update wins and visits back up to the root"""
    while node is not None:
        node.visits += 1
        mover = other(node.to_move)         # who moved into this node
        if result == mover:
            node.wins += 1
        elif result == 0:
            node.wins += 0.5                # draw = half a win
        node = node.parent


def mcts(board, player, iterations=1000, c=1.4):
    """MCTS: select, expand, simulate (rollout), backpropagate. Plays the most visited move."""
    root = MCTSNode(board, player)
    for _ in range(iterations):
        node = mcts_select(root, c)                              # 1
        if node.result is None and len(node.untried) > 0:
            node = mcts_expand(node)                             # 2
        if node.result is not None:                              # 3
            result = node.result                                 # game already over
        else:
            result = rollout(node.board, node.to_move)
        mcts_backpropagate(node, result)                         # 4

    best = root.children[0]
    for child in root.children:
        if child.visits > best.visits:
            best = child
    info = {}
    for child in root.children:
        info[child.move] = (child.visits, child.wins / child.visits)
    return best.move, info


# agents
def make_agent(kind, depth=4, iterations=1000):
    if kind == "random":
        return random_agent

    if kind == "minimax":
        def minimax_agent(board, player):
            return search_root(board, player, depth, pruning=False, ordering=True)[0]
        return minimax_agent

    if kind == "alphabeta":
        def alphabeta_agent(board, player):
            return search_root(board, player, depth, pruning=True, ordering=True)[0]
        return alphabeta_agent

    if kind == "mcts":
        def mcts_agent(board, player):
            return mcts(board, player, iterations)[0]
        return mcts_agent

    if kind == "perfect":
        import perfect
        return perfect.perfect_agent

    raise ValueError("unknown agent kind: " + kind)
