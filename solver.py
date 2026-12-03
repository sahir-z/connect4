"""Exact solver. Searches every game to the end so the answer is exact.
The board is stored as bitboards (see the comment below). Score for the player to move:
positive = they win (bigger = faster), 0 = draw, negative = they lose.
"""
from bitboard import W, H, to_bitboards

# Bitboards: each column gets 7 bits (6 cells + 1 extra empty bit on top so lines
# can't wrap around into the next column). bit number = column * 7 + height.
# cur = stones of the player to move, mask = all stones.

SIZE = W * H                                    # 42 cells
ORDER = [3, 2, 4, 1, 5, 0, 6]                   # center columns first
BOTTOM_ALL = sum(1 << (c * (H + 1)) for c in range(W))                  # bottom cell of each column
BOARD_MASK = sum(((1 << H) - 1) << (c * (H + 1)) for c in range(W))     # the 42 real cells

# what we store in the table: the score is at least / at most this
LOWER_BOUND = 1
UPPER_BOUND = 2


def half(x):
    """divide by 2, rounding toward zero (same as the C version)"""
    return int(x / 2)


def column_mask(col):
    return ((1 << H) - 1) << (col * (H + 1))


def has_four(stones):
    """is there four in a row? (shift the board and AND it with itself)"""
    for shift in (H + 1, H, H + 2, 1):          # horizontal, 2 diagonals, vertical
        pairs = stones & (stones >> shift)
        if pairs & (pairs >> (2 * shift)):
            return True
    return False


def winning_cells(stones, mask):
    """empty cells where these stones would make four in a row"""
    result = (stones << 1) & (stones << 2) & (stones << 3)      # vertical
    for shift in (H + 1, H, H + 2):                              # other directions
        p = (stones << shift) & (stones << 2 * shift)
        result |= p & (stones << 3 * shift)
        result |= p & (stones >> shift)
        p = (stones >> shift) & (stones >> 2 * shift)
        result |= p & (stones << shift)
        result |= p & (stones >> 3 * shift)
    empty_cells = BOARD_MASK ^ mask
    return result & empty_cells


def playable_cells(mask):
    """the lowest empty cell in each column"""
    return (mask + BOTTOM_ALL) & BOARD_MASK


def non_losing_moves(cur, mask):
    """cells I can play without losing right away (0 if every move loses)"""
    moves = playable_cells(mask)
    opponent_stones = cur ^ mask
    opponent_wins = winning_cells(opponent_stones, mask)

    must_block = moves & opponent_wins
    if must_block != 0:
        if must_block & (must_block - 1) != 0:      # two threats
            return 0
        moves = must_block
    return moves & ~(opponent_wins >> 1)            # don't play under a threat


class Solver:
    def __init__(self, use_table=True, use_order=True):
        self.table = {}                  # transposition table
        self.nodes = 0
        self.use_table = use_table       # switches for the experiments
        self.use_order = use_order
        self.max_nodes = None

    def negamax(self, cur, mask, moves, alpha, beta):
        """alpha-beta in negamax form (the opponent's score is minus mine)"""
        self.nodes += 1
        if self.max_nodes is not None and self.nodes > self.max_nodes:
            raise TimeoutError("node limit")

        candidates = non_losing_moves(cur, mask)
        if candidates == 0:                          # every move loses
            return -half(SIZE - moves)
        if moves >= SIZE - 2:                        # the board is about to fill up: draw
            return 0

        # score can't be worse than the slowest loss
        lowest = -half(SIZE - 2 - moves)
        if alpha < lowest:
            alpha = lowest
            if alpha >= beta:
                return alpha
        # or better than the fastest win
        highest = half(SIZE - 1 - moves)
        if beta > highest:
            beta = highest
            if alpha >= beta:
                return beta

        # have we seen this position before?
        key = cur + mask + BOTTOM_ALL
        if self.use_table and key in self.table:
            kind, value = self.table[key]
            if kind == LOWER_BOUND and alpha < value:
                alpha = value
            elif kind == UPPER_BOUND and beta > value:
                beta = value
            if alpha >= beta:
                return alpha if kind == LOWER_BOUND else beta

        # try moves that make the most winning cells first
        ordered = []
        for i in range(len(ORDER)):
            cell = candidates & column_mask(ORDER[i])    # where the piece lands
            if cell != 0:
                new_threats = bin(winning_cells(cur | cell, mask)).count("1")
                ordered.append((-new_threats, i, cell))
        if self.use_order:
            ordered.sort()               # most threats first
        else:
            ordered.reverse()            # no ordering (for the experiment)

        original_alpha = alpha
        for _, _, cell in ordered:
            # roles swap after my move
            score = -self.negamax(cur ^ mask, mask | cell, moves + 1, -beta, -alpha)
            if score >= beta:                            # cutoff
                if self.use_table:
                    self.table[key] = (LOWER_BOUND, score)
                return score
            if score > alpha:
                alpha = score

        if self.use_table:
            if alpha > original_alpha:
                self.table[key] = (LOWER_BOUND, alpha)
            else:
                self.table[key] = (UPPER_BOUND, alpha)
        return alpha

    def solve(self, cur, mask, moves):
        """exact score of the position for the player to move"""
        if has_four(cur ^ mask):                     # the other player already won
            return -half(SIZE + 1 - moves)
        if playable_cells(mask) & winning_cells(cur, mask):
            return half(SIZE + 1 - moves)            # I can win right now

        # binary search on the score, each call just asks "is it above med?"
        low = -half(SIZE - moves)
        high = half(SIZE + 1 - moves)
        while low < high:
            med = low + (high - low) // 2
            if med <= 0 and half(low) < med:         # check near 0 first
                med = half(low)
            elif med >= 0 and half(high) > med:
                med = half(high)
            r = self.negamax(cur, mask, moves, med, med + 1)
            if r <= med:
                high = r
            else:
                low = r
        return low


def column_scores(board, player):
    """exact score for each legal column"""
    cur, mask, moves = to_bitboards(board, player)
    solver = Solver()
    scores = {}
    for col in range(W):
        top_cell = 1 << (col * (H + 1) + H - 1)
        if mask & top_cell:
            continue                                  # column is full
        cell = (mask + (1 << (col * (H + 1)))) & column_mask(col)   # where my piece lands
        if has_four(cur | cell):
            scores[col] = half(SIZE + 1 - moves)      # this move wins at once
        elif moves + 1 >= SIZE:
            scores[col] = 0                           # this move fills the board: draw
        else:
            # opponent moves next so flip the sign
            scores[col] = -solver.solve(cur ^ mask, mask | cell, moves + 1)
    return scores


def describe(score, moves_played):
    """score to text, like 'win in 5 moves'"""
    if score == 0:
        return "draw with perfect play"
    if score > 0:
        # winner ends with 22 - score stones
        n = (22 - score) - moves_played // 2
        return "win in %d move%s" % (n, "" if n == 1 else "s")
    # opponent wins instead
    n = (22 + score) - (moves_played + 1) // 2
    return "loss (opponent wins in %d move%s)" % (n, "" if n == 1 else "s")
