/* Exact Connect 4 solver (bitboards + negamax + alpha-beta + transposition table).
 *
 * The same algorithm as solver.py, written in C so it is about 100x faster. It compiles
 * two ways: natively (used to run the experiments) and to WebAssembly (runs inside the
 * web page, so the Solver player needs no server).
 *
 * Board encoding: 7 columns x (6 rows + 1 sentinel row) = 49 bits.
 *   bit index = col * 7 + row, row 0 is the BOTTOM row of a column.
 *   `cur`  = stones of the player to move, `mask` = stones of both players.
 *
 * Score convention (from the point of view of the player to move):
 *   > 0 : player to move wins; 22 - (stones the winner will have played at the end)
 *   = 0 : draw with perfect play
 *   < 0 : player to move loses
 * A bigger score is a faster win (or a slower loss).
 */
#include <stdint.h>

#define W 7
#define H 6
#ifndef TT_BITS
#define TT_BITS 22
#endif
#define TT_SIZE (1u << TT_BITS)

typedef uint64_t u64;

static const int ORDER[W] = {3, 2, 4, 1, 5, 0, 6};   /* center columns first */

/* ---------- bit tricks ---------- */
static u64 BOTTOM_ALL;                 /* bottom cell of every column */
static u64 BOARD_MASK;                 /* all 42 real cells */

static inline u64 top_mask(int c)     { return ((u64)1 << (H - 1)) << (c * (H + 1)); }
static inline u64 bottom_mask(int c)  { return (u64)1 << (c * (H + 1)); }
static inline u64 column_mask(int c)  { return (((u64)1 << H) - 1) << (c * (H + 1)); }
static inline int popcount(u64 x)     { return __builtin_popcountll(x); }

/* ---------- transposition table: one 64-bit word per entry ----------
 * low 49 bits  = position key, next 2 bits = flag (1 lower bound, 2 upper bound),
 * top bits = value + 64.                                                           */
static u64 TT[TT_SIZE];
static u64 NODES;
static u64 NODE_LIMIT = 0;      /* 0 = no limit */
static int ABORTED = 0;

void set_node_limit(u64 n) { NODE_LIMIT = n; }
int  was_aborted(void)     { return ABORTED; }

static inline u64 key_of(u64 cur, u64 mask) { return cur + mask + BOTTOM_ALL; }

static inline int tt_get(u64 key, int *flag) {
    u64 e = TT[key & (TT_SIZE - 1)];
    if ((e & (((u64)1 << 49) - 1)) == key && (e >> 49) & 3) {
        *flag = (int)((e >> 49) & 3);
        return (int)(e >> 51) - 64;
    }
    return 0x7fffffff;
}
static inline void tt_put(u64 key, int flag, int val) {
    TT[key & (TT_SIZE - 1)] = key | ((u64)flag << 49) | ((u64)(val + 64) << 51);
}


/* ---------- opening book (optional) ----------
 * book_12ply_distances.dat from the bitbully-databases package (M. Thill, MIT license): exact scores
 * for positions with exactly 12 stones. Each record is 5 bytes: a 4-byte position code (big endian,
 * sorted) and 1 signed byte, the score for the player to move written as 100 - (moves until the game
 * ends) for a win and -(100 - moves) for a loss, 0 for a draw. Positions with a forced move or an
 * immediate win are not in the file, so the normal search handles those.                           */
#define BOOK_PLY 12
#define BOOK_MAX_BYTES 21100000u
#define NO_BOOK 0x7fffffff
static unsigned char BOOK[BOOK_MAX_BYTES];
static u64 BOOK_COUNT = 0;

unsigned char *book_ptr(void)          { return BOOK; }
u64  book_max_bytes(void)              { return BOOK_MAX_BYTES; }
void book_set_size(u64 bytes)          { BOOK_COUNT = bytes / 5; }
u64  book_entries(void)                { return BOOK_COUNT; }

/* position code: columns left to right, bottom to top, '10' = first player's stone,
 * '11' = second player's stone, '0' ends every column, plus one padding zero. At 12 stones it is 32 bits. */
static int32_t book_code(u64 first, u64 mask, int mirror) {
    uint32_t k = 0;
    for (int i = 0; i < W; i++) {
        int c = mirror ? W - 1 - i : i;
        for (int r = 0; r < H; r++) {
            u64 bit = (u64)1 << (c * (H + 1) + r);
            if (!(mask & bit)) break;
            k = (k << 2) | ((first & bit) ? 2u : 3u);
        }
        k <<= 1;
    }
    k <<= 1;
    return (int32_t)k;
}

static int book_find(int32_t code) {
    u64 lo = 0, hi = BOOK_COUNT;
    while (lo < hi) {
        u64 mid = (lo + hi) / 2;
        const unsigned char *r = BOOK + 5 * mid;
        int32_t k = (int32_t)(((uint32_t)r[0] << 24) | ((uint32_t)r[1] << 16) | ((uint32_t)r[2] << 8) | r[3]);
        if (k == code) return (int8_t)r[4];
        if (k < code) lo = mid + 1; else hi = mid;
    }
    return NO_BOOK;
}

/* score of a 12-stone position for the player to move (who is the first player), or NO_BOOK */
static int book_score(u64 cur, u64 mask) {
    int v = book_find(book_code(cur, mask, 0));
    if (v == NO_BOOK) v = book_find(book_code(cur, mask, 1));     /* mirror image */
    if (v == NO_BOOK) return NO_BOOK;
    if (v == 0) return 0;
    if (v > 0) return 22 - (BOOK_PLY + (100 - v) + 1) / 2;       /* we win: 22 - our final stone count */
    return -(22 - (BOOK_PLY + (100 + v)) / 2);                    /* we lose */
}

void init(void) {
    BOTTOM_ALL = 0; BOARD_MASK = 0;
    for (int c = 0; c < W; c++) { BOTTOM_ALL |= bottom_mask(c); BOARD_MASK |= column_mask(c); }
    for (u64 i = 0; i < TT_SIZE; i++) TT[i] = 0;
}

void reset_table(void) { for (u64 i = 0; i < TT_SIZE; i++) TT[i] = 0; }
u64  nodes_searched(void) { return NODES; }

/* ---------- position logic ---------- */
static int alignment(u64 pos) {                       /* does `pos` contain 4 in a row? */
    u64 m = pos & (pos >> (H + 1));       if (m & (m >> (2 * (H + 1)))) return 1;   /* horizontal */
    m = pos & (pos >> H);                 if (m & (m >> (2 * H)))       return 1;   /* diagonal \ */
    m = pos & (pos >> (H + 2));           if (m & (m >> (2 * (H + 2)))) return 1;   /* diagonal / */
    m = pos & (pos >> 1);                 if (m & (m >> 2))             return 1;   /* vertical   */
    return 0;
}

/* cells where `pos` would complete 4 in a row (empty or not) */
static u64 winning_cells(u64 pos, u64 mask) {
    u64 r = (pos << 1) & (pos << 2) & (pos << 3);                       /* vertical */
    u64 p = (pos << (H + 1)) & (pos << 2 * (H + 1));
    r |= p & (pos << 3 * (H + 1));  r |= p & (pos >> (H + 1));          /* horizontal */
    p = (pos >> (H + 1)) & (pos >> 2 * (H + 1));
    r |= p & (pos << (H + 1));      r |= p & (pos >> 3 * (H + 1));
    p = (pos << H) & (pos << 2 * H);
    r |= p & (pos << 3 * H);        r |= p & (pos >> H);                /* diagonal \ */
    p = (pos >> H) & (pos >> 2 * H);
    r |= p & (pos << H);            r |= p & (pos >> 3 * H);
    p = (pos << (H + 2)) & (pos << 2 * (H + 2));
    r |= p & (pos << 3 * (H + 2));  r |= p & (pos >> (H + 2));          /* diagonal / */
    p = (pos >> (H + 2)) & (pos >> 2 * (H + 2));
    r |= p & (pos << (H + 2));      r |= p & (pos >> 3 * (H + 2));
    return r & (BOARD_MASK ^ mask);
}

static inline u64 possible(u64 mask)        { return (mask + BOTTOM_ALL) & BOARD_MASK; }

static u64 possible_non_losing(u64 cur, u64 mask) {
    u64 poss = possible(mask);
    u64 opp_win = winning_cells(cur ^ mask, mask);
    u64 forced = poss & opp_win;
    if (forced) {
        if (forced & (forced - 1)) return 0;            /* two threats: we lose */
        poss = forced;
    }
    return poss & ~(opp_win >> 1);                      /* do not play under a threat */
}

static int move_score(u64 cur, u64 mask, u64 move) {    /* how many winning cells does this make? */
    return popcount(winning_cells(cur | move, mask));
}

/* ---------- search ---------- */
static int negamax(u64 cur, u64 mask, int moves, int alpha, int beta) {
    NODES++;
    if (NODE_LIMIT && NODES > NODE_LIMIT) { ABORTED = 1; return 0; }
    if (moves == BOOK_PLY && BOOK_COUNT) {               /* opening book: exact answer, no search */
        int b = book_score(cur, mask);
        if (b != NO_BOOK) return b;
    }
    u64 next = possible_non_losing(cur, mask);
    if (next == 0) return -(W * H - moves) / 2;
    if (moves >= W * H - 2) return 0;

    int lo = -(W * H - 2 - moves) / 2;                  /* cannot lose faster than this */
    if (alpha < lo) { alpha = lo; if (alpha >= beta) return alpha; }
    int hi = (W * H - 1 - moves) / 2;                   /* cannot win faster than this */
    if (beta > hi) { beta = hi; if (alpha >= beta) return beta; }

    u64 key = key_of(cur, mask);
    int flag, v = tt_get(key, &flag);
    if (v != 0x7fffffff) {
        if (flag == 1) { if (alpha < v) { alpha = v; if (alpha >= beta) return alpha; } }
        else           { if (beta  > v) { beta  = v; if (alpha >= beta) return beta;  } }
    }

    /* order the moves: most winning cells first, center columns win ties */
    u64 mv[W]; int sc[W]; int n = 0;
    for (int i = 0; i < W; i++) {
        u64 m = next & column_mask(ORDER[i]);
        if (!m) continue;
        int s = move_score(cur, mask, m), j = n++;
        while (j > 0 && sc[j - 1] < s) { sc[j] = sc[j - 1]; mv[j] = mv[j - 1]; j--; }
        sc[j] = s; mv[j] = m;
    }

    int orig_alpha = alpha;
    for (int i = 0; i < n; i++) {
        u64 ncur = cur ^ mask, nmask = mask | mv[i];
        int s = -negamax(ncur, nmask, moves + 1, -beta, -alpha);
        if (ABORTED) return 0;                           /* out of budget: store nothing */
        if (s >= beta) { tt_put(key, 1, s); return s; }
        if (s > alpha) alpha = s;
    }
    if (alpha > orig_alpha) tt_put(key, 1, alpha);      /* exact value found: also a lower bound */
    else                    tt_put(key, 2, alpha);      /* nothing beat alpha: upper bound */
    return alpha;
}

/* Exact score of a position (strong solve): binary search with null windows. */
int solve(u64 cur, u64 mask, int moves, int weak) {
    NODES = 0; ABORTED = 0;
    if (alignment(cur ^ mask)) return -(W * H + 1 - moves) / 2;        /* already lost */
    if (possible(mask) & winning_cells(cur, mask)) return (W * H + 1 - moves) / 2;  /* win now */
    int lo = -(W * H - moves) / 2, hi = (W * H + 1 - moves) / 2;
    if (weak) { lo = -1; hi = 1; }
    while (lo < hi) {
        int med = lo + (hi - lo) / 2;
        if (med <= 0 && lo / 2 < med) med = lo / 2;
        else if (med >= 0 && hi / 2 > med) med = hi / 2;
        int r = negamax(cur, mask, moves, med, med + 1);
        if (ABORTED) return 0x7fffffff;                 /* could not finish within the budget */
        if (r <= med) hi = r; else lo = r;
    }
    return lo;
}

/* Score of EVERY legal column for the player to move: out[c] = score, or -1000 if illegal. */
void column_scores(u64 cur, u64 mask, int moves, int weak, int *out) {
    u64 total = 0;                       /* solve() restarts NODES, so add up all columns */
    for (int c = 0; c < W; c++) {
        if (mask & top_mask(c)) { out[c] = -1000; continue; }
        u64 m = (mask + bottom_mask(c)) & column_mask(c);
        u64 ncur = cur | m;
        if (alignment(ncur)) { out[c] = (W * H + 1 - moves) / 2; continue; }   /* wins at once */
        if (moves + 1 >= W * H) { out[c] = 0; continue; }                      /* board full: draw */
        int r = solve(cur ^ mask, mask | m, moves + 1, weak);
        total += NODES;
        if (r == 0x7fffffff) {           /* over budget: give up on the whole position */
            for (int k = c; k < W; k++) out[k] = (mask & top_mask(k)) ? -1000 : 0x7fffffff;
            NODES = total;
            return;
        }
        out[c] = -r;
    }
    NODES = total;
}


/* =====================================================================
 * Depth-limited search with a heuristic, for positions too early to solve.
 * Same ideas as ai.py: alpha-beta, center-first ordering, win/loss detection,
 * plus a transposition table and iterative deepening.
 * ===================================================================== */
#define WINV 1000
#ifndef HT_BITS
#define HT_BITS 20
#endif
#define HT_SIZE (1u << HT_BITS)
typedef struct { u64 key; int16_t val; int8_t depth; int8_t flag; } HEntry;
static HEntry HT[HT_SIZE];

static int heuristic(u64 cur, u64 mask) {
    u64 opp = cur ^ mask;
    int s = 4 * (popcount(winning_cells(cur, mask)) - popcount(winning_cells(opp, mask)));
    u64 center = column_mask(3);
    s += 3 * (popcount(cur & center) - popcount(opp & center));
    return s;
}

static int hsearch(u64 cur, u64 mask, int moves, int depth, int alpha, int beta) {
    NODES++;
    if (NODE_LIMIT && NODES > NODE_LIMIT) { ABORTED = 1; return 0; }
    if (possible(mask) & winning_cells(cur, mask)) return WINV - moves;      /* I win now */
    if (moves >= W * H) return 0;
    u64 next = possible_non_losing(cur, mask);
    if (next == 0) return -(WINV - (moves + 1));                              /* opponent wins next */
    if (depth == 0) return heuristic(cur, mask);

    u64 key = key_of(cur, mask);
    HEntry *e = &HT[key & (HT_SIZE - 1)];
    if (e->key == key && e->depth >= depth) {
        if (e->flag == 0) return e->val;
        if (e->flag == 1 && e->val > alpha) alpha = e->val;
        if (e->flag == 2 && e->val < beta)  beta = e->val;
        if (alpha >= beta) return e->val;
    }
    u64 mv[W]; int sc[W]; int n = 0;
    for (int i = 0; i < W; i++) {
        u64 m = next & column_mask(ORDER[i]);
        if (!m) continue;
        int s = move_score(cur, mask, m), j = n++;
        while (j > 0 && sc[j - 1] < s) { sc[j] = sc[j - 1]; mv[j] = mv[j - 1]; j--; }
        sc[j] = s; mv[j] = m;
    }
    int orig = alpha, best = -100000;
    for (int i = 0; i < n; i++) {
        int s = -hsearch(cur ^ mask, mask | mv[i], moves + 1, depth - 1, -beta, -alpha);
        if (ABORTED) return 0;
        if (s > best) best = s;
        if (s > alpha) alpha = s;
        if (alpha >= beta) break;
    }
    e->key = key; e->depth = (int8_t)depth; e->val = (int16_t)best;
    e->flag = best <= orig ? 2 : (best >= beta ? 1 : 0);
    return best;
}

/* Iterative deepening. out[c] = heuristic score of playing column c (or -1000 if illegal),
 * from the point of view of the player to move. Returns the deepest COMPLETED depth. */
int search(u64 cur, u64 mask, int moves, int max_depth, u64 node_limit, int *out, u64 *nodes_used) {
    int done = 0, tmp[W];
    for (u64 i = 0; i < HT_SIZE; i++) HT[i].key = 0;
    for (int c = 0; c < W; c++) out[c] = -1000;
    NODES = 0; ABORTED = 0; NODE_LIMIT = node_limit;
    for (int d = 1; d <= max_depth && moves + d <= W * H + 1; d++) {
        for (int c = 0; c < W; c++) {
            if (mask & top_mask(c)) { tmp[c] = -1000; continue; }
            u64 m = (mask + bottom_mask(c)) & column_mask(c);
            u64 ncur = cur | m;
            if (alignment(ncur)) { tmp[c] = WINV - moves; continue; }
            if (moves + 1 >= W * H) { tmp[c] = 0; continue; }
            tmp[c] = -hsearch(cur ^ mask, mask | m, moves + 1, d - 1, -WINV - 1, WINV + 1);
            if (ABORTED) break;
        }
        if (ABORTED) break;
        for (int c = 0; c < W; c++) out[c] = tmp[c];
        done = d;
        int best = -1000, allmax = 1;
        for (int c = 0; c < W; c++) if (tmp[c] > best) best = tmp[c];
        if (best >= WINV - 60 || best <= -(WINV - 60)) break;      /* the result is already decided */
        (void)allmax;
    }
    NODE_LIMIT = 0;
    if (nodes_used) *nodes_used = NODES;
    return done;
}

/* ---------- thin wrappers used by the web page (WebAssembly) ----------
 * JavaScript cannot easily pass arrays, so results go into a small buffer it can read. */
static int OUT[W];
int *out_ptr(void) { return OUT; }

/* exact score of every column into OUT; entries are 0x7fffffff if the node budget ran out */
void js_scores(u64 cur, u64 mask, int moves, int weak, u64 node_limit) {
    set_node_limit(node_limit);
    column_scores(cur, mask, moves, weak, OUT);
    set_node_limit(0);
}

/* heuristic iterative deepening into OUT; returns the depth completed */
int js_search(u64 cur, u64 mask, int moves, int depth, u64 node_limit) {
    u64 used;
    return search(cur, mask, moves, depth, node_limit, OUT, &used);
}

double nodes_double(void) { return (double)NODES; }
