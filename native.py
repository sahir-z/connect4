"""Wrapper for the C solver (engine/solver.c). Optional: without the C library we use solver.py.
Build it with: gcc -O3 -shared -fPIC -o engine/libc4.so engine/solver.c
"""
import ctypes
import os
import sys

from bitboard import to_bitboards, W

HERE = os.path.dirname(os.path.abspath(__file__))
UNKNOWN = 0x7fffffff          # C returns this when it runs out of nodes
FULL_COLUMN = -1000           # C returns this for a full column

lib = None                    # None = not loaded yet, False = not found


def library_names():
    if sys.platform == "win32":
        return ["c4.dll"]
    if sys.platform == "darwin":
        return ["libc4.dylib", "libc4.so"]
    return ["libc4.so"]


def set_up_functions(c_lib):
    u64 = ctypes.c_uint64
    int_array = ctypes.POINTER(ctypes.c_int)
    c_lib.init()
    c_lib.solve.restype = ctypes.c_int
    c_lib.solve.argtypes = [u64, u64, ctypes.c_int, ctypes.c_int]
    c_lib.column_scores.restype = None
    c_lib.column_scores.argtypes = [u64, u64, ctypes.c_int, ctypes.c_int, int_array]
    c_lib.search.restype = ctypes.c_int
    c_lib.search.argtypes = [u64, u64, ctypes.c_int, ctypes.c_int, u64, int_array,
                             ctypes.POINTER(u64)]
    c_lib.nodes_searched.restype = u64
    c_lib.set_node_limit.argtypes = [u64]
    c_lib.was_aborted.restype = ctypes.c_int
    c_lib.book_ptr.restype = ctypes.c_void_p
    c_lib.book_max_bytes.restype = u64
    c_lib.book_set_size.argtypes = [u64]
    c_lib.book_entries.restype = u64


def load():
    global lib
    if lib is not None:
        return lib
    lib = False
    for name in library_names():
        path = os.path.join(HERE, "engine", name)
        if not os.path.exists(path):
            continue
        try:
            c_lib = ctypes.CDLL(path)
        except OSError:
            continue
        set_up_functions(c_lib)
        lib = c_lib
        load_book(c_lib)
        break
    return lib


BOOK_FILE = os.path.join(HERE, "book_12ply_distances.dat")


def load_book(c_lib):
    """Give the C solver the 12-stone opening book, if the file is there."""
    if not os.path.exists(BOOK_FILE):
        return
    with open(BOOK_FILE, "rb") as f:
        data = f.read()
    if len(data) % 5 != 0 or len(data) > c_lib.book_max_bytes():
        return
    ctypes.memmove(c_lib.book_ptr(), data, len(data))
    c_lib.book_set_size(len(data))


def book_entries():
    return load().book_entries() if load() else 0


def available():
    return bool(load())


def nodes_searched():
    return load().nodes_searched()


def exact_scores(board, player, weak=False, node_limit=0):
    """exact score of each legal column, or None if it needed more than node_limit nodes"""
    c_lib = load()
    cur, mask, moves = to_bitboards(board, player)
    c_lib.set_node_limit(node_limit)
    out = (ctypes.c_int * W)()                     # C fills in 7 numbers
    c_lib.column_scores(cur, mask, moves, 1 if weak else 0, out)
    c_lib.set_node_limit(0)

    scores = {}
    for col in range(W):
        if out[col] == FULL_COLUMN:
            continue
        if out[col] == UNKNOWN:
            return None
        scores[col] = out[col]
    return scores


def heuristic_scores(board, player, depth, node_limit=0):
    """iterative deepening alpha-beta in C. Returns (scores, depth_reached, nodes)"""
    c_lib = load()
    cur, mask, moves = to_bitboards(board, player)
    out = (ctypes.c_int * W)()
    nodes = ctypes.c_uint64(0)
    depth_reached = c_lib.search(cur, mask, moves, depth, node_limit, out, ctypes.byref(nodes))
    scores = {}
    for col in range(W):
        if out[col] != FULL_COLUMN:
            scores[col] = out[col]
    return scores, depth_reached, nodes.value
