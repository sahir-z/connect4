"""Small web server for the local version, plus a text mode.
    python play.py            opens the browser page
    python play.py --text     plays in the terminal
"""
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from connect4 import (ROWS, COLS, EMPTY, P1, P2, new_board, legal_moves, drop, is_win,
                      is_full, other, show)
import perfect
import solver
from ai import (search_root, mcts, column_scores, winning_cells, landing_row, make_agent,
                WIN_SCORE)

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = 8352


# API for the web page
def check_board(board):
    """make sure the board from the page is 6x7 with only 0, 1, 2"""
    if not isinstance(board, list) or len(board) != ROWS:
        raise ValueError("bad board")
    for row in board:
        if not isinstance(row, list) or len(row) != COLS:
            raise ValueError("bad board")
        for value in row:
            if value not in (EMPTY, P1, P2):
                raise ValueError("bad board")


def clamp(value, low, high):
    return max(low, min(high, value))


def api_move(data):
    """drop a piece, report the new board and if the game ended"""
    board = data["board"]
    col = int(data["col"])
    player = int(data["player"])
    check_board(board)
    if player not in (P1, P2) or col not in legal_moves(board):
        raise ValueError("illegal move")

    row = landing_row(board, col)
    new = drop(board, col, player)
    reply = {"board": new, "row": row, "col": col, "winner": None, "line": None, "draw": False}
    if is_win(new, player):
        reply["winner"] = player
        reply["line"] = winning_cells(new, player)
    elif is_full(new):
        reply["draw"] = True
    return reply


def describe_score(score):
    if score >= WIN_SCORE:
        return "forced win"
    if score <= -WIN_SCORE:
        return "forced loss"
    return "%+d" % score


def api_ai(data):
    """ask an AI for its move"""
    board = data["board"]
    player = int(data["player"])
    check_board(board)
    kind = data.get("kind", "alphabeta")
    depth = clamp(int(data.get("depth", 4)), 1, 8)
    iterations = clamp(int(data.get("iterations", 1000)), 10, 20000)
    if len(legal_moves(board)) == 0:
        raise ValueError("no legal moves")

    if kind == "alphabeta" or kind == "minimax":
        use_pruning = (kind == "alphabeta")
        col, score, nodes = search_root(board, player, depth, pruning=use_pruning, ordering=True)
        if use_pruning:
            name = "Alpha-beta"
        else:
            name = "Minimax"
        text = "%s depth %d: column %d, score %s, %d nodes searched" % (
            name, depth, col + 1, describe_score(score), nodes)
    elif kind == "perfect":
        result = perfect.analyse(board, player)
        col = result["best"]
        text = perfect.describe(result)
    elif kind == "mcts":
        col, info = mcts(board, player, iterations)
        visits, win_rate = info[col]
        text = "MCTS %d rollouts: column %d, played %d times, win rate %d%%" % (
            iterations, col + 1, visits, round(100 * win_rate))
    else:
        col = make_agent("random")(board, player)
        text = "Random: column %d" % (col + 1)
    return {"col": col, "text": text}


def api_hint(data):
    """score every column (hint button)"""
    board = data["board"]
    player = int(data["player"])
    check_board(board)
    depth = clamp(int(data.get("depth", 5)), 1, 7)
    scores = column_scores(board, player, depth)
    best = max(scores, key=lambda c: (scores[c], -abs(c - 3)))     # ties go to the center
    # JSON keys have to be strings
    text_scores = {}
    for col in scores:
        text_scores[str(col)] = scores[col]
    return {"scores": text_scores, "best": best, "depth": depth}


def api_eval(data):
    """value of every column (evaluation bar)"""
    board = data["board"]
    player = int(data["player"])
    check_board(board)
    result = perfect.analyse(board, player, budget=int(data.get("budget", 5_000_000)))
    best = result["best"]
    if result["exact"]:
        result["text"] = solver.describe(result["scores"][best], result["stones"])
    else:
        result["text"] = "unsolved"
    text_scores = {}
    for col in result["scores"]:
        text_scores[str(col)] = result["scores"][col]
    result["scores"] = text_scores
    return result


ROUTES = {"/api/move": api_move, "/api/ai": api_ai, "/api/hint": api_hint, "/api/eval": api_eval}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # no logging
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/ping":            # lets the page check the server is up
            self._send(200, b'{"ok": true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if fn is None:
            return self._send(404, b"not found", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, json.dumps(fn(data)).encode(), "application/json")
        except Exception as e:                # send the error back
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")


def serve(open_browser=True, port=PORT):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)   # local machine only
    url = "http://127.0.0.1:%d/" % port
    print("Connect 4 is running at", url)
    print("Press Ctrl+C in this window to stop it.")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


# text version
def human_agent(board, player):
    show(board)
    while True:
        raw = input("Player %s, column (0-%d): " % ("X" if player == P1 else "O", COLS - 1))
        if raw.strip().isdigit() and int(raw) in legal_moves(board):
            return int(raw)
        print("Not a legal column.")


def text_game():
    kinds = ["human", "random", "minimax", "alphabeta", "mcts"]
    chosen = []
    for n in (1, 2):
        k = ""
        while k not in kinds:
            k = input("Player %d (%s): " % (n, "/".join(kinds))).strip().lower()
        chosen.append(k)
    agents = [human_agent if k == "human" else make_agent(k, depth=5, iterations=1000)
              for k in chosen]
    board, player = new_board(), P1
    while True:
        col = agents[player - 1](board, player)
        board = drop(board, col, player)
        if is_win(board, player):
            show(board)
            print("Player %s wins!" % ("X" if player == P1 else "O"))
            return
        if is_full(board):
            show(board)
            print("Draw.")
            return
        if chosen[player - 1] != "human":
            print("Player %s plays column %d" % ("X" if player == P1 else "O", col))
            if "human" not in chosen:
                show(board)
        player = other(player)


if __name__ == "__main__":
    if "--text" in sys.argv:
        text_game()
    else:
        serve(open_browser="--no-browser" not in sys.argv)
