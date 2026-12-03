"""Builds index.html (the web page, also served by GitHub Pages) from web/template.html.

It pastes in two things so the page works as ONE self-contained file (no server needed):
  - engine/engine.wasm (the C solver compiled to WebAssembly), as base64 text
  - the experiment results (results/results.json and results/analysis.json) for the Analysis tab
Run it again after re-running the experiments or rebuilding the engine:   python build_frontend.py
"""
import base64, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
path = lambda *p: os.path.join(HERE, *p)


def load(name):
    try:
        with open(path("results", name)) as f:
            return json.load(f)
    except OSError:
        return {}


def main():
    with open(path("web", "template.html"), encoding="utf-8") as f:
        page = f.read()
    with open(path("engine", "engine.wasm"), "rb") as f:
        wasm = base64.b64encode(f.read()).decode()
    results = {"experiments": load("results.json"), "analysis": load("analysis.json")}
    page = page.replace("/*WASM_B64*/", wasm).replace("/*RESULTS_JSON*/", json.dumps(results).replace("</", "<\\/"))
    with open(path("web", "connect4_lab.html"), "w", encoding="utf-8") as f:       # body-only version for hosting
        f.write(page)
    head = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n')
    title_end = page.index("</style>") + len("</style>")
    full = head + page[:title_end] + "\n</head>\n<body>\n" + page[title_end:] + "\n</body>\n</html>\n"
    with open(path("index.html"), "w", encoding="utf-8") as f:
        f.write(full)
    print("wrote index.html (%d KB)" % (len(full) // 1024))


if __name__ == "__main__":
    main()
