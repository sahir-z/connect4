# Building the C engine (optional)

Everything works without it. Without the library, Python uses `solver.py` (slow but exact
late in the game) and the normal AIs. The web page does not need it either, because
`index.html` already contains `engine.wasm`.

## Native library (for Python, via native.py)

Linux / WSL:
    gcc -O3 -march=native -shared -fPIC -o engine/libc4.so engine/solver.c
macOS:
    clang -O3 -shared -fPIC -o engine/libc4.dylib engine/solver.c
Windows (MSYS2 / MinGW gcc):
    gcc -O3 -shared -o engine/c4.dll engine/solver.c

## WebAssembly (for the web page)

    clang --target=wasm32 -O3 -fno-builtin -nostdlib -DTT_BITS=21 -DHT_BITS=19 \
      -Wl,--no-entry -Wl,--export-memory -Wl,--export=init -Wl,--export=reset_table \
      -Wl,--export=out_ptr -Wl,--export=js_scores -Wl,--export=js_search \
      -Wl,--export=nodes_double -Wl,--export=solve \
      -Wl,--export=book_ptr -Wl,--export=book_set_size -Wl,--export=book_max_bytes -Wl,--export=book_entries \
      -Wl,--initial-memory=67108864 -Wl,--max-memory=67108864 -Wl,-z,stack-size=1048576 \
      -o engine/engine.wasm engine/solver.c
    python build_frontend.py      # pastes the new engine.wasm into index.html

TT_BITS/HT_BITS are smaller for WebAssembly so the tables and the 21 MB opening book fit in 64 MB of memory.
