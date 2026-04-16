"""
HTTP server cục bộ để xem icon_gallery.html (tránh hạn chế file:// với ảnh).

Chạy: python serve_icon_gallery.py
Mở: http://127.0.0.1:8765/icon_gallery.html
"""

from __future__ import annotations

import argparse
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    import build_icon_gallery

    build_icon_gallery.main()

    url = f"http://127.0.0.1:{args.port}/icon_gallery.html"

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(ROOT), **kw)

        def log_message(self, fmt, *log_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    if not args.no_browser:
        webbrowser.open(url)
    print(f"Serving {ROOT}")
    print(f"Gallery: {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
