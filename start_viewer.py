"""TM3D Viewer を起動する（ローカル HTTP サーバーを立ててブラウザで開く）。

    python start_viewer.py                      # 広島のサンプルを開く
    python start_viewer.py maps/xxxx.tm3d       # 任意の .tm3d を開く
"""
import functools
import http.server
import os
import socketserver
import sys
import threading
import urllib.parse
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = args[0] if args else "maps/hiroshima_peace_park.tm3d"
    rel = os.path.relpath(os.path.abspath(target), ROOT).replace(os.sep, "/")
    port = int(os.environ.get("TM3D_PORT", "8765"))
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=ROOT)
    handler.extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                              ".tm3d": "application/octet-stream", ".js": "text/javascript"}
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/viewer/index.html?file=../{urllib.parse.quote(rel)}"
        print(f"TM3D Viewer: {url}\n終了するには Ctrl+C")
        if "--no-browser" not in sys.argv:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
