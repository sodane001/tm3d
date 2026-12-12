"""TM3D Viewer アプリ本体（インストール版）。

- 内蔵の小さな HTTP サーバーでビューア（viewer/）と .tm3d ファイルを配信し、
  Microsoft Edge のアプリモード（アドレスバーのない専用ウィンドウ）で開く
- .tm3d をダブルクリック（関連付け）すると、そのファイルを開く
- すでに起動中なら、その起動中のサーバーにファイルを登録して新しいウィンドウを開く
- 開いているウィンドウからの生存通知が途絶えたら自動で終了する
"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser

APP = "TM3D Viewer"
PORT = 48765                       # 固定（ブラウザに保存されるピンが起動ごとに消えないように）
HERE = os.path.dirname(sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__))


def _find_root():
    """viewer/tm3d-viewer.js のあるフォルダを、exe の場所から上へさかのぼって探す。
    インストール先: <dir>/app/TM3D Viewer.exe と <dir>/viewer/、<dir>/maps/
    開発時: build/installer/app/TM3D Viewer/ から起動してもリポジトリ直下を見つける"""
    for start in (HERE, os.path.dirname(os.path.abspath(__file__))):
        d = start
        for _ in range(6):
            if os.path.isfile(os.path.join(d, "viewer", "tm3d-viewer.js")):
                return d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    return None


ROOT = _find_root() or HERE
DATA = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), APP)

files: dict[str, str] = {}         # token → 実ファイルのパス
last_ping = [time.time()]
started = [False]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".tm3d": "application/octet-stream", ".js": "text/javascript", ".webp": "image/webp"}

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/__tm3d":
            return self._json({"app": APP})
        if u.path == "/__alive":
            last_ping[0] = time.time()
            started[0] = True
            return self._json({"ok": True})
        if u.path == "/__register":
            if self.client_address[0] != "127.0.0.1":
                return self._json({"error": "forbidden"}, 403)
            p = urllib.parse.parse_qs(u.query).get("path", [""])[0]
            if not os.path.isfile(p):
                return self._json({"error": "not found"}, 404)
            return self._json({"url": register(p)})
        if u.path.startswith("/__file/"):
            tok = u.path.split("/")[2]
            p = files.get(tok)
            if not p or not os.path.isfile(p):
                self.send_error(404)
                return
            size = os.path.getsize(p)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with open(p, "rb") as f:
                shutil.copyfileobj(f, self.wfile, 1 << 20)
            return
        # viewer/ と maps/ 以外は配信しない
        if not (u.path.startswith("/viewer/") or u.path.startswith("/maps/") or u.path == "/favicon.ico"):
            self.send_error(404)
            return
        return super().do_GET()


def register(path: str) -> str:
    tok = uuid.uuid4().hex[:12]
    files[tok] = os.path.abspath(path)
    name = urllib.parse.quote(os.path.basename(path))
    return f"/__file/{tok}/{name}"


def viewer_url(file_url: str | None) -> str:
    q = "app=1" + (f"&file={urllib.parse.quote(file_url, safe='/')}" if file_url else "")
    return f"http://127.0.0.1:{PORT}/viewer/index.html?{q}"


def find_edge() -> str | None:
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
        if base:
            p = os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")
            if os.path.exists(p):
                return p
    return shutil.which("msedge")


def open_window(url: str):
    edge = find_edge()
    if edge:
        prof = os.path.join(DATA, "browser-profile")
        os.makedirs(prof, exist_ok=True)
        subprocess.Popen([edge, f"--app={url}", f"--user-data-dir={prof}", "--no-first-run",
                          "--no-default-browser-check", "--window-size=1440,900", "--disable-features=Translate"],
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    else:
        webbrowser.open(url)


def existing_server() -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/__tm3d", timeout=1.5) as r:
            return json.load(r).get("app") == APP
    except Exception:  # noqa: BLE001
        return False


def target_file() -> str | None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if args and os.path.isfile(args[0]):
        return os.path.abspath(args[0])
    sample = os.path.join(ROOT, "maps", "shibuya_scramble.tm3d")
    if not args and os.path.isfile(sample):
        return sample
    return None


def file_url_for(path: str | None) -> str | None:
    if path is None:
        return None
    rel = os.path.relpath(path, ROOT) if os.path.splitdrive(path)[0].lower() == os.path.splitdrive(ROOT)[0].lower() else ""
    if rel.replace(os.sep, "/").startswith("maps/"):
        return "../" + rel.replace(os.sep, "/")
    return register(path)


def message(text: str):
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, APP, 0x40)
    except Exception:  # noqa: BLE001
        print(text)


def main():
    if not os.path.isfile(os.path.join(ROOT, "viewer", "tm3d-viewer.js")):
        message("ビューアのファイル（viewer フォルダ）が見つかりません。\n"
                "インストーラー（TM3D_Viewer_Setup）でインストールしたものを起動してください。\n\n"
                f"起動した場所: {HERE}")
        return
    path = target_file()
    if existing_server():
        # 起動中のサーバーにファイルを登録して、新しいウィンドウだけ開く
        fu = None
        if path:
            rel = os.path.relpath(path, ROOT) if os.path.splitdrive(path)[0].lower() == os.path.splitdrive(ROOT)[0].lower() else ""
            if rel.replace(os.sep, "/").startswith("maps/"):
                fu = "../" + rel.replace(os.sep, "/")
            else:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/__register?path={urllib.parse.quote(path)}") as r:
                    fu = json.load(r)["url"]
        open_window(viewer_url(fu))
        return
    socketserver.ThreadingTCPServer.allow_reuse_address = False
    socketserver.ThreadingTCPServer.daemon_threads = True
    try:
        httpd = socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        message(f"ポート {PORT} が他のソフトで使われているため起動できません。")
        return
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    open_window(viewer_url(file_url_for(path)))
    # 生存通知（ビューアが 5 秒ごとに送る。最小化中は 1 分ごとに間引かれる）が 90 秒途絶えたら終了。最初の 2 分は起動待ち
    t0 = time.time()
    while True:
        time.sleep(2)
        if started[0] and time.time() - last_ping[0] > 90:
            break
        if not started[0] and time.time() - t0 > 120:
            break
    httpd.shutdown()


if __name__ == "__main__":
    main()
