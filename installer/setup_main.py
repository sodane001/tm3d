"""TM3D Viewer セットアップ（インストーラー兼アンインストーラー）。

管理者権限は不要（ユーザーごとのインストール）。
    TM3D_Viewer_Setup.exe                     画面に従ってインストール
    TM3D_Viewer_Setup.exe /S [/D=フォルダ] [/nosamples] [/nodesktop] [/noassoc]   無人インストール
    uninstall.exe [/S]                        アンインストール（「設定 > アプリ」からも可）
"""
from __future__ import annotations

import ctypes
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import winreg
import zipfile

APP = "TM3D Viewer"
VERSION = "3.11.0"
PUBLISHER = "TM3D Project"
EXE = "TM3D Viewer.exe"
UNINST_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\TM3DViewer"
PROGID = "TM3D.Map"
DEFAULT_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Programs", APP)
DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), APP)
BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
PAYLOAD = os.path.join(BASE, "payload.zip")
SELF = sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ------------------------------------------------------------------ 共通処理
def args():
    a = {"silent": False, "dir": None, "samples": True, "desktop": True, "assoc": True, "uninstall": False,
         "temp_dir": None}
    argv = sys.argv[1:]
    for i, x in enumerate(argv):   # /D= は最後に置き、空白を含んでもよい（一般的なインストーラーと同じ）
        if x.lower().startswith("/d="):
            argv = argv[:i] + [" ".join(argv[i:])]
            break
    for x in argv:
        u = x.lower()
        if u in ("/s", "/silent"):
            a["silent"] = True
        elif u.startswith("/d="):
            a["dir"] = x[3:]
        elif u == "/nosamples":
            a["samples"] = False
        elif u == "/nodesktop":
            a["desktop"] = False
        elif u == "/noassoc":
            a["assoc"] = False
        elif u == "/uninstall":
            a["uninstall"] = True
        elif u.startswith("/from-temp="):
            a["temp_dir"] = x[len("/from-temp="):]
    if os.path.basename(SELF).lower().startswith("uninstall"):
        a["uninstall"] = True
    return a


def installed_dir():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, UNINST_KEY) as k:
            return winreg.QueryValueEx(k, "InstallLocation")[0]
    except OSError:
        return None


def payload_info():
    with zipfile.ZipFile(PAYLOAD) as z:
        total = sum(i.file_size for i in z.infolist())
        samples = sum(i.file_size for i in z.infolist() if i.filename.startswith("maps/"))
    return total, samples


def stop_running_app():
    subprocess.run(["taskkill", "/F", "/IM", EXE], capture_output=True, creationflags=NO_WINDOW)
    time.sleep(0.5)


def powershell(script, env):
    e = dict(os.environ, **env)
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                   env=e, capture_output=True, creationflags=NO_WINDOW)


SHORTCUT_PS = r"""
$w = New-Object -ComObject WScript.Shell
$targets = @([Environment]::GetFolderPath('Programs'))
if ($env:TM3D_DESKTOP -eq '1') { $targets += [Environment]::GetFolderPath('Desktop') }
foreach ($d in $targets) {
  $s = $w.CreateShortcut((Join-Path $d 'TM3D Viewer.lnk'))
  $s.TargetPath = $env:TM3D_EXE
  $s.WorkingDirectory = $env:TM3D_DIR
  $s.IconLocation = $env:TM3D_ICON
  $s.Description = '3D 地図ビューア（.tm3d）'
  $s.Save()
}
"""
UNSHORTCUT_PS = r"""
foreach ($d in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
  $p = Join-Path $d 'TM3D Viewer.lnk'
  if (Test-Path $p) { Remove-Item $p -Force }
}
"""


def set_value(root, path, name, value, kind=winreg.REG_SZ):
    with winreg.CreateKey(root, path) as k:
        winreg.SetValueEx(k, name, 0, kind, value)


def delete_tree(root, path):
    try:
        with winreg.OpenKey(root, path, 0, winreg.KEY_ALL_ACCESS) as k:
            while True:
                try:
                    sub = winreg.EnumKey(k, 0)
                except OSError:
                    break
                delete_tree(root, path + "\\" + sub)
        winreg.DeleteKey(root, path)
    except OSError:
        pass


def notify_assoc_changed():
    try:
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)
    except Exception:  # noqa: BLE001
        pass


def install(opts, progress=lambda f, msg: None):
    d = opts["dir"]
    progress(0.0, "準備しています…")
    stop_running_app()
    os.makedirs(d, exist_ok=True)
    # 前のバージョンのプログラム部分は消してから入れ直す（地図やユーザーのファイルはそのまま）
    for sub in ("app", "viewer"):
        shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
    with zipfile.ZipFile(PAYLOAD) as z:
        items = [i for i in z.infolist() if opts["samples"] or not i.filename.startswith("maps/")]
        total = sum(i.file_size for i in items) or 1
        done = 0
        for i in items:
            out = os.path.join(d, *i.filename.split("/"))
            if i.is_dir():
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(i) as src, open(out, "wb") as dst:
                while True:
                    buf = src.read(1 << 20)
                    if not buf:
                        break
                    dst.write(buf)
                    done += len(buf)
                    progress(0.9 * done / total, f"ファイルをコピーしています… {i.filename}")
    os.makedirs(os.path.join(d, "maps"), exist_ok=True)
    progress(0.92, "アンインストーラーを登録しています…")
    uninst = os.path.join(d, "uninstall.exe")   # 小さなアンインストーラー（payload に同梱）
    exe = os.path.join(d, "app", EXE)
    icon = os.path.join(d, "tm3d.ico")
    H = winreg.HKEY_CURRENT_USER
    size_kb = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) // 1024
    for name, val in (("DisplayName", APP), ("DisplayVersion", VERSION), ("Publisher", PUBLISHER),
                      ("DisplayIcon", icon), ("InstallLocation", d),
                      ("UninstallString", f'"{uninst}"'), ("QuietUninstallString", f'"{uninst}" /S')):
        set_value(H, UNINST_KEY, name, val)
    for name, val in (("EstimatedSize", size_kb), ("NoModify", 1), ("NoRepair", 1)):
        set_value(H, UNINST_KEY, name, val, winreg.REG_DWORD)
    if opts["assoc"]:
        progress(0.95, ".tm3d ファイルを関連付けています…")
        set_value(H, r"Software\Classes\.tm3d", "", PROGID)
        set_value(H, r"Software\Classes\.tm3d", "Content Type", "application/x-tm3d")
        set_value(H, rf"Software\Classes\{PROGID}", "", "TM3D 3D地図")
        set_value(H, rf"Software\Classes\{PROGID}\DefaultIcon", "", icon)
        set_value(H, rf"Software\Classes\{PROGID}\shell\open\command", "", f'"{exe}" "%1"')
        set_value(H, rf"Software\Classes\Applications\{EXE}\shell\open\command", "", f'"{exe}" "%1"')
        set_value(H, rf"Software\Classes\Applications\{EXE}\SupportedTypes", ".tm3d", "")
        notify_assoc_changed()
    progress(0.97, "ショートカットを作っています…")
    powershell(SHORTCUT_PS, {"TM3D_EXE": exe, "TM3D_DIR": d, "TM3D_ICON": icon,
                             "TM3D_DESKTOP": "1" if opts["desktop"] else "0"})
    progress(1.0, "完了しました")


def uninstall(d, remove_data=False):
    stop_running_app()
    powershell(UNSHORTCUT_PS, {})
    H = winreg.HKEY_CURRENT_USER
    try:
        with winreg.OpenKey(H, r"Software\Classes\.tm3d") as k:
            mine = winreg.QueryValueEx(k, "")[0] == PROGID
    except OSError:
        mine = False
    if mine:
        delete_tree(H, r"Software\Classes\.tm3d")
    delete_tree(H, rf"Software\Classes\{PROGID}")
    delete_tree(H, rf"Software\Classes\Applications\{EXE}")
    delete_tree(H, UNINST_KEY)
    notify_assoc_changed()
    if d and os.path.isdir(d):
        # 自分で入れたものだけ消す（利用者が maps に置いた地図は残す）
        for sub in ("app", "viewer", "docs"):
            shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
        for f in ("README.md", "tm3d.ico", "uninstall.exe", "LICENSE-DATA.txt"):
            for _ in range(20):   # 元の uninstall.exe が終了するまで少し待つ
                try:
                    os.remove(os.path.join(d, f))
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.25)
        for f in ("hiroshima_peace_park.tm3d", "shibuya_scramble.tm3d", "sapporo_station.tm3d"):   # 渋谷は 3.10.x で入れたもの
            try:
                os.remove(os.path.join(d, "maps", f))
            except OSError:
                pass
        for p in (os.path.join(d, "maps"), d):
            try:
                os.rmdir(p)   # 空のときだけ消える
            except OSError:
                pass
    if remove_data:
        shutil.rmtree(DATA_DIR, ignore_errors=True)


def relaunch_from_temp(d, silent):
    """uninstall.exe 自身はインストール先にあって消せないため、一時フォルダへ写してから実行する"""
    tmp = os.path.join(tempfile.gettempdir(), f"tm3d_uninstall_{os.getpid()}.exe")
    shutil.copy2(SELF, tmp)
    cmd = [tmp, "/uninstall", f"/from-temp={d}"] + (["/S"] if silent else [])
    subprocess.Popen(cmd, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))


def schedule_self_delete():
    if getattr(sys, "frozen", False):
        subprocess.Popen(f'cmd /c ping -n 4 127.0.0.1 >nul & del /f /q "{SELF}"', creationflags=NO_WINDOW,
                         shell=False)


# ------------------------------------------------------------------ 画面
def run_gui_install(opts):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    total, samples = payload_info() if os.path.exists(PAYLOAD) else (0, 0)
    root = tk.Tk()
    root.title(f"{APP} {VERSION} セットアップ")
    root.geometry("560x420")
    root.resizable(False, False)
    try:
        root.iconbitmap(os.path.join(BASE, "tm3d.ico"))
    except Exception:  # noqa: BLE001
        pass
    font = ("Yu Gothic UI", 10)
    head = ("Yu Gothic UI", 15, "bold")
    root.option_add("*Font", font)
    banner = tk.Frame(root, bg="#1c2c46", height=74)
    banner.pack(fill="x")
    banner.pack_propagate(False)
    try:
        logo = tk.PhotoImage(file=os.path.join(BASE, "tm3d_64.png"))
        tk.Label(banner, image=logo, bg="#1c2c46").pack(side="left", padx=(16, 8))
    except Exception:  # noqa: BLE001
        logo = None
    tk.Label(banner, text=f"{APP}", fg="white", bg="#1c2c46", font=head).pack(side="left")
    tk.Label(banner, text=f"  3D 地図ビューア  v{VERSION}", fg="#a9bad3", bg="#1c2c46").pack(side="left", pady=(6, 0))
    body = tk.Frame(root, padx=22, pady=14)
    body.pack(fill="both", expand=True)
    foot = tk.Frame(root, padx=16, pady=12)
    foot.pack(fill="x", side="bottom")
    ttk.Separator(root).pack(fill="x", side="bottom")

    v_dir = tk.StringVar(value=opts["dir"] or installed_dir() or DEFAULT_DIR)
    v_samples = tk.BooleanVar(value=True)
    v_desktop = tk.BooleanVar(value=True)
    v_assoc = tk.BooleanVar(value=True)
    v_launch = tk.BooleanVar(value=True)
    state = {"page": 0}

    def clear():
        for w in body.winfo_children():
            w.destroy()
        for w in foot.winfo_children():
            w.destroy()

    def page_welcome():
        clear()
        tk.Label(body, text=f"{APP} をインストールします", font=("Yu Gothic UI", 12, "bold")).pack(anchor="w")
        upd = installed_dir()
        msg = ("独自形式の 3D 地図ファイル（.tm3d）を開いて、建物・地形・航空写真・道路を\n"
               "立体で見られるソフトです。地図上にピンで場所の名前を書き込めます。\n\n"
               "・管理者権限は不要です（このユーザーだけにインストール）\n"
               "・ブラウザは使わず、専用の画面（OpenGL）で直接描画します\n")
        if upd:
            msg += f"\nすでにインストールされています。上書きして更新します:\n{upd}\n"
        tk.Label(body, text=msg, justify="left").pack(anchor="w", pady=(8, 0))
        tk.Label(body, text="収録地図のデータ出典: 国土交通省 PLATEAU (CC BY 4.0) / © OpenStreetMap contributors (ODbL)\n"
                            "／ 国土地理院（航空写真・標高）", justify="left", fg="#666", font=("Yu Gothic UI", 9)) \
            .pack(anchor="w", side="bottom")
        ttk.Button(foot, text="キャンセル", command=root.destroy).pack(side="right")
        ttk.Button(foot, text="次へ >", command=page_options).pack(side="right", padx=8)

    def page_options():
        clear()
        tk.Label(body, text="インストール先", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        row = tk.Frame(body)
        row.pack(fill="x", pady=(4, 12))
        ttk.Entry(row, textvariable=v_dir).pack(side="left", fill="x", expand=True)

        def browse():
            p = filedialog.askdirectory(initialdir=os.path.dirname(v_dir.get()))
            if p:
                v_dir.set(os.path.join(os.path.normpath(p), APP))
        ttk.Button(row, text="参照…", command=browse).pack(side="left", padx=(6, 0))
        tk.Label(body, text="オプション", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        ttk.Checkbutton(body, text=f"サンプル地図を入れる（広島 平和記念公園、{samples / 1e6:.0f} MB。札幌の地図は別のファイルです）",
                        variable=v_samples).pack(anchor="w", pady=2)
        ttk.Checkbutton(body, text="デスクトップにショートカットを作る", variable=v_desktop).pack(anchor="w", pady=2)
        ttk.Checkbutton(body, text=".tm3d ファイルをダブルクリックで開けるようにする（関連付け）",
                        variable=v_assoc).pack(anchor="w", pady=2)
        need = lambda: (total if v_samples.get() else total - samples) / 1e6  # noqa: E731
        lbl = tk.Label(body, fg="#555")
        lbl.pack(anchor="w", pady=(14, 0))

        def upd(*_):
            lbl.config(text=f"必要なディスク容量: 約 {need():.0f} MB")
        v_samples.trace_add("write", upd)
        upd()
        ttk.Button(foot, text="キャンセル", command=root.destroy).pack(side="right")
        ttk.Button(foot, text="インストール", command=start).pack(side="right", padx=8)
        ttk.Button(foot, text="< 戻る", command=page_welcome).pack(side="right")

    def start():
        d = v_dir.get().strip()
        if not d or not os.path.isabs(d):
            messagebox.showerror(APP, "インストール先のフォルダを正しく指定してください。")
            return
        try:
            os.makedirs(d, exist_ok=True)
            t = os.path.join(d, ".write_test")
            open(t, "w").close()
            os.remove(t)
        except OSError as e:
            messagebox.showerror(APP, f"このフォルダには書き込めません:\n{d}\n\n{e}")
            return
        clear()
        tk.Label(body, text="インストールしています…", font=("Yu Gothic UI", 11, "bold")).pack(anchor="w")
        bar = ttk.Progressbar(body, length=500, mode="determinate", maximum=1000)
        bar.pack(pady=(18, 6))
        msg = tk.Label(body, text="", fg="#555", anchor="w", width=64)
        msg.pack(anchor="w")
        q = queue.Queue()
        o = dict(opts, dir=d, samples=v_samples.get(), desktop=v_desktop.get(), assoc=v_assoc.get())

        def work():
            try:
                install(o, lambda f, m: q.put(("p", f, m)))
                q.put(("done", None, None))
            except Exception as e:  # noqa: BLE001
                q.put(("err", None, str(e)))

        def poll():
            last = None
            try:
                while True:
                    last = q.get_nowait()
                    if last[0] == "p":
                        bar["value"] = last[1] * 1000
                        msg.config(text=last[2][:70])
                    else:
                        break
            except queue.Empty:
                pass
            if last and last[0] == "done":
                page_done(d)
            elif last and last[0] == "err":
                messagebox.showerror(APP, f"インストールに失敗しました:\n{last[2]}")
                root.destroy()
            else:
                root.after(60, poll)
        threading.Thread(target=work, daemon=True).start()
        poll()

    def finish(d):
        exe = os.path.join(d, "app", EXE) if d else ""
        if v_launch.get() and exe and os.path.exists(exe):
            subprocess.Popen([exe], cwd=d, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        root.destroy()

    def page_done(d):
        clear()
        tk.Label(body, text="インストールが完了しました", font=("Yu Gothic UI", 12, "bold")).pack(anchor="w")
        tk.Label(body, text=f"\n{APP} はスタートメニューから起動できます。\n"
                            ".tm3d ファイルはダブルクリックか、ウィンドウへのドラッグで開けます。\n\n"
                            f"インストール先: {d}\n"
                            "アンインストールは「設定 > アプリ > インストールされているアプリ」から行えます。",
                 justify="left", wraplength=510).pack(anchor="w")
        tk.Label(body, text="最初の起動（更新したときは更新後の最初の起動）で、基本の操作を案内する「使い方」が出ます。",
                 fg="#1c5fb8").pack(anchor="w", pady=(14, 0))
        ttk.Checkbutton(body, text=f"{APP} を起動する", variable=v_launch).pack(anchor="w", pady=(10, 0))
        ttk.Button(foot, text="完了", command=lambda: finish(d)).pack(side="right")

    page_welcome()
    root.mainloop()


def main():
    opts = args()
    if opts["uninstall"]:
        if opts["temp_dir"] is None:
            d = installed_dir() or os.path.dirname(SELF)
            if not opts["silent"]:
                r = ctypes.windll.user32.MessageBoxW(
                    None, f"{APP} をアンインストールしますか？\n\n{d}", f"{APP} のアンインストール", 0x24)
                if r != 6:
                    return
            if getattr(sys, "frozen", False):
                relaunch_from_temp(d, opts["silent"])
            else:
                uninstall(d)
            return
        d = opts["temp_dir"]
        remove_data = False
        if not opts["silent"]:
            remove_data = ctypes.windll.user32.MessageBoxW(
                None, "ビューアに保存されている設定やピン（ファイルに保存していないもの）も削除しますか？\n"
                      "「いいえ」を選ぶと残します。", f"{APP} のアンインストール", 0x124) == 6
        uninstall(d, remove_data)
        if not opts["silent"]:
            ctypes.windll.user32.MessageBoxW(None, f"{APP} をアンインストールしました。", APP, 0x40)
        schedule_self_delete()
        return
    if opts["silent"]:
        opts["dir"] = opts["dir"] or installed_dir() or DEFAULT_DIR
        install(opts)
        return
    run_gui_install(opts)


if __name__ == "__main__":
    main()
