"""インストーラーを作る。

    python installer/build.py            → dist/v<版>/TM3D_Viewer_Setup_<版>.exe
                                           dist/v<版>/sapporo_station.tm3d（別に配る地図）と LICENSE-DATA.txt

1. アイコンを描く
2. アプリ本体（TM3D Viewer.exe。使い方のチュートリアルの画像を screenshots/ から縮小して入れる）と
   アンインストーラー（uninstall.exe）を PyInstaller で作る
3. ビューア・サンプル地図（広島）・文書と一緒に payload.zip にまとめる
4. payload.zip を内蔵したセットアップ（1 ファイルの exe）を作る
5. 大きな地図（札幌）はインストーラーに入れず、同じフォルダーに .tm3d のまま置く
"""
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
B = os.path.join(ROOT, "build", "installer")
sys.path.insert(0, HERE)
import make_icon  # noqa: E402
from setup_main import VERSION  # noqa: E402

BUNDLED_MAPS = ("hiroshima_peace_park.tm3d",)      # インストーラーに入れるサンプル地図
BUNDLED_DOCS = ("SOFTWARE_SPEC.md", "TM3D_SPEC.md")   # インストーラーに入れる docs/ の文書（ほかの文書は入れない）
SEPARATE_MAPS = ("sapporo_station.tm3d",)      # インストーラーとは別のファイルとして配る地図（大きいので分ける）

DATA_LICENSE = """TM3D Viewer のサンプル地図（同梱の広島、別に配る札幌の .tm3d）のデータ出典

- 建物の 3D モデル、道路の敷地の形・土地利用: 国土交通省 Project PLATEAU 3D 都市モデル（CC BY 4.0）
  https://www.mlit.go.jp/plateau/
- 道路・建物名・店舗名など: © OpenStreetMap contributors（ODbL 1.0）
  https://www.openstreetmap.org/copyright
- 標高、緑地・樹木・車の位置の読み取り、真上から見た地図: 国土地理院（標高タイル・地理院タイル・シームレス空中写真。
  空中写真は表示には使っていません）
  https://maps.gsi.go.jp/development/ichiran.html

地面の塗り分け、箱形の建物に付けた屋根・屋上の設備・ベランダ・外壁の色、車両・路面標示・看板、
材質と光の計算（SURF）は、上記のデータから自動で生成したもので、実際とは異なります。
地図の外側（周辺）の建物は、PLATEAU の箱の形をもとにした簡易モデルです。
原爆ドーム・平和記念資料館・広島国際会議場・レストハウス・原爆死没者慰霊碑・平和の灯・原爆の子の像（広島）、
札幌駅・さっぽろテレビ塔・北海道庁旧本庁舎・時計台（札幌）は、OpenStreetMap・PLATEAU の形と高さに合わせ、
公開されている写真を参考に独自に作成したモデルで、写真そのものは含みません。細部は推定で、実物とは異なります。
札幌の都心の建物の窓は、PLATEAU の建物テクスチャから読み取った壁の色・窓の有無をもとに描いたものです。
"""


# ビューアの使い方のチュートリアルに載せる画面の画像（元の画像 → アプリの tutorial/ の名前）
TUTORIAL_SHOTS = (("screenshots/v3.11.0/welcome.png", "1_open.jpg"),
                  ("screenshots/v3.11.0/hiroshima_overview.png", "2_view.jpg"),
                  ("screenshots/v3.11.0/hiroshima_walk.png", "3_walk.jpg"))
TUTORIAL_SIZE = (1120, 700)    # 表示は 560×350。高 DPI の画面でもぼやけないよう 2 倍で持つ


def make_tutorial_images(out):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    for src, name in TUTORIAL_SHOTS:
        im = Image.open(os.path.join(ROOT, *src.split("/"))).convert("RGB")
        im.resize(TUTORIAL_SIZE, Image.LANCZOS).save(os.path.join(out, name), quality=88, optimize=True)


def pyinstaller(*a):
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN",
                    "--workpath", os.path.join(B, "work"), "--specpath", os.path.join(B, "spec"), *a], check=True)


def main():
    shutil.rmtree(B, ignore_errors=True)
    os.makedirs(B)
    ico = os.path.join(B, "tm3d.ico")
    make_icon.draw(256).save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    make_icon.draw(256).resize((52, 52)).save(os.path.join(B, "tm3d_64.png"))
    shutil.copy(ico, os.path.join(ROOT, "viewer", "favicon.ico"))

    print("[1/3] アプリ本体とアンインストーラー")
    tut = os.path.join(B, "tutorial")
    make_tutorial_images(tut)
    # 専用ビューア（ブラウザを使わないネイティブ版: Qt ＋ OpenGL）
    pyinstaller("--onedir", "--windowed", "--name", "TM3D Viewer", "--icon", ico,
                "--paths", os.path.join(ROOT, "native"), "--paths", os.path.join(ROOT, "tools"),
                "--hidden-import", "glcontext", "--hidden-import", "glcontext.wgl",
                "--add-data", f"{ico};.", "--add-data", f"{tut};tutorial",
                "--exclude-module", "tkinter", "--exclude-module", "matplotlib", "--exclude-module", "scipy",
                "--distpath", os.path.join(B, "app"), os.path.join(ROOT, "native", "tm3d_app.py"))
    pyinstaller("--onefile", "--windowed", "--name", "uninstall", "--icon", ico,
                "--distpath", os.path.join(B, "uninst"), os.path.join(HERE, "setup_main.py"))

    print("[2/3] payload.zip")
    payload = os.path.join(B, "payload.zip")
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        app = os.path.join(B, "app", "TM3D Viewer")
        for r, _, fs in os.walk(app):
            for f in fs:
                p = os.path.join(r, f)
                z.write(p, "app/" + os.path.relpath(p, app).replace(os.sep, "/"))
        for f in BUNDLED_DOCS:
            z.write(os.path.join(ROOT, "docs", f), "docs/" + f)
        for f in BUNDLED_MAPS:
            p = os.path.join(ROOT, "maps", f)
            if os.path.exists(p):
                z.write(p, "maps/" + f, compress_type=zipfile.ZIP_STORED)  # 中身は圧縮済み
        z.write(os.path.join(ROOT, "README.md"), "README.md")
        z.write(ico, "tm3d.ico")
        z.write(os.path.join(B, "uninst", "uninstall.exe"), "uninstall.exe")
        z.writestr("LICENSE-DATA.txt", DATA_LICENSE)

    print("[3/3] セットアップ")
    out = os.path.join(ROOT, "dist", f"v{VERSION}")      # 版ごとのフォルダーに出力する
    sep = ";"
    pyinstaller("--onefile", "--windowed", "--name", f"TM3D_Viewer_Setup_{VERSION}", "--icon", ico,
                "--add-data", f"{payload}{sep}.", "--add-data", f"{ico}{sep}.",
                "--add-data", f"{os.path.join(B, 'tm3d_64.png')}{sep}.",
                "--distpath", out, os.path.join(HERE, "setup_main.py"))
    exe = os.path.join(out, f"TM3D_Viewer_Setup_{VERSION}.exe")
    print(f"→ {exe} ({os.path.getsize(exe) / 1e6:.1f} MB)")
    # 別に配る地図: .tm3d のまま、インストーラーの隣に置く（出典の説明も添える）
    for f in SEPARATE_MAPS:
        p = os.path.join(ROOT, "maps", f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, f))
            print(f"→ {os.path.join(out, f)} ({os.path.getsize(p) / 1e6:.1f} MB)")
    with open(os.path.join(out, "LICENSE-DATA.txt"), "w", encoding="utf-8") as fh:
        fh.write(DATA_LICENSE)


if __name__ == "__main__":
    main()
