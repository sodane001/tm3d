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
import argparse
import hashlib
from pathlib import Path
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
BUNDLED_DOCS = ("SOFTWARE_SPEC.md", "TM3D_SPEC.md", "SAPPORO_LIGHT.md")   # インストーラーに入れる docs/ の文書（ほかの文書は入れない）
SEPARATE_MAPS = ("sapporo_station.tm3d",)      # インストーラーとは別のファイルとして配る地図（大きいので分ける）

DATA_LICENSE = """TM3D Viewer のサンプル地図（同梱の広島、別に配る札幌の .tm3d）のデータ出典

- 建物の 3D モデル、道路の敷地の形・土地利用: 国土交通省 Project PLATEAU 3D 都市モデル（CC BY 4.0）
  https://www.mlit.go.jp/plateau/
- 札幌の遠景の建物（data/sapporo_skyline.npz）は、同プロジェクトの 2020 年度札幌市の
  Flateau から位置・外接矩形・高さ・街区の密度を集計して作成。遠景の窓や明かりは演出です。
  (c) Pacific Spatial Solutions, inc. 2023 CC BY 4.0
  https://source.coop/pacificspatial/flateau   https://creativecommons.org/licenses/by/4.0/
- 道路・建物名・店舗名など: © OpenStreetMap contributors（ODbL 1.0）
  https://www.openstreetmap.org/copyright
- 標高、緑地・樹木・車の位置の読み取り、真上から見た地図と航空写真: 国土地理院（標高タイル・地理院タイル・シームレス空中写真）。
  札幌では 3D の地面を独自に描画し、真上からの航空写真には地理院タイルを加工して使用しています。
  札幌の遠景（data/sapporo_hills.npz）は国土地理院の標高タイル（DEM10B）を加工して作成しました。
  https://maps.gsi.go.jp/development/ichiran.html

地面の塗り分け、箱形の建物に付けた屋根・屋上の設備・ベランダ・外壁の色、車両・路面標示・看板、
材質と光の計算（SURF）は、上記のデータから自動で生成したもので、実際とは異なります。
地図の外側（周辺）の建物は、PLATEAU の箱の形をもとにした簡易モデルです。
原爆ドーム・平和記念資料館・広島国際会議場・レストハウス・原爆死没者慰霊碑・平和の灯・原爆の子の像（広島）、
札幌駅・さっぽろテレビ塔・北海道庁旧本庁舎・時計台（札幌）は、OpenStreetMap・PLATEAU の形と高さに合わせ、
公開されている写真を参考に独自に作成したモデルで、写真そのものは含みません。細部は推定で、実物とは異なります。
札幌の都心の建物の窓は、PLATEAU の建物テクスチャから読み取った壁の色・窓の有無をもとに描いたものです。
札幌の街路・市電・停留場・建物外形の一部は © OpenStreetMap contributors（ODbL 1.0）のデータを加工しています。
駅前通、狸小路、市電、再開発ビルなどは、札幌市・札幌市交通事業振興公社・事業者などの公開資料を参考に独自に造形しました。
出入口や街路設備の位置、路面標示、外装や店頭の表現には推定を含み、現在の営業・交通状況は反映していません。
  https://www.city.sapporo.jp/sogokotsu/shisaku/romen/loopka-jigyougaiyou.html
  https://www.stsp.or.jp/museum/a1200%E5%BD%A2/
  https://tanukikoji.or.jp/about-tanukikoji/

札幌の夜空の恒星データ（data/stars.tsv）
HYG Stellar Database v4.1, David Nash (Astronexus) から 8 等以上の明るさの恒星を抽出。
赤経・赤緯と明るさ・色指数を抜粋して丸め、色指数がない星は 0.5 としました。
https://github.com/astronexus/HYG-Database/tree/main/hyg/CURRENT
恒星データは元のデータ、加工後のデータともに CC BY-SA 4.0 で提供します。
https://creativecommons.org/licenses/by-sa/4.0/

天の川の輝度・色指数（data/milky_way.npz）
Deep Star Maps 2020 の銀河座標の背景から作成。明るい星は含みません。
NASA/Goddard Space Flight Center Scientific Visualization Studio.
Gaia DR2: ESA/Gaia/DPAC. Ernie Wright (STC). https://svs.gsfc.nasa.gov/4851/

太陽と月の地心位置（data/ephemeris.npz）
NASA/JPL Solar System Dynamics, DE440s を Skyfield で 6 時間おきに加工しました。
https://ssd.jpl.nasa.gov/planets/eph_export.html
https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/

月面の色と標高（data/lroc_color_poles_1k.jpg、data/ldem_4_uint.tif、
望遠用の data/lroc_color_poles_4k.tif、data/ldem_16_uint.tif）
NASA's Scientific Visualization Studio, CGI Moon Kit (2019)
Lunar Reconnaissance Orbiter / LROC WAC Color Mosaic, Arizona State University
Lunar Reconnaissance Orbiter / Lunar Orbiter Laser Altimeter (LOLA)
https://svs.gsfc.nasa.gov/4720/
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


def sha256_file(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def write_portable_zip(dest, out, app):
    """展開版の札幌地図と、今回作成したアプリのファイルだけを格納・照合する。"""
    # dist 内の古い DLL や、利用者が追加したファイルは配布しない。
    folder = f"TM3D_Sapporo_{VERSION}"
    relative = [Path("Viewer") / f.relative_to(app) for f in app.rglob("*") if f.is_file()]
    relative.extend(map(Path, ("札幌の空と光.bat", "LICENSE-DATA.txt", "SAPPORO_LIGHT.md",
                                "sapporo_station.tm3d")))
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for rel in sorted(relative):
            file = out / rel
            if file.is_symlink() or not file.resolve().is_relative_to(out.resolve()):
                raise ValueError(f"出力フォルダー外のファイルです {file}")
            stored = rel.suffix.lower() in {".tm3d", ".jpg", ".jpeg", ".npz"}
            z.write(file, f"{folder}/{rel.as_posix()}",
                    compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        for rel in relative:
            with z.open(f"{folder}/{rel.as_posix()}") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != sha256_file(out / rel):
                    raise ValueError(f"ZIP の検証に失敗しました {rel}")


def archive_portable(out, app):
    archive = out / f"TM3D_Sapporo_Portable_{VERSION}.zip"
    tmp = archive.with_suffix(".zip.part")
    write_portable_zip(tmp, out, app)
    tmp.replace(archive)
    files = (archive, out / f"TM3D_Viewer_Setup_{VERSION}.exe", out / "sapporo_station.tm3d",
             out / "Viewer" / "TM3D Viewer.exe", out / "札幌の空と光.bat")
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(out).as_posix()}\n" for p in files),
        encoding="utf-8")
    print(f"→ {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


def main(*, portable=False, refresh_icon=True):
    # 作業フォルダーがプロジェクト内の build の下にある場合にだけ整理する。
    root = os.path.realpath(os.path.join(ROOT, "build"))
    work = os.path.realpath(B)
    if os.path.commonpath((root,work))!=root or work==root or os.path.basename(work)!="installer":
        raise ValueError(f"作業フォルダーを確認してください {work}")
    if os.path.exists(B):
        shutil.rmtree(B)
    os.makedirs(B)
    ico = os.path.join(B, "tm3d.ico")
    make_icon.draw(256).save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    make_icon.draw(256).resize((52, 52)).save(os.path.join(B, "tm3d_64.png"))
    if refresh_icon:
        shutil.copy(ico, os.path.join(ROOT, "viewer", "favicon.ico"))

    print("[1/3] アプリ本体とアンインストーラー")
    tut = os.path.join(B, "tutorial")
    make_tutorial_images(tut)
    # 専用ビューア（ブラウザを使わないネイティブ版: Qt ＋ OpenGL）
    encoder = os.path.join(ROOT,"native","texture_bc1.dll")
    extension = ["--add-binary",f"{encoder};."] if os.path.isfile(encoder) else []
    pyinstaller(*extension, "--onedir", "--windowed", "--name", "TM3D Viewer", "--icon", ico,
                "--paths", os.path.join(ROOT, "native"), "--paths", os.path.join(ROOT, "tools"),
                "--hidden-import", "glcontext", "--hidden-import", "glcontext.wgl",
                "--add-data", f"{ico};.", "--add-data", f"{tut};tutorial",
                "--add-data", f"{os.path.join(ROOT, 'native', 'data')};data",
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
    if portable:
        # Python や管理者権限なしで札幌を直接開ける形も一緒に置く。
        # 設定やピンの保存場所は通常のインストール版と共通。
        if not os.path.isfile(os.path.join(out,"sapporo_station.tm3d")):
            raise FileNotFoundError("展開版には札幌の地図が必要です")
        shutil.copytree(app, os.path.join(out, "Viewer"), dirs_exist_ok=True)
        shutil.copy2(os.path.join(ROOT,"docs","SAPPORO_LIGHT.md"),out)
        launcher = os.path.join(out,"札幌の空と光.bat")
        with open(launcher,"w",encoding="ascii",newline="\r\n") as fh:
            fh.write(PORTABLE_LAUNCHER)
        print("→",launcher)
        archive_portable(Path(out), Path(app))


PORTABLE_LAUNCHER = r"""@echo off
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%Viewer\TM3D Viewer.exe" goto missing
if not exist "%ROOT%sapporo_station.tm3d" goto missing
start "" "%ROOT%Viewer\TM3D Viewer.exe" "%ROOT%sapporo_station.tm3d" --scene=sunset --page=sky --shader=photo --quality=high --draw=0
exit /b 0
:missing
echo Please keep the Viewer folder and sapporo_station.tm3d beside this launcher.
pause
exit /b 1
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable",action="store_true",help="展開したアプリ、札幌の起動ファイル、地図入りの ZIP と SHA256SUMS.txt も作る")
    parser.add_argument("--keep-icon",action="store_true",help="旧ブラウザ版のアイコンを更新しない")
    options = parser.parse_args()
    main(portable=options.portable,refresh_icon=not options.keep_icon)
