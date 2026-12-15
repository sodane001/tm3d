"""札幌の街並みを同一視点・同一時刻で撮影する。地図は読み取り専用。
旧版と新版を別々に実行できる。HTML は出力先の index.html を使用する。
"""
from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from sapporo_scenes import Scene, STREET_SCENES

SUMMER = date(2026, 6, 25)
STREETS = {s.key: s for s in STREET_SCENES}
EXTRA = (
    Scene("northroad", "西5丁目樽川通", "北海道大学の東側から北へ", -432.,1365.,10.6,24,10*60,1,78,day=SUMMER),
    Scene("parking", "北大病院前の駐車場", "西5丁目樽川通の西側", -431.882,907.649,15.,61,11*60,1,118.53,day=SUMMER),
    Scene("odoripark", "大通公園を横切る道", "大通西3丁目・西4丁目の間", 102.308,-813.055,10.6,56,13*60,4,115,day=SUMMER),
    Scene("stationfront", "札幌駅へ", "北4条から駅南口の時計を望む", -10.643,-225.811,7.,18,10*60,4,86,day=SUMMER),
    Scene("junction", "北1条の車線", "北1条通と札幌駅前通", 72.198,-663.034,13.6,55,12*60,3,106,day=SUMMER),
    Scene("tramway", "市電のカーブ", "すすきの停留場の東側", 206.546,-1375.478,10.6,67,11*60,5,100,day=SUMMER),
    Scene("platform", "西8丁目の電停", "南1条通の中央を走る軌道", -366.435,-1097.128,-77.4,9,11*60,4,60,day=SUMMER),
    Scene("shop", "商店街の店先", "狸小路4丁目の飲食店前", 72.999,-1210.936,164.6,4,11*60,day=SUMMER),
    Scene("cocono", "ココノススキノ", "すすきの交差点から南西へ", 148.168,-1433.201,150.6,16,12*60,37,160,day=SUMMER),
    Scene("snowstreet", "雪の駅前通", "北2条の交差点を南から", 50.434,-535.867,28.6,25,11*60,4,52,
          day=date(2026,2,10),snow=True),
    Scene("wetrails", "雨の停留場", "狸小路の横断歩道から北へ", 177.613,-1193.698,6.6,3,13*60,day=SUMMER,weather="rain"),
    Scene("houses", "桑園の住宅街", "北14条西15丁目付近", -1668.553,746.117,-115.81,4,11*60,day=SUMMER),
    Scene("residence", "集合住宅の玄関", "南6条西11丁目付近", -788.673,-1750.812,68.7,8,11*60,day=SUMMER),
    Scene("shops", "路面店のひさし", "すすきの交差点の南西", 60.749,-1608.804,74.22,4,11*60,day=SUMMER),
)
SCENES = {**STREETS, **{s.key: s for s in EXTRA}}

# コードと同じ情報からサムネイル、写真、時刻、見どころを揃える。
NOTES = {
    "tram": ("市電", "車道の両脇を通るレールと乗降場を設け、低床車の3つの車体を連接部でつなぎました。車両は停車した状態です。"),
    "crossing": ("道路", "交差点を斜めに渡る縞模様に注目。車線の白線を横断歩道の手前で切り、中央分離帯には街路樹を並べました。"),
    "chikaho": ("歩道", "ガラスの上屋に7番の案内、扉、手すりを取り付けました。地図で歩けるのは地上部分です。"),
    "fourpla": ("建物", "建て替え後の札幌4丁目プレイス。低層部の横に長い格子、角を曲がるガラス面、4PLAの表示を見比べてください。"),
    "tanuki": ("狸小路", "駅前通側から4丁目へ。入口のアーチから屋根の骨組み、照明、足元のタイルまで続きます。"),
    "arcade": ("狸小路", "夜の通りを照らす帯状の照明と、軒先から突き出す看板。道の中央には誘導ブロックが延びています。"),
    "shop": ("狸小路", "店の間口に合わせて扉やひさしを設け、メニュー台や植木鉢を添えました。店頭の細部はイメージです。"),
    "moyuk": ("建物", "低層部と住居の塔を分けて形を取り、屋上の緑と階ごとに重なるバルコニーを表現しました。"),
    "susukino": ("建物", "交差点の両側で、すすきのビルの角の看板とココノススキノの大きな発光面が向かい合います。広告の絵柄は独自に描いています。"),
    "cocono": ("建物", "低層部の段差、交差点に面した角のスクリーン、上層階の縦長の窓を建物の外形に合わせました。"),
    "tramway": ("市電", "駅前通の両側から曲がる線路が、すすきの停留場の並行区間につながります。レールの間隔や停止線も見比べられます。"),
    "platform": ("市電", "南1条通の中央にはホーム、上屋と架線。駅前通の歩道際にある狸小路停留場とは線路の位置が異なります。"),
    "junction": ("道路", "中央分離帯の切れ目、横断歩道と停止線の間隔、進む方向を示す矢印を交差点の形に合わせました。"),
    "stationfront": ("道路", "札幌駅の時計に向かって続く並木と両側の歩道。斜めの横断歩道を渡った先に、分離帯と出入口が並びます。"),
    "odoripark": ("道路", "二つの噴水の間を駅前通が通ります。公園の両側に横断歩道を設け、通りの中央に緑地を加えました。"),
    "northroad": ("道路", "空中写真で繰り返し確認できる白線を手がかりに片側2車線を推定し、車の位置と向きをそろえました。"),
    "parking": ("道路", "構内路を空けて区画線を引き直し、写真から車体を読み取れた区画に駐車中の車を置きました。駐車状況は推定です。"),
    "busstop": ("歩道", "バス停の標柱と上屋、建物脇の自動販売機、その間を通る黄色い誘導ブロックが目印です。"),
    "hydrant": ("歩道", "札幌の黄色い消火栓と表示柱、赤いポスト。通行部分や街路樹に重ならないよう、位置を調整しました。"),
    "shops": ("建物", "幹線道路から少し入った街路にも、ガラスの店先、ひさし、柱を追加しました。壁ごとに幅や向きを変えています。"),
    "residence": ("建物", "集合住宅の入口にガラス扉やひさし、集合ポストを付け、玄関の向きを道路側に合わせました。"),
    "houses": ("建物", "通りに面した住宅に玄関扉やひさしを追加しました。位置や仕上げは壁の長さや用途から推定しています。"),
    "wetrails": ("市電", "雨でぬれた道路と、乗降場の端、レールの上面の光り方を材質ごとに変えています。"),
    "snowstreet": ("道路", "積雪時の交差点。ガラス張りの出入口、歩道、中央分離帯が冬の光の中でどう見えるかを比べられます。"),
}


def catalog():
    if set(NOTES) != set(SCENES):
        raise ValueError("撮影位置と説明の不一致")
    rows = []
    for key, (group, note) in NOTES.items():
        s = SCENES[key]
        hour, minute = divmod(s.minute, 60)
        rows.append(dict(key=key, title=s.title, place=s.location, group=group, note=note,
                         time=f"{hour:02d}:{minute:02d}", day=s.day.isoformat(),
                         weather="積雪" if s.snow else "雨" if s.weather == "rain" else "晴れ",
                         mode="俯瞰" if s.distance else "地上", preset=key in STREETS))
    return rows


def shoot(path: Path, side: str, folder: Path, width: int):
    import moderngl
    from PySide6.QtGui import QFontDatabase
    import renderer
    from tm3d_app import QApplication, clock_image

    app = QApplication([])
    font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "consolab.ttf"
    if font.is_file():
        QFontDatabase.addApplicationFont(str(font))
    ctx = moderngl.create_standalone_context(require=330)
    r = renderer.Renderer(ctx)
    r.make_clock_texture = clock_image
    r.set_quality(3)
    r.set_shader(4)
    r.draw_dist = 0.
    prepared = renderer.prepare(str(path), compress=r.compress_ok)
    if not prepared.sapporo or bool(prepared.meta.get("sapporo_streets")) != (side == "after"):
        raise ValueError("指定した地図と更新前後の指定が一致しません")
    r.load(prepared)
    del prepared
    frame = ctx.simple_framebuffer((width, width * 5 // 8))
    (folder / side).mkdir(parents=True, exist_ok=True)
    if side == "after":
        (folder / "thumb").mkdir(exist_ok=True)
    try:
        for item in catalog():
            key = item["key"]
            scene = SCENES[key]
            scene.apply(r)
            r.frame(frame, *frame.size, 0., time_s=scene.preview_time)
            img = Image.frombytes("RGB", frame.size, frame.read(), "raw", "RGB", 0, -1)
            error = ctx.error
            if error != "GL_NO_ERROR":
                raise RuntimeError(f"{key} {error}")
            img.save(folder / side / f"{key}.webp", quality=93, method=5)
            if side == "after":
                img.resize((320, 200), Image.Resampling.LANCZOS).save(folder / "thumb" / f"{key}.webp", quality=87)
            print(side, key, error, flush=True)
    finally:
        frame.release()
        r.dispose_map()
        app.quit()
    if side == "after":
        data = json.dumps(catalog(), ensure_ascii=False, indent=2)
        (folder / "scenes.js").write_text("const SCENES = " + data + ";\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("before", "after"))
    parser.add_argument("map", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"screenshots"/"sapporo-streets-20261214")
    parser.add_argument("--width", type=int, default=1920)
    args = parser.parse_args()
    if args.width < 320 or args.width % 8:
        parser.error("横幅は320以上、8の倍数で指定してください")
    shoot(args.map, args.side, args.output, args.width)
