# 札幌　空と光

TM3D Viewer 3.12.0 の Windows 版と `sapporo_station.tm3d` を使います。札幌駅から中島公園、豊平川まで、同じ街を季節と時刻を変えて歩けます。画面では雲や水が動き続け、空の日時は利用者が指定できます。

## まずは夕方の大通から

1. 展開版では `札幌の空と光.bat` をダブルクリックします。インストール版では「ファイルを開く」から別配布の札幌の地図を開き、左の星形ボタン（空と光）を押します。
2. 「空と光」の「景色を選ぶ」から「大通の夕暮れ」を押します。展開版では最初からこの景色が開きます。シェーダーが「標準」以下なら、先に「リアルに切り替える」を押します。
3. 太陽の高さを描いたグラフを右に少しずつなぞってください。西の山に日が沈むと、窓の明かりと街灯が浮かび上がります。「再生」を押すと、今の時刻から 24 時間分を 1 分ずつ進めます。
4. 「風景ツアー」では、朝の菖蒲池から北の星空まで 24 場面を約 1 分 54 秒で巡ります。地図をその場で描くため動画ファイルは不要です。音は鳴りません。

| ツアー中の操作 | 動作 |
|---|---|
| 画面をクリック、または Space | 一時停止・再開 |
| ← / → | 前・次の景色へ移動 |
| Home / End | 最初・最後の景色へ移動 |
| 下のバーをドラッグ | 好きな瞬間へ移動 |
| 「この景色を開く」または Enter | 表示中の視点と光を通常の操作に引き継ぐ。停止中なら水なども止めたまま開く |
| Esc または「終了」 | ツアーを始める前の視点と表示に戻る |
| F11 | 全画面の切り替え |

ツアーから景色を開くと、日時は最寄りの分、望遠と星の軌跡は選べる値に揃います。歩行時は地面からの目線の高さに戻ります。

## 見どころ

「景色を選ぶ」の 36 枚の写真で、視点、日時、天気、波、望遠をまとめて切り替えられます。選んだあとも視点は自由に動かせます。

| 場所 | 景色の名前 | 試してみること |
|---|---|---|
| 札幌駅南口 | 二つの星時計、夜のアピアドーム | ドームの前を左右に移動し、ガラスに映る駅舎と内側の照明を見比べます。 |
| 中島公園 | 夏至のころの朝日、池の朝焼け、雨上がりの虹、赤と金の水辺 | 「光・天気の調整」で波を 0% にして水鏡を作り、徐々に波を高くします。 |
| 豊平川 | 川を渡る夕日、水底の光、川面の夕映え、月と水鏡 | 橋脚の後ろの渦、浅瀬で石の上を走る光、月明かりの反射を探します。 |
| 大通公園 | 夜の噴水、大通の雪明かり、街に灯がともる | 水の軌道を止めて見ます。冬の景色では凍った水盤と積雪に映る光が見えます。 |
| 大通上空 | 山に沈む太陽、テレビ塔と月、月面を望遠で | 「天体を追う」で太陽や月を選んでから時刻を変えます。ドラッグで追尾を解除できます。 |
| 菖蒲池の夜 | 池に映る天の川、ふたつの月 | 星や街灯の映り込みを楽しめます。波を 0% から上げてみてください。 |
| 夜空 | 夏の天の川、冬の大三角、夏の流星群、北天の星の軌跡 | 「星の名前と星座線」で目印を確認します。雲を減らし、星を明るくすると天の川の暗い筋が見えます。 |
| 北海道庁旧本庁舎 | 春の花と水鏡、冬の池、赤れんがの夜 | 春の花びら、氷のひび、れんがの陰影を見比べます。 |

### 太陽が輪になる瞬間と、赤銅色の月

「札幌の金環日食」または「皆既月食」を選ぶと、12 倍の望遠で太陽や月を追います。「日食を再生」「月食を再生」で食の前から早送りし、食の中心付近ではゆっくり進みます。細いバーを動かすと止まり、左右キーで 1 コマずつ確認できます。通常の「再生」は 1 分刻みです。

- [2030 年 6 月 1 日の札幌の金環日食](https://eco.mtk.nao.ac.jp/cgi-bin/koyomi/eclipsey_s.cgi?eclid=20301) では 16 時 57 分ごろが目印です。光る輪ができるときに、1 倍に戻して街に落ちる光も見比べられます。
- [2026 年 3 月 3 日の皆既月食](https://www.nao.ac.jp/astro/sky/2026/03-topics02.html) は 20 時 34 分ごろが中心です。地球の影に入る月の青白い縁と、暗い部分の赤みが変わります。

食の時刻や覆われる面積は、円盤の表示倍率によらず地球・月・太陽の位置と半径から計算します。色と明るさは変化を見やすく調整してあります。札幌駅を観測点とした描画用の近似です。

## 光・天気の調整と撮影

- **日時**　2000 年から 2050 年の日本時間を指定できます。標準は 2026 年 9 月 24 日 14 時。実際の天気は取得しません。N で昼と夜を行き来できます。
- **雲、波、星**　雲は晴れたときに調整できます。波を 0% にしても雨滴と噴水は動きます。星の軌跡は指定時刻までの 15 分、1 時間、2 時間を選べます。月と街、雲の形は現在の時刻のままです。
- **光と時計**　初期状態では太陽と月を見つけやすく大きめに描きます。「太陽と月を実際に近い大きさに」を選べます。レンズフレア、街の時計と空の連動も個別に切り替えられます。
- **空の演出**　虹は太陽を背にすると、暈は太陽や月の周囲に見えます。流星群は短い間隔で楽しめるよう出現を増やしてあります。流星の日時や本数は予報ではありません。
- **動きを止める**　水、雲、雪、流星などを止めてから視点を変えられます。スライダーは前後 3 秒、左右キーで 1/60 秒ずつ動きます。「±0」で元の瞬間へ戻ります。「動きを再開」でその続きから動きます。
- **撮影**　「撮影」で 4K（3840 × 2160）、フル HD（1920 × 1080）、縦長（1080 × 1920）の PNG を保存します。操作画面、地図の名札、ピンは入りません。「星の名前と星座線」は表示したまま撮れます。通常の「画面を画像で保存」は従来どおりです。
- **シャッター**　「撮影」内で先に選び、もう一度「撮影」からサイズを選びます。初期値は「瞬間を止める」。細い窓枠や月の輪郭をきれいに残すには「瞬間を止める（高精細）」を選びます。通常の 4 回から 16 回に描画を増やし、水滴や星は同じ位置に留めます。1/8 秒または 1/2 秒を選ぶと、流れる水や流星がその時間だけ線を引きます。構図と日時を固定し、動く部分を含む複数のフレームを線形光で平均するため、長い露光ほど保存に時間がかかります。

重い場合は「表示の設定」でグラフィックを「高」から「中」へ、次に描画距離を 1〜2 km へ下げてください。水面の細かな波、雪や雨の立体的な表現、遠い街並みは「中」以上がおすすめです。空と光は「リアル」「写実」で利用できます。旧ブラウザ版は対象外です。

## データと表現の範囲

- 都心の地物は [国土交通省 PLATEAU](https://www.mlit.go.jp/plateau/)、[OpenStreetMap contributors](https://www.openstreetmap.org/copyright)、[国土地理院](https://maps.gsi.go.jp/development/ichiran.html) のデータを加工しています。山は国土地理院の標高タイル DEM10B、遠い市街地は [Flateau](https://source.coop/pacificspatial/flateau) の 2020 年度札幌市データから作りました。遠景の建物は外接矩形による簡易表現です。© Pacific Spatial Solutions, inc. 2023、[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 橋の細部、川底と水流、噴水、ガラス越しの室内、点灯、花や紅葉は地図と季節に合わせた推定・演出です。現況や水位、開花日を示すものではありません。ガラスの反射には画面内の像、近隣の三角形データ、木や車の簡易形状を使い、水には反転視点から描いた像も使います。遠距離、遮蔽、画面の端では細部が省略される場合があります。
- 2000〜2050 年の太陽と月の方向には NASA/JPL の [DE440s](https://ssd.jpl.nasa.gov/planets/eph_export.html) を使用。光行時間を考慮した地心からの位置を 6 時間ごとに収録し、補間して地表からの方向を求めます。月食の地球の影には [NASA の Danjon 法の解説](https://eclipse.gsfc.nasa.gov/LEcat5/shadow.html) を参照しました。天体の位置は札幌での見え方の近似です。精密な観測時刻の決定には向きません。
- 恒星時は米国海軍天文台の [恒星時](https://aa.usno.navy.mil/faq/GAST)、月面の向きと惑星は NASA/JPL の [IAU 自転要素](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc) と [惑星位置の近似](https://ssd.jpl.nasa.gov/planets/approx_pos.html) を参照しています。収録期間外の計算には [太陽の近似](https://aa.usno.navy.mil/faq/sun_approx) と [P. Schlyter の近似](https://stjarnhimlen.se/comp/ppcomp.html) を使います。
- 恒星は David Nash (Astronexus) の [HYG v4.1](https://github.com/astronexus/HYG-Database/tree/main/hyg/CURRENT) から 8 等までの 41,487 星を抽出し、座標・等級・色指数を丸めています。加工した `stars.tsv` も [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) で提供します。表示する星の数は空の明るさや設定により変わります。
- 天の川は [Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851/) の銀河座標データの輝度と色を変換しました。NASA/Goddard Space Flight Center Scientific Visualization Studio. Gaia DR2: ESA/Gaia/DPAC. Ernie Wright (STC).
- 月の色と標高は [NASA’s Scientific Visualization Studio, CGI Moon Kit](https://svs.gsfc.nasa.gov/4720/) を使用。Lunar Reconnaissance Orbiter / LROC WAC Color Mosaic, Arizona State University および Lunar Orbiter Laser Altimeter (LOLA)。望遠 5・12 倍では最軽量設定を除き、幅 4,096 画素の月面と幅 5,760 画素の標高を追加で読み込みます。
- 流星の放射点と速度は [国際流星機構の 2026 年流星群カレンダー](https://www.imo.net/files/meteor-shower/cal2026.pdf)、虹の角度は [Georgia State University](https://www.hyperphysics.phy-astr.gsu.edu/hbase/atmos/rbowpri.html)、暈と幻日は [米国国立気象局](https://www.weather.gov/arx/why_halos_sundogs_pillars) を参照しています。

## 開発・再現

以下はソース一式のあるフォルダーで実行します。通常の閲覧では地図やデータを再生成する必要はありません。展開版の設定とピンの保存場所はインストール版と共通です。

```powershell
python -X utf8 native/tm3d_app.py maps/sapporo_station.tm3d --shader=photo --scene=sunset --page=sky
python -X utf8 native/tm3d_app.py maps/sapporo_station.tm3d --scene=perseid --still=on --guide=on
python -X utf8 native/tm3d_app.py maps/sapporo_station.tm3d --scene=moon --waves=40 --hour=22:00 --stars=170
```

### 光の焼き込み

元の地図を残し、別のファイルに出力します。地形と水域は `regions/sapporo_station.json`、材質は `regions/sapporo_station_surface.json` を使います。高精度版には CPU 用の `embreex` 4.4 と水面用の OpenCV が必要です。処理には数時間かかる場合があります。

```powershell
$old = 'dist/v3.11.0/sapporo_station.tm3d'
$out = 'build/sapporo-lit.tm3d'
python -X utf8 tools/bake_surface.py $old --out $out --region regions/sapporo_station_surface.json --water regions/sapporo_station.json --samples 8192 --workers 8 --cache build/sapporo-bounce
python -X utf8 tools/verify_bake.py $old $out --water --samples 8192 --cache build/sapporo-bounce
```

初回は 256 方向で周囲の明るさを求め、本計算は 8,192 方向です。キャッシュは地図の形状や計算条件に対応します。`--reuse-light` は計算済みの光を保持して材質だけを調整する場合に使います。`tools/verify_bake.py` は地物や形状、地図画像などが変わっていないことと、全メッシュの照明を確認します。

### テクスチャと読み込み

- 展開版とセットアップには Windows x64 用の `texture_bc1.dll` を含めています。札幌の写真テクスチャを GPU 向けの BC1 形式に変換する際、4 × 4 画素ごとに従来の色範囲、色の相関、最小二乗法の候補を比較して色の誤差が小さいものを残します。地図の中の画像は変えません。
- 再ビルドには Visual Studio の C++ ビルドツールを使います。PowerShell で `.\tools\build_texture.ps1`、次に `python -X utf8 installer/build.py --portable` を実行します。DLL がない環境では従来の NumPy 版が動きます。表示する写真の圧縮による色の違いと、初回読み込みの時間が変わります。
- 256 MiB を超える地図をビューアで開くときは、最大 6 スレッドで CRC の照合と展開を行います。メッシュと材質の対応を保つため、ファイル内と同じ順に取り込みます。
- `python -X utf8 tools/benchmark_sapporo.py --quality 2 --shader 4` で、フル HD、描画距離無制限での描画速度を測定できます。ウィンドウの表示、画面の同期、操作パネルの描画は含みません。雲・波・雨などを動かした連続フレームを測ります。

### 表示用データと検査

- `tools/make_ephemeris.py de440s.bsp` は [NAIF の地球・月・惑星暦](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp) を照合して変換します。再作成には Skyfield と jplephem が必要です。
- `tools/make_stars.py hygdata_v41.csv`、`tools/pack_milky_way.py milkyway_2020_4k_gal.exr`、`tools/make_skyline.py 01100_sapporo-shi_2020_building_lod0.parquet` は指定した入力ファイルのハッシュを照合して変換します。EXR の変換には OpenEXR、遠景の集計には pyarrow、shapely 2、scipy を使います。
- `tools/make_horizon.py` は国土地理院の標高タイルを取得します。`tools/make_canopy.py` は scipy を使い、樹形モデルから反射用のデータを作ります。`tools/scene_previews.py` は景色のボタン用の画像を地図から描きます。
- `python -X utf8 tools/test_sapporo_light.py` で空・水・光・ツアーの計算を検査します。道路の検査には OpenCV、反射光の検査には embreex が必要です。両方を用意した環境で `python -X utf8 -m unittest discover -s tools` を実行すると、これらを含めて検査できます。`python -X utf8 tools/check_lighting.py --day --compare-map maps/hiroshima_peace_park.tm3d` は OpenGL を使い、24 時間、天気、各画質、地図切り替え、撮影を検査します。
- `python -X utf8 installer/build.py --portable` で通常のセットアップと、同じ版の展開済みアプリ・札幌用起動ファイルを作成します。
