"""「空と光」パネル（名所の景色は札幌用）。時刻の単位は日本時間の午前 0 時からの分。"""
from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path

from PySide6.QtCore import QDate, QPointF, QRectF, QSignalBlocker, Qt, QTime, QTimer, Signal
from PySide6.QtGui import QActionGroup, QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractButton, QDateEdit, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QSlider, QTimeEdit, QVBoxLayout, QWidget)

import celestial
import eclipses
from sapporo_scenes import EFFECTS, LENSES, SCENES, gallery_keys
import star_guide
import ui


def star_labels(names):
    """夜空のガイド文字。一度だけ Qt で描き、以後は地図側で奥行きと雲を照合する。"""
    cell, line, cols = 240, 46, 4
    rows = (len(names)+cols-1)//cols
    image = QImage(cell*cols,line*rows,QImage.Format_RGBA8888)
    image.fill(Qt.transparent)
    p = QPainter(image)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
    font = QFont()
    font.setFamilies(["Yu Gothic UI","Meiryo UI","Segoe UI"])
    font.setPixelSize(30)
    font.setWeight(QFont.DemiBold)
    metrics = QFontMetricsF(font)
    cells = {}
    for i,name in enumerate(names):
        x,y = i%cols*cell,i//cols*line
        path = QPainterPath()
        path.addText(x+5.,y+(line+metrics.ascent()-metrics.descent())*.5,font,name)
        p.strokePath(path,QPen(QColor(0,0,0,180),4.,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin))
        p.fillPath(path,Qt.white)
        cells[name] = (x,y,min(cell,math.ceil(metrics.horizontalAdvance(name))+10),line)
    p.end()
    return (image.width(),image.height()),bytes(image.constBits()),cells


def from_qdate(q):
    return date(q.year(), q.month(), q.day())


def _altitude(v):
    return math.degrees(math.asin(max(-1.,min(1.,float(v[1])))))


def _bearing(v):
    angle = math.degrees(math.atan2(float(v[0]), -float(v[2]))) % 360.
    direction = ("北","北東","東","南東","南","南西","西","北西")[round(angle/45)%8]
    return f"{direction}　{_altitude(v):.0f}°" if v[1] >= .0 else "地平線の下"


class SunPath(QWidget):
    """日の出・日没を含む 24 時間の太陽高度。空の明るさと時刻の関係をなぞって確認できる。"""
    scrub = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(84)
        self.setMinimumWidth(128)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("横にドラッグして時刻を変更。曲線は地図の場所の太陽の高度です。")
        self.setAccessibleName("一日の太陽の高さ")
        self.day = None
        self.set_time(celestial.DEFAULT_DATE, 840)

    def set_time(self, day, minutes):
        if day != self.day:
            self.day = day
            self.sun = [_altitude(celestial.positions(day, i/3.)[0]) for i in range(73)]
        self.minutes = minutes
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._point(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._point(e.position().x())

    def _point(self, x):
        self.scrub.emit(min(1439,max(0,round((x-14)*1440./(self.width()-28)))))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        pixel = lambda t: 14.+(w-28.)*t
        sy = lambda a: 46.-a*.53 if a >= 0. else 46.-a*.252
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(.5,.5,w-1,h-1),9,9)
        p.setClipPath(clip)
        scale = QLinearGradient(14.,0.,w-14.,0.)
        colors = ((-12,"#0f1933"),(-5,"#574a74"),(1,"#b46b56"),(10,"#506a99"),(36,"#24659f"))
        for i, value in enumerate(self.sun):
            col = QColor(colors[0][1])
            for a,b in zip(colors, colors[1:]):
                t = min(1.,max(0.,(value-a[0])/(b[0]-a[0])))
                if t > 0.:
                    one,two = QColor(a[1]),QColor(b[1])
                    col = QColor.fromRgbF(*(x*(1.-t)+y*t for x,y in zip(one.getRgbF()[:3],two.getRgbF()[:3])))
            scale.setColorAt(i/72.,col)
        p.fillRect(self.rect(),scale)
        p.fillRect(QRectF(0,46.,w,h-46.),QColor(7,14,33,79))
        p.setPen(QPen(QColor(255,255,255,74),1))
        p.drawLine(QPointF(0.,46.),QPointF(w,46.))
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        for a in range(0,25,6):
            x = pixel(a/24.)
            p.setPen(QPen(QColor(255,255,255,44),1,Qt.DotLine))
            p.drawLine(QPointF(x,7.),QPointF(x,h-20.))
            p.setPen(QColor("#e5edfc"))
            p.drawText(QRectF(x-13,h-20,26,16),Qt.AlignCenter,str(a))
        arc = QPainterPath()
        for i,el in enumerate(self.sun):
            (arc.lineTo if i else arc.moveTo)(pixel(i/72.),sy(el))
        p.setPen(QPen(QColor("#ffd78e"),1.6))
        p.drawPath(arc)
        x = pixel(self.minutes/1440.)
        a = _altitude(celestial.positions(self.day,self.minutes/60.)[0])
        spot = QPointF(x,sy(a))
        p.setPen(QPen(QColor(255,255,255,185),1.))
        p.drawLine(QPointF(x,4.),QPointF(x,h-20.))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255,223,146,59))
        p.drawEllipse(spot,10.,10.)
        p.setBrush(QColor("#fff7de"))
        p.drawEllipse(spot,5.,5.)
        p.end()


class SceneButton(QAbstractButton):
    def __init__(self, scene):
        super().__init__()
        self.scene = scene
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        self.setFixedHeight(82)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCheckable(True)
        self.setText(scene.title)
        h,m = divmod(scene.minute,60)
        self.setToolTip(f"{scene.location}　{scene.day.month}月{scene.day.day}日 {h:02d}:{m:02d}")
        self.image = QPixmap(str(Path(__file__).resolve().parent / "data" / "scenes" / (scene.key+".jpg")))

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        w,h = self.width(),self.height()
        border = QPainterPath()
        border.addRoundedRect(QRectF(1,1,w-2,h-2),9.,9.)
        p.setClipPath(border)
        p.fillRect(self.rect(),QColor(ui.T["raised"]))
        if not self.image.isNull():
            p.drawPixmap(self.rect(),self.image)
        gradient = QLinearGradient(0.,h*.40,0.,h)
        gradient.setColorAt(.0,QColor(3,10,21,0))
        gradient.setColorAt(.91,QColor(3,10,21,216))
        p.fillRect(self.rect(),gradient)
        if self.isDown():
            p.fillRect(self.rect(),QColor(3,10,21,64))
        p.setPen(QColor("#ffffff"))
        font = p.font()
        font.setPixelSize(12)
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(9.,h-27,w-12,22),Qt.AlignVCenter | Qt.AlignLeft,self.text())
        p.setClipping(False)
        active = self.underMouse() or self.hasFocus() or self.isChecked()
        p.setPen(QPen(QColor(ui.T["accent" if active else "border"]),2. if active else 1.))
        p.drawPath(border)
        p.end()


class SkyPanel(QWidget):
    timeChanged = Signal(bool)
    lookChanged = Signal()
    lensChanged = Signal(str)
    trackChanged = Signal(str)
    sceneRequested = Signal(str)
    tourRequested = Signal()
    photoRequested = Signal(int,int)
    enableRequested = Signal()
    weatherChanged = Signal(str)
    snowChanged = Signal(bool)
    resetWeather = Signal()

    def __init__(self, weather_names):
        super().__init__()
        self.day = celestial.DEFAULT_DATE
        self.minute = 840
        self.memory = [840,1320]
        self.timer = QTimer(self)
        self.timer.setInterval(90)
        self.timer.timeout.connect(self._advance)
        self.remaining = 0
        self.replaying = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0,0,0,0)
        root.setSpacing(6)
        self.notice = ui.sub("太陽や月、雲、水の反射を見るには「リアル」か「写実」を選びます。")
        self.enable = QPushButton("リアルに切り替える")
        self.enable.setObjectName("primary")
        self.enable.clicked.connect(self.enableRequested)
        root.addWidget(self.notice)
        root.addWidget(self.enable)
        self.controls = QWidget()
        root.addWidget(self.controls)
        pane = QVBoxLayout(self.controls)
        pane.setContentsMargins(0,0,0,0)
        pane.setSpacing(6)
        head = QHBoxLayout()
        head.addWidget(ui.caption("日本時間"))
        head.addStretch()
        self.freeze = QPushButton("動きを止める")
        self.freeze.setToolTip("水、雲、流星などを止めて、前後 3 秒を 1/60 秒刻みで調整できます。視点や日時は動かせます。")
        self.freeze.setCheckable(True)
        self.freeze.setFocusPolicy(Qt.NoFocus)
        self.freeze.toggled.connect(self._freeze)
        head.addWidget(self.freeze)
        self.photo = QPushButton("撮影")
        self.photo.setToolTip("画面サイズに関係なく景色を PNG で保存します。シャッターを長く開くと水や流星の軌跡が写ります。"
                              "ピンと操作画面は写りません。星の名前と星座線は表示設定に従います。")
        shots = ui.menu(self.photo)
        for title,w,h in (("4K",3840,2160),("フル HD",1920,1080),("縦長",1080,1920)):
            action = shots.addAction(f"{title}　{w} × {h}…")
            action.triggered.connect(lambda _=False,w=w,h=h:self.photoRequested.emit(w,h))
        shots.addSeparator()
        shutter = ui.menu(shots,"シャッター")
        self.shutter = QActionGroup(self)
        modes = ((.0,"瞬間を止める"),(.0,"瞬間を止める（高精細）"),(.125,"1/8 秒"),(.5,"1/2 秒"))
        for index,(seconds,title) in enumerate(modes):
            action = shutter.addAction(title)
            action.setData(seconds)
            action.setCheckable(True)
            self.shutter.addAction(action)
            action.setChecked(index==0)
            if index==1:
                self.fine_still = action
                action.setToolTip("同じ瞬間を 16 回描き、遠くの窓枠や水面、星の輪郭をなめらかにします。")
        shots.addMenu(shutter)
        self.photo.setMenu(shots)
        head.addWidget(self.photo)
        pane.addLayout(head)
        self.frame_bar = QWidget()
        frame = QHBoxLayout(self.frame_bar)
        frame.setContentsMargins(0,0,0,0)
        self.frame_offset = QSlider(Qt.Horizontal)
        self.frame_offset.setAccessibleName("動きを止めた瞬間からのコマ数")
        self.frame_offset.setRange(-180,180)
        self.frame_offset.setPageStep(6)
        self.frame_time = ui.sub("",False)
        self.frame_time.setMinimumWidth(62)
        self.frame_time.setAlignment(Qt.AlignCenter)
        self.frame_offset.valueChanged.connect(self._frame_label)
        self._frame_label(0)
        frame.addWidget(self.frame_time)
        frame.addWidget(self.frame_offset,1)
        center = QPushButton("±0")
        center.setToolTip("止めた瞬間に戻る")
        center.clicked.connect(lambda:self.frame_offset.setValue(0))
        frame.addWidget(center)
        self.frame_bar.hide()
        pane.addWidget(self.frame_bar)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.calendar = QDateEdit()
        self.calendar.setDisplayFormat("yyyy/MM/dd")
        self.calendar.setCalendarPopup(True)
        self.calendar.setDateRange(QDate(2000,1,1),QDate(2050,12,31))
        self.calendar.setAccessibleName("日付")
        self.calendar.setKeyboardTracking(False)
        self.time = QTimeEdit()
        self.time.setDisplayFormat("HH:mm")
        self.time.setWrapping(True)
        self.time.setKeyboardTracking(False)
        self.time.setAccessibleName("日本時間")
        self.time.setMinimumWidth(72)
        for box in (self.calendar, self.time):
            box.setMinimumHeight(30)
        self.play = QPushButton("再生")
        self.play.setToolTip("現在の時刻から 24 時間、1 分ずつ進めます。もう一度押すと停止します。")
        self.play.setCheckable(True)
        self.play.setFocusPolicy(Qt.NoFocus)
        self.play.setMinimumWidth(52)
        self.play.toggled.connect(self._play)
        row.addWidget(self.calendar,1)
        row.addWidget(self.time)
        row.addWidget(self.play)
        pane.addLayout(row)
        self.path = SunPath()
        pane.addWidget(self.path)
        self.body = ui.sub("",False)
        pane.addWidget(self.body)
        self.event_info = QLabel()
        self.event_info.setWordWrap(True)
        self.event_info.setToolTip("太陽と月の表示を拡大している場合でも、食の計算は本来の見かけの大きさを使います。")
        self.event_info.hide()
        pane.addWidget(self.event_info)
        self.event_row = QWidget()
        row = QHBoxLayout(self.event_row)
        row.setContentsMargins(0,0,0,0)
        row.setSpacing(6)
        self.replay = QPushButton()
        self.replay.setFocusPolicy(Qt.NoFocus)
        self.replay.setToolTip("食の始めから早送りし、太陽や月を追います。食の中心付近はゆっくり進みます。")
        self.replay.clicked.connect(self._replay)
        row.addWidget(self.replay)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setRange(0,480)
        self.timeline.setAccessibleName("食の始まりから終わりまで")
        self.timeline.setToolTip("食の時刻を細かく調整できます。左右キーで 1 コマずつ進みます。")
        self.timeline.valueChanged.connect(self._scrub_event)
        row.addWidget(self.timeline,1)
        self.event_clock = ui.sub("",False)
        self.event_clock.setMinimumWidth(55)
        row.addWidget(self.event_clock)
        self.event_row.hide()
        pane.addWidget(self.event_row)
        self.calendar.dateChanged.connect(lambda x:self.set_time(from_qdate(x),self.minute))
        self.time.timeChanged.connect(lambda x:self.set_time(self.day,x.hour()*60+x.minute()))
        self.path.scrub.connect(lambda m:self.set_time(self.day,m))

        self.section = ui.Segmented([("scenes","景色を選ぶ"),("settings","光・天気の調整")])
        self.section.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        self.section.changed.connect(self.show_section)
        pane.addWidget(self.section)
        self.gallery = QWidget()
        self.options_page = QWidget()
        pane.addWidget(self.gallery)
        pane.addWidget(self.options_page)
        pane = QVBoxLayout(self.options_page)
        pane.setContentsMargins(0,0,0,0)
        pane.setSpacing(6)
        pane.addWidget(ui.caption("天気・水面・星空"))
        self.weather = ui.Segmented(list(weather_names))
        self.weather.changed.connect(self.weatherChanged)
        conditions = QHBoxLayout()
        conditions.addWidget(self.weather)
        conditions.addStretch()
        self.snow = ui.SwitchRow("積雪")
        self.snow.toggled.connect(self.snowChanged)
        conditions.addWidget(self.snow)
        pane.addLayout(conditions)
        self.clouds,self.clouds_v = self._level(pane,"雲の量",100,38)
        self.waves,self.waves_v = self._level(pane,"波の高さ",200,100)
        self.waves.setToolTip("風と水流による波の強さです。0% では晴れた池が鏡のように静まります。雨粒や噴水は別に動きます。")
        self.stars,self.stars_v = self._level(pane,"星の明るさ",250,100)
        self.stars.setToolTip("100% で市街の夜空。高くすると暗い星や天の川まで明るく映ります。")
        row = QHBoxLayout()
        row.addWidget(ui.caption("星の軌跡"))
        self.exposure = ui.Segmented([("0","なし"),("15","15分"),("60","1時間"),("120","2時間")])
        self.exposure.setStyleSheet("QPushButton#segbtn { padding: 5px 7px; }")
        self.exposure.setToolTip("夜空に、今の時刻までの星の道筋を描きます。雲や月、街は現在の時刻のままです。")
        self.exposure.select("0")
        self.exposure.changed.connect(self.set_exposure)
        self.trails = 0
        row.addWidget(self.exposure)
        row.addStretch()
        pane.addLayout(row)
        self.clouds.setToolTip("晴れのときの雲の量です。雨と雪のときは空を厚い雲で覆います。")
        self.guide = ui.SwitchRow("星の名前と星座線")
        self.guide.setToolTip("夜空に目印となる星や惑星の名前と、北斗七星や夏の大三角などの補助線を重ねます。")
        self.guide.toggled.connect(lambda _: self.lookChanged.emit())
        pane.addWidget(self.guide)
        optics = QHBoxLayout()
        optics.addWidget(ui.caption("望遠"))
        self.lens = ui.Segmented([(str(n),f"{n}×") for n in LENSES])
        self.lens.select("1")
        self.lens.setToolTip("視点はそのままで、月や遠くの景色を大きく見られます。1× で元の画角に戻ります。")
        self.lens.changed.connect(self.lensChanged)
        optics.addWidget(self.lens)
        optics.addStretch()
        pane.addLayout(optics)
        row = QHBoxLayout()
        self.tracking = None
        self.track = QPushButton("天体を追う")
        self.track.setToolTip("太陽や月、星を中心に捉えます。ドラッグで解除。建物や雲に隠れている場合があります。")
        self.track_menu = ui.menu(self.track)
        self.track_menu.aboutToShow.connect(self._fill_targets)
        self.track.setMenu(self.track_menu)
        row.addWidget(self.track,1)
        self.options = QPushButton("光と時計")
        self.options_menu = ui.menu(self.options)
        self.options.setMenu(self.options_menu)
        self.natural = self._option("太陽と月を実際に近い大きさに",False)
        self.flare = self._option("レンズフレア",True)
        self.clock = self._option("街の時計もこの時刻に",True)
        row.addWidget(self.options,1)
        pane.addLayout(row)
        self.effects = QPushButton()
        self.effects.setToolTip("晴れた日の低い太陽を背にすると虹が、薄雲では太陽や月の周りに暈が見えます。"
                                "流星群は夜に表示し、実際よりも出現間隔を短くしています。")
        self.effect_menu = ui.menu(self.effects)
        self.effects.setMenu(self.effect_menu)
        self.effects_by_key = {}
        for key,name in EFFECTS.items():
            action = self.effect_menu.addAction(name)
            action.setCheckable(True)
            action.triggered.connect(lambda _=False,key=key:self.set_effect(key))
            self.effects_by_key[key] = action
        self.set_effect("none",False)
        pane.addWidget(self.effects)
        self.stop = QPushButton()
        self.stop.setToolTip("この方向を向いたまま追尾を終了します。")
        self.stop.clicked.connect(lambda:self.trackChanged.emit(""))
        self.stop.hide()
        pane.addWidget(self.stop)
        self.reset = QPushButton("空と天気を初期値に戻す")
        self.reset.clicked.connect(self.reset_sky)
        pane.addWidget(self.reset)
        pane = QVBoxLayout(self.gallery)
        pane.setContentsMargins(0,0,0,0)
        pane.setSpacing(6)
        self.tour = QPushButton("風景ツアー　1分54秒")
        self.tour.setObjectName("primary")
        self.tour.setIcon(ui.make_icon("play","#ffffff",14))
        self.tour.setToolTip("朝の菖蒲池から北の星空まで、24の景色を巡ります。スペースで一時停止、Esc で終了。")
        self.tour.clicked.connect(self.tourRequested.emit)
        pane.addWidget(self.tour)
        self.category = ui.Segmented([("all","すべて"),("sun","太陽"),("water","水辺"),("city","街"),("stars","星・月")])
        self.category.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Fixed)
        self.category.setStyleSheet("QPushButton#segbtn { padding: 5px 6px; }")
        self.category.changed.connect(self.filter_gallery)
        pane.addWidget(self.category)
        pane.addWidget(ui.sub("選ぶと視点と日時、天気が切り替わります。"))
        self.grid = QGridLayout()
        self.grid.setSpacing(7)
        self.buttons = {}
        self.has_streets = False
        for scene in SCENES:
            button = SceneButton(scene)
            button.clicked.connect(lambda _=False,key=scene.key:self.sceneRequested.emit(key))
            self.buttons[scene.key] = button
        pane.addLayout(self.grid)
        pane.addWidget(ui.sub("星の位置は HYG 星表、天の川と月面は NASA の公開データ、遠くの山は国土地理院の標高タイルを基にしています。"))
        pane.addWidget(ui.sub("春の花や紅葉は日付に合わせた演出です。虹や暈も選べます。流星は鑑賞用に出現間隔を短くしています。"))
        self.filter_gallery("all")
        self.show_section("scenes")
        self.set_weather("clear")
        self.set_time(self.day,self.minute,notify=False)
        self.set_active(True)

    def set_scenes(self, available, streets=False):
        """名所の景色とツアーは札幌の地図だけ。ほかの地図では光・天気の調整だけを出す"""
        if self.has_streets != streets:
            self.has_streets = streets
            self.filter_gallery(self.gallery_category)
        self.section.setVisible(available)
        self.show_section("scenes" if available else "settings")

    def show_section(self, key):
        self.section.select(key)
        self.options_page.setVisible(key=="settings")
        self.gallery.setVisible(key=="scenes")

    def filter_gallery(self, key):
        self.gallery_category = key
        self.category.select(key)
        for button in self.buttons.values():
            self.grid.removeWidget(button)
            button.hide()
        for i,name in enumerate(gallery_keys(key, self.has_streets)):
            button = self.buttons[name]
            self.grid.addWidget(button,i//2,i%2)
            button.show()

    def highlight(self, key):
        for name,button in self.buttons.items():
            button.setChecked(key==name)

    def _option(self, label, checked):
        action = self.options_menu.addAction(label)
        action.setCheckable(True)
        action.setChecked(checked)
        action.toggled.connect(lambda _: self.lookChanged.emit())
        return action

    def _fill_targets(self):
        """開いたときの空で、地平線の上にある星とその方角を示す。"""
        menu = self.track_menu
        menu.clear()
        hour = self.minute/60.
        night = celestial.is_night(self.day,hour)
        groups = {}
        for key,name in star_guide.TARGETS.items():
            if key in ("sun","moon"):
                group = menu
            elif not night:
                continue
            else:
                title = ("星座・星の並び" if key.startswith("g") else
                         "惑星" if name in celestial.PLANET_NAMES else "明るい星")
                groups.setdefault(title,[]).append((key,name))
                continue
            self._add_target(group,key,name,hour)
        menu.addSeparator()
        if not night:
            menu.addAction("星や惑星は夜に選べます").setEnabled(False)
        for title, items in groups.items():
            submenu = menu.addMenu(title)
            visible = 0
            for key,name in items:
                visible += self._add_target(submenu,key,name,hour,hide_low=True)
            submenu.setEnabled(visible > 0)

    def _add_target(self, menu, key, name, hour, hide_low=False):
        direction = star_guide.sightline(key,self.day,hour)
        if hide_low and direction[1] <= .0:
            return 0
        action = menu.addAction(name+"\t"+_bearing(direction))
        action.setEnabled(bool(direction[1] >= .0))
        action.setData(key)
        action.triggered.connect(lambda _=False,k=key:self.trackChanged.emit(k))
        return 1

    def set_tracking(self, key):
        if key == self.tracking:
            return
        self.tracking = key
        self.stop.setVisible(bool(key))
        if key:
            self.stop.setText(f"{star_guide.TARGETS[key]}の追尾を終了")

    def set_exposure(self, key):
        self.trails = int(key)
        self.lookChanged.emit()

    def set_effect(self,key,notify=True):
        self.effect = key if key in EFFECTS else "none"
        self.effects.setText("空の演出　"+EFFECTS[self.effect])
        for k,action in self.effects_by_key.items():
            action.setChecked(k==self.effect)
        if notify:
            self.lookChanged.emit()

    def _level(self, pane, name, limit, value):
        row = QHBoxLayout()
        row.setContentsMargins(2,1,2,1)
        label = QLabel(name)
        label.setMinimumWidth(74)
        row.addWidget(label)
        sl = QSlider(Qt.Horizontal)
        sl.setAccessibleName(name)
        sl.setRange(0,limit)
        sl.setValue(value)
        sl.setPageStep(10)
        row.addWidget(sl,1)
        val = ui.sub(f"{value}%",False)
        val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        val.setMinimumWidth(44)
        row.addWidget(val)
        sl.valueChanged.connect(lambda v:val.setText(f"{v}%"))
        sl.valueChanged.connect(lambda _v:self.lookChanged.emit())
        pane.addLayout(row)
        return sl,val

    def set_active(self, active):
        self.enable.setVisible(not active)
        self.notice.setVisible(not active)
        self.controls.setVisible(active)
        if not active:
            self.play.setChecked(False)
            self.freeze.setChecked(False)

    def _frame_label(self, value):
        self.frame_time.setText(f"{value/60.:+.2f} 秒")

    def _freeze(self, held):
        self.freeze.setText("動きを再開" if held else "動きを止める")
        self.frame_bar.setVisible(held)
        if held:
            self.play.setChecked(False)
            self.frame_offset.setValue(0)

    def set_weather(self, key):
        self.weather.select(key)
        self.clouds.setEnabled(key=="clear")
        self.clouds_v.setText(f"{self.clouds.value()}%" if key=="clear" else "自動")

    def set_snow(self, on):
        with QSignalBlocker(self.snow):
            self.snow.setChecked(on)

    def set_time(self, day, minute, *, notify=True, animate=False, advancing=False):
        if not advancing:
            self.play.setChecked(False)
        self.day = min(date(2050,12,31),max(date(2000,1,1),day))
        self.minute = min(1439,max(0,int(minute)))
        self.hour = min(86399./3600.,max(0.,minute/60.))
        with QSignalBlocker(self.calendar), QSignalBlocker(self.time):
            self.calendar.setDate(QDate(self.day.year,self.day.month,self.day.day))
            self.time.setTime(QTime(*divmod(self.minute,60)))
        sun,moon,*_ = celestial.positions(self.day,self.hour)
        h = _altitude(sun)
        if not advancing and (h > 6. or h < -9.):
            self.memory[int(h<0.)] = self.minute
        phase = .5-.5*float(sun @ moon)
        self.path.set_time(self.day,self.minute)
        self.body.setText(f"太陽 {h:.0f}°　 月 {_altitude(moon):.0f}°　 月の輝面 {phase:.0%}")
        self.body.setToolTip("角度は水平線からの高さ。マイナスは水平線の下です。")
        event = celestial.eclipse(self.day,self.hour)
        seq = eclipses.SEQUENCES.get(self.day)
        self.event_row.setVisible(seq is not None)
        self.event_info.setVisible(bool(event.phase or seq))
        if seq:
            what = "日食" if seq.body=="sun" else "月食"
            self.replay.setText("最初から" if self.replaying else what+"を再生")
            self.event_clock.setText(QTime(0,0).addSecs(int(self.hour*3600.+1.e-6)).toString("HH:mm:ss"))
            with QSignalBlocker(self.timeline):
                self.timeline.setValue(round(self.timeline.maximum()*seq.fraction(minute)))
            if not event.phase:
                self.event_info.setText(what+"のある日　下のバーで食の前後に移動できます")
        if event.phase:
            extra = (f"太陽の面積の {1.-event.light:.0%} が隠れています" if event.light<1. else
                     "地球の影を通過中")
            self.event_info.setText(event.phase+"　"+extra)
        if notify:
            self.timeChanged.emit(animate)

    def set_night(self, on):
        current = celestial.is_night(self.day,self.minute/60.)
        if current != on:
            self.memory[int(current)] = self.minute
        m = self.memory[int(on)]
        if celestial.is_night(self.day,m/60.) != on:
            m = 1320 if on else 840
        self.set_time(self.day,m,animate=True)

    def set_look(self, clouds, stars, waves=100, trails=0, effect="none"):
        with QSignalBlocker(self.clouds), QSignalBlocker(self.stars), QSignalBlocker(self.waves):
            self.clouds.setValue(int(clouds))
            self.stars.setValue(int(stars))
            self.waves.setValue(int(waves))
        if self.clouds.isEnabled():
            self.clouds_v.setText(f"{self.clouds.value()}%")
        self.stars_v.setText(f"{self.stars.value()}%")
        self.waves_v.setText(f"{self.waves.value()}%")
        self.trails = int(trails) if str(trails) in self.exposure.btns else 0
        self.exposure.select(str(self.trails))
        self.set_effect(effect,False)
        self.lookChanged.emit()

    def reset_sky(self):
        self.memory = [840,1320]
        self.freeze.setChecked(False)
        self.shutter.actions()[0].setChecked(True)
        self.highlight(None)
        self.trackChanged.emit("")
        self.resetWeather.emit()
        self.clock.setChecked(True)
        self.natural.setChecked(False)
        self.flare.setChecked(True)
        self.guide.setChecked(False)
        self.lens.select("1",True)
        self.set_look(38,100)
        self.set_time(celestial.DEFAULT_DATE,840)

    def _scrub_event(self, tick):
        seq = eclipses.SEQUENCES.get(self.day)
        if seq:
            self.play.setChecked(False)
            self.set_time(self.day,seq.minute(tick/self.timeline.maximum()),advancing=True)

    def _replay(self):
        seq = eclipses.SEQUENCES.get(self.day)
        if seq:
            self.play.setChecked(False)
            self.replaying = True
            self.set_time(self.day,seq.minute(.0),advancing=True)
            self.trackChanged.emit(seq.body)
            self.play.setChecked(True)

    def _play(self, checked):
        if checked:
            self.remaining = 1440
            self.timer.start(40 if self.replaying else 90)
        else:
            self.timer.stop()
            self.replaying = False
            seq = eclipses.SEQUENCES.get(self.day)
            if seq:
                self.replay.setText(("日食" if seq.body=="sun" else "月食")+"を再生")
        self.play.setText("停止" if checked else "再生")

    def _advance(self):
        if not self.play.isChecked():
            return
        day = self.day
        if self.replaying:
            seq = eclipses.SEQUENCES.get(day)
            tick = self.timeline.value()+1
            if seq:
                self.set_time(day,seq.minute(tick/self.timeline.maximum()),advancing=True)
            if not seq or tick>=self.timeline.maximum():
                self.play.setChecked(False)
            return
        if self.minute == 1439:
            if day >= date(2050,12,31):
                self.play.setChecked(False)
                return
            day += timedelta(days=1)
        self.set_time(day,(self.minute+1)%1440,advancing=True)
        self.remaining -= 1
        if self.remaining <= 0:
            self.play.setChecked(False)
