"""TM3D Viewer — 独自形式 .tm3d 専用の 3D 地図閲覧ソフト（ネイティブ版）。

ブラウザや WebView は使わず、.tm3d を直接読み込み、OpenGL で描画する。
画面: Qt（PySide6）、描画: OpenGL 3.3（moderngl）。配色や部品は ui.py。

    python native/tm3d_app.py [ファイル.tm3d]
"""
from __future__ import annotations

import hashlib
import html
import json
import math
import os
import sys
import time
import traceback
import uuid
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from PySide6.QtCore import (QFileSystemWatcher, QIODevice, QObject, QPoint, QPointF, QRectF, QSaveFile, QSettings, QSignalBlocker, QStringListModel, Qt, QThread, QTimer,  # noqa: E402
                            Signal)
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QFont, QFontMetricsF, QIcon, QImage, QKeySequence,  # noqa: E402
                           QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QSurfaceFormat)
from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: E402
from PySide6.QtWidgets import (QApplication, QCompleter, QDialog, QDialogButtonBox, QFileDialog,  # noqa: E402
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSlider,
                               QStackedWidget, QTextBrowser, QToolButton, QVBoxLayout, QWidget)

import moderngl  # noqa: E402

import photograph  # noqa: E402
import renderer as R  # noqa: E402
import sapporo_scenes  # noqa: E402
import tm3d_library as lib  # noqa: E402
from sapporo_tour import Tour  # noqa: E402
from sky_panel import SkyPanel, star_labels  # noqa: E402
from tour_player import Controls as TourControls  # noqa: E402
import ui  # noqa: E402

APP = "TM3D Viewer"
VERSION = "3.14.0"
DATA = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), APP)


def app_root():
    """maps/ のあるフォルダ（インストール先 or リポジトリ直下）"""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else HERE
    d = base
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "maps")):
            return d
        if os.path.dirname(d) == d:
            break
        d = os.path.dirname(d)
    return base


def resource(name):
    base = getattr(sys, "_MEIPASS", HERE)
    for d in (base, HERE, os.path.join(app_root(), "installer"), app_root(),
              os.path.join(app_root(), "build", "installer")):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


# ======================================================================= 読み込みスレッド
class Loader(QObject):
    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path, compress=False):
        super().__init__()
        self.path, self.compress = path, compress

    def run(self):
        try:
            self.done.emit(R.prepare(self.path, self.progress.emit, self.compress))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.failed.emit(str(e))


# ======================================================================= ラベル・方位などの重ね描き
class Overlay(QWidget):
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.pin_rects = []
        self.message = ""
        self.scenic = False
        self.f_lbl = QFont(self.font())
        self.f_lbl.setPointSizeF(9.0)
        self.f_pin = QFont(self.font())
        self.f_pin.setPointSizeF(9.5)
        self.f_pin.setBold(True)
        self.f_note = QFont(self.font())
        self.f_note.setPointSizeF(8.5)

    def paintEvent(self, _):
        v = self.view
        r = v.r
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        self.pin_rects = []
        if r is None or r.map is None or r.cam is None:
            if self.message:
                self.draw_center(p, self.message)
            p.end()
            return
        dpr = v.devicePixelRatioF()
        W, H = self.width(), self.height()
        # 地名・建物名
        show, show_b = r.layer_visible["labels"], r.layer_visible["bldgLabels"]
        eye = r.cam["eye"]
        walk = r.mode == "walk"
        cands = []
        for poi in (() if self.scenic else r.map.pois):
            is_b = poi.get("kind") == "building"
            if not (show_b if is_b else show):
                continue
            pos = poi["pos"]
            dist = math.dist((pos[0], pos[2], -pos[1]), eye)
            max_d = (140 if walk else 650) if is_b else (260 if walk else 380)
            if dist > max_d:
                continue
            if not r.in_draw(pos, 0.5):                    # 描画距離の外（描いていない所）
                continue
            q = r.project(pos)
            if not q:
                continue
            x, y = q[0] / dpr, q[1] / dpr
            if x < -0.05 * W or x > 1.05 * W or y < -0.05 * H or y > 1.05 * H:
                continue
            cands.append((is_b, dist, x, y, poi))
        cands.sort(key=lambda c: (c[0], c[1]))
        placed = []
        fm = QFontMetricsF(self.f_lbl)
        p.setFont(self.f_lbl)
        for is_b, dist, x, y, poi in cands:
            if any(abs(ox - x) < 90 and abs(oy - y) < 22 for ox, oy in placed) or len(placed) > (14 if walk else 45):
                continue
            placed.append((x, y))
            kind = poi.get("kind")
            bg = QColor(30, 110, 60, 217) if kind == "station" else \
                QColor(170, 85, 20, 224) if kind in ("memorial", "attraction", "artwork", "monument") else QColor(15, 18, 24, 225)
            p.setOpacity(max(0.65, 1 - dist / 1400))
            tw = fm.horizontalAdvance(poi["name"]) + 14
            rect = QRectF(x - tw / 2, y - 5 - fm.height() - 4, tw, fm.height() + 4)
            p.setPen(QPen(QColor(255, 255, 255, 46)))
            p.setBrush(bg)
            p.drawRoundedRect(rect, 10, 10)
            p.setPen(QColor(255, 255, 255, 153))
            p.drawLine(QPointF(x, rect.bottom()), QPointF(x, y))
            p.setPen(Qt.white)
            p.drawText(rect, Qt.AlignCenter, poi["name"])
        p.setOpacity(1.0)
        # ピンの名札
        if r.pins_visible:
            for pin in r.pins:
                s = r.pin_scale(pin["pos"])
                q = r.project((pin["pos"][0], pin["pos"][1], pin["pos"][2] + s * 1.02))
                if not q:
                    continue
                x, y = q[0] / dpr, q[1] / dpr - 4
                if x < -0.2 * W or x > 1.2 * W or y < -0.2 * H or y > 1.2 * H:
                    continue
                fmb, fmn = QFontMetricsF(self.f_pin), QFontMetricsF(self.f_note)
                note = (pin.get("note") or "").strip()
                tw = min(max(fmb.horizontalAdvance(pin["name"]), fmn.horizontalAdvance(note.split("\n")[0]) if note else 0) + 18, 260)
                nh = fmn.boundingRect(QRectF(0, 0, tw - 14, 400), Qt.TextWordWrap, note).height() if note else 0
                hgt = fmb.height() + 6 + nh
                rect = QRectF(x - tw / 2, y - hgt, tw, hgt)
                c = R.PIN_COLORS.get(pin.get("color"), R.PIN_COLORS["red"])
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(0, 0, 0, 70))
                p.drawRoundedRect(rect.translated(0, 2), 6, 6)
                p.setBrush(QColor(255, 255, 255, 242))
                p.drawRoundedRect(rect, 6, 6)
                p.setBrush(QColor(*c))
                p.drawRoundedRect(QRectF(rect.left(), rect.top(), 5, rect.height()), 2, 2)
                p.setPen(QColor(27, 31, 36))
                p.setFont(self.f_pin)
                p.drawText(QRectF(rect.left() + 9, rect.top() + 3, tw - 12, fmb.height()), Qt.AlignLeft | Qt.AlignVCenter, pin["name"])
                if note:
                    p.setPen(QColor(85, 85, 85))
                    p.setFont(self.f_note)
                    p.drawText(QRectF(rect.left() + 9, rect.top() + 3 + fmb.height(), tw - 14, nh), Qt.TextWordWrap, note)
                self.pin_rects.append((rect, pin))
        if v.captured:                       # 歩行中の照準（画面の中央。クリックで正面の建物の情報）
            p.setPen(QPen(QColor(0, 0, 0, 120), 1))
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawEllipse(QPointF(W / 2, H / 2), 2.6, 2.6)
        if self.message:
            self.draw_center(p, self.message)
        p.end()

    def draw_center(self, p, text):
        """読み込み中のお知らせ（回る輪 ＋ 文字）"""
        f = QFont(self.font())
        f.setPixelSize(14)
        p.setFont(f)
        fm = QFontMetricsF(f)
        w = max(fm.horizontalAdvance(text) + 92, 300)
        rect = QRectF((self.width() - w) / 2, (self.height() - 60) / 2, w, 60)
        p.setPen(QPen(ui.color("card_border")))
        p.setBrush(ui.color("card"))
        p.drawRoundedRect(rect, 14, 14)
        ring = QRectF(rect.left() + 22, rect.center().y() - 11, 22, 22)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(ui.color("press"), 3))
        p.drawEllipse(ring)
        pen = QPen(ui.color("accent"), 3)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(ring, int(-(time.time() * 420) % 360) * 16, 100 * 16)
        p.setPen(ui.color("text"))
        p.drawText(QRectF(rect.left() + 58, rect.top(), w - 74, rect.height()), Qt.AlignVCenter | Qt.AlignLeft, text)


# ======================================================================= 3D 表示
class GLView(QOpenGLWidget):
    picked = Signal(int)
    place = Signal(list)
    pin_clicked = Signal(object)
    viewChanged = Signal()
    toggleBldg = Signal()
    toggleNight = Signal()
    toggleMode = Signal()
    escape = Signal()
    resized = Signal()
    captureChanged = Signal(bool)
    captureLost = Signal()             # ほかのウィンドウに切り替わるなどして、マウス視点が外れた
    clickResume = Signal()             # 歩行中に地図をクリックした（マウス視点に戻る）
    toggleMini = Signal()
    toggleSnow = Signal()
    miniReady = Signal(object, float, float, float)     # ミニマップの画像, 中心 x, z, 半径

    def __init__(self, parent=None):
        super().__init__(parent)
        self.r = None
        self.ctx = None
        self.pending = None
        self.load_failed = None
        self.drag = None
        self.placing = False
        self.last = time.time()
        self.overlay = Overlay(self)
        self.tour = None
        self.still = None
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)
        self.timer.start(16)
        self.gl_error = None
        self._sig = None
        self.captured = False      # 歩行中のマウス視点（カーソルを隠して画面の中央に留める）
        self.no_grab = False       # 動作確認用: 実際のカーソルには触らない
        self.block_keys = False    # メニューを開いている間は歩かない
        self.look_sens = 1.0
        self.draw_dist = float(R.DRAW_DEFAULT)             # 描画距離（m）。0 = 無制限
        self.weather = "clear"                             # 天気（clear = 晴れ, rain = 雨, snow = 雪）
        self.snow_cover = False                            # 雪が積もった冬の景色
        self.snow_opts = dict(R.SNOW_DEFAULT)              # 雪景色の設定（雪の量・車道・雪山など）
        self.shader = R.SHADER_DEFAULT                     # シェーダー（描画のリアルさ。0 = 簡易 … 4 = 写実）
        self.weather_snap = False                          # True = 天気の移り変わりを待たない（画面の撮影用）
        self.mini_req = None       # ミニマップの描き直しの依頼 (中心 x, z, 半径, 画素数)
        self.quality = R.QUALITY_DEFAULT       # グラフィックの設定（0 = 低 … 4 = 最高）
        self._cap_t = 0.0

    def capture(self, on):
        """歩行中のマウス視点。カーソルを隠して画面の中央に留め、マウスを動かした分だけ視点を回す"""
        on = bool(on)
        if on == self.captured:
            return
        self.captured = on
        self.drag = None
        if on:
            self.setFocus()
            self._cap_t = time.time()
            self.setMouseTracking(True)
            if not self.no_grab:
                self.grabMouse(QCursor(Qt.BlankCursor))
                QCursor.setPos(self.mapToGlobal(self.rect().center()))
        else:
            if self.r:
                self.r.keys.clear()
            self.setMouseTracking(False)
            if not self.no_grab:
                self.releaseMouse()
            self.setCursor(Qt.CrossCursor if self.placing else Qt.ArrowCursor)
        self.overlay.update()
        self.captureChanged.emit(on)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.overlay.setGeometry(self.rect())
        self.resized.emit()

    def initializeGL(self):
        try:
            self.ctx = moderngl.create_context(require=330)
            self.r = R.Renderer(self.ctx)
            self.r.make_clock_texture = clock_image
            self.r.make_star_labels = star_labels
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.gl_error = str(e)

    def paintGL(self):
        if self.r is None:
            return
        now = time.time()
        dt = min(now - self.last, 0.1)
        self.last = now
        self.r.draw_dist = float(self.draw_dist)
        if self.tour is None:
            self.r.weather, self.r.snow_cover = self.weather, bool(self.snow_cover)
        self.r.snow_opts = self.snow_opts
        if self.r.shader != self.shader:
            self.r.set_shader(self.shader)
        if self.weather_snap and self.tour is None:
            self.r.snap_weather()
        if self.r.quality != self.quality:                 # グラフィックの設定が変わった
            try:
                self.r.set_quality(self.quality)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.quality = self.r.quality
        if self.pending is not None:
            P, self.pending = self.pending, None
            try:
                self.r.load(P)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.load_failed = str(e) or type(e).__name__
        if self.tour is None and self.mini_req is not None and self.r.map is not None:
            req, self.mini_req = self.mini_req, None
            try:
                data = self.r.render_topdown(*req)
                if data:
                    img = QImage(data, req[3], req[3], req[3] * 4, QImage.Format_RGBA8888).copy()
                    self.miniReady.emit(img, req[0], req[1], req[2])
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        dpr = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        fbo = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        try:
            if self.tour is not None:
                tick = self.tour.frame(time.perf_counter())
                self.r.frame(fbo,w,h,.0,time_s=tick)
            else:
                self.r.frame(fbo, w, h, dt, time_s=self.still)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        sig = None
        if self.r.cam is not None:
            o = self.r.orbit if self.r.mode == "orbit" else self.r.walk
            sig = (self.r.mode, tuple(round(float(x), 2) for x in self.r.cam["eye"]), round(o["yaw"], 4),
                   round(o["pitch"], 4), w, h, self.captured)
        if sig != self._sig or self.overlay.message:      # 名札は視点が動いたときだけ描き直す
            self._sig = sig
            self.overlay.update()
        self.viewChanged.emit()

    # ---- マウス
    def mousePressEvent(self, e):
        if self.captured:                    # 歩行中: 左クリックで正面の建物の情報、右クリックで閉じる
            if self.r and self.r.map:
                if e.button() == Qt.LeftButton:
                    hit = self.r.raycast(self.r.size[0] / 2, self.r.size[1] / 2)
                    if self.placing:
                        if hit:
                            self.place.emit(hit["point"])
                    else:
                        self.picked.emit(hit["fid"] if hit else 0)
                elif e.button() == Qt.RightButton:
                    self.picked.emit(0)
            return
        self.setFocus()
        pos = e.position()
        for rect, pin in reversed(self.overlay.pin_rects):
            if rect.contains(pos) and e.button() == Qt.LeftButton:
                self.pin_clicked.emit(pin)
                return
        pan = e.button() in (Qt.RightButton, Qt.MiddleButton) or bool(e.modifiers() & Qt.ShiftModifier)
        self.drag = {"x": pos.x(), "y": pos.y(), "sx": pos.x(), "sy": pos.y(), "pan": pan, "btn": e.button()}
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self.captured:
            if not self.r:
                return
            c = self.mapToGlobal(self.rect().center())
            gp = e.globalPosition().toPoint()
            dx, dy = gp.x() - c.x(), gp.y() - c.y()
            if dx or dy:
                # 視点操作を始めた直後は、カーソルを中央へ運んだ分の動きが届くので読み飛ばす
                if time.time() - self._cap_t > 0.12 and abs(dx) < 600 and abs(dy) < 600:
                    self.r.look(dx, dy, 0.0022 * self.look_sens)
                if not self.no_grab:
                    QCursor.setPos(c)
            return
        if not self.drag or not self.r:
            return
        pos = e.position()
        dx, dy = pos.x() - self.drag["x"], pos.y() - self.drag["y"]
        self.drag["x"], self.drag["y"] = pos.x(), pos.y()
        if self.drag["pan"]:
            self.r.pan(dx, dy)
        else:
            self.r.rotate(dx, dy)

    def mouseReleaseEvent(self, e):
        if self.captured:
            return
        d, self.drag = self.drag, None
        self.setCursor(Qt.CrossCursor if self.placing else Qt.ArrowCursor)
        if not d or not self.r or not self.r.map or d["btn"] != Qt.LeftButton:
            return
        pos = e.position()
        if math.hypot(pos.x() - d["sx"], pos.y() - d["sy"]) >= 4:
            return
        if self.r.mode == "walk" and not self.placing:
            self.clickResume.emit()          # 歩行中は、クリックでマウス視点に戻る
            return
        dpr = self.devicePixelRatioF()
        hit = self.r.raycast(pos.x() * dpr, pos.y() * dpr)
        if self.placing:
            if hit:
                self.place.emit(hit["point"])
        else:
            self.picked.emit(hit["fid"] if hit else 0)

    def wheelEvent(self, e):
        if self.r:
            self.r.zoom(-e.angleDelta().y() / 1.2)

    # ---- キーボード
    KEYMAP = {Qt.Key_W: "W", Qt.Key_A: "A", Qt.Key_S: "S", Qt.Key_D: "D", Qt.Key_Up: "Up", Qt.Key_Down: "Down",
              Qt.Key_Left: "Left", Qt.Key_Right: "Right", Qt.Key_Shift: "Shift", Qt.Key_Space: "Space"}

    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key_Escape:
            self.escape.emit()
            return
        if e.isAutoRepeat():
            return
        if k == Qt.Key_B:
            self.toggleBldg.emit()
        elif k == Qt.Key_N:
            self.toggleNight.emit()
        elif k == Qt.Key_V:
            self.toggleMode.emit()
        elif k == Qt.Key_M:
            self.toggleMini.emit()
        elif k == Qt.Key_K:
            self.toggleSnow.emit()
        elif k in self.KEYMAP and self.r:
            if not self.block_keys:
                self.r.keys.add(self.KEYMAP[k])
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.isAutoRepeat():
            return
        if e.key() in self.KEYMAP and self.r:
            self.r.keys.discard(self.KEYMAP[e.key()])

    def focusOutEvent(self, e):
        if self.r:
            self.r.keys.clear()
        if self.captured:                    # ほかのウィンドウへ移った → カーソルを返す
            self.capture(False)
            self.captureLost.emit()
        super().focusOutEvent(e)


def star_clock_image(txt, W, H):
    """札幌駅南口の「星の大時計」: 濃い青の文字盤に白い星と針（RGB バイト列）"""
    img = QImage(W, H, QImage.Format_RGB888)
    img.fill(QColor(30, 37, 50))                       # まわりのガラスの色
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    cx, cy, R = W / 2, H / 2, min(W, H) * 0.47
    p.setPen(QPen(QColor(214, 220, 232), R * 0.035))
    p.setBrush(QColor(24, 52, 136))
    p.drawEllipse(QPointF(cx, cy), R, R)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(246, 248, 255))
    for k in range(12):                                # 12 個の星
        a = math.radians(k * 30)
        sx, sy = cx + math.sin(a) * R * 0.78, cy - math.cos(a) * R * 0.78
        r1, r0 = R * (0.085 if k % 3 == 0 else 0.062), R * (0.036 if k % 3 == 0 else 0.026)
        star = QPainterPath()
        for j in range(10):
            b = math.radians(j * 36)
            rr = r1 if j % 2 == 0 else r0
            pt = QPointF(sx + math.sin(b) * rr, sy - math.cos(b) * rr)
            star.moveTo(pt) if j == 0 else star.lineTo(pt)
        star.closeSubpath()
        p.drawPath(star)
    try:
        hh, mm = (int(v) for v in txt.split(":"))
    except ValueError:
        hh, mm = 10, 10
    for ang, ln, wd in (((hh % 12) * 30 + mm * 0.5, 0.46, 0.06), (mm * 6, 0.68, 0.042)):
        a = math.radians(ang)
        p.setPen(QPen(QColor(250, 251, 255), R * wd, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(cx - math.sin(a) * R * 0.1, cy + math.cos(a) * R * 0.1),
                   QPointF(cx + math.sin(a) * R * ln, cy - math.cos(a) * R * ln))
    p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(cx, cy), R * 0.05, R * 0.05)
    p.end()
    bpl = img.bytesPerLine()
    data = bytes(img.constBits())
    if bpl != W * 3:
        data = b"".join(data[y * bpl:y * bpl + W * 3] for y in range(H))
    return data[:W * H * 3]


def roman_clock_image(txt, W, H):
    """札幌市時計台の時計: 白い文字盤に黒い目盛りと針（RGB バイト列）"""
    img = QImage(W, H, QImage.Format_RGB888)
    img.fill(QColor(226, 224, 206))                    # 下見板の壁の色
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    cx, cy, R = W / 2, H / 2, min(W, H) * 0.47
    p.setPen(QPen(QColor(52, 48, 44), R * 0.05))
    p.setBrush(QColor(250, 249, 244))
    p.drawEllipse(QPointF(cx, cy), R, R)
    p.setPen(QPen(QColor(52, 48, 44), R * 0.012))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), R * 0.62, R * 0.62)
    for k in range(60):                                # 目盛り（5 分ごとは太く長い = ローマ数字の位置）
        a = math.radians(k * 6)
        big = k % 5 == 0
        p.setPen(QPen(QColor(30, 28, 26), R * (0.05 if big else 0.012), Qt.SolidLine, Qt.FlatCap))
        r0 = R * (0.66 if big else 0.86)
        p.drawLine(QPointF(cx + math.sin(a) * r0, cy - math.cos(a) * r0),
                   QPointF(cx + math.sin(a) * R * 0.92, cy - math.cos(a) * R * 0.92))
    try:
        hh, mm = (int(v) for v in txt.split(":"))
    except ValueError:
        hh, mm = 10, 10
    for ang, ln, wd in (((hh % 12) * 30 + mm * 0.5, 0.5, 0.07), (mm * 6, 0.8, 0.045)):
        a = math.radians(ang)
        p.setPen(QPen(QColor(24, 22, 20), R * wd, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(cx - math.sin(a) * R * 0.12, cy + math.cos(a) * R * 0.12),
                   QPointF(cx + math.sin(a) * R * ln, cy - math.cos(a) * R * ln))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(24, 22, 20))
    p.drawEllipse(QPointF(cx, cy), R * 0.06, R * 0.06)
    p.end()
    bpl = img.bytesPerLine()
    data = bytes(img.constBits())
    if bpl != W * 3:
        data = b"".join(data[y * bpl:y * bpl + W * 3] for y in range(H))
    return data[:W * H * 3]


def clock_image(txt, W, H, style=None):
    """電光時計の表示（RGB バイト列）"""
    if style == "star":
        return star_clock_image(txt, W, H)
    if style == "roman":
        return roman_clock_image(txt, W, H)
    img = QImage(W, H, QImage.Format_RGB888)
    img.fill(QColor(11, 13, 16))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.setPen(QPen(QColor(58, 63, 70), 8))
    p.drawRect(4, 4, W - 8, H - 8)
    f = QFont("Consolas")
    f.setPixelSize(round(H * 0.78))
    f.setBold(True)
    p.setFont(f)
    for k, a in ((6, 40), (3, 90)):     # 文字のにじみ
        p.setPen(QPen(QColor(255, 255, 255, a), k))
        path = QPainterPath()
        fm = QFontMetricsF(f)
        path.addText((W - fm.horizontalAdvance(txt)) / 2, H / 2 + fm.ascent() * 0.38, f, txt)
        p.drawPath(path)
    p.setPen(QColor(244, 247, 255))
    p.drawText(QRectF(0, H * 0.04, W, H), Qt.AlignCenter, txt)
    p.end()
    bpl = img.bytesPerLine()
    data = bytes(img.constBits())
    if bpl != W * 3:
        data = b"".join(data[y * bpl:y * bpl + W * 3] for y in range(H))
    return data[:W * H * 3]


# ======================================================================= ピンの編集
class PinDialog(QDialog):
    def __init__(self, parent, title, pin, coord_text, color):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.color = color
        self.deleted = False
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(pin.get("name", "") if pin else "")
        self.name.setPlaceholderText("例: 待ち合わせ場所")
        self.note = QPlainTextEdit(pin.get("note", "") if pin else "")
        self.note.setPlaceholderText("メモ（任意）")
        self.note.setFixedHeight(70)
        form.addRow("名前", self.name)
        form.addRow("メモ", self.note)
        row = QHBoxLayout()
        self.cbtn = {}
        for nm, c in R.PIN_COLORS.items():
            b = QToolButton()
            b.setFixedSize(24, 24)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(f"QToolButton{{background:rgb{c};border-radius:12px;border:2px solid {ui.T['border']}}}"
                            f"QToolButton:checked{{border:3px solid {ui.T['text']}}}")
            b.clicked.connect(lambda _=False, n=nm: self.set_color(n))
            row.addWidget(b)
            self.cbtn[nm] = b
        row.addStretch()
        form.addRow("色", row)
        lay.addLayout(form)
        lab = ui.sub(coord_text)
        lay.addWidget(lab)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("保存")
        bb.button(QDialogButtonBox.Ok).setObjectName("primary")
        bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
        if pin:
            d = bb.addButton("削除", QDialogButtonBox.DestructiveRole)
            d.clicked.connect(self.on_delete)
        bb.accepted.connect(self.on_ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.set_color(color)
        self.resize(380, 0)

    def set_color(self, n):
        self.color = n
        for k, b in self.cbtn.items():
            b.setChecked(k == n)

    def on_ok(self):
        if not self.name.text().strip():
            self.name.setPlaceholderText("名前を入力してください")
            self.name.setFocus()
            return
        self.accept()

    def on_delete(self):
        if QMessageBox.question(self, "ピンの削除", f"ピン「{self.name.text()}」を削除しますか？") == QMessageBox.Yes:
            self.deleted = True
            self.accept()


class Scrim(QWidget):
    """メニューの後ろに敷く、うす暗い幕。押すとメニューを閉じる"""
    clicked = Signal()

    def mousePressEvent(self, e):
        self.clicked.emit()


class MenuCard(ui.Card):
    """メニューの箱（すき間を押しても、後ろの幕には伝えない）"""

    def mousePressEvent(self, e):
        e.accept()


# ======================================================================= メインウィンドウ
# グラフィックの設定の説明（低・中・高・超高・最高）
def draw_index(meters):
    """描画距離（m。0 以下 = 無制限）→ 選べる値の番号（いちばん近いもの）"""
    try:
        m = float(meters)
    except (TypeError, ValueError):
        m = float(R.DRAW_DEFAULT)
    if not (m > 0) or m != m:
        return R.DRAW_STEPS.index(0)
    lim = [(abs(s - m), i) for i, s in enumerate(R.DRAW_STEPS) if s > 0]
    if m > max(R.DRAW_STEPS) * 1.5:
        return R.DRAW_STEPS.index(0)
    return min(lim)[1]


def draw_text(m):
    if m <= 0:
        return "無制限"
    return f"{m:.0f} m" if m < 1000 else f"{m / 1000:g} km"


WEATHER_NAMES = (("clear", "晴れ"), ("rain", "雨"), ("snow", "雪"))
WEATHER_NOTE = {
    "clear": "晴れ。日ざしと影がはっきり出ます。",
    "rain": "雨。路面が濡れて、街並みや明かりが映り込みます。",
    "snow": "雪。曇り空から雪が降ります。",
}


SNOW_AMOUNT_NAMES = (("0", "少なめ"), ("1", "ふつう"), ("2", "多め"))
SNOW_ROAD_NAMES = (("0", "圧雪"), ("1", "まだら"), ("2", "除雪済み"))
SNOW_ROAD_NOTE = ("車道は一面の圧雪です。", "車道は圧雪で、ところどころ路面がのぞきます。", "車道は除雪してあり、濡れた黒い路面が出ています。")
# 雪景色のスイッチ: 設定の名前 → (保存するときの名前, 見出し, 説明)
SNOW_SWITCHES = (
    ("banks", "snowBanks", "除雪の雪山", "車道わきに、除雪で寄せた雪の山を表示します"),
    ("walk", "snowWalk", "歩道も除雪", "歩道の雪をかいて、舗装が見えるようにします"),
    ("roof", "snowRoof", "屋根の雪", "屋根や屋上に雪を積もらせます"),
    ("trees", "snowTrees", "冬の木", "広葉樹の葉を落とし、枝に雪をのせます"),
    ("ice", "snowIce", "水面の氷", "川や池の水面を凍らせます"),
)


def shader_text(k):
    """シェーダーの説明（名前・ひとこと・特徴の箇条書き）"""
    sh = R.SHADERS[k]
    return f"{k + 1}. {sh['title']} … {sh['note']}\n" + "\n".join("・" + f for f in sh["feat"])


QUALITY_NOTE = (
    "軽さを優先します。粗めの解像度で描き、影と地面の細部を簡単にします。",
    "やや軽めです。輪郭のなめらかさと影の細かさを少し抑えます。",
    "標準の設定です。ふつうはこのままで使えます。",
    "輪郭をよりなめらかに、影と地面の細部をより細かく描きます。",
    "画面の 1.5 倍の解像度で描いてから縮めます。性能の高い GPU 向けです。",
)

PAGES = (("layers", "layers", "レイヤー"), ("pins", "pin", "ピン"), ("sky", "star", "空と光"), ("display", "light", "表示の設定"),
         ("about", "info", "この地図について"))
LAYER_NAMES = {1: "建物", 2: "道路（線の地図）", 3: "横断歩道", 4: "水域", 5: "樹木", 6: "高架橋・高架線",
               7: "地形・地面", 8: "路面標示", 9: "車両", 10: "看板", 11: "街灯・夜の明かり", 12: "車道・歩道・公園"}
HELP = (("左ドラッグ", "回転"), ("右ドラッグ / Shift＋ドラッグ", "移動"),
        ("ホイール", "ズーム（歩行中は前後に進む）"), ("クリック", "建物の情報を表示"),
        ("V", "俯瞰 ⇔ 歩行"), ("歩行: マウス", "見回す（カーソルは隠れます）"),
        ("歩行: W A S D / 矢印キー", "歩いて移動（Shift で速く）"),
        ("歩行: Space", "ジャンプ（走りながらだと少し高く。車やベンチの上に乗れます）"),
        ("歩行: 当たり判定", "建物・木・車・柱・雪山にぶつかります（表示の設定で切れます）"),
        ("歩行: クリック / 右クリック", "正面の建物の情報を表示 / 閉じる"),
        ("歩行: Esc", "メニューを開く・閉じる（カーソルが戻ります）"),
        ("M", "ミニマップの表示"), ("N", "夜モード"), ("K", "積雪の切り替え"), ("B", "建物の名前の表示"),
        ("Home", "初期位置に戻す"), ("Ctrl + F", "場所・建物を検索"),
        ("F11", "全画面表示"), ("Esc", "ピンの配置をやめる・カードを閉じる"))

# 使い方のチュートリアル（初めて起動したときと、新しい版に更新したあとの最初の起動で出す）
# (見出し, 画像（tutorial/ の中。無ければ文字だけ）, 説明, [(操作, できること), ...])
TUTORIAL = (
    ("地図を開く", "1_open.jpg",
     "はじめの画面に地図が並びます。見たい地図をクリックすると開きます。",
     [("地図をクリック", "その地図を開く（インストーラーに入っている地図は最初から並んでいます）"),
      ("「ファイルを開く…」", "別に配られた地図（札幌など）の .tm3d を選んで開く"),
      ("ダブルクリック / ドラッグ", "地図のファイルをダブルクリックするか、この画面へドラッグ＆ドロップしても開けます")]),
    ("街を上から眺める（俯瞰）", "2_view.jpg",
     "地図を開くと、まず空から見下ろす「俯瞰」で表示されます。マウスで自由に見回せます。",
     [("左ドラッグ", "回転"),
      ("右ドラッグ / Shift＋ドラッグ", "移動"),
      ("ホイール", "ズーム"),
      ("建物をクリック", "建物の名前や高さなどの情報を表示"),
      ("Home", "はじめの位置に戻る")]),
    ("地上を歩く（歩行）", "3_walk.jpg",
     "右上の「歩行」ボタンか V キーで、人の目の高さで街を歩けます。",
     [("V", "俯瞰 ⇔ 歩行 の切り替え"),
      ("マウス", "見回す（歩行中はカーソルが隠れます）"),
      ("W A S D / 矢印キー", "歩く（Shift を押しながらで速く）"),
      ("Space", "ジャンプ（車やベンチの上にも乗れます）"),
      ("Esc", "メニューを開く（カーソルが戻ります）")]),
    ("ピンと表示の設定", None,
     "画面左の列のボタンから、いろいろな機能を開けます。",
     [("レイヤー", "建物・道路・樹木・車などを、種類ごとに表示したり隠したりする"),
      ("ピン", "「ピンを置く」で好きな場所に名前とメモ付きの目印を置く（Ctrl+S で地図ファイルに保存）"),
      ("表示の設定", "夜モード・天気（晴れ / 雨 / 雪）・積雪・画質などを切り替える"),
      ("この地図について", "地図の範囲やデータの出典を見る"),
      ("下の時刻スライダー", "動かすと、太陽の位置と影が変わります")]),
    ("覚えておくと便利なキー", None,
     "操作に迷ったら、F1 キー（または左下の「?」）でいつでも操作方法を表示できます。",
     [("F1", "操作方法を表示"),
      ("Ctrl + F", "場所・建物を名前で検索"),
      ("N / K", "夜モード / 積雪 の切り替え"),
      ("M / B", "ミニマップ / 建物の名前 の表示"),
      ("F11", "全画面表示"),
      ("左上のメニュー（≡）", "「使い方のチュートリアル」から、このチュートリアルをいつでも見直せます")]),
)
TUTORIAL_IMG_W = 560      # 画像を出す幅（論理ピクセル。画像は 2 倍の解像度で用意する）

# 版ごとの「新しくなったこと」（ページの形は TUTORIAL と同じ）。
# 新しい版に更新したあとの最初の起動では、前に見た版より新しい版の分だけを出す。
# 初めて入れたときは、いまの版の分に続けて TUTORIAL（基本の使い方）を出す。
# 版を上げて、利用者に知らせたい変更があるときは、ここに足す（無ければ更新のときは何も出ない）。
WHATS_NEW = {
    "3.14.0": (
        ("自分の地図", None,
         "「TM3D 地図作成」と共通の地図フォルダー（ドキュメントの「TM3D 地図」）を作りました。はじめの画面の「自分の地図」に、ここにある地図が並びます。",
         [("作った地図", "TM3D 地図作成で作った地図は、このフォルダーに保存され、すぐに一覧に出ます"),
          ("地図を足す", "もらった .tm3d をフォルダーに入れるか、メニューの「この地図を『自分の地図』に入れる」でコピーできます"),
          ("フォルダーを開く", "はじめの画面の「地図フォルダー」か、メニューの「地図フォルダーを開く」で開けます")]),
    ),
    "3.13.0": (
        ("どの地図でも空と光", None,
         "札幌だけだった「空と光」を、広島や「TM3D 地図作成」で作った地図でも使えるようにしました（「リアル」か「写実」のとき）。",
         [("太陽と月", "地図の場所の緯度・経度から、日付と時刻に合わせて太陽と月の位置、夕焼けや月明かりを求めます"),
          ("星空", "星・惑星・天の川が、その場所から見える位置に出ます。星の名前と星座線、望遠、星の軌跡も使えます"),
          ("光の反射", "ガラスや水面、雨の路面に、空や画面の外の建物・木が映ります。レンズフレアも出ます"),
          ("景色の一覧", "「景色を選ぶ」と風景ツアーは札幌の地図だけです。ほかの地図では「光・天気の調整」が開きます")]),
    ),
    "3.12.0": (
        ("札幌の空と光", None,
         "新しい札幌の地図を開き、左の「空と光」で気になる景色を選んでください。「リアル」か「写実」で楽しめます。",
         [("太陽と雲", "大通の夕暮れを選んで「再生」を押すと、太陽が西の山に沈み、街に明かりがともります"),
          ("光の反射", "札幌駅のガラスには星時計が、雨の交差点には街灯やヘッドライトが映ります"),
          ("水辺の風景", "豊平川の流れ、菖蒲池の水鏡、大通公園の噴水を見比べられます。春の花や紅葉は日付に連動します"),
          ("月と星", "望遠で星や月を追い、星座線や軌跡を重ねられます。「札幌の金環日食」「皆既月食」では食の経過も見られます"),
          ("ツアーと撮影", "「風景ツアー」で自動で街を巡ります。「撮影」で操作画面やピンを隠し、4K・フル HD・縦長の画像を保存できます")]),
    ),
    "3.11.0": (
        ("街の見え方が新しくなりました", None,
         "光と雨の描き方を強くしました（「表示の設定」→「シェーダー」で「リアル」以上のとき。日かげは「基本」以上）。",
         [("影と日かげ", "通りの谷間・軒下・木の下・建物の足元が、空の見えにくい分だけ暗くなります。曇りの日や夜にも効きます"),
          ("光の照り返し", "日の当たった地面や向かいの壁の光が、その色を帯びて建物に届きます"),
          ("ガラスの映り込み", "窓ガラスのビルに、空や向かいの街並みがはっきり映ります"),
          ("雨と水たまり", "雨の日は車道や広場に水たまりができ、空や街並みが鏡のように映ります"),
          ("レンズフレア", "太陽が画面に入ると、レンズの光の像が出ます（建物や木に隠れると消えます）")]),
        ("地図が変わりました", None,
         "インストーラーに入る地図と、別に配る地図を更新しました。",
         [("広島 平和記念公園", "インストーラーに入る地図が、渋谷から広島（原爆ドーム～平和記念資料館）に替わりました。"
                              "これまでに入れた渋谷の地図は、残っていればそのまま開けます"),
          ("札幌の地図", "車道・歩道と建物を作り直しました。新しい sapporo_station.tm3d を開くと見られます")]),
        ("使い方の案内", None,
         "困ったときに、すぐ操作を確かめられるようにしました。",
         [("使い方のチュートリアル", "初めて起動したときに、基本の操作を案内します。"
                                   "メニュー（≡）の「使い方のチュートリアル」からいつでも見直せます"),
          ("更新のお知らせ", "新しい版に更新したあとの最初の起動で、その版で変わったことだけをお知らせします（この画面です）。"
                           "メニュー（≡）の「この版の新しいこと」から見直せます")]),
    ),
}


def version_key(v):
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return (0,)


def whats_new_pages(since=None):
    """since より新しく、いまの版までの「新しくなったこと」（新しい版から順に）。since が None ならいまの版の分だけ"""
    out = []
    for ver in sorted(WHATS_NEW, key=version_key, reverse=True):
        k = version_key(ver)
        if k > version_key(VERSION):
            continue
        if since is None and ver != VERSION:
            continue
        if since is not None and k <= version_key(since):
            continue
        out += [(f"新しくなったこと（{ver}）", pg) for pg in WHATS_NEW[ver]]
    return out


def basic_pages():
    return [("使い方", pg) for pg in TUTORIAL]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        ico = resource("tm3d.ico")
        if ico:
            self.setWindowIcon(QIcon(ico))
        self.resize(1440, 900)
        self.setAcceptDrops(True)
        self.settings = QSettings("TM3D", APP)
        self.current = None
        self.thread = None
        self.pin_color = "red"
        self.quiet = False
        self.start_options = {}
        self.sky_mode = False
        self.standard_time = 56, False
        self.page = None
        self.poi_index = {}
        self.layer_rows = {}
        self._coord = self._attr = ""
        self._attr_full = []
        self._mm_t = self._place_t = 0.0      # ミニマップ: 最後に描き直した時刻 / 場所の名前を調べた時刻
        self._mm_dirty = True
        self._poi_xz = []

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        self.view = GLView(root)
        v = self.view
        v.picked.connect(self.show_info)
        v.place.connect(lambda pt: self.edit_pin(None, pt))
        v.pin_clicked.connect(lambda pin: self.edit_pin(pin))
        v.viewChanged.connect(self.update_status)
        v.toggleBldg.connect(lambda: self.chk_bldg.toggle())
        v.toggleNight.connect(lambda: self.chk_night.toggle())
        v.toggleMode.connect(lambda: self.set_mode("walk" if v.r and v.r.mode == "orbit" else "orbit"))
        v.escape.connect(self.on_escape)
        v.captureChanged.connect(lambda _on: self.update_walk_ui())
        v.captureLost.connect(lambda: self.show_pause(True))
        v.clickResume.connect(self.resume_walk)
        v.toggleMini.connect(lambda: self.chk_mini.toggle())
        v.toggleSnow.connect(lambda: self.chk_snow.toggle())
        v.miniReady.connect(lambda img, cx, cz, rad: self.minimap.set_image(img, cx, cz, rad))

        self.build_actions()
        self.build_topbar()
        self.build_rail()
        self.build_side()
        self.build_floating()
        self.tour_controls = TourControls(v)
        self.tour_controls.stop.connect(self.end_tour)
        self.tour_controls.full.connect(self.toggle_full)
        col = QVBoxLayout(root)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        col.addWidget(self.topbar)
        row = QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(self.rail)
        row.addWidget(self.side)
        row.addWidget(self.view, 1)
        col.addLayout(row, 1)
        v.resized.connect(self.layout_floating)
        start_page = str(self.settings.value("page", "layers")) or None
        self.pending_sky_page = start_page == "sky"
        self.rail_btns["sky"].hide()
        self.show_page("layers" if self.pending_sky_page else start_page, save=False)
        self.set_map_ui(False)

    # ---------------------------------------------------------------- 操作（ショートカット）
    def build_actions(self):
        def act(text, slot, key=None):
            a = QAction(text, self)
            a.triggered.connect(lambda _=False: slot())
            if key:
                a.setShortcut(key)
            self.addAction(a)
            return a
        self.act_open = act("ファイルを開く…", self.open_dialog, QKeySequence.Open)
        self.act_library = act("地図フォルダーを開く", self.open_library)
        self.act_add_lib = act("この地図を「自分の地図」に入れる", self.add_to_library)
        self.act_save = act("ピンを地図ファイルに書き込んで保存…", self.save_pins, QKeySequence.Save)
        self.act_shot = act("画面を画像で保存…", self.save_image, "Ctrl+Shift+S")
        self.act_home = act("視点を初期位置に戻す", self.go_home, "Home")
        self.act_full = act("全画面表示", self.toggle_full, "F11")
        self.act_find = act("場所・建物を検索", self.focus_search, QKeySequence.Find)
        self.act_help = act("操作方法", self.toggle_help, "F1")
        self.act_tutorial = act("使い方のチュートリアル", lambda: self.show_tutorial(basic_pages()))
        self.act_news = act("この版の新しいこと", lambda: self.show_tutorial(whats_new_pages()))
        self.act_news.setEnabled(bool(whats_new_pages()))
        self.act_about = act(f"{APP} について", self.show_about)
        self.act_quit = act("終了", self.close)

    def open_menu(self, btn):
        m = ui.menu(self)
        m.addAction(self.act_open)
        sm = ui.menu(m, "地図を選ぶ")
        self.fill_map_menu(sm)
        sm.setEnabled(bool(sm.actions()))
        m.addMenu(sm)
        m.addAction(self.act_library)
        self.act_add_lib.setEnabled(bool(self.current) and not self.in_library(self.current.path))
        m.addAction(self.act_add_lib)
        m.addSeparator()
        m.addAction(self.act_save)
        m.addAction(self.act_shot)
        m.addSeparator()
        m.addAction(self.act_find)
        m.addAction(self.act_home)
        m.addAction(self.act_full)
        m.addSeparator()
        m.addAction(self.act_help)
        m.addAction(self.act_tutorial)
        m.addAction(self.act_news)
        m.addAction(self.act_about)
        m.addSeparator()
        m.addAction(self.act_quit)
        m.exec(btn.mapToGlobal(QPoint(0, btn.height() + 6)))
        m.deleteLater()

    def open_map_menu(self, btn):
        m = ui.menu(self)
        self.fill_map_menu(m)
        if m.actions():
            m.addSeparator()
        m.addAction(self.act_open)
        m.addAction(self.act_library)
        m.exec(btn.mapToGlobal(QPoint(0, btn.height() + 6)))
        m.deleteLater()

    def fill_map_menu(self, m):
        own, other = self.library_list(), self.map_list()
        if own:
            m.addSection("自分の地図")
        for path, name, _d, size in own:
            m.addAction(f"{name}　（{size / 1e6:.0f} MB）").triggered.connect(lambda _=False, p=path: self.open_file(p))
        if own and other:
            m.addSection("サンプル・最近開いた地図")
        for path, name, _d, size in other:
            m.addAction(f"{name}　（{size / 1e6:.0f} MB）").triggered.connect(lambda _=False, p=path: self.open_file(p))

    def open_library(self):
        os.startfile(lib.library_dir())

    def add_to_library(self):
        """開いている地図を自分の地図フォルダーにコピーする"""
        if not self.current or self.in_library(self.current.path):
            return
        src = self.current.path
        dst = lib.unique_path(lib.library_dir(), os.path.basename(src))
        try:
            import shutil
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                shutil.copy2(src, dst)
            finally:
                QApplication.restoreOverrideCursor()
        except OSError as ex:
            QMessageBox.warning(self, APP, f"コピーできませんでした。\n{ex}")
            return
        self.toast("自分の地図に入れました", 2500)

    def library_changed(self, *_):
        d = lib.library_dir(create=False)
        if os.path.isdir(d) and d not in self.lib_watch.directories():
            self.lib_watch.addPath(d)
        if self.welcome.isVisible():
            self.lib_timer.start()        # 書き込み中は何度も呼ばれるので、落ち着いてから並べ直す

    def toggle_full(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def show_about(self):
        QMessageBox.about(self, APP, f"<b>{APP}</b> {VERSION}<br>独自形式 .tm3d 専用の 3D 地図閲覧ソフト<br>"
                                     "描画: OpenGL 3.3（ブラウザは使用していません）")

    def go_home(self):
        if self.view.r and self.view.r.map:
            self.view.r.home()
            self.sync_mode()

    def north_up(self):
        r = self.view.r
        if r and r.map:
            r.track(None)
            (r.orbit if r.mode == "orbit" else r.walk)["yaw"] = 0.0

    def zoom_by(self, delta):
        if self.view.r and self.view.r.map:
            self.view.r.zoom(delta)

    def focus_search(self):
        self.view.capture(False)
        self.show_pause(False)
        self.search.setFocus()
        self.search.selectAll()

    def is_walking(self):
        r = self.view.r
        return bool(r and r.map and r.mode == "walk")

    def on_escape(self):
        if self.view.tour:
            self.end_tour()
            return
        walk = self.is_walking()
        if self.tut.isVisible():
            self.close_tutorial()
        elif self.view.placing:
            self.set_placing(False)
        elif self.help.isVisible():
            self.help.hide()
            if walk:
                self.show_pause(True)
        elif walk:                           # 歩行中は Esc でメニューを開く・閉じる
            if self.scrim.isHidden():
                self.show_pause(True)
            else:
                self.resume_walk()
        elif self.info.isVisible():
            self.close_info()

    # ---------------------------------------------------------------- 歩行中のマウス視点とメニュー
    def show_pause(self, on):
        """メニューを開く（カーソルを返して、歩くのを止める）・閉じる"""
        on = bool(on) and self.is_walking()
        if on:
            self.view.capture(False)
            self.refresh_pause()
            self.toast("")
        self.view.block_keys = on
        self.scrim.setVisible(on)
        if on:
            self.layout_floating()
            self.scrim.raise_()
            self.view.setFocus()
        self.update_walk_ui()

    def resume_walk(self):
        """メニューを閉じて、マウス視点に戻る"""
        self.show_pause(False)
        self.help.hide()
        if self.is_walking():
            self.view.capture(True)

    def refresh_pause(self):
        self.mi_mini.set_text("ミニマップを隠す" if self.chk_mini.isChecked() else "ミニマップを表示する")
        self.mi_night.set_text("昼に戻す" if self.chk_night.isChecked() else "夜モードにする")

    def update_walk_ui(self):
        """歩行中にカーソルが出ているときの案内（クリックで視点操作に戻る）"""
        show = (self.is_walking() and not self.view.captured and self.scrim.isHidden()
                and not self.view.placing and not self.view.overlay.scenic)
        self.walk_hint.setVisible(show)
        if show:
            self.walk_hint.raise_()

    def pin_here(self):
        r = self.view.r
        if not self.is_walking():
            return
        w = r.walk["pos"]
        self.show_pause(False)
        self.edit_pin(None, [w[0], -w[2], r.height_at(w[0], -w[2])])
        self.show_pause(True)

    def menu_save_image(self):
        self.scrim.hide()
        self.save_image()
        self.show_pause(True)

    def menu_settings(self):
        self.show_pause(False)
        self.show_page("display")

    def menu_help(self):
        self.show_pause(False)
        if not self.help.isVisible():
            self.toggle_help()

    # ---------------------------------------------------------------- ミニマップ
    def on_minimap(self, on):
        if not self.quiet:
            self.settings.setValue("minimap", "1" if on else "0")
        self._mm_dirty = True
        if on and self.view.overlay.scenic:
            self.map_overlays.setChecked(True)
        self.minimap.setVisible(bool(on) and self.current is not None)
        self.refresh_pause()
        self.layout_floating()

    def on_minimap_north(self, key):
        if not self.quiet:
            self.settings.setValue("minimapNorth", "1" if key == "north" else "0")
        self.minimap.set_north_up(key == "north")

    def set_quality(self, q, save=True):
        q = min(max(int(q), 0), len(R.QUALITY) - 1)
        self.view.quality = q
        self.seg_quality.select(str(q))
        self.lbl_quality.setText(QUALITY_NOTE[q])
        if save and not self.quiet:
            self.settings.setValue("quality", q)
        self.view.update()

    def set_weather(self, key, save=True, auto_snow=True):
        """天気（clear・rain・snow）。雪を選ぶと積雪も入れ、雨を選ぶと積雪を外す（あとから個別に切り替えられる）"""
        if key not in R.WEATHERS:
            key = "clear"
        self.view.weather = key
        self.sky.set_weather(key)
        self.seg_weather.select(key)
        self.lbl_weather.setText(WEATHER_NOTE[key])
        if save and not self.quiet:
            self.settings.setValue("weather", key)
        if auto_snow and key != "clear" and self.chk_snow.isChecked() != (key == "snow"):
            self.chk_snow.setChecked(key == "snow")       # → on_snow_cover
        self.view.update()

    def on_snow_cover(self, on):
        self.view.snow_cover = bool(on)
        self.sky.set_snow(on)
        self.snow_box.setVisible(bool(on))
        if not self.quiet:
            self.settings.setValue("snowCover", "1" if on else "0")
        self.view.update()

    def set_shader(self, k, save=True):
        """シェーダー（描画のリアルさ）: 0 = 簡易 … 4 = 写実"""
        try:
            k = int(k)
        except (TypeError, ValueError):
            k = R.SHADER_DEFAULT
        k = min(max(k, 0), len(R.SHADERS) - 1)
        self.view.shader = k
        self.seg_shader.select(str(k))
        self.lbl_shader.setText(shader_text(k))
        if save and not self.quiet:
            self.settings.setValue("shader", k)
        self.update_sky_mode()
        self.view.update()

    def set_snow_opt(self, key, value, save=True):
        """雪景色の設定を 1 つ変える（key = amount・road・banks・walk・roof・trees・ice）"""
        d = dict(self.view.snow_opts)
        if key in ("amount", "road"):
            try:
                value = min(max(int(value), 0), 2)
            except (TypeError, ValueError):
                value = R.SNOW_DEFAULT[key]
        elif key in d:
            value = bool(value)
        else:
            return
        d[key] = value
        self.view.snow_opts = d                      # 描画側には、作り直した表ごと渡す
        if key == "amount":
            self.seg_snow_amt.select(str(value))
        elif key == "road":
            self.seg_snow_road.select(str(value))
            self.lbl_snow_road.setText(SNOW_ROAD_NOTE[value])
        elif self.snow_sw[key].isChecked() != value:
            self.snow_sw[key].setChecked(value)
        if save and not self.quiet:
            name = {"amount": "snowAmount", "road": "snowRoad"}.get(key) or next(x[1] for x in SNOW_SWITCHES if x[0] == key)
            self.settings.setValue(name, int(value))
        self.view.update()

    def set_draw(self, meters, save=True):
        """描画距離（m。0 = 無制限）。選べる値のうち、いちばん近いものにそろえる"""
        i = draw_index(meters)
        m = R.DRAW_STEPS[i]
        self.view.draw_dist = float(m)
        if self.sl_draw.value() != i:
            self.sl_draw.blockSignals(True)
            self.sl_draw.setValue(i)
            self.sl_draw.blockSignals(False)
        self.lbl_draw.setText(draw_text(m))
        if save and not self.quiet:
            self.settings.setValue("drawDist", int(m))
        if self.view.r is not None:
            self.view.r.draw_dist = float(m)
        self.view.update()
        self.view.overlay.update()

    def on_collide(self, on):
        """歩行モードの当たり判定の入・切"""
        if self.view.r:
            self.view.r.collide_on = bool(on)
        if not self.quiet:
            self.settings.setValue("collide", "1" if on else "0")

    def on_sway(self, on):
        """木の揺れの入・切"""
        if self.view.r:
            self.view.r.sway = 1.0 if on else 0.0
        if not self.quiet:
            self.settings.setValue("treeSway", "1" if on else "0")
        self.view.update()

    def on_sens(self, v):
        self.view.look_sens = v / 100.0
        if not self.quiet:
            self.settings.setValue("lookSens", int(v))
        for sl in (self.sl_sens, self.sl_sens2):
            if sl.value() != v:
                sl.blockSignals(True)
                sl.setValue(v)
                sl.blockSignals(False)

    def on_minimap_jump(self, x, z):
        r = self.view.r
        if not r or not r.map:
            return
        r.track(None)
        if r.mode == "walk":
            r.walk["pos"][0], r.walk["pos"][2] = x, z
        else:
            r.orbit["target"][0], r.orbit["target"][2] = x, z

    def sync_minimap_pins(self):
        r = self.view.r
        self.minimap.pins = [(p["pos"][0], -p["pos"][1], R.PIN_COLORS.get(p.get("color"), R.PIN_COLORS["red"]))
                             for p in r.pins] if r and r.pins_visible else []
        self.minimap.update()

    def place_name(self, x, z):
        """いちばん近い地名・建物名（400 m 以内）"""
        if not self._poi_xz:
            return ""
        d, name = min((math.hypot(px - x, pz - z), nm) for px, pz, nm in self._poi_xz)
        return "" if d > 400 else name if d < 25 else f"{name} 付近"

    def update_minimap(self):
        mm, r = self.minimap, self.view.r
        if mm.isHidden() or not r or not r.map:
            return
        walk = r.mode == "walk"
        if walk:
            x, z, yaw, rad = r.walk["pos"][0], r.walk["pos"][2], r.walk["yaw"], 130.0
        else:
            o = r.orbit
            x, z, yaw, rad = o["target"][0], o["target"][2], o["yaw"], min(max(o["dist"] * 0.75, 130.0), 2600.0)
        mm.set_view(x, z, yaw, rad, walk)
        mm.set_dim(r.night_t)
        now = time.time()
        if (mm.needs_render() or self._mm_dirty) and self.view.mini_req is None and now - self._mm_t > 0.15:
            self._mm_t, self._mm_dirty = now, False
            px = round(mm.SIZE * self.view.devicePixelRatioF() * mm.COVER / 64) * 64
            self.view.mini_req = (x, z, rad * mm.COVER, int(min(max(px, 384), 1024)))
        if now - self._place_t > 0.4:
            self._place_t = now
            mm.set_place(self.place_name(x, z))

    # ---------------------------------------------------------------- 地図の一覧（サンプル ＋ 最近開いたもの）
    def recent(self):
        try:
            return [p for p in json.loads(str(self.settings.value("recent", "[]"))) if isinstance(p, str)]
        except ValueError:
            return []

    def remember(self, path):
        if self.quiet:
            return
        path = os.path.abspath(path)
        lst = [path] + [p for p in self.recent() if os.path.normcase(p) != os.path.normcase(path)]
        self.settings.setValue("recent", json.dumps(lst[:8], ensure_ascii=False))

    def in_library(self, path):
        lib_dir = os.path.normcase(lib.library_dir(create=False)) + os.sep
        return os.path.normcase(os.path.abspath(path)).startswith(lib_dir)

    def library_list(self):
        """自分の地図（TM3D 地図作成と共通の地図フォルダー）"""
        out = []
        for p in lib.list_maps():
            try:
                meta = ui.peek_meta(p)
                out.append((p, meta.get("name") or os.path.basename(p),
                             meta.get("description") or os.path.basename(p), os.path.getsize(p)))
            except OSError:
                pass
        return out

    def map_list(self):
        """サンプルと最近開いた地図（自分の地図フォルダーにあるものは除く）"""
        mdir = os.path.join(app_root(), "maps")
        paths = [os.path.join(mdir, f) for f in sorted(os.listdir(mdir)) if f.endswith(".tm3d")] if os.path.isdir(mdir) else []
        seen, out = set(), []
        for p in paths + self.recent():
            k = os.path.normcase(os.path.abspath(p))
            if k in seen or not os.path.isfile(p) or self.in_library(p):
                continue
            seen.add(k)
            meta = ui.peek_meta(p)
            name, size = meta.get("name") or os.path.basename(p), os.path.getsize(p)
            if (name, size) in seen:         # 置き場所が違うだけの同じ地図（名前も大きさも同じ）は 1 枚にまとめる
                continue
            seen.add((name, size))
            out.append((p, name, meta.get("description") or os.path.basename(p), size))
        return out

    # ---------------------------------------------------------------- 上のバー
    def build_topbar(self):
        bar = QWidget()
        bar.setObjectName("topbar")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        bar.setFixedHeight(52)
        h = QHBoxLayout(bar)
        h.setContentsMargins(11, 0, 12, 0)
        h.setSpacing(6)
        bm = ui.IconButton("menu", "メニュー", 36)
        bm.clicked.connect(lambda: self.open_menu(bm))
        h.addWidget(bm)
        self.btn_title = QPushButton(APP)
        self.btn_title.setObjectName("title")
        self.btn_title.setCursor(Qt.PointingHandCursor)
        self.btn_title.setFocusPolicy(Qt.NoFocus)
        self.btn_title.setToolTip("地図を切り替える")
        self.btn_title.clicked.connect(lambda: self.open_map_menu(self.btn_title))
        h.addWidget(self.btn_title)
        h.addStretch(1)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("場所・建物を検索（Ctrl+F）")
        self.search.setFixedSize(380, 36)
        self.search.setClearButtonEnabled(True)
        a = self.search.addAction(ui.make_icon("search", ui.T["sub"]), QLineEdit.LeadingPosition)
        ui.set_icon(a, "search", "sub")
        self.completer = QCompleter([], self)
        self.completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchContains)
        self.completer.setMaxVisibleItems(12)
        self.completer.popup().setObjectName("popup")
        self.completer.activated[str].connect(self.goto_name)
        self.search.setCompleter(self.completer)
        self.search.returnPressed.connect(lambda: self.goto_name(self.search.text()))
        h.addWidget(self.search)
        h.addStretch(1)
        self.seg_mode = ui.Segmented([("orbit", "俯瞰"), ("walk", "歩行")])
        self.seg_mode.setToolTip("視点の切り替え（V キー）")
        self.seg_mode.select("orbit")
        self.seg_mode.changed.connect(self.set_mode)
        h.addWidget(self.seg_mode)
        h.addSpacing(6)
        for glyph, tip, act in (("camera", "画面を画像で保存", self.act_shot), ("full", "全画面表示（F11）", self.act_full)):
            b = ui.IconButton(glyph, tip, 36)
            b.clicked.connect(act.trigger)
            h.addWidget(b)
        self.topbar = bar

    # ---------------------------------------------------------------- 左のアイコンの列と引き出しパネル
    def build_rail(self):
        rail = QWidget()
        rail.setObjectName("rail")
        rail.setAttribute(Qt.WA_StyledBackground, True)
        rail.setFixedWidth(58)
        v = QVBoxLayout(rail)
        v.setContentsMargins(7, 10, 7, 10)
        v.setSpacing(6)
        self.rail_btns = {}
        for key, glyph, tip in PAGES:
            b = ui.IconButton(glyph, tip, 44, True, "railbtn")
            b.clicked.connect(lambda _=False, k=key: self.show_page(None if self.page == k else k))
            v.addWidget(b)
            self.rail_btns[key] = b
        v.addStretch(1)
        b = ui.IconButton("contrast", "配色の切り替え（ダーク / ライト）", 44, False, "railbtn")
        b.clicked.connect(lambda: self.set_theme("light" if ui.T["name"] == "dark" else "dark"))
        v.addWidget(b)
        b = ui.IconButton("help", "操作方法（F1）", 44, False, "railbtn")
        b.clicked.connect(self.toggle_help)
        v.addWidget(b)
        self.rail = rail

    def build_side(self):
        side = QWidget()
        side.setObjectName("side")
        side.setAttribute(Qt.WA_StyledBackground, True)
        side.setFixedWidth(312)
        col = QVBoxLayout(side)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(16, 12, 8, 6)
        self.side_title = QLabel("")
        self.side_title.setObjectName("h1")
        head.addWidget(self.side_title, 1)
        self.map_overlays = ui.IconButton("hide", "地名とミニマップを表示する", 30,True)
        self.map_overlays.toggled.connect(self.update_scenic)
        head.addWidget(self.map_overlays)
        b = ui.IconButton("left", "パネルを閉じる", 30)
        b.clicked.connect(lambda: self.show_page(None))
        head.addWidget(b)
        col.addLayout(head)
        self.stack = QStackedWidget()
        col.addWidget(self.stack, 1)
        self.page_idx = {}
        for key, build in (("layers", self.page_layers), ("pins", self.page_pins), ("display", self.page_display),
                           ("sky", self.page_sky),
                           ("about", self.page_about)):
            w = QWidget()
            lay = QVBoxLayout(w)
            lay.setContentsMargins(14, 0, 14, 14)
            lay.setSpacing(4)
            build(lay)
            sc = QScrollArea()
            sc.setWidget(w)
            sc.setWidgetResizable(True)
            sc.setFrameShape(QFrame.NoFrame)
            sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.page_idx[key] = self.stack.addWidget(sc)
        self.side = side

    def show_page(self, key, save=True):
        if key not in self.page_idx or (key == "sky" and not (self.current and getattr(self.current, "sky", self.current.sapporo))):
            key = None
        if key != "sky":
            self.sky.play.setChecked(False)
        if save:
            self.pending_sky_page = False
        self.page = key
        for k, b in self.rail_btns.items():
            b.setChecked(k == key)
        self.side.setVisible(key is not None)
        self.update_scenic()
        if key:
            self.stack.setCurrentIndex(self.page_idx[key])
            self.side_title.setText({k: t for k, _g, t in PAGES}[key])
        if save and not self.quiet:
            self.settings.setValue("page", key or "")

    def update_scenic(self):
        """空と光を見ている間は、地名とミニマップだけを一時的に隠せる。"""
        available = self.page == "sky" and self.sky_mode
        visible = self.map_overlays.isChecked()
        self.map_overlays.setVisible(available)
        self.map_overlays.set_glyph("view" if visible else "hide")
        self.map_overlays.setToolTip("地名とミニマップを隠す" if visible else "地名とミニマップを表示する")
        self.view.overlay.scenic = available and not visible
        self.view.overlay.update()
        self.minimap.setVisible(bool(self.current and self.chk_mini.isChecked() and not self.view.overlay.scenic))
        self.update_walk_ui()
        self.layout_floating()

    def page_layers(self, lay):
        lay.addWidget(ui.caption("表示するもの"))
        self.layer_box = QVBoxLayout()
        self.layer_box.setSpacing(0)
        lay.addLayout(self.layer_box)
        self.layer_empty = ui.sub("地図を開くと、建物・道路・樹木などの表示をここで切り替えられます。")
        lay.addWidget(self.layer_empty)
        self.cap_names = ui.caption("名前の表示")
        lay.addWidget(self.cap_names)
        self.chk_bldg = ui.LayerRow("建物の名前", checked=self.settings.value("bldgLabels", "1") != "0")
        self.chk_bldg.setToolTip("B キーでも切り替えられます")
        self.chk_bldg.toggled.connect(self.on_bldg)
        self.chk_lbl = ui.LayerRow("地名・駅など")
        self.chk_lbl.toggled.connect(lambda on: self.set_layer("labels", on))
        lay.addWidget(self.chk_bldg)
        lay.addWidget(self.chk_lbl)
        lay.addSpacing(6)
        b = QPushButton("すべて表示する")
        b.setObjectName("link")
        b.setCursor(Qt.PointingHandCursor)
        b.setFocusPolicy(Qt.NoFocus)
        b.clicked.connect(self.show_all_layers)
        lay.addWidget(b, 0, Qt.AlignLeft)
        lay.addStretch(1)

    def page_pins(self, lay):
        lay.addSpacing(6)
        self.btn_pin = QPushButton(" ピンを置く")
        self.btn_pin.setObjectName("primary")
        self.btn_pin.setCheckable(True)
        self.btn_pin.setFocusPolicy(Qt.NoFocus)
        self.btn_pin.setCursor(Qt.PointingHandCursor)
        ui.set_icon(self.btn_pin, "pin", "on_accent")
        self.btn_pin.toggled.connect(self.set_placing)
        lay.addWidget(self.btn_pin)
        lay.addWidget(ui.sub("地図の好きな場所に、名前とメモを付けた目印を置けます。"))
        self.chk_pins = ui.SwitchRow("ピンを表示", checked=True)
        self.chk_pins.toggled.connect(self.on_pins_visible)
        lay.addWidget(self.chk_pins)
        lay.addWidget(ui.caption("置いたピン"))
        self.pin_list = QListWidget()
        self.pin_list.setMinimumHeight(180)
        self.pin_list.setFocusPolicy(Qt.NoFocus)
        self.pin_list.itemClicked.connect(self.goto_pin)
        self.pin_list.itemDoubleClicked.connect(lambda it: it.data(Qt.UserRole) and self.edit_pin(it.data(Qt.UserRole)))
        lay.addWidget(self.pin_list, 1)
        lay.addWidget(ui.sub("クリックで移動、ダブルクリックで編集"))
        lay.addSpacing(6)
        b = QPushButton(" 地図ファイルに書き込んで保存…")
        b.setFocusPolicy(Qt.NoFocus)
        ui.set_icon(b, "save", "text")
        b.clicked.connect(self.save_pins)
        lay.addWidget(b)

    def page_display(self, lay):
        lay.addWidget(ui.caption("時間帯"))
        self.chk_night = ui.SwitchRow("夜モード", "街灯・窓・看板に明かりが灯ります（N キー）")
        self.chk_night.toggled.connect(self.on_night)
        lay.addWidget(self.chk_night)
        self.time_note = ui.sub("昼の時刻は、地図の下にあるスライダーで変えられます。")
        lay.addWidget(self.time_note)
        lay.addWidget(ui.caption("天気"))
        wk = str(self.settings.value("weather", "clear"))
        if wk not in R.WEATHERS:
            wk = "clear"
        self.seg_weather = ui.Segmented(list(WEATHER_NAMES))
        self.seg_weather.select(wk)
        lay.addWidget(self.seg_weather, 0, Qt.AlignLeft)
        self.lbl_weather = ui.sub(WEATHER_NOTE[wk])
        lay.addWidget(self.lbl_weather)
        lay.addWidget(ui.caption("雪景色"))
        self.chk_snow = ui.SwitchRow("積雪", "ふだんの景色と、雪が積もった冬の景色を切り替えます（K キー）",
                                     str(self.settings.value("snowCover", "0")) == "1")
        lay.addWidget(self.chk_snow)
        self.view.weather, self.view.snow_cover = wk, self.chk_snow.isChecked()
        self.seg_weather.changed.connect(lambda k: self.set_weather(k))
        # 雪景色の細かい設定（積雪を入れているときだけ見せる）
        self.snow_box = QWidget()
        sb = QVBoxLayout(self.snow_box)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(lay.spacing())

        def saved_int(name, default):
            try:
                return min(max(int(self.settings.value(name, default)), 0), 2)
            except (TypeError, ValueError):
                return default
        opts = dict(R.SNOW_DEFAULT)
        opts["amount"], opts["road"] = saved_int("snowAmount", opts["amount"]), saved_int("snowRoad", opts["road"])
        for key, name, _t, _h in SNOW_SWITCHES:
            opts[key] = str(self.settings.value(name, int(opts[key]))) in ("1", "true")
        self.view.snow_opts = opts
        for label, attr, names, key in (("雪の量", "seg_snow_amt", SNOW_AMOUNT_NAMES, "amount"), ("車道", "seg_snow_road", SNOW_ROAD_NAMES, "road")):
            row = QHBoxLayout()
            row.setContentsMargins(2, 4, 2, 2)
            row.setSpacing(12)
            row.addWidget(QLabel(label))
            seg = ui.Segmented(list(names))
            seg.select(str(opts[key]))
            seg.changed.connect(lambda v, key=key: self.set_snow_opt(key, v))
            setattr(self, attr, seg)
            row.addWidget(seg, 0, Qt.AlignLeft)
            row.addStretch(1)
            sb.addLayout(row)
        self.lbl_snow_road = ui.sub(SNOW_ROAD_NOTE[opts["road"]])
        sb.addWidget(self.lbl_snow_road)
        self.snow_sw = {}
        for key, _name, title, hint in SNOW_SWITCHES:
            sw = ui.SwitchRow(title, hint, opts[key])
            sw.toggled.connect(lambda on, key=key: self.set_snow_opt(key, on))
            self.snow_sw[key] = sw
            sb.addWidget(sw)
        lay.addWidget(self.snow_box)
        self.snow_box.setVisible(self.chk_snow.isChecked())
        self.chk_snow.toggled.connect(self.on_snow_cover)
        lay.addWidget(ui.caption("シェーダー（描画のリアルさ）"))
        try:
            shd = int(self.settings.value("shader", R.SHADER_DEFAULT))
        except (TypeError, ValueError):
            shd = R.SHADER_DEFAULT
        shd = min(max(shd, 0), len(R.SHADERS) - 1)
        self.seg_shader = ui.Segmented([(str(i), x["name"]) for i, x in enumerate(R.SHADERS)])
        self.seg_shader.select(str(shd))
        self.seg_shader.changed.connect(lambda k: self.set_shader(int(k)))
        lay.addWidget(self.seg_shader, 0, Qt.AlignLeft)
        self.lbl_shader = ui.sub(shader_text(shd))
        lay.addWidget(self.lbl_shader)
        lay.addWidget(ui.sub("光をどこまで本物らしく計算するかを選びます。右へいくほどリアルで、重くなります"
                             "（細かさは下の「グラフィック」で選びます）。"))
        self.view.shader = shd
        lay.addWidget(ui.caption("グラフィック"))
        try:
            q = int(self.settings.value("quality", R.QUALITY_DEFAULT))
        except (TypeError, ValueError):
            q = R.QUALITY_DEFAULT
        q = min(max(q, 0), len(R.QUALITY) - 1)
        self.seg_quality = ui.Segmented([(str(i), x["name"]) for i, x in enumerate(R.QUALITY)])
        self.seg_quality.select(str(q))
        self.seg_quality.changed.connect(lambda k: self.set_quality(int(k)))
        lay.addWidget(self.seg_quality, 0, Qt.AlignLeft)
        self.lbl_quality = ui.sub(QUALITY_NOTE[q])
        lay.addWidget(self.lbl_quality)
        self.view.quality = q
        row = QHBoxLayout()
        row.setContentsMargins(2, 8, 2, 2)
        row.setSpacing(12)
        row.addWidget(QLabel("描画距離"))
        self.sl_draw = QSlider(Qt.Horizontal)
        self.sl_draw.setRange(0, len(R.DRAW_STEPS) - 1)
        self.sl_draw.setPageStep(1)
        self.sl_draw.setFocusPolicy(Qt.NoFocus)
        row.addWidget(self.sl_draw, 1)
        self.lbl_draw = QLabel("")
        self.lbl_draw.setMinimumWidth(64)
        self.lbl_draw.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.lbl_draw)
        lay.addLayout(row)
        lay.addWidget(ui.sub("これより遠くの建物や地面を描かず、動きを軽くします。歩行中は自分の位置から、"
                             "俯瞰では見ている場所からの距離です（俯瞰はカメラを引いた分だけ広がります）。"))
        try:
            dd = float(self.settings.value("drawDist", R.DRAW_DEFAULT))
        except (TypeError, ValueError):
            dd = R.DRAW_DEFAULT
        self.set_draw(dd, False)
        self.sl_draw.valueChanged.connect(lambda i: self.set_draw(R.DRAW_STEPS[i]))
        lay.addWidget(ui.caption("描画"))
        self.chk_shadow = ui.SwitchRow("影", "太陽の向きに合わせて建物の影を落とします", True)
        self.chk_shadow.toggled.connect(lambda on: setattr(self.view.r, "shadows_on", on) if self.view.r else None)
        lay.addWidget(self.chk_shadow)
        self.chk_win = ui.SwitchRow("窓の描画", "写真のない壁に窓を描き足します", True)
        self.chk_win.toggled.connect(lambda on: setattr(self.view.r, "windows_on", on) if self.view.r else None)
        lay.addWidget(self.chk_win)
        self.chk_sway = ui.SwitchRow("木の揺れ", "風で木の枝と葉が揺れます（雨の日は少し強く揺れます）",
                                     str(self.settings.value("treeSway", "1")) != "0")
        self.chk_sway.toggled.connect(self.on_sway)
        lay.addWidget(self.chk_sway)
        lay.addWidget(ui.caption("ミニマップ"))
        self.chk_mini = ui.SwitchRow("ミニマップ", "右上に周辺の地図を表示します（M キー）",
                                     str(self.settings.value("minimap", "1")) != "0")
        self.chk_mini.toggled.connect(self.on_minimap)
        lay.addWidget(self.chk_mini)
        self.seg_mini = ui.Segmented([("head", "進行方向を上"), ("north", "北を上")])
        self.seg_mini.select("north" if str(self.settings.value("minimapNorth", "0")) == "1" else "head")
        self.seg_mini.changed.connect(self.on_minimap_north)
        lay.addWidget(self.seg_mini, 0, Qt.AlignLeft)
        lay.addWidget(ui.caption("歩行モード"))
        lay.addWidget(ui.sub("マウスを動かすと見回せます。Esc でメニューが開き、カーソルが戻ります。"))
        row = QHBoxLayout()
        row.setContentsMargins(2, 2, 2, 2)
        row.setSpacing(12)
        row.addWidget(QLabel("マウスの感度"))
        try:
            sens = int(min(max(float(self.settings.value("lookSens", 100)), 20), 300))
        except (TypeError, ValueError):
            sens = 100
        self.sl_sens = QSlider(Qt.Horizontal)
        self.sl_sens.setRange(20, 300)
        self.sl_sens.setValue(sens)
        self.sl_sens.setFocusPolicy(Qt.NoFocus)
        self.sl_sens.valueChanged.connect(self.on_sens)
        row.addWidget(self.sl_sens, 1)
        lay.addLayout(row)
        self.view.look_sens = sens / 100.0
        self.chk_collide = ui.SwitchRow("当たり判定", "建物・木の幹・車・柱・ベンチ・噴水・雪山にぶつかり、水面には入れません。"
                                        "切ると、すり抜けて歩けます",
                                        str(self.settings.value("collide", "1")) != "0")
        self.chk_collide.toggled.connect(self.on_collide)
        lay.addWidget(self.chk_collide)
        lay.addWidget(ui.caption("配色"))
        self.seg_theme = ui.Segmented([(k, t["label"]) for k, t in ui.THEMES.items()])
        self.seg_theme.select(ui.T["name"])
        self.seg_theme.changed.connect(self.set_theme)
        lay.addWidget(self.seg_theme, 0, Qt.AlignLeft)
        lay.addStretch(1)

    def page_sky(self, lay):
        self.sky = SkyPanel(WEATHER_NAMES)
        self.sky.timeChanged.connect(self.set_sky_time)
        self.sky.lookChanged.connect(self.set_sky_look)
        self.sky.lensChanged.connect(self.set_lens)
        self.sky.trackChanged.connect(self.track_sky)
        self.sky.weatherChanged.connect(self.set_weather)
        self.sky.snowChanged.connect(self.chk_snow.setChecked)
        self.sky.set_snow(self.chk_snow.isChecked())
        self.sky.resetWeather.connect(lambda:self.scene_weather("clear",False))
        self.sky.enableRequested.connect(lambda:self.set_shader(3))
        self.sky.sceneRequested.connect(self.open_scene)
        self.sky.tourRequested.connect(self.start_tour)
        self.sky.photoRequested.connect(self.save_scenery)
        self.sky.freeze.toggled.connect(self.freeze_motion)
        self.sky.frame_offset.valueChanged.connect(self.seek_motion)
        self.sky.set_weather(self.view.weather)
        lay.addWidget(self.sky)
        lay.addStretch(1)

    def page_about(self, lay):
        self.ab = QLabel("地図が開かれていません")
        self.ab.setObjectName("sub")
        self.ab.setWordWrap(True)
        self.ab.setTextFormat(Qt.RichText)
        self.ab.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.ab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addSpacing(4)
        lay.addWidget(self.ab)
        lay.addStretch(1)

    def fill_about(self):
        P, t, e = self.current, ui.T, html.escape
        if not P:
            return
        m, r = P.meta, self.view.r
        tris = sum(len(x["ray"]["idx"]) // 3 for x in r.meshes)
        rows = [("建物", f"{len(P.features):,} 棟"), ("形状", f"{tris:,} 面"), ("地点・建物名", f"{len(P.pois):,} 件"),
                ("ファイル", f"{P.name}（{os.path.getsize(P.path) / 1e6:.0f} MB）"),
                ("原点", f"{P.origin[0]:.5f}, {P.origin[1]:.5f}")]
        body = "".join(f"<tr><td style='color:{t['sub']};padding:3px 14px 3px 0;white-space:nowrap'>{e(k)}</td>"
                       f"<td style='color:{t['text']};padding:3px 0'>{e(v)}</td></tr>" for k, v in rows)
        attr = "".join(f"<p style='color:{t['sub']};margin:0 0 6px 0'>{e(a)}</p>" for a in (m.get("attribution") or []))
        self.ab.setText(
            f"<p style='font-size:17px;font-weight:700;color:{t['text']};margin:0 0 8px 0'>{e(m.get('name') or P.name)}</p>"
            f"<p style='color:{t['sub']};line-height:150%;margin:0 0 12px 0'>{e(m.get('description') or '')}</p>"
            f"<table cellspacing='0'>{body}</table>"
            f"<p style='font-size:11px;font-weight:700;color:{t['sub']};margin:16px 0 6px 0'>出典</p>{attr}")

    # ---------------------------------------------------------------- 地図の上に浮かべる部品
    def build_floating(self):
        v = self.view
        # 時刻
        self.pill = ui.Card(v)
        h = QHBoxLayout(self.pill)
        h.setContentsMargins(14, 5, 6, 5)
        h.setSpacing(10)
        self.day_icon = QLabel(ui.g("sun"))
        self.day_icon.setObjectName("glyph")
        h.addWidget(self.day_icon)
        self.sky_button = ui.IconButton("sun","空と光を開く（日時・雲・星・おすすめの景色）",32)
        self.sky_button.clicked.connect(lambda:self.show_page(None if self.page == "sky" else "sky"))
        self.sky_button.hide()
        h.addWidget(self.sky_button)
        self.sl_time = QSlider(Qt.Horizontal)
        self.sl_time.setRange(20, 76)    # 5:00〜19:00（15 分刻み）
        self.sl_time.setValue(56)
        self.sl_time.setFixedWidth(250)
        self.sl_time.setFocusPolicy(Qt.NoFocus)
        self.sl_time.setToolTip("昼の時刻（太陽の向きと影が変わります）")
        self.sl_time.valueChanged.connect(self.on_time)
        h.addWidget(self.sl_time)
        self.lbl_time = QLabel("14:00")
        self.lbl_time.setMinimumWidth(42)
        self.lbl_time.setAlignment(Qt.AlignCenter)
        h.addWidget(self.lbl_time)
        self.btn_night = ui.IconButton("moon", "夜モード（N キー）", 32, True)
        self.btn_night.toggled.connect(self.chk_night.setChecked)
        h.addWidget(self.btn_night)
        # 方位・ズーム
        self.nav = ui.Card(v)
        n = QVBoxLayout(self.nav)
        n.setContentsMargins(4, 4, 4, 4)
        n.setSpacing(2)
        self.compass = ui.Compass()
        self.compass.clicked.connect(self.north_up)
        n.addWidget(self.compass)
        for glyph, tip, fn in (("add", "近づく", lambda: self.zoom_by(-220)), ("remove", "離れる", lambda: self.zoom_by(220)),
                               ("home", "初期位置に戻す（Home）", self.go_home)):
            b = ui.IconButton(glyph, tip, 36)
            b.clicked.connect(lambda _=False, f=fn: f())
            b.setAutoRepeat(glyph != "home")
            n.addWidget(b)
        # 位置・出典
        self.lbl_coord = QLabel("", v)
        self.lbl_coord.setObjectName("pill")
        self.lbl_attr = QLabel("", v)
        self.lbl_attr.setObjectName("attr")
        # 建物の情報
        self.info = ui.Card(v)
        il = QVBoxLayout(self.info)
        il.setContentsMargins(16, 10, 8, 12)
        il.setSpacing(4)
        top = QHBoxLayout()
        self.info_title = QLabel("")
        self.info_title.setObjectName("h1")
        self.info_title.setWordWrap(True)
        top.addWidget(self.info_title, 1)
        b = ui.IconButton("close", "閉じる（Esc）", 28)
        b.clicked.connect(self.close_info)
        top.addWidget(b, 0, Qt.AlignTop)
        il.addLayout(top)
        self.info_chips = ui.sub("")
        il.addWidget(self.info_chips)
        il.addSpacing(4)
        self.info_body = QTextBrowser()
        self.info_body.setOpenExternalLinks(True)
        self.info_body.setFrameShape(QFrame.NoFrame)
        self.info_body.setFocusPolicy(Qt.NoFocus)
        il.addWidget(self.info_body, 1)
        self.info.hide()
        # お知らせ
        self.toast_lbl = QLabel("", v)
        self.toast_lbl.setObjectName("toast")
        self.toast_lbl.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self.toast_lbl.hide)
        # 操作方法
        self.help = ui.Card(v)
        hl = QVBoxLayout(self.help)
        hl.setContentsMargins(20, 12, 10, 18)
        top = QHBoxLayout()
        t = QLabel("操作方法")
        t.setObjectName("h1")
        top.addWidget(t, 1)
        b = ui.IconButton("close", "閉じる（Esc）", 28)
        b.clicked.connect(self.help.hide)
        top.addWidget(b)
        hl.addLayout(top)
        self.help_lbl = QLabel(self.help_html())
        self.help_lbl.setTextFormat(Qt.RichText)
        hl.addWidget(self.help_lbl)
        self.help.hide()
        # 使い方のチュートリアル（うす暗い幕の上にカードを出す）
        self.tut = QWidget(v)
        self.tut.setObjectName("scrim")
        self.tut.setAttribute(Qt.WA_StyledBackground, True)
        self.tut_card = ui.Card(self.tut)
        self.tut_page = 0
        self.tut_pages = basic_pages()     # いま出している並び: [(見出しの上の札, ページ), ...]
        self.tut_imgs = {}
        self.tut_img_lbl = None
        self.tut.hide()
        # ミニマップ（右上）
        self.minimap = ui.MiniMap(v)
        self.minimap.set_north_up(str(self.settings.value("minimapNorth", "0")) == "1")
        self.minimap.jump.connect(self.on_minimap_jump)
        self.minimap.hide()
        # 歩行中にカーソルが出ているときの案内
        self.walk_hint = QLabel("地図をクリックすると視点操作に戻ります　·　Esc でメニュー", v)
        self.walk_hint.setObjectName("hint")
        self.walk_hint.hide()
        # 歩行中のメニュー（Esc）
        self.scrim = Scrim(v)
        self.scrim.setObjectName("scrim")
        self.scrim.setAttribute(Qt.WA_StyledBackground, True)
        self.scrim.clicked.connect(self.resume_walk)
        self.scrim.hide()
        self.pmenu = MenuCard(self.scrim)
        pl = QVBoxLayout(self.pmenu)
        pl.setContentsMargins(12, 14, 12, 12)
        pl.setSpacing(2)
        t = QLabel("メニュー")
        t.setObjectName("h1")
        t.setContentsMargins(8, 0, 0, 0)
        pl.addWidget(t)
        t = ui.sub("歩行モードを止めています。Esc で歩行に戻ります。")
        t.setContentsMargins(8, 0, 0, 0)
        pl.addWidget(t)
        pl.addSpacing(8)

        def item(glyph, text, slot, key="", primary=False):
            b = ui.MenuItem(glyph, text, key, primary)
            b.clicked.connect(lambda _=False: slot())
            pl.addWidget(b)
            return b
        item("play", "歩行に戻る", self.resume_walk, "Esc", True)
        pl.addSpacing(6)
        item("globe", "俯瞰モードに切り替える", lambda: self.set_mode("orbit"), "V")
        self.mi_mini = item("location", "ミニマップを隠す", lambda: self.chk_mini.toggle(), "M")
        self.mi_night = item("moon", "夜モードにする", lambda: self.chk_night.toggle(), "N")
        item("pin", "いまいる場所にピンを置く", self.pin_here)
        item("camera", "画面を画像で保存…", self.menu_save_image, "Ctrl+Shift+S")
        pl.addSpacing(4)
        pl.addWidget(ui.line())
        row = QHBoxLayout()
        row.setContentsMargins(10, 6, 12, 6)
        row.setSpacing(10)
        gl = QLabel(ui.g("mouse"))
        gl.setObjectName("glyph")
        gl.setFixedWidth(24)
        gl.setAlignment(Qt.AlignCenter)
        row.addWidget(gl)
        row.addWidget(QLabel("マウスの感度"))
        self.sl_sens2 = QSlider(Qt.Horizontal)
        self.sl_sens2.setRange(20, 300)
        self.sl_sens2.setValue(self.sl_sens.value())
        self.sl_sens2.setFocusPolicy(Qt.NoFocus)
        self.sl_sens2.valueChanged.connect(self.on_sens)
        row.addWidget(self.sl_sens2, 1)
        pl.addLayout(row)
        pl.addWidget(ui.line())
        pl.addSpacing(4)
        item("setting", "表示の設定を開く", self.menu_settings)
        item("keyboard", "操作方法", self.menu_help, "F1")
        item("power", f"{APP} を終了", self.close)
        self.chk_night.toggled.connect(lambda _on: self.refresh_pause())
        # はじめの画面
        self.welcome = QWidget(v)
        self.welcome.setObjectName("welcome")
        self.welcome.setAttribute(Qt.WA_StyledBackground, True)
        outer = QVBoxLayout(self.welcome)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(2)
        box = QWidget()
        box.setMaximumWidth(640)
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)
        t = QLabel(APP)
        t.setObjectName("h0")
        col.addWidget(t)
        col.addWidget(ui.sub("独自形式 .tm3d の 3D 地図を開いて、街を上から眺めたり、地上を歩いたりできます。"))
        col.addSpacing(12)
        lw = QWidget()
        self.welcome_list = QVBoxLayout(lw)
        self.welcome_list.setContentsMargins(0, 0, 6, 0)
        self.welcome_list.setSpacing(10)
        self.welcome_scroll = QScrollArea()
        self.welcome_scroll.setWidget(lw)
        self.welcome_scroll.setWidgetResizable(True)
        self.welcome_scroll.setFrameShape(QFrame.NoFrame)
        self.welcome_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        col.addWidget(self.welcome_scroll)
        col.addSpacing(8)
        rowl = QHBoxLayout()
        b = QPushButton(" ファイルを開く…")
        b.setObjectName("primary")
        b.setCursor(Qt.PointingHandCursor)
        ui.set_icon(b, "folder", "on_accent")
        b.clicked.connect(self.open_dialog)
        rowl.addWidget(b)
        b2 = QPushButton(" 地図フォルダー")
        b2.setCursor(Qt.PointingHandCursor)
        b2.setToolTip(f"自分の地図のフォルダーを開く\n{lib.library_dir(create=False)}")
        ui.set_icon(b2, "folder", "text")
        b2.clicked.connect(self.open_library)
        rowl.addWidget(b2)
        rowl.addSpacing(8)
        rowl.addWidget(ui.sub("または .tm3d ファイルをこの画面にドラッグ＆ドロップ", wrap=False))
        rowl.addStretch(1)
        col.addLayout(rowl)
        col.addSpacing(6)
        # 別に配っている地図（札幌など）の開き方
        col.addWidget(ui.sub("TM3D 地図作成で作った地図や、地図フォルダー（ドキュメントの「TM3D 地図」）に入れた .tm3d は"
                             "「自分の地図」に並びます。ほかの場所の地図も一度開けば、次からここに並びます。"))
        # 自分の地図フォルダーを見張って、地図ができたら並べ直す
        self.lib_timer = QTimer(self)
        self.lib_timer.setSingleShot(True)
        self.lib_timer.setInterval(800)
        self.lib_timer.timeout.connect(self.refresh_welcome)
        self.lib_watch = QFileSystemWatcher(self)
        self.lib_watch.directoryChanged.connect(self.library_changed)
        self.library_changed()
        hb = QHBoxLayout()
        hb.addStretch(1)
        hb.addWidget(box, 20)
        hb.addStretch(1)
        outer.addLayout(hb)
        outer.addStretch(3)

    def help_html(self):
        t, e = ui.T, html.escape
        rows = "".join(f"<tr><td style='padding:5px 22px 5px 0;white-space:nowrap;color:{t['text']}'><b>{e(k)}</b></td>"
                       f"<td style='color:{t['sub']};padding:5px 0'>{e(v)}</td></tr>" for k, v in HELP)
        return f"<table cellspacing='0'>{rows}</table>"

    def toggle_help(self):
        self.help.setVisible(not self.help.isVisible())
        self.layout_floating()
        self.help.raise_()

    # ---------------------------------------------------------------- 使い方のチュートリアル
    def show_tutorial(self, pages, page=0):
        """pages: [(見出しの上の札, ページ), ...]（basic_pages()・whats_new_pages() など）"""
        if not pages:
            return
        if self.is_walking():
            self.show_pause(False)
            self.view.capture(False)
        self.help.hide()
        self.tut_pages = list(pages)
        self.tut_page = max(0, min(page, len(self.tut_pages) - 1))
        self.fill_tutorial()
        self.tut.show()
        self.tut.raise_()
        self.layout_floating()

    def startup_tutorial_pages(self):
        """起動したときに出すページ。初めて入れたとき: いまの版の新しいこと＋基本の使い方。
        更新したあと: 前に見た版より新しい版の「新しくなったこと」だけ。同じ版: 出さない"""
        shown = str(self.settings.value("tutorialShown", "") or "")
        if shown == VERSION:
            return []
        if shown:
            return whats_new_pages(shown)
        # チュートリアルの無かった版（3.10.1 以前）から更新した人: ほかの設定（配色・最近の地図など）が残っている
        if any(k != "tutorialShown" for k in self.settings.allKeys()):
            return whats_new_pages()
        return whats_new_pages() + basic_pages()

    def close_tutorial(self):
        self.tut.hide()
        self.view.setFocus()

    def tutorial_pixmap(self, name):
        if name not in self.tut_imgs:
            p = resource(os.path.join("tutorial", name))
            pm = QPixmap(p) if p else QPixmap()
            self.tut_imgs[name] = None if pm.isNull() else pm
        return self.tut_imgs[name]

    def fill_tutorial(self):
        t, e = ui.T, html.escape
        old = self.tut_card.layout()
        if old is not None:                  # 前のページの中身を捨てる
            QWidget().setLayout(old)
        tag, (title, img, lead, rows) = self.tut_pages[self.tut_page]
        n = len(self.tut_pages)
        lay = QVBoxLayout(self.tut_card)
        lay.setContentsMargins(24, 18, 16, 18)
        lay.setSpacing(6)
        top = QHBoxLayout()
        step = QLabel(f"{tag}　{self.tut_page + 1} / {n}" if n > 1 else tag)
        step.setStyleSheet(f"color:{t['accent']}; font-weight:700; font-size:12px;")
        top.addWidget(step, 1)
        b = ui.IconButton("close", "閉じる（Esc）", 28)
        b.clicked.connect(self.close_tutorial)
        top.addWidget(b)
        lay.addLayout(top)
        h = QLabel(title)
        h.setObjectName("h0")
        h.setStyleSheet("font-size:20px;")
        lay.addWidget(h)
        lay.addWidget(ui.sub(lead))
        lay.addSpacing(8)
        body = QHBoxLayout()
        body.setSpacing(20)
        pm = self.tutorial_pixmap(img) if img else None
        self.tut_img_lbl = None
        if pm is not None:
            self.tut_img_lbl = QLabel()
            self.tut_img_lbl.setStyleSheet(f"border:1px solid {t['card_border']}; border-radius:6px;")
            self.tut_img_lbl.setAlignment(Qt.AlignTop)
            body.addWidget(self.tut_img_lbl, 0, Qt.AlignTop)
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        chip = (f"background:{t['accent_soft']}; color:{t['accent']}; border-radius:6px; padding:3px 9px;"
                "font-weight:700;")
        for r, (key, desc) in enumerate(rows):
            k = QLabel(key)
            k.setStyleSheet(chip)
            d = QLabel(desc)
            d.setWordWrap(True)
            d.setStyleSheet(f"color:{t['text']};")
            if pm is not None:               # 画像の横では、操作の下に説明を置く
                grid.addWidget(k, 2 * r, 0, Qt.AlignLeft)
                grid.addWidget(d, 2 * r + 1, 0)
            else:
                grid.addWidget(k, r, 0, Qt.AlignLeft | Qt.AlignTop)
                grid.addWidget(d, r, 1)
        if pm is None:
            grid.setColumnStretch(1, 1)
        box = QWidget()
        box.setLayout(grid)
        box.setMinimumWidth(300 if pm is not None else 560)
        body.addWidget(box, 1, Qt.AlignTop)
        lay.addLayout(body, 1)
        lay.addSpacing(10)
        foot = QHBoxLayout()
        dots = QLabel(" ".join("●" if i == self.tut_page else "○" for i in range(n)) if n > 1 else "")
        dots.setStyleSheet(f"color:{t['accent']}; font-size:11px; letter-spacing:2px;")
        foot.addWidget(dots)
        foot.addStretch(1)

        def button(text, slot, primary=False):
            bt = QPushButton(text)
            bt.setCursor(Qt.PointingHandCursor)
            bt.setFocusPolicy(Qt.NoFocus)        # キーは地図の画面が受ける（Esc で閉じられるように）
            if primary:
                bt.setObjectName("primary")
                bt.setMinimumWidth(110)
            bt.clicked.connect(lambda _=False: slot())
            foot.addWidget(bt)
            return bt
        last = self.tut_page == n - 1
        if not last:
            button("スキップ", self.close_tutorial)
        if self.tut_page > 0:
            button("< 戻る", lambda: self.goto_tutorial(self.tut_page - 1))
        news_only = all(tg != "使い方" for tg, _pg in self.tut_pages)
        nxt = button(("閉じる" if news_only else "はじめる") if last else "次へ >",
                     self.close_tutorial if last else (lambda: self.goto_tutorial(self.tut_page + 1)), True)
        lay.addLayout(foot)

    def goto_tutorial(self, page):
        self.tut_page = page
        self.fill_tutorial()
        self.layout_tutorial()

    def layout_tutorial(self):
        v = self.view
        W, H, m = v.width(), v.height(), 16
        self.tut.setGeometry(0, 0, W, H)
        img = self.tut_pages[self.tut_page][1][1]
        pm = self.tutorial_pixmap(img) if img else None
        if self.tut_img_lbl is not None and pm is not None:
            # 画面が狭いときは画像を縮める（右の説明に 300 ほど残す）
            iw = int(max(240, min(TUTORIAL_IMG_W, W - 2 * m - 24 - 16 - 20 - 300)))
            ih = round(iw * pm.height() / pm.width())
            dpr = self.devicePixelRatioF()
            sp = pm.scaled(round(iw * dpr), round(ih * dpr), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            sp.setDevicePixelRatio(dpr)
            self.tut_img_lbl.setPixmap(sp)
            self.tut_img_lbl.setFixedSize(iw + 2, ih + 2)
        cw = min(W - 2 * m, 960)
        self.tut_card.setFixedWidth(cw)
        ch = min(H - 2 * m, self.tut_card.heightForWidth(cw) if self.tut_card.hasHeightForWidth()
                 else self.tut_card.sizeHint().height())
        self.tut_card.setGeometry((W - cw) // 2, max(m, (H - ch) // 2), cw, ch)
        self.tut.raise_()

    def refresh_welcome(self):
        while self.welcome_list.count():
            it = self.welcome_list.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        def cap(text):
            lbl = QLabel(text)
            lbl.setObjectName("cap")
            self.welcome_list.addWidget(lbl)

        def cards(items, glyph):
            for path, name, desc, size in items:
                c = ui.MapCard(name, desc, f"{size / 1e6:.0f} MB", glyph)
                c.setToolTip(path)
                c.clicked.connect(lambda _=False, p=path: self.open_file(p))
                self.welcome_list.addWidget(c)
        own, other = self.library_list(), self.map_list()
        cap("自分の地図")
        if own:
            cards(own, "pin")
        else:
            self.welcome_list.addWidget(ui.sub("まだありません。TM3D 地図作成で地図を作るか、.tm3d を地図フォルダーに入れると、ここに並びます。"))
        cap("サンプル・最近開いた地図")
        if other:
            cards(other, "city")
        else:
            self.welcome_list.addWidget(ui.sub("サンプルの地図が見つかりません。「ファイルを開く」から .tm3d ファイルを選んでください。"))
        # 並べた分の高さ（多いときは 4 枚半ほどで止めて、スクロールにする）
        h = sum(98 if isinstance(self.welcome_list.itemAt(i).widget(), ui.MapCard) else 40
                for i in range(self.welcome_list.count()))
        self.welcome_scroll.setFixedHeight(int(min(h, 98 * 4.6 + 40)))

    def set_map_ui(self, loaded):
        for w in (self.pill, self.nav, self.lbl_coord, self.lbl_attr):
            w.setVisible(loaded)
        self.minimap.setVisible(loaded and self.chk_mini.isChecked() and not self.view.overlay.scenic)
        self.seg_mode.setEnabled(loaded)
        self.search.setEnabled(loaded)
        show = not loaded and self.thread is None
        if show:
            self.refresh_welcome()
        self.welcome.setVisible(show)
        self.layout_floating()

    def toast(self, text, ms=0):
        self.toast_timer.stop()
        if not text:
            self.toast_lbl.hide()
            return
        self.toast_lbl.setText(text)
        self.toast_lbl.adjustSize()
        self.toast_lbl.move((self.view.width() - self.toast_lbl.width()) // 2, 14)
        self.toast_lbl.show()
        self.toast_lbl.raise_()
        if ms:
            self.toast_timer.start(ms)

    def layout_floating(self):
        v = self.view
        if v.tour is not None:
            self.tour_controls.setGeometry(v.rect())
            return
        W, H, m = v.width(), v.height(), 12
        self.welcome.setGeometry(0, 0, W, H)
        ps = self.pill.sizeHint()
        pw = min(ps.width(), W - 2 * m)
        self.pill.setGeometry((W - pw) // 2, H - ps.height() - 14, pw, ps.height())
        ns = self.nav.sizeHint()
        self.nav.setGeometry(W - ns.width() - m, H - ns.height() - 56, ns.width(), ns.height())
        side = (W - pw) // 2 - 2 * m           # 時刻のカードの左右に空いている幅
        self.lbl_coord.adjustSize()
        self.lbl_coord.move(m, H - self.lbl_coord.height() - 16)
        self.lbl_coord.setVisible(self.current is not None and self.lbl_coord.width() <= side)
        fm = self.lbl_attr.fontMetrics()
        self.lbl_attr.setText(fm.elidedText(self._attr, Qt.ElideRight, max(40, side - 26)))
        self.lbl_attr.adjustSize()
        self.lbl_attr.move(W - self.lbl_attr.width() - m, H - self.lbl_attr.height() - 16)
        self.lbl_attr.setVisible(self.current is not None and bool(self._attr) and side > 120)
        mm = self.minimap
        mm.move(W - mm.width() - m, m)
        iw = min(336, W - 2 * m)
        ix, iy = W - iw - m, m
        if not mm.isHidden():                 # 建物の情報は、ミニマップの左（狭いときは下）に置く
            if W - mm.width() - iw - 2 * m >= m:
                ix = W - mm.width() - iw - 2 * m
            else:
                iy = mm.height() + 2 * m
        ih = min(self.info.sizeHint().height(), max(140, self.nav.y() - m - iy))
        self.info.setGeometry(ix, iy, iw, ih)
        self.scrim.setGeometry(0, 0, W, H)
        qs = self.pmenu.sizeHint()
        qw, qh = min(max(qs.width(), 340), W - 2 * m), min(qs.height(), H - 2 * m)
        self.pmenu.setGeometry((W - qw) // 2, max(m, (H - qh) // 2), qw, qh)
        self.walk_hint.adjustSize()
        self.walk_hint.move((W - self.walk_hint.width()) // 2, max(m, self.pill.y() - self.walk_hint.height() - 10))
        self.toast_lbl.move((W - self.toast_lbl.width()) // 2, 14)
        hs = self.help.sizeHint()
        self.help.setGeometry((W - hs.width()) // 2, max(m, (H - hs.height()) // 2), hs.width(), hs.height())
        if self.tut.isVisible():
            self.layout_tutorial()

    def set_theme(self, name):
        ui.apply(QApplication.instance(), name)
        ui.titlebar(self, ui.T["name"] == "dark")
        if not self.quiet:
            self.settings.setValue("theme", ui.T["name"])
        self.seg_theme.select(ui.T["name"])
        self.help_lbl.setText(self.help_html())
        if self.tut.isVisible():
            self.fill_tutorial()
            self.layout_tutorial()
        self.fill_about()
        if self.view.r and self.view.r.map:
            self.render_pins()
            if self.info.isVisible():
                self.show_info(self.view.r.selected)
        for w in self.findChildren(QWidget):
            w.update()

    # ---------------------------------------------------------------- ファイル
    def open_dialog(self):
        start = os.path.dirname(self.current.path) if self.current else lib.library_dir()
        p, _ = QFileDialog.getOpenFileName(self, "TM3D 地図を開く", start, "TM3D 3D地図 (*.tm3d);;すべてのファイル (*)")
        if p:
            self.open_file(p)

    def open_file(self, path):
        if self.thread is not None:
            return
        if self.view.tour is not None:
            self.end_tour()
        if self.view.gl_error:
            if self.quiet:      # 動作確認（--shot）のときは画面を出さずに終了する
                print(self.view.gl_error, file=sys.stderr)
                QApplication.exit(2)
                return
            QMessageBox.critical(self, APP, "OpenGL 3.3 を初期化できませんでした。\n" + self.view.gl_error)
            return
        self.set_placing(False)
        self.help.hide()
        self.sky.play.setChecked(False)
        self.view.overlay.message = f"{os.path.basename(path)} を読み込み中…"
        self.thread = QThread()
        self.welcome.hide()
        self.loader = Loader(path, bool(self.view.r and self.view.r.compress_ok))
        self.loader.moveToThread(self.thread)
        self.thread.started.connect(self.loader.run)
        self.loader.progress.connect(lambda m: setattr(self.view.overlay, "message", f"{os.path.basename(path)} — {m}"))
        self.loader.done.connect(self.on_loaded)
        self.loader.failed.connect(self.on_failed)
        self.thread.start()

    def _end_thread(self):
        self.thread.quit()
        self.thread.wait()
        self.thread = None

    def on_failed(self, msg):
        self._end_thread()
        self.view.overlay.message = ""
        self.view.overlay.update()
        self.set_map_ui(self.current is not None)
        self.load_error(msg)

    def load_error(self, msg):
        if self.quiet:                  # 動作確認（--shot）のときは、画面を出さずに終了する
            print("読み込みに失敗しました:", msg, flush=True)
            os._exit(3)
        QMessageBox.critical(self, APP, f"読み込みに失敗しました:\n{msg}")

    def on_loaded(self, P):
        self._end_thread()
        self.view.overlay.message = "GPU へ転送中…"
        self.view.pending = P
        QTimer.singleShot(50, lambda: self.after_upload(P))

    def after_upload(self, P):
        if self.view.pending is not None:   # まだ転送されていない
            QTimer.singleShot(50, lambda: self.after_upload(P))
            return
        self.view.overlay.message = ""
        self.view.overlay.update()
        r = self.view.r
        if self.view.load_failed:
            msg, self.view.load_failed = self.view.load_failed, None
            if r.compress_ok:            # 圧縮した写真を GPU が受け付けなかった → 無圧縮でやり直す
                r.compress_ok = False
                self.open_file(P.path)
            else:
                self.set_map_ui(self.current is not None)
                self.load_error(msg)
            return
        self.sky.freeze.setChecked(False)
        self.current = P
        meta = P.meta
        name = meta.get("name") or P.name
        self.setWindowTitle(f"{name} — {APP}")
        self.btn_title.setText(f"{name}  ▾")
        self._attr_full = list(meta.get("attribution") or [])
        joined = " ".join(self._attr_full)
        short = [nm for key, nm in (("OpenStreetMap", "© OpenStreetMap"), ("PLATEAU", "国土交通省 PLATEAU"),
                                    ("国土地理院", "国土地理院")) if key in joined]
        if not short:               # 知らない出典は、そのまま短くして並べる
            for a in self._attr_full:
                nm = a.split(": ", 1)[-1].split("（")[0].split(" (")[0].strip()
                if nm and nm not in short:
                    short.append(nm)
        self._attr = " · ".join(short)
        self.lbl_attr.setToolTip("\n".join(self._attr_full))
        self.info.hide()
        # レイヤー
        while self.layer_box.count():
            it = self.layer_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        self.layer_rows = {}
        if not P.has_terrain and P.grounds:
            self.add_layer_row("ground", "航空写真", f"{len(P.grounds)} 面")
        tris = {}
        for m in r.meshes:
            tris[m["layer"]] = tris.get(m["layer"], 0) + len(m["ray"]["idx"]) // 3
        photo = not getattr(r, "ground_model", False)
        for L in sorted(tris, key=lambda L: [m["layer"] for m in r.meshes].index(L)):
            label = "地形＋航空写真" if (L == 7 and photo) else LAYER_NAMES.get(L, f"レイヤー {L}")
            self.add_layer_row(L, label, f"{tris[L]:,} 面")
        self.layer_empty.hide()
        nb = sum(1 for p in P.pois if p.get("kind") == "building")
        self.chk_bldg.set_count(f"{nb:,} 件")
        self.chk_lbl.set_count(f"{len(P.pois) - nb:,} 件")
        self.chk_bldg.setVisible(bool(nb))
        self.chk_lbl.setVisible(bool(len(P.pois) - nb))
        self.cap_names.setVisible(bool(P.pois))
        r.layer_visible["bldgLabels"] = self.chk_bldg.isChecked()
        r.layer_visible["labels"] = self.chk_lbl.isChecked()
        r.night, r.shadows_on, r.windows_on = self.chk_night.isChecked(), self.chk_shadow.isChecked(), self.chk_win.isChecked()
        r.collide_on, r.sway = self.chk_collide.isChecked(), 1.0 if self.chk_sway.isChecked() else 0.0
        r.pins_visible = self.chk_pins.isChecked()
        self.update_sky_mode()
        if not self.sky_mode:
            r.hour = self.sl_time.value()/4
        # 検索
        self.poi_index = {}
        for i, p in sorted(enumerate(P.pois), key=lambda x: x[1].get("kind") == "building"):
            self.poi_index.setdefault(p["name"], i)
        self.completer.setModel(QStringListModel(list(self.poi_index), self.completer))
        self._poi_xz = [(p["pos"][0], -p["pos"][1], p["name"]) for p in P.pois if p.get("name")]
        self.minimap.clear()
        self._mm_dirty = True
        self.fill_about()
        self.remember(P.path)
        self.load_pins()
        self.sync_mode()
        self.set_map_ui(True)
        if self.pending_sky_page and P.sky:
            self.show_page("sky",save=False)
        self.pending_sky_page = False
        if self.start_options:
            self.apply_start_sky(self.start_options)
            self.start_options = {}
        self.view.setFocus()

    def add_layer_row(self, key, text, count):
        c = ui.LayerRow(text, count, self.view.r.layer_visible.get(key, True))
        c.toggled.connect(lambda on: self.set_layer(key, on))
        self.layer_box.addWidget(c)
        self.layer_rows[key] = c

    def show_all_layers(self):
        for c in list(self.layer_rows.values()) + [self.chk_bldg, self.chk_lbl]:
            c.setChecked(True)

    def set_layer(self, key, on):
        if self.view.r:
            self.view.r.layer_visible[key] = on
            self.view.r.shadow_dirty = True
            self.view.overlay.update()
            self._mm_dirty = True

    def on_bldg(self, on):
        if not self.quiet:
            self.settings.setValue("bldgLabels", "1" if on else "0")
        self.set_layer("bldgLabels", on)

    def on_pins_visible(self, on):
        if self.view.r:
            self.view.r.pins_visible = on
            self.view.overlay.update()
            self.sync_minimap_pins()

    def update_sky_mode(self):
        """「空と光」のある地図のリアル以上は 0〜23 時。以前のスライダーの状態は分けておく。"""
        r = self.view.r
        available = bool(self.current and getattr(self.current, "sky", self.current.sapporo))
        sapporo = bool(self.current and self.current.sapporo)
        self.sky.set_scenes(sapporo, sapporo and bool(self.current.meta.get("sapporo_streets")))
        active = available and self.view.shader >= 3
        self.rail_btns["sky"].setVisible(available)
        self.sky_button.setVisible(available)
        self.day_icon.setVisible(not available)
        self.sky.set_active(active)
        if not available and self.page == "sky":
            self.show_page("layers",save=False)
        if active:
            if not self.sky_mode:
                self.standard_time = self.sl_time.value(),self.chk_night.isChecked()
            self.sky_mode = True
            with QSignalBlocker(self.sl_time):
                self.sl_time.setRange(0,1439)
                self.sl_time.setPageStep(60)
            self.sl_time.setEnabled(True)
            self.sl_time.setToolTip("日本時間（1 分刻み）。太陽のボタンで空と光を調整します。")
            self.time_note.setText("下のスライダーで深夜から日中まで調整できます。日付や雲、星は「空と光」から。")
            self.set_sky_time()
            self.set_sky_look()
        elif self.sky_mode:
            self.sky_mode = False
            self.sky.lens.select("1",True)
            quarters,night = self.standard_time
            with QSignalBlocker(self.sl_time):
                self.sl_time.setRange(20,76)
                self.sl_time.setPageStep(10)
                self.sl_time.setValue(quarters)
            self.sl_time.setToolTip("昼の時刻（太陽の向きと影が変わります）")
            self.time_note.setText("昼の時刻は、地図の下にあるスライダーで変えられます。")
            self.chk_night.setChecked(night)
            self.on_night(night)
            self.on_time(quarters)
            if r:
                r.night_t = float(night)
        self.update_scenic()

    def set_sky_time(self, animate=False):
        if not self.sky_mode or not self.view.r:
            return
        r = self.view.r
        r.set_sky(self.sky.day,self.sky.hour,animate)
        with QSignalBlocker(self.sl_time), QSignalBlocker(self.chk_night), QSignalBlocker(self.btn_night):
            self.sl_time.setValue(self.sky.minute)
            self.chk_night.setChecked(r.night)
            self.btn_night.setChecked(r.night)
        self.update_time_label()
        self.refresh_pause()
        self.view.update()

    def set_lens(self, key):
        if self.view.r:
            self.view.r.lens = int(key)
            self.view.update()

    def track_sky(self, key):
        r = self.view.r
        if self.sky_mode and r:
            r.track(key)
            self.sky.set_tracking(r.tracking)
            self.view.update()

    def set_sky_look(self):
        r = self.view.r
        if self.sky_mode and r:
            r.cloudiness = self.sky.clouds.value()/100.
            r.star_intensity = self.sky.stars.value()/100.
            r.trails = self.sky.trails
            r.sky_effect = self.sky.effect
            r.wave_scale = self.sky.waves.value()/100.
            r.star_guide_enabled = self.sky.guide.isChecked()
            r.clock_follows_sky = self.sky.clock.isChecked()
            r.natural_disks = self.sky.natural.isChecked()
            r.flare_on = self.sky.flare.isChecked()
            self.view.update()

    def scene_weather(self, key, snow):
        """おすすめの景色は、利用者が保存した天気と積雪の設定を上書きしない。"""
        self.set_weather(key,save=False,auto_snow=False)
        with QSignalBlocker(self.chk_snow):
            self.chk_snow.setChecked(snow)
        self.snow_box.setVisible(snow)
        self.sky.set_snow(snow)
        self.view.snow_cover = snow
        r = self.view.r
        if r:
            r.weather, r.snow_cover = key,snow
            r.snap_weather()

    def start_tour(self):
        """地図のまま再生。操作ボタンを隠し、通常の設定を保存し直さない。"""
        v = self.view
        if not self.sky_mode or v.tour or not v.r or not v.r.map or self.thread is not None:
            return
        self.sky.play.setChecked(False)
        v.capture(False)
        self.set_placing(False)
        self.show_pause(False)
        self.toast("")
        self.help.hide()
        v.drag = None
        v.tour = Tour(v.r)
        widgets = (self.topbar,self.rail,self.side,self.nav,self.pill,self.minimap,self.walk_hint,
                   self.lbl_coord,self.lbl_attr,self.info,v.overlay)
        self.tour_visible = [w for w in widgets if not w.isHidden()]
        self.tour_actions = [action for action in self.actions() if action!=self.act_full and action.isEnabled()]
        for action in self.tour_actions:
            action.setEnabled(False)
        for w in self.tour_visible:
            w.hide()
        self.tour_controls.begin()
        v.update()

    def end_tour(self, open_here=False):
        v = self.view
        if v.tour is None:
            return
        held = v.tour.paused
        scene = v.tour.viewpoint() if open_here else None
        self.tour_controls.end()
        v.tour.close()
        v.tour = None
        for action in self.tour_actions:
            action.setEnabled(True)
        for w in self.tour_visible:
            w.show()
        self.tour_visible.clear()
        self.tour_actions.clear()
        self.update_scenic()
        self._mm_dirty = True
        if scene:
            self.show_landscape(scene,held=held,from_tour=True)
        v.setFocus()
        v.update()

    def open_scene(self, key):
        scene = sapporo_scenes.BY_KEY.get(key)
        if not scene or not self.current or not self.current.sapporo:
            return
        if key in sapporo_scenes.STREET_KEYS and not self.sky.has_streets:
            return
        self.show_landscape(scene)
        if scene.follow and self.page=="sky" and isinstance(self.stack.currentWidget(),QScrollArea):
            self.stack.currentWidget().verticalScrollBar().setValue(0)

    def freeze_motion(self, held):
        v = self.view
        if not v.r:
            return
        if held:
            self.still_origin = v.still = v.r.tick
        elif v.still is not None:
            v.r.t0 = time.time()-v.still
            v.still = None
        v.update()

    def seek_motion(self, frames):
        if self.view.still is not None:
            self.view.still = max(.0,self.still_origin+frames/60.)
            self.view.update()

    def show_landscape(self, scene, *, held=False, from_tour=False):
        self.sky.freeze.setChecked(False)
        if not self.sky_mode:
            self.set_shader(3,save=False)
        self.view.capture(False)
        self.set_placing(False)
        self.show_pause(False)
        self.info.hide()
        self.view.r.keys.clear()
        self.view.drag = None
        scene.position(self.view.r)
        self.sky.highlight(scene.key)
        self.sky.set_look(scene.clouds,scene.stars,scene.waves,scene.trails,scene.effect)
        self.scene_weather(scene.weather,scene.snow)
        self.sky.set_time(scene.day,scene.minute)
        if scene.follow:
            self.track_sky(scene.follow)
        # 流星群では表示が落ち着いた直後に、案内の画像の流星が見えるようにする。
        lead = .0 if held or from_tour or scene.effect not in ("perseid","geminid") else 1.25
        self.view.r.tick = scene.preview_time-lead
        self.view.r.t0 = time.time()-self.view.r.tick
        self.sky.freeze.setChecked(held)
        self.sync_mode()
        self.view.overlay.update()
        self._mm_dirty = True
        self.view.setFocus()

    def apply_start_sky(self, opts):
        """地図が確定してから、起動時に指定された景色と空の条件を反映する。"""
        if "scene" in opts and self.current.sapporo:
            self.open_scene(opts["scene"])
            if self.sky.has_streets and opts["scene"] in sapporo_scenes.STREET_KEYS:
                self.sky.filter_gallery("city")
            if "weather" in opts or "snow" in opts:
                key = opts.get("weather",self.view.weather)
                snow = (opts["snow"] != "off" if "snow" in opts else
                        key == "snow" if key != "clear" else self.view.snow_cover)
                self.scene_weather(key,snow)
        if self.sky_mode:
            sky = self.sky
            day = datetime.strptime(opts["date"],"%Y-%m-%d").date() if "date" in opts else sky.day
            minute = sky.minute
            if "hour" in opts:
                minute = sapporo_scenes.parse_minutes(opts["hour"])
            if "night-hour" in opts:
                minute = sapporo_scenes.parse_minutes(opts["night-hour"])
            elif "night" in opts:
                minute = sky.memory[1]
            sky.set_look(opts.get("clouds",sky.clouds.value()),opts.get("stars",sky.stars.value()),
                         opts.get("waves",sky.waves.value()),opts.get("trails",sky.trails),
                         opts.get("effect",sky.effect))
            if "effect" in opts:
                self.view.r.snap_weather()
            if "guide" in opts:
                sky.guide.setChecked(opts["guide"] != "off")
            if "disks" in opts:
                sky.natural.setChecked(opts["disks"] == "natural")
            if "flare" in opts:
                sky.flare.setChecked(opts["flare"] != "off")
            if "lens" in opts and opts["lens"] in sky.lens.btns:
                sky.lens.select(opts["lens"], True)
            sky.set_time(day,minute)
            if "track" in opts:
                self.track_sky(opts["track"])
            if "still" in opts:
                scene = sapporo_scenes.BY_KEY.get(opts.get("scene"))
                value = opts["still"]
                self.view.r.tick = (scene.preview_time if scene else 13.5) if value=="on" else max(.0,float(value))
                sky.freeze.setChecked(True)
        else:
            if "hour" in opts:
                self.sl_time.setValue(round(sapporo_scenes.parse_minutes(opts["hour"])/15))
            if "night" in opts:
                self.chk_night.setChecked(True)
                self.view.r.night_t = 1.
        if "page" in opts:
            self.show_page(opts["page"],save=False)

    def on_night(self, on):
        if self.sky_mode:
            self.sky.set_night(on)
            return
        if self.view.r:
            self.view.r.night = on
        if self.btn_night.isChecked() != on:
            self.btn_night.setChecked(on)
        self.sl_time.setEnabled(not on)
        self.update_time_label()

    def on_time(self, v):
        if self.sky_mode:
            self.sky.set_time(self.sky.day,v)
            return
        if self.view.r:
            self.view.r.hour = v / 4
            self.view.r.shadow_dirty = True
        self.update_time_label()

    def update_time_label(self):
        if self.sky_mode:
            self.lbl_time.setText(self.sky.time.time().toString("HH:mm"))
            return
        h = self.sl_time.value() / 4
        self.lbl_time.setText("夜" if self.chk_night.isChecked() else f"{int(h)}:{round((h % 1) * 60):02d}")

    # ---------------------------------------------------------------- 視点
    def set_mode(self, md):
        r = self.view.r
        was = r.mode if r else "orbit"
        if r:
            r.set_mode(md)
        self.sync_mode()
        self.view.setFocus()
        if self.is_walking():                # 歩行に入ったら、すぐマウスで見回せるようにする
            self.resume_walk()
            if was != "walk":
                self.toast("マウスで見回す　·　W A S D で移動　·　Space でジャンプ　·　Esc でメニュー", 4000)

    def sync_mode(self):
        self.seg_mode.select(self.view.r.mode if self.view.r else "orbit")
        self.sky.lens.select(str(self.view.r.lens if self.view.r else 1))
        if not self.is_walking():
            self.view.capture(False)
            self.show_pause(False)
        self.update_walk_ui()

    def goto_name(self, text):
        t = (text or "").strip()
        if not t or not self.current:
            return
        i = self.poi_index.get(t)
        if i is None:
            i = next((k for nm, k in self.poi_index.items() if t.lower() in nm.lower()), None)
        if i is None:
            self.toast(f"「{t}」は見つかりませんでした", 2500)
            return
        p = self.current.pois[i]
        self.view.r.fly_to(p["pos"], max(160, p["pos"][2] * 2.2) if p.get("kind") == "building" else 110)
        self.sync_mode()
        self.toast(p["name"], 1800)
        QTimer.singleShot(0, self.search.clear)
        self.view.setFocus()

    def update_status(self):
        if self.view.tour is not None:
            self.tour_controls.sync()
            return
        r = self.view.r
        if not r or not r.map:
            return
        self.sky.set_tracking(r.tracking)
        orbit = r.mode == "orbit"
        t = r.orbit["target"] if orbit else r.walk["pos"]
        lat, lon = r.enu_to_latlon(t[0], -t[2])
        s = f"{lat:.5f}, {lon:.5f}　·　" + (f"距離 {r.orbit['dist']:.0f} m" if orbit else "歩行中（目線 1.6 m）")
        if s != self._coord:
            self._coord = s
            self.lbl_coord.setText(s)
            self.lbl_coord.adjustSize()
        self.compass.set_yaw(r.orbit["yaw"] if orbit else r.walk["yaw"])
        self.update_minimap()

    # ---------------------------------------------------------------- 建物の情報
    def show_info(self, fid):
        r = self.view.r
        if not r:
            return
        r.selected = fid
        f = self.current.features.get(fid) if self.current else None
        if not f:
            self.info.hide()
            return
        e, t = html.escape, ui.T
        self.info_title.setText(f.get("name") or "名称不明の建物")
        chips = ["建物の一部" if f.get("kind") == "building_part" else "建物"]
        if f.get("height") is not None:
            chips.append(f"高さ {f['height']} m")
        if f.get("levels") is not None:
            chips.append(f"{f['levels']} 階")
        self.info_chips.setText("　·　".join(chips))
        rows = []
        if f.get("min_height"):
            rows.append(("地上からの高さ", f"{f['min_height']} m"))
        rows += [(k, v) for k, v in (f.get("tags") or {}).items()]
        rows.append(("データ", "国土交通省 PLATEAU 3D都市モデル" if f.get("source") == "PLATEAU" else "OpenStreetMap"))

        def cell(v):
            v = str(v)
            return f"<a href='{e(v)}' style='color:{t['accent']}'>{e(v)}</a>" if v.startswith(("http://", "https://")) else e(v)
        body = "".join(f"<tr><td style='color:{t['sub']};padding:3px 12px 3px 0;white-space:nowrap'>{e(str(k))}</td>"
                       f"<td style='color:{t['text']};padding:3px 0'>{cell(v)}</td></tr>" for k, v in rows)
        if f.get("osm"):
            body += (f"<tr><td style='color:{t['sub']};padding:3px 12px 3px 0'>OSM</td><td><a style='color:{t['accent']}' "
                     f"href='https://www.openstreetmap.org/{e(f['osm'])}'>{e(f['osm'])}</a></td></tr>")
        self.info_body.setHtml(f"<table cellspacing='0'>{body}</table>")
        doc = self.info_body.document()
        doc.setDocumentMargin(0)
        doc.setTextWidth(336 - 30)
        self.info_body.setFixedHeight(int(min(doc.size().height() + 8, 440)))
        self.info.show()
        self.layout_floating()
        self.info.raise_()

    def close_info(self):
        if self.view.r:
            self.view.r.selected = 0
        self.info.hide()

    # ---------------------------------------------------------------- ピン
    def pin_store(self):
        P = self.current
        key = f"{P.meta.get('name', '')}:{P.name}:{os.path.getsize(P.path)}"
        return os.path.join(DATA, "pins", hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")

    def load_pins(self):
        pins = list(self.current.pins or [])
        try:
            with open(self.pin_store(), encoding="utf-8") as f:
                pins = json.load(f)
        except (OSError, ValueError):
            pass
        self.view.r.pins = pins
        self.render_pins()

    def persist_pins(self):
        p = self.pin_store()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.view.r.pins, f, ensure_ascii=False)
        self.render_pins()

    def render_pins(self):
        self.pin_list.clear()
        for pin in self.view.r.pins:
            it = QListWidgetItem("●  " + pin["name"])
            it.setForeground(QColor(*R.PIN_COLORS.get(pin.get("color"), R.PIN_COLORS["red"])))
            it.setToolTip(((pin.get("note") or "") + "\nクリック: 移動　ダブルクリック: 編集").strip())
            it.setData(Qt.UserRole, pin)
            self.pin_list.addItem(it)
        if not self.view.r.pins:
            it = QListWidgetItem("まだピンはありません")
            it.setFlags(Qt.NoItemFlags)
            it.setForeground(ui.color("faint"))
            self.pin_list.addItem(it)
        self.view.overlay.update()
        self.sync_minimap_pins()

    def goto_pin(self, it):
        pin = it.data(Qt.UserRole)
        if pin:
            self.view.r.fly_to(pin["pos"], 90)
            self.sync_mode()

    def set_placing(self, on):
        self.view.placing = on
        self.view.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if self.btn_pin.isChecked() != on:
            self.btn_pin.setChecked(on)
        self.btn_pin.setText(" 配置をやめる（Esc）" if on else " ピンを置く")
        self.toast("ピンを置きたい場所をクリックしてください" if on else "")
        if on:
            self.view.setFocus()
        self.update_walk_ui()

    def edit_pin(self, pin, pos=None):
        if not self.current:
            return
        self.set_placing(False)
        r = self.view.r
        was = self.view.captured             # 入力の間はカーソルを返す
        self.view.capture(False)
        draft = pin["pos"] if pin else [round(v, 2) for v in pos]
        lat, lon = r.enu_to_latlon(draft[0], draft[1])
        coord = f"緯度 {lat:.6f} / 経度 {lon:.6f} / 高さ {draft[2] + (self.current.origin[2] or 0):.1f} m"
        dlg = PinDialog(self, "ピンを編集" if pin else "ピンを追加", pin, coord, pin.get("color", "red") if pin else self.pin_color)
        ok = dlg.exec() == QDialog.Accepted
        if was and self.is_walking():
            self.view.capture(True)
        if not ok:
            return
        if dlg.deleted:
            r.pins = [p for p in r.pins if p is not pin]
        else:
            self.pin_color = dlg.color
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            vals = {"name": dlg.name.text().strip(), "note": dlg.note.toPlainText().strip(), "color": dlg.color}
            if pin:
                pin.update(vals, updated=now)
            else:
                r.pins.append({"id": "pin-" + uuid.uuid4().hex[:10], **vals, "pos": draft, "created": now})
        self.persist_pins()

    def save_pins(self):
        if not self.current:
            return
        p, _ = QFileDialog.getSaveFileName(self, "ピンを書き込んで保存", self.current.path, "TM3D 3D地図 (*.tm3d)")
        if not p:
            return
        try:
            R.save_with_pins(self.current.path, p, self.view.r.pins)
            self.toast(f"保存しました: {os.path.basename(p)}", 4000)
        except OSError as e:
            QMessageBox.critical(self, APP, f"保存に失敗しました:\n{e}")

    def capture_scenery(self, w, h):
        """通常の保存と別に、現在のアニメーションと同じ瞬間を高解像度で撮影する。"""
        view = self.view
        view.makeCurrent()
        try:
            destination = view.ctx.detect_framebuffer(view.defaultFramebufferObject())
            destination.use()
            try:
                tick = view.r.tick if view.still is None else view.still
                duration = self.sky.shutter.checkedAction().data()
                with photograph.Capture(view.r,(w,h)) as camera:
                    data = camera.expose(tick,duration,fine=self.sky.fine_still.isChecked())
                return QImage(data,w,h,3*w,QImage.Format_RGB888).copy()
            finally:
                destination.use()
        finally:
            view.doneCurrent()
            view.update()

    def save_scenery(self, w, h):
        if not self.current or not self.sky_mode or not self.view.r or self.view.r.map is None:
            return
        # ダイアログの操作中に流星や水の形が変わらないよう、先に撮影しておく。
        stamp = f"{self.sky.day:%Y%m%d}-{self.sky.minute//60:02d}{self.sky.minute%60:02d}"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            image = self.capture_scenery(w,h)
        except Exception as exc:  # noqa: BLE001
            self.toast(f"撮影できませんでした　{exc}",6500)
            return
        finally:
            QApplication.restoreOverrideCursor()
        place = "札幌" if self.current and self.current.sapporo else os.path.splitext(self.current.name if self.current else "景色")[0]
        name = os.path.expanduser(f"~/Pictures/{place}-{stamp}-{w}x{h}.png")
        path, _ = QFileDialog.getSaveFileName(self,"景色を保存",name,"PNG 画像 (*.png)")
        if not path:
            return
        output = QSaveFile(path)
        if (not output.open(QIODevice.WriteOnly) or not image.save(output,"PNG") or not output.commit()):
            QMessageBox.critical(self,APP,f"撮影した画像を保存できませんでした。\n{output.errorString()}")
            return
        self.toast(f"景色を保存しました　{os.path.basename(path)}",4000)

    def save_image(self):
        if not self.current:
            return
        p, _ = QFileDialog.getSaveFileName(self, "画面を画像で保存", os.path.expanduser("~/Pictures/tm3d.png"), "PNG 画像 (*.png);;JPEG 画像 (*.jpg)")
        if p:
            img = self.view.grabFramebuffer()
            ov = self.view.overlay.grab().toImage()
            qp = QPainter(img)
            qp.drawImage(img.rect(), ov)
            qp.end()
            if img.save(p):
                self.toast(f"保存しました: {os.path.basename(p)}", 4000)

    # ---------------------------------------------------------------- ドラッグ＆ドロップ
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            if u.isLocalFile():
                self.open_file(u.toLocalFile())
                break


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    # 動作確認用: --shot=出力.png [--night] [--orbit=x,y,z,yaw,pitch,dist] [--walk=x,z,yaw,pitch]
    #             [--theme=light] [--page=layers|pins|sky|display|about|none] [--info] [--helpcard] [--tutorial=1〜] [--bench]
    # 札幌:       [--scene=sunset] [--date=2026-09-24] [--hour=17:05] [--night-hour=22] [--clouds=38]
    #             [--stars=100] [--waves=100] [--guide=on|off] [--lens=1|2|5|12] [--trails=0|15|60|120]
    #             [--effect=none|rainbow|halo|perseid|geminid]
    #             [--track=sun|moon|jupiter|s0|g3] [--disks=natural|large] [--flare=on|off]
    #             [--menu]（歩行中のメニュー） [--mini=on|off|north|head]（ミニマップ） [--quality=0〜4]
    #             [--draw=メートル]（描画距離。0 = 無制限） [--weather=clear|rain|snow]（天気） [--snow=on|off]（積雪）
    #             [--shader=1〜5]（シェーダー: 簡易・基本・標準・リアル・写実）
    #             [--snowopt=amount:0〜2,road:0〜2,banks:on|off,walk:…,roof:…,trees:…,ice:…]（雪景色の設定）
    opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
    ui.init(app)
    ui.apply(app, opts.get("theme") or str(QSettings("TM3D", APP).value("theme", "dark")))
    w = MainWindow()
    w.start_options = opts
    w.quiet = "shot" in opts
    if w.quiet:
        w.setAttribute(Qt.WA_DontShowOnScreen,True)
        w.view.no_grab = True                # 画面の撮影中は、実際のカーソルには触らない
        w.set_quality(R.QUALITY_DEFAULT, False)          # 保存してある設定に左右されないように
        w.set_draw(R.DRAW_DEFAULT, False)
        w.set_weather("clear", False, False)
        w.chk_snow.setChecked(False)
        w.view.weather_snap = True               # 撮影のときは、天気の移り変わりを待たない
        w.set_shader(R.SHADER_DEFAULT, False)
        for key, val in R.SNOW_DEFAULT.items():
            w.set_snow_opt(key, val, False)
    if "quality" in opts:                    # --quality=0〜4（低・中・高・超高・最高）
        keys = [x["key"] for x in R.QUALITY]
        w.set_quality(keys.index(opts["quality"]) if opts["quality"] in keys else int(opts["quality"]), False)
    if "weather" in opts:                    # --weather=clear|rain|snow（雪は積雪つき）
        w.set_weather(opts["weather"], False)
    if "snow" in opts:                       # --snow=on|off（積雪）
        w.chk_snow.setChecked(opts["snow"] != "off")
    if "shader" in opts:                     # --shader=1〜5（または simple・basic・standard・real・photo）
        keys = [x["key"] for x in R.SHADERS]
        w.set_shader(keys.index(opts["shader"]) if opts["shader"] in keys else int(opts["shader"]) - 1, False)
    if "snowopt" in opts:                    # --snowopt=amount:2,road:0,banks:off …
        for item in opts["snowopt"].split(","):
            key, _, val = item.partition(":")
            w.set_snow_opt(key, int(val) if key in ("amount", "road") else val != "off", False)
    if "collide" in opts:                    # --collide=on|off（歩行モードの当たり判定）
        w.chk_collide.setChecked(opts["collide"] != "off")
    if "sway" in opts:                       # --sway=on|off（木の揺れ）
        w.chk_sway.setChecked(opts["sway"] != "off")
    if "draw" in opts:                       # --draw=メートル（0 = 無制限）
        w.set_draw(opts["draw"], False)
    if "mini" in opts:
        w.chk_mini.setChecked(opts["mini"] != "off")
        if opts["mini"] in ("north", "head"):
            w.seg_mini.select(opts["mini"], True)
    w.show()
    ui.titlebar(w, ui.T["name"] == "dark")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args and os.path.isfile(args[0]) else None
    if path:
        QTimer.singleShot(100, lambda: w.open_file(path))
    # 初めて起動したとき・新しい版に更新したあとの最初の起動で、使い方のチュートリアルを出す
    # 初めて入れたとき: いまの版の新しいこと＋基本の使い方。更新したあと: 更新の内容だけ
    if not w.quiet:
        pages = w.startup_tutorial_pages()
        w.settings.setValue("tutorialShown", VERSION)
        if pages:
            QTimer.singleShot(250, lambda: w.show_tutorial(pages))
    if "shot" in opts:
        def grab():
            w.grab().toImage().save(opts["shot"])
            app.quit()

        def shot():
            if path is None:                 # はじめの画面
                if "helpcard" in opts:
                    w.toggle_help()
                if "tutorial" in opts:       # --tutorial=1〜（初めて入れたときの並びのページ）
                    w.show_tutorial(whats_new_pages() + basic_pages(), int(opts["tutorial"]) - 1)
                QTimer.singleShot(600, grab)
                return
            if w.current is None or w.view.pending is not None:
                QTimer.singleShot(300, shot)
                return
            r = w.view.r
            if "orbit" in opts:
                x, y, z, yaw, pitch, dist = map(float, opts["orbit"].split(","))
                r.orbit = {"target": [x, y, z], "yaw": yaw, "pitch": pitch, "dist": dist}
            if "walk" in opts:
                x, z, yaw, pitch = map(float, opts["walk"].split(","))
                r.mode = "walk"
                r.walk = {"pos": [x, 1.6, z], "yaw": yaw, "pitch": pitch}
                w.sync_mode()
                w.view.capture(True)
                if "menu" in opts:
                    w.show_pause(True)
            if "page" in opts:
                w.show_page(None if opts["page"] == "none" else opts["page"], save=False)
            if "scroll" in opts and isinstance(w.stack.currentWidget(), QScrollArea):     # --scroll=0〜1（開いたページをスクロールする）
                bar = w.stack.currentWidget().verticalScrollBar()
                QTimer.singleShot(150, lambda: bar.setValue(int(bar.maximum() * float(opts["scroll"]))))
            if "helpcard" in opts:
                w.toggle_help()
            r.shadow_dirty = True

            def save():
                if "info" in opts:            # 画面の中央にある建物の情報を出す
                    hit = r.raycast(r.size[0] / 2, r.size[1] / 2)
                    if hit and hit.get("fid"):
                        w.show_info(hit["fid"])
                if "bench" in opts:      # 1 コマの描画時間を測る
                    w.view.makeCurrent()
                    ctx = w.view.ctx
                    fbo = ctx.detect_framebuffer(w.view.defaultFramebufferObject())
                    ctx.finish()
                    t0 = time.perf_counter()
                    for _ in range(20):
                        r.frame(fbo, r.size[0], r.size[1], 0.016)
                    ctx.finish()
                    ms = (time.perf_counter() - t0) / 20 * 1000
                    print(f"bench: {ms:.1f} ms/frame  compress={r.compress_ok}  tex={r.tex_bytes / 1e6:.0f} MB  "
                          f"load={w.current.load_ms / 1000:.1f} s  upload={getattr(r, 'upload_ms', 0) / 1000:.1f} s", flush=True)
                    w.view.doneCurrent()
                QTimer.singleShot(400, grab)
            QTimer.singleShot(2500, save)
        QTimer.singleShot(500, shot)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
