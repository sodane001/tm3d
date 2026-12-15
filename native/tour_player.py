"""「空と光」の風景ツアー。映像ファイルがなくても地図をその場で描画して再生する。"""
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QLinearGradient, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

import ui
from sapporo_tour import CUTS, DURATION, STARTS


def clock(seconds):
    value = int(seconds)
    return f"{value//60}:{value%60:02d}"


class Timeline(QSlider):
    """つまみの外も押した時点でその位置へ移動。"""
    def mousePressEvent(self, event):
        if event.button()==Qt.LeftButton:
            self.setSliderDown(True)
            self.mouseMoveEvent(event)
        else:
            event.ignore()

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self.setValue(round(self.maximum()*(event.position().x()-6.)/max(1.,self.width()-12.)))

    def mouseReleaseEvent(self, event):
        self.setSliderDown(False)


class Controls(QWidget):
    stop = Signal(bool)
    full = Signal()

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAttribute(Qt.WA_NoMousePropagation)
        self.hide()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(2950)
        self.timer.timeout.connect(self.conceal)
        self.ending = False
        self.hud = QWidget(self)
        self.hud.setObjectName("tourHud")
        self.hud.setMouseTracking(True)
        self.hud.setStyleSheet("""
            QWidget#tourHud { background: transparent; }
            QWidget#tourHud QLabel { color: #f7f8ff; background: transparent; }
            QWidget#tourHud QLabel#heading { color: white; font-size: 20px; font-weight: 700; }
            QWidget#tourHud QLabel#number { color: #a6ddff; font-size: 13px; font-weight: 700; }
            QWidget#tourHud QLabel#elapsed { color: #dee7f4; font-family: Consolas, monospace; font-size: 14px; }
            QWidget#tourHud QPushButton {
                border-radius: 7px; padding: 0px 9px; font-size: 12px; font-weight: 500;
                color: white; background: rgba(33,48,71,210); border: 1px solid rgba(177,215,251,65);
            }
            QWidget#tourHud QPushButton:hover { background: rgb(58,83,115); }
            QWidget#tourHud QPushButton:pressed { background: #26538d; }
            QWidget#tourHud QPushButton:disabled { color: #728196; }
            QWidget#tourHud QPushButton#open { color: #0b2238; font-weight: 600; background: #b9e5ff; }
            QWidget#tourHud QPushButton#open:hover { background: #f6fbff; }
            QWidget#tourHud QSlider::groove:horizontal { height: 4px; border: none; background: rgba(189,217,250,78); }
            QWidget#tourHud QSlider::sub-page:horizontal { background: #abe3ff; }
            QWidget#tourHud QSlider::handle:horizontal {
                width: 12px; border-radius: 6px; background: white; border: none; margin: -4px 0px;
            }
        """)
        box = QVBoxLayout(self.hud)
        box.setContentsMargins(0,0,0,0)
        box.setSpacing(4)
        title = QHBoxLayout()
        self.count = QLabel()
        self.count.setObjectName("number")
        self.title = QLabel()
        self.title.setObjectName("heading")
        self.elapsed = QLabel()
        self.elapsed.setObjectName("elapsed")
        title.addWidget(self.count)
        title.addSpacing(5)
        title.addWidget(self.title)
        title.addStretch(1)
        title.addWidget(self.elapsed)
        box.addLayout(title)
        self.seek = Timeline(Qt.Horizontal)
        self.seek.setFocusPolicy(Qt.NoFocus)
        self.seek.setAccessibleName("ツアーの再生位置")
        self.seek.setRange(0,round(DURATION*100))
        self.seek.setFixedHeight(22)
        self.seek.valueChanged.connect(self.jump)
        self.seek.sliderPressed.connect(self.begin_seek)
        self.seek.sliderReleased.connect(self.end_seek)
        box.addWidget(self.seek)
        row = QHBoxLayout()
        row.setSpacing(6)

        def button(name,tip,handler,glyph=None):
            b = QPushButton(name)
            b.setFixedHeight(34)
            b.setAccessibleName(tip)
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.setFocusPolicy(Qt.NoFocus)
            if glyph:
                b.setIcon(ui.make_icon(glyph,"#eef6ff",14))
                b.setFixedWidth(38)
            b.clicked.connect(lambda _:handler())
            row.addWidget(b)
            return b
        self.prev = button("","前の景色（←）",lambda:self.step(-1),"left")
        self.play = button("一時停止","再生・一時停止（スペース）",self.toggle)
        self.play.setFixedWidth(83)
        self.next = button("","次の景色（→）",lambda:self.step(1),"right")
        row.addStretch()
        self.here = button("この景色を開く","表示中の景色に移動する（Enter）",lambda:self.stop.emit(True))
        self.here.setObjectName("open")
        self.expand = button("","全画面表示（F11）",self.full.emit,"full")
        self.exit = button("終了  Esc","ツアーを終了して元の視点に戻る（Esc）",lambda:self.stop.emit(False))
        box.addLayout(row)
        self.was_paused = False

    def begin(self):
        self.ending = False
        self.resize(self.view.size())
        self.raise_()
        self.show()
        self.reveal()
        self.setFocus()
        self.sync()

    def end(self):
        self.timer.stop()
        self.unsetCursor()
        self.hide()
        self.ending = False

    def step(self, delta):
        tour = self.view.tour
        if tour is not None:
            tour.advance(delta)
            self.sync()
            self.reveal()

    def toggle(self):
        tour = self.view.tour
        if tour is not None:
            if tour.finished:
                tour.seek(0.)
            tour.pause(not tour.paused)
            self.sync()
            self.reveal()

    def begin_seek(self):
        tour = self.view.tour
        if tour is not None:
            self.was_paused = tour.paused
            tour.pause(True)

    def jump(self, pos):
        if self.view.tour is not None:
            self.view.tour.seek(pos/100.)
            self.sync()
            self.reveal()

    def end_seek(self):
        if self.view.tour is not None:
            self.view.tour.pause(self.was_paused)
            self.reveal()

    def sync(self):
        tour = self.view.tour
        if tour is None:
            return
        if tour.finished and not tour.paused and not self.ending:
            self.ending = True
            QTimer.singleShot(0,self.finish)
        if self.hud.isHidden():
            return
        c = tour.index
        self.count.setText(f"{c+1:02d}  /  {len(CUTS):02d}")
        self.title.setText(CUTS[c].title)
        self.elapsed.setText(f"{clock(tour.elapsed)}  /  {clock(DURATION)}")
        self.prev.setEnabled(c>0)
        self.next.setEnabled(c+1<len(CUTS))
        self.play.setText("再生" if tour.paused else "一時停止")
        with QSignalBlocker(self.seek):
            self.seek.setValue(round(tour.elapsed*100.))

    def finish(self):
        self.ending = False
        if self.view.tour and self.view.tour.finished and not self.view.tour.paused:
            self.stop.emit(False)

    def reveal(self):
        if self.hud.isHidden():
            self.hud.show()
            self.sync()
            self.update()
        self.unsetCursor()
        self.timer.start()

    def conceal(self):
        if self.view.tour and not self.view.tour.paused:
            if self.hud.underMouse() or self.seek.isSliderDown():
                self.timer.start()
                return
            self.hud.hide()
            self.setCursor(Qt.BlankCursor)
            self.update()

    def paintEvent(self, event):
        if self.hud.isHidden():
            return
        p = QPainter(self)
        grad = QLinearGradient(0.,self.height()-232.,0.,self.height())
        grad.setColorAt(0.,QColor(1,7,18,0))
        grad.setColorAt(.60,QColor(5,14,26,204))
        grad.setColorAt(1.,QColor(3,9,18,236))
        p.fillRect(self.rect(),grad)
        p.end()

    def resizeEvent(self, event):
        width = min(self.width()-36,812)
        self.hud.setGeometry((self.width()-width)//2,self.height()-131,width,103)
        self.expand.setVisible(width>440)
        self.elapsed.setVisible(width>409)

    def keyPressEvent(self, e):
        key = e.key()
        if key==Qt.Key_Escape:
            self.stop.emit(False)
        elif key in (Qt.Key_Left, Qt.Key_Right):
            self.step(-1 if key==Qt.Key_Left else 1)
        elif key==Qt.Key_Space:
            self.toggle()
        elif key in (Qt.Key_Enter, Qt.Key_Return):
            self.stop.emit(True)
        elif key==Qt.Key_Home:
            self.jump(0)
        elif key==Qt.Key_End:
            self.jump(round(STARTS[-2]*100))
        else:
            self.reveal()
        e.accept()

    def mouseMoveEvent(self, event):
        self.reveal()

    def mousePressEvent(self, event):
        if event.button()==Qt.LeftButton:
            self.toggle()
        else:
            self.reveal()
        event.accept()
