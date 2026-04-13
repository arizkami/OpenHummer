import math
import sys
from typing import Optional, Tuple

import mido
import sounddevice as sd

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import QColor, QCloseEvent, QFont, QKeyEvent, QPainter, QPalette, QPen, QRadialGradient
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core import (
    KEY_NAMES,
    SCALES,
    VoiceToMidi,
    VoiceToMidiConfig,
    cents_deviation,
    midi_note_to_name,
    open_midi_output,
)


class PitchMeterWidget(QWidget):
    """Centre-zero tuner bar showing cents deviation from the nearest semitone."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._cents = 0.0
        self._active = False
        self.setFixedHeight(28)
        self.setMinimumWidth(200)

    def set_value(self, cents: float, active: bool) -> None:
        self._cents = max(-50.0, min(50.0, cents))
        self._active = active
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        pad = 3

        p.fillRect(0, 0, w, h, QColor(0x28, 0x28, 0x2e))

        cx = w // 2
        half = cx - pad
        bar_h = h - pad * 2

        if self._active:
            fill = int(self._cents / 50.0 * half)
            if abs(self._cents) < 10:
                color = QColor(0x50, 0xb4, 0x78)
            elif abs(self._cents) < 25:
                color = QColor(0xe0, 0xb0, 0x30)
            else:
                color = QColor(0xe0, 0x50, 0x40)
            if fill >= 0:
                p.fillRect(cx, pad, fill, bar_h, color)
            else:
                p.fillRect(cx + fill, pad, -fill, bar_h, color)

        for frac in (-1.0, -0.5, 0.5, 1.0):
            tx = int(cx + frac * half)
            p.setPen(QColor(0x50, 0x50, 0x58))
            p.drawLine(tx, pad + 2, tx, h - pad - 2)

        p.setPen(QColor(0xc0, 0xc0, 0xc8))
        p.drawLine(cx, 0, cx, h)
        p.end()


class ScaleWheelWidget(QWidget):
    """Circular note wheel: shows which notes are in the current scale/key
    and highlights the active MIDI note in real time."""

    _NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 240)
        self._active_chroma: Optional[int] = None
        self._scale_set: frozenset = frozenset(range(12))
        self._key: int = 0
        self._octave: Optional[int] = None

    def update_state(
        self,
        active_note: Optional[int],
        scale_name: str,
        key: int,
        scales: dict,
    ) -> None:
        self._active_chroma = active_note % 12 if active_note is not None else None
        self._octave = (active_note // 12) - 1 if active_note is not None else None
        scale = scales.get(scale_name, list(range(12)))
        self._scale_set = frozenset((s + key) % 12 for s in scale)
        self._key = key
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        size = min(w, h)
        cx, cy = w / 2.0, h / 2.0
        r_out = size * 0.455
        r_in  = size * 0.255
        r_txt = (r_out + r_in) * 0.515

        # Outer ring shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(10, 10, 14))
        painter.drawEllipse(QPointF(cx, cy), r_out + 4, r_out + 4)

        outer_rect = QRectF(cx - r_out, cy - r_out, r_out * 2, r_out * 2)

        for i in range(12):
            chroma = i
            # Qt angles: 0=3 o'clock, positive=counterclockwise
            # C at 12 o'clock (90°), clockwise (negative span)
            center_deg = 90 - i * 30
            start_qt   = int((center_deg + 13) * 16)   # 26° span + 4° gap
            span_qt    = int(-26 * 16)

            active = chroma == self._active_chroma
            is_key = chroma == self._key
            in_scale = chroma in self._scale_set

            if active:
                fill   = QColor(255, 215, 50)
                border = QColor(255, 255, 140, 200)
                bw     = 2.0
            elif is_key:
                fill   = QColor(48, 135, 195)
                border = QColor(90, 175, 235)
                bw     = 1.5
            elif in_scale:
                fill   = QColor(55, 165, 85)
                border = QColor(80, 195, 110)
                bw     = 1.0
            else:
                fill   = QColor(36, 36, 44)
                border = QColor(52, 52, 62)
                bw     = 0.5

            painter.setBrush(fill)
            painter.setPen(QPen(border, bw))
            painter.drawPie(outer_rect, start_qt, span_qt)

            # Note label inside segment
            angle_rad = math.radians(center_deg)
            tx = cx + r_txt * math.cos(angle_rad)
            ty = cy - r_txt * math.sin(angle_rad)

            name = self._NAMES[chroma]
            fsz  = max(8, int(size * 0.073))
            fnt  = QFont()
            fnt.setPixelSize(fsz)
            fnt.setBold(active or is_key)
            painter.setFont(fnt)

            painter.setPen(QColor(18, 18, 18) if active else QColor(225, 225, 235))
            fm = painter.fontMetrics()
            painter.drawText(
                QPointF(tx - fm.horizontalAdvance(name) / 2.0,
                        ty + fm.ascent() / 2.0),
                name,
            )

        # Centre cutout
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(14, 14, 20))
        painter.drawEllipse(QPointF(cx, cy), r_in, r_in)

        # Centre: key name (large) + octave info
        key_str = self._NAMES[self._key]
        fnt = QFont()
        fnt.setPixelSize(max(14, int(size * 0.115)))
        fnt.setBold(True)
        painter.setFont(fnt)
        painter.setPen(QColor(200, 200, 220))
        fm = painter.fontMetrics()
        painter.drawText(
            QPointF(cx - fm.horizontalAdvance(key_str) / 2.0,
                    cy + fm.ascent() / 2.0 - (fm.height() * 0.15 if self._octave is not None else 0)),
            key_str,
        )
        if self._octave is not None:
            oct_str = f"oct {self._octave}"
            fnt2 = QFont()
            fnt2.setPixelSize(max(7, int(size * 0.065)))
            painter.setFont(fnt2)
            fm2 = painter.fontMetrics()
            painter.setPen(QColor(140, 140, 160))
            painter.drawText(
                QPointF(cx - fm2.horizontalAdvance(oct_str) / 2.0,
                        cy + fm.ascent() * 0.9),
                oct_str,
            )

        painter.end()


class VowelDisplayWidget(QWidget):
    """Animated confidence bars for AAA / EEE / OOO vowel detection."""

    _VOWELS = ["AAA", "EEE", "OOO"]
    _COLORS = {
        "AAA": QColor(220,  85,  60),
        "EEE": QColor( 55, 160, 220),
        "OOO": QColor(155,  80, 210),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(80)
        self._scores: dict = {"AAA": 0.0, "EEE": 0.0, "OOO": 0.0}

    def update_scores(self, scores: dict) -> None:
        self._scores = scores
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        n = len(self._VOWELS)
        label_w = 38
        gap = 5
        bar_h = max(10, (h - gap * (n + 1)) // n)
        bar_max_w = w - label_w - gap * 2

        for i, v in enumerate(self._VOWELS):
            score = self._scores.get(v, 0.0)
            y = gap + i * (bar_h + gap)

            # Track background
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(28, 28, 34))
            p.drawRoundedRect(label_w, y, bar_max_w, bar_h, 4, 4)

            # Filled portion
            fill = int(bar_max_w * score)
            if fill > 2:
                c = QColor(self._COLORS[v])
                c.setAlpha(max(60, int(255 * score)))
                p.setBrush(c)
                p.drawRoundedRect(label_w, y, fill, bar_h, 4, 4)

            # Dominant vowel highlight ring
            if score > 0.45:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(self._COLORS[v], 1.5))
                p.drawRoundedRect(label_w, y, bar_max_w, bar_h, 4, 4)

            # Label
            fnt = QFont()
            fnt.setPixelSize(max(9, bar_h - 4))
            fnt.setBold(score > 0.45)
            p.setFont(fnt)
            fm = p.fontMetrics()
            p.setPen(QColor(210, 210, 220) if score > 0.3 else QColor(110, 110, 125))
            p.drawText(
                QPointF(label_w - fm.horizontalAdvance(v) - gap,
                        y + (bar_h + fm.ascent()) / 2.0 - 1),
                v,
            )

            # Percentage text inside bar
            if fill > 28:
                pct = f"{int(score * 100)}%"
                fnt2 = QFont()
                fnt2.setPixelSize(max(7, bar_h - 6))
                p.setFont(fnt2)
                fm2 = p.fontMetrics()
                p.setPen(QColor(240, 240, 250, 200))
                p.drawText(
                    QPointF(label_w + 4,
                            y + (bar_h + fm2.ascent()) / 2.0 - 1),
                    pct,
                )

        p.end()


class KnobWidget(QWidget):
    """VST-style rotary knob. Drop-in replacement for QSlider (integer values).

    Drag upward to increase, downward to decrease. Mouse wheel also works.
    """

    valueChanged = Signal(int)

    _ARC_START = 225   # degrees CCW from east — lower-left = minimum
    _ARC_SPAN  = 270   # clockwise sweep in degrees

    def __init__(
        self,
        minimum: int = 0,
        maximum: int = 100,
        value: int = 50,
        label: str = "",
        fmt_fn=None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._min = minimum
        self._max = maximum
        self._val = max(minimum, min(maximum, value))
        self._label = label
        self._fmt = fmt_fn if fmt_fn is not None else str
        self._drag_y: Optional[float] = None
        self._drag_val: int = self._val
        self.setFixedSize(78, 86)
        self.setCursor(Qt.CursorShape.SizeVerCursor)

    # ── QSlider-compatible interface ──────────────────────────────────────────
    def minimum(self) -> int: return self._min
    def maximum(self) -> int: return self._max
    def value(self) -> int: return self._val

    def setValue(self, v: int) -> None:
        v = int(max(self._min, min(self._max, v)))
        if v != self._val:
            self._val = v
            self.update()
            self.valueChanged.emit(v)

    # ── Painting ──────────────────────────────────────────────────────────────
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = float(self.width()), float(self.height())
        lh = 22.0                                       # label + value area
        cx, cy = w / 2.0, (h - lh) / 2.0
        r = min(cx, cy) - 2.0
        frac = (self._val - self._min) / max(1, self._max - self._min)

        # Shadow
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 90))
        p.drawEllipse(QPointF(cx + 1.0, cy + 2.5), r + 3.5, r + 3.5)

        arc_r = r - 4.0
        arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2, arc_r * 2)

        # Track arc (full range, dark)
        tk = QPen(QColor(0x14, 0x14, 0x22), 4.5)
        tk.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(tk)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawArc(arc_rect, int(self._ARC_START * 16), int(-self._ARC_SPAN * 16))

        # Value arc (teal fill)
        if frac > 0.004:
            vp = QPen(QColor(0x3d, 0xd8, 0xc8), 4.5)
            vp.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(vp)
            p.drawArc(arc_rect,
                      int(self._ARC_START * 16),
                      int(-frac * self._ARC_SPAN * 16))

        # Knob body — metallic radial gradient
        br = r - 6.0
        grad = QRadialGradient(cx - br * 0.3, cy - br * 0.35, br * 1.4)
        grad.setColorAt(0.00, QColor(0x62, 0x62, 0x78))
        grad.setColorAt(0.45, QColor(0x2a, 0x2a, 0x3e))
        grad.setColorAt(1.00, QColor(0x0e, 0x0e, 0x1a))
        p.setPen(QPen(QColor(0x3c, 0x3c, 0x54), 1.0))
        p.setBrush(grad)
        p.drawEllipse(QPointF(cx, cy), br, br)

        # Specular highlight
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 18))
        p.drawEllipse(QPointF(cx - br * 0.22, cy - br * 0.25), br * 0.55, br * 0.44)

        # Indicator dot
        ind = br - 5.5
        ang = math.radians(self._ARC_START - frac * self._ARC_SPAN)
        ix = cx + ind * math.cos(ang)
        iy = cy - ind * math.sin(ang)
        p.setBrush(QColor(255, 255, 255, 230))
        p.drawEllipse(QPointF(ix, iy), 2.9, 2.9)

        # Parameter label
        fnt = QFont()
        fnt.setPixelSize(9)
        fnt.setBold(True)
        p.setFont(fnt)
        fm = p.fontMetrics()
        lbl = self._label.upper()
        p.setPen(QColor(0x66, 0x66, 0x80))
        p.drawText(QPointF((w - fm.horizontalAdvance(lbl)) / 2.0, h - 11.0), lbl)

        # Value text
        fnt2 = QFont()
        fnt2.setPixelSize(10)
        p.setFont(fnt2)
        fm2 = p.fontMetrics()
        val_s = self._fmt(self._val)
        p.setPen(QColor(0xcc, 0xd8, 0xf4))
        p.drawText(QPointF((w - fm2.horizontalAdvance(val_s)) / 2.0, h - 1.0), val_s)

        p.end()

    # ── Interaction ───────────────────────────────────────────────────────────
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_y = float(event.position().y())
            self._drag_val = self._val

    def mouseMoveEvent(self, event) -> None:
        if self._drag_y is not None:
            dy = self._drag_y - float(event.position().y())
            step = (self._max - self._min) / 120.0
            self.setValue(int(round(self._drag_val + dy * step)))

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_y = None

    def wheelEvent(self, event) -> None:
        self.setValue(self._val + (1 if event.angleDelta().y() > 0 else -1))


class PianoKeyboardWidget(QWidget):
    """Full-width piano keyboard (C2–C7) showing active note and scale coloring."""

    _WHITE = {0, 2, 4, 5, 7, 9, 11}
    _BLACK = {1, 3, 6, 8, 10}
    _WHITE_IDX = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4, 9: 5, 11: 6}
    MIDI_LO = 36   # C2
    MIDI_HI = 96   # C7

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(72)
        self._active_note: Optional[int] = None
        self._scale_set: frozenset = frozenset(range(12))
        self._key: int = 0

    def update_state(
        self, active_note: Optional[int], scale_name: str, key: int, scales: dict
    ) -> None:
        self._active_note = active_note
        scale = scales.get(scale_name, list(range(12)))
        self._scale_set = frozenset((s + key) % 12 for s in scale)
        self._key = key
        self.update()

    def _wx(self, note: int, wk_w: float) -> float:
        """Left-edge x of a white key."""
        ofs = (note - self.MIDI_LO) // 12
        return (ofs * 7 + self._WHITE_IDX[note % 12]) * wk_w

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = float(self.width()), float(self.height())
        n_white = sum(1 for n in range(self.MIDI_LO, self.MIDI_HI + 1)
                      if n % 12 in self._WHITE)
        if n_white == 0:
            painter.end()
            return

        wk_w = w / n_white
        bk_w = wk_w * 0.58
        bk_h = h * 0.60

        # ── white keys ────────────────────────────────────────────────────────
        for note in range(self.MIDI_LO, self.MIDI_HI + 1):
            ch = note % 12
            if ch not in self._WHITE:
                continue
            x = self._wx(note, wk_w)
            active   = note == self._active_note
            is_key   = ch   == self._key
            in_scale = ch   in self._scale_set

            if active:
                fill = QColor(255, 210, 50)
            elif is_key:
                fill = QColor(170, 215, 245)
            elif in_scale:
                fill = QColor(195, 235, 205)
            else:
                fill = QColor(238, 238, 243)

            painter.setBrush(fill)
            painter.setPen(QPen(QColor(120, 120, 138), 0.6))
            painter.drawRect(QRectF(x + 0.6, 0.5, wk_w - 1.2, h - 1.0))

            if ch == 0:
                lbl = f"C{note // 12 - 1}"
                fnt = QFont()
                fnt.setPixelSize(max(6, int(wk_w * 0.42)))
                painter.setFont(fnt)
                fm = painter.fontMetrics()
                painter.setPen(QColor(90, 90, 115))
                painter.drawText(
                    QPointF(x + (wk_w - fm.horizontalAdvance(lbl)) / 2.0, h - 3.0),
                    lbl,
                )

        # ── black keys (drawn on top) ─────────────────────────────────────────
        for note in range(self.MIDI_LO, self.MIDI_HI + 1):
            ch = note % 12
            if ch not in self._BLACK:
                continue
            left = note - 1
            if left < self.MIDI_LO:
                continue
            lx = self._wx(left, wk_w)
            bx = lx + wk_w - bk_w / 2.0

            active   = note == self._active_note
            is_key   = ch   == self._key
            in_scale = ch   in self._scale_set

            if active:
                fill = QColor(255, 195, 30)
            elif is_key:
                fill = QColor(30, 95, 180)
            elif in_scale:
                fill = QColor(30, 115, 65)
            else:
                fill = QColor(24, 24, 30)

            painter.setBrush(fill)
            painter.setPen(QPen(QColor(12, 12, 18), 0.5))
            painter.drawRoundedRect(QRectF(bx, 0.5, bk_w, bk_h), 2.0, 2.0)

        painter.end()


class SettingsDialog(QDialog):
    """Non-modal settings dialog holding MIDI and Audio I/O controls."""

    def __init__(self, mw: "MainWindow") -> None:
        super().__init__(mw)
        self.setWindowTitle("Settings")
        self.setWindowFlags(
            Qt.WindowType.Window | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumWidth(500)
        self._build(mw)

    def _build(self, mw: "MainWindow") -> None:
        root = QVBoxLayout(self)
        root.setSpacing(14)
        root.setContentsMargins(20, 18, 20, 18)

        def _sep() -> QFrame:
            f = QFrame()
            f.setFrameShape(QFrame.Shape.HLine)
            return f

        def _hdr(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #c0c0d8; font-weight: bold; font-size: 12px;")
            return lbl

        # ── MIDI ──────────────────────────────────────────────────────────────
        root.addWidget(_hdr("MIDI Output"))
        midi_row = QHBoxLayout()
        self._combo_midi = QComboBox()
        self._combo_midi.setMinimumWidth(280)
        midi_row.addWidget(self._combo_midi, 1)
        ref_midi = QPushButton("⟳")
        ref_midi.setFixedWidth(34)
        ref_midi.setToolTip("Refresh MIDI ports")
        ref_midi.clicked.connect(mw._refresh_midi_ports)
        midi_row.addWidget(ref_midi)
        midi_row.addSpacing(12)
        self._lbl_midi_ch = QLabel()
        midi_row.addWidget(self._lbl_midi_ch)
        root.addLayout(midi_row)
        self._combo_midi.currentIndexChanged.connect(mw._on_midi_port_changed)

        root.addWidget(_sep())

        # ── Audio ─────────────────────────────────────────────────────────────
        root.addWidget(_hdr("Audio Input"))
        audio_row = QHBoxLayout()
        self._combo_device = QComboBox()
        self._combo_device.setMinimumWidth(280)
        audio_row.addWidget(self._combo_device, 1)
        ref_dev = QPushButton("⟳")
        ref_dev.setFixedWidth(34)
        ref_dev.setToolTip("Refresh audio devices")
        ref_dev.clicked.connect(mw._refresh_audio_devices)
        audio_row.addWidget(ref_dev)
        audio_row.addSpacing(8)
        self._btn_listen = QPushButton("▶  Listen")
        self._btn_listen.setMinimumWidth(100)
        self._btn_listen.setToolTip("Monitor mic through speakers")
        self._btn_listen.clicked.connect(mw._toggle_listen)
        audio_row.addWidget(self._btn_listen)
        root.addLayout(audio_row)
        self._combo_device.currentIndexChanged.connect(mw._on_device_changed)

        root.addStretch()
        root.addWidget(_sep())

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Close")
        close_btn.setMinimumWidth(84)
        close_btn.clicked.connect(self.hide)
        btn_row.addWidget(close_btn)
        root.addLayout(btn_row)


class MainWindow(QMainWindow):
    def __init__(
        self,
        cfg: VoiceToMidiConfig,
        defaults: VoiceToMidiConfig,
        engine: VoiceToMidi,
        midi_out: mido.ports.BaseOutput,
        stream: sd.Stream,
    ) -> None:
        super().__init__()
        self._cfg = cfg
        self._defaults = defaults
        self._engine = engine
        self._midi_out = midi_out
        self._stream = stream
        self._listening = False
        self._pitch_shift = 0
        self._onset_flash: int = 0

        # Create settings dialog first so we can alias its I/O widgets
        self._settings_dlg = SettingsDialog(self)
        self._combo_midi   = self._settings_dlg._combo_midi
        self._lbl_midi_ch  = self._settings_dlg._lbl_midi_ch
        self._combo_device = self._settings_dlg._combo_device
        self._btn_listen   = self._settings_dlg._btn_listen
        self._populate_midi_ports()
        self._populate_audio_devices()

        self.setWindowTitle("Voice → MIDI")
        self.setMinimumWidth(820)
        self.resize(1200, 800)

        self._build_ui()

        self._stream.start()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(10)

    def _build_ui(self) -> None:
        # ── Menu bar ──────────────────────────────────────────────────────────
        menubar = self.menuBar()
        menubar.setNativeMenuBar(False)
        file_menu = menubar.addMenu("&File")
        act_settings = file_menu.addAction("⚙  Settings...")
        act_settings.setShortcut("Ctrl+,")
        act_settings.triggered.connect(self._open_settings)
        file_menu.addSeparator()
        act_reset = file_menu.addAction("↺  Reset All")
        act_reset.triggered.connect(
            lambda: self.keyPressEvent(
                QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_R,
                          Qt.KeyboardModifier.NoModifier)
            )
        )
        file_menu.addSeparator()
        act_quit = file_menu.addAction("Quit")
        act_quit.setShortcut("Ctrl+Q")
        act_quit.triggered.connect(self.close)

        central = QWidget()
        self.setCentralWidget(central)
        outer_v = QVBoxLayout(central)
        outer_v.setSpacing(6)
        outer_v.setContentsMargins(10, 10, 10, 6)

        # ── Top half: controls (left) + wheel/vowel (right) ──────────────────
        top = QWidget()
        main_h = QHBoxLayout(top)
        main_h.setSpacing(12)
        main_h.setContentsMargins(0, 0, 0, 0)
        outer_v.addWidget(top, 1)

        # ── Bottom: piano keyboard ────────────────────────────────────────────
        self._piano = PianoKeyboardWidget()
        self._piano.setFixedHeight(84)
        outer_v.addWidget(self._piano, 0)

        # ── Right panel: scale wheel ─────────────────────────────────────────
        right_panel = QWidget()
        right_panel.setMinimumWidth(260)
        right_v = QVBoxLayout(right_panel)
        right_v.setContentsMargins(0, 4, 0, 4)
        right_v.setSpacing(8)
        self._scale_wheel = ScaleWheelWidget()
        right_v.addWidget(self._scale_wheel, 1)
        self._vowel_display = VowelDisplayWidget()
        right_v.addWidget(self._vowel_display)
        main_h.addWidget(right_panel, 0)

        # ── Left panel: all controls ─────────────────────────────────────────
        left_panel = QWidget()
        root = QVBoxLayout(left_panel)
        root.setSpacing(6)
        root.setContentsMargins(0, 0, 0, 0)
        main_h.addWidget(left_panel, 1)

        self._lbl_level = QLabel()
        root.addWidget(self._lbl_level)
        self._meter = QProgressBar()
        self._meter.setRange(0, 1000)
        self._meter.setTextVisible(False)
        self._meter.setFixedHeight(10)
        root.addWidget(self._meter)
        self._lbl_velocity = QLabel("MIDI velocity: 0")
        root.addWidget(self._lbl_velocity)
        self._vel_meter = QProgressBar()
        self._vel_meter.setRange(0, 127)
        self._vel_meter.setTextVisible(False)
        self._vel_meter.setFixedHeight(10)
        self._vel_meter.setObjectName("velMeter")
        root.addWidget(self._vel_meter)

        root.addWidget(self._make_separator())

        self._lbl_pitch = QLabel()
        root.addWidget(self._lbl_pitch)
        self._pitch_meter = PitchMeterWidget()
        root.addWidget(self._pitch_meter)
        self._lbl_note = QLabel()
        root.addWidget(self._lbl_note)

        key_scale_row = QHBoxLayout()
        key_scale_row.addWidget(QLabel("Key:"))
        self._combo_key = QComboBox()
        for name in KEY_NAMES:
            self._combo_key.addItem(name)
        self._combo_key.setCurrentIndex(self._cfg.scale_key)
        self._combo_key.currentIndexChanged.connect(lambda v: setattr(self._cfg, "scale_key", v))
        key_scale_row.addWidget(self._combo_key)
        key_scale_row.addSpacing(16)
        key_scale_row.addWidget(QLabel("Scale:"))
        self._combo_scale = QComboBox()
        for name in SCALES:
            self._combo_scale.addItem(name)
        self._combo_scale.setCurrentText(self._cfg.scale_name)
        self._combo_scale.currentTextChanged.connect(lambda t: setattr(self._cfg, "scale_name", t))
        key_scale_row.addWidget(self._combo_scale)
        key_scale_row.addStretch()
        root.addLayout(key_scale_row)

        root.addWidget(self._make_separator())

        # ── Knob grid ─────────────────────────────────────────────────────────
        def _mk(mn, mx, val, lbl, fmt_fn, on_ch):
            k = KnobWidget(mn, mx, val, lbl, fmt_fn)
            k.valueChanged.connect(on_ch)
            return k

        kr1 = QHBoxLayout()
        kr1.setSpacing(8)
        self._knob_gate = _mk(-90, -10, int(self._cfg.gate_db), "Gate dB",
            lambda v: f"{v}dB",
            lambda v: setattr(self._cfg, "gate_db", float(v)))
        kr1.addWidget(self._knob_gate)
        self._knob_clarity = _mk(5, 95, int(self._cfg.clarity_threshold * 100), "Clarity",
            lambda v: f"{v / 100:.2f}",
            lambda v: setattr(self._cfg, "clarity_threshold", v / 100.0))
        kr1.addWidget(self._knob_clarity)
        self._knob_stability = _mk(1, 12, self._cfg.note_stability_frames, "Stability",
            str,
            lambda v: setattr(self._cfg, "note_stability_frames", v))
        kr1.addWidget(self._knob_stability)
        kr1.addStretch()
        root.addLayout(kr1)

        kr2 = QHBoxLayout()
        kr2.setSpacing(8)
        self._knob_noteoff = _mk(0, 500, self._cfg.note_off_silence_ms, "Note Off",
            lambda v: f"{v}ms",
            lambda v: setattr(self._cfg, "note_off_silence_ms", v))
        kr2.addWidget(self._knob_noteoff)

        self._knob_attack = _mk(0, 120, int(getattr(self._cfg, "attack_ms", 20)), "Attack",
            lambda v: f"{v}ms",
            lambda v: setattr(self._cfg, "attack_ms", v))
        kr2.addWidget(self._knob_attack)

        self._knob_oct = _mk(-4, 4, int(getattr(self._cfg, "output_octave_shift", 0)), "Octave",
            str,
            lambda v: setattr(self._cfg, "output_octave_shift", v))
        kr2.addWidget(self._knob_oct)
        kr2.addStretch()
        root.addLayout(kr2)

        opts_row = QHBoxLayout()
        self._chk_legato = QCheckBox("Legato")
        self._chk_legato.setChecked(self._cfg.legato)
        self._chk_legato.toggled.connect(lambda v: setattr(self._cfg, "legato", v))
        opts_row.addWidget(self._chk_legato)
        self._chk_pb = QCheckBox("Pitch bend")
        self._chk_pb.setChecked(self._cfg.pitch_bend)
        self._chk_pb.toggled.connect(lambda v: setattr(self._cfg, "pitch_bend", v))
        opts_row.addWidget(self._chk_pb)
        self._chk_onset = QCheckBox("Onset detect")
        self._chk_onset.setChecked(self._cfg.onset_detection)
        self._chk_onset.toggled.connect(lambda v: setattr(self._cfg, "onset_detection", v))
        opts_row.addWidget(self._chk_onset)
        opts_row.addStretch()
        root.addLayout(opts_row)

        root.addWidget(self._make_separator())

        hints = QLabel("[-/+] gate   [[ / ]] clarity   [,/.] stability   [;/'] note-off   [C] channel   [Z/X] pitch ±12st   [R] reset   [Esc] quit")
        hints.setWordWrap(True)
        hints.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hints.setStyleSheet("color: #888;")
        root.addWidget(hints)

        self._refresh_labels()

    def _open_settings(self) -> None:
        self._settings_dlg.show()
        self._settings_dlg.raise_()
        self._settings_dlg.activateWindow()

    @staticmethod
    def _make_separator() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _add_param_row(self, layout: QVBoxLayout, vmin: int, vmax: int, value: int) -> Tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        lbl = QLabel()
        lbl.setFixedWidth(200)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(vmin, vmax)
        slider.setValue(value)
        row.addWidget(lbl)
        row.addWidget(slider)
        layout.addLayout(row)
        return slider, lbl

    def _tick(self) -> None:
        self._engine.pitch_shift_semitones = self._pitch_shift
        self._engine.process_once()
        self._refresh_labels()

    def _refresh_labels(self) -> None:
        cfg = self._cfg
        eng = self._engine

        self._lbl_midi_ch.setText(f"Channel: {cfg.midi_channel + 1}   (C)")

        db = eng.last_db
        meter_val = int((db + 80.0) / 80.0 * 1000)
        self._meter.setValue(max(0, min(1000, meter_val)))
        self._lbl_level.setText(f"Level: {db:6.1f} dBFS   Gate: {cfg.gate_db:.1f} dBFS")

        pitch = eng.last_pitch_hz
        clarity = eng.last_clarity
        if pitch:
            dev = cents_deviation(pitch)
            pitch_str = f"{pitch:8.2f} Hz   {dev:+.1f} ¢"
            self._pitch_meter.set_value(dev, True)
        else:
            pitch_str = "  (none)    "
            self._pitch_meter.set_value(0.0, False)
        self._lbl_pitch.setText(f"Pitch: {pitch_str}   Clarity: {clarity:.2f}")

        vel = eng.last_velocity if eng.active_note is not None else 0
        self._vel_meter.setValue(vel)
        pb_cents = eng.last_pitch_bend / 8191.0 * cfg.pitch_bend_range * 100.0
        self._lbl_velocity.setText(f"MIDI velocity: {vel}   Bend: {pb_cents:+.1f} ¢")

        if eng.last_onset:
            self._onset_flash = 5
        elif self._onset_flash > 0:
            self._onset_flash -= 1
        onset_str = " ⚡" if self._onset_flash > 0 else ""

        note = eng.active_note
        note_str = f"{note} ({midi_note_to_name(note)})" if note is not None else "(none)"
        shift_str = f"{self._pitch_shift:+d}st"
        self._lbl_note.setText(
            f"Note: {note_str}{onset_str}   │   Shift: {shift_str}   Ch: {self._cfg.midi_channel + 1}"
        )

        self._scale_wheel.update_state(
            eng.active_note, cfg.scale_name, cfg.scale_key, SCALES
        )
        self._vowel_display.update_scores(eng.last_vowel)
        self._piano.update_state(
            eng.active_note, cfg.scale_name, cfg.scale_key, SCALES
        )

    def _populate_midi_ports(self) -> None:
        self._combo_midi.blockSignals(True)
        current_name = getattr(self._midi_out, "name", None)
        self._combo_midi.clear()
        self._combo_midi.addItem("Virtual: VoiceToMIDI", "__virtual__")
        for name in mido.get_output_names():
            self._combo_midi.addItem(name, name)
        for i in range(self._combo_midi.count()):
            data = self._combo_midi.itemData(i)
            if (data == "__virtual__" and current_name == "VoiceToMIDI") or data == current_name:
                self._combo_midi.setCurrentIndex(i)
                break
        self._combo_midi.blockSignals(False)

    def _refresh_midi_ports(self) -> None:
        self._populate_midi_ports()

    def _on_midi_port_changed(self, index: int) -> None:
        port_id = self._combo_midi.itemData(index)
        if not port_id:
            return
        self._stop_active_note()
        try:
            self._midi_out.close()
        except Exception:
            pass
        try:
            if port_id == "__virtual__":
                self._midi_out = open_midi_output("VoiceToMIDI", virtual=True)
            else:
                self._midi_out = mido.open_output(port_id)
            self._engine.midi_out = self._midi_out
        except Exception as exc:
            self._combo_midi.blockSignals(True)
            self._combo_midi.setCurrentIndex(0)
            self._combo_midi.blockSignals(False)
            self._midi_out = open_midi_output("VoiceToMIDI", virtual=True)
            self._engine.midi_out = self._midi_out
            print(f"MIDI port switch failed: {exc}")

    def _stop_active_note(self) -> None:
        if self._engine.active_note is not None:
            self._engine._send_note_off(self._engine.active_note)
            self._engine.active_note = None

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        cfg = self._cfg

        if key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_Minus:
            cfg.gate_db = float(max(-90.0, min(-10.0, cfg.gate_db - 1.0)))
            self._knob_gate.setValue(int(cfg.gate_db))
        elif key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
            cfg.gate_db = float(max(-90.0, min(-10.0, cfg.gate_db + 1.0)))
            self._knob_gate.setValue(int(cfg.gate_db))
        elif key == Qt.Key.Key_BracketLeft:
            cfg.clarity_threshold = float(max(0.05, min(0.95, round(cfg.clarity_threshold - 0.02, 10))))
            self._knob_clarity.setValue(int(cfg.clarity_threshold * 100))
        elif key == Qt.Key.Key_BracketRight:
            cfg.clarity_threshold = float(max(0.05, min(0.95, round(cfg.clarity_threshold + 0.02, 10))))
            self._knob_clarity.setValue(int(cfg.clarity_threshold * 100))
        elif key == Qt.Key.Key_Comma:
            cfg.note_stability_frames = int(max(1, min(12, cfg.note_stability_frames - 1)))
            self._knob_stability.setValue(cfg.note_stability_frames)
        elif key == Qt.Key.Key_Period:
            cfg.note_stability_frames = int(max(1, min(12, cfg.note_stability_frames + 1)))
            self._knob_stability.setValue(cfg.note_stability_frames)
        elif key == Qt.Key.Key_Semicolon:
            cfg.note_off_silence_ms = int(max(0, min(500, cfg.note_off_silence_ms - 20)))
            self._knob_noteoff.setValue(cfg.note_off_silence_ms)
        elif key == Qt.Key.Key_Apostrophe:
            cfg.note_off_silence_ms = int(max(0, min(500, cfg.note_off_silence_ms + 20)))
            self._knob_noteoff.setValue(cfg.note_off_silence_ms)
        elif key == Qt.Key.Key_R:
            cfg.gate_db = self._defaults.gate_db
            cfg.clarity_threshold = self._defaults.clarity_threshold
            cfg.note_stability_frames = self._defaults.note_stability_frames
            cfg.note_off_silence_ms = self._defaults.note_off_silence_ms
            cfg.attack_ms = getattr(self._defaults, "attack_ms", 20)
            cfg.output_octave_shift = getattr(self._defaults, "output_octave_shift", 0)
            cfg.midi_channel = self._defaults.midi_channel
            cfg.fmin = self._defaults.fmin
            cfg.fmax = self._defaults.fmax
            cfg.pitch_smooth = self._defaults.pitch_smooth
            cfg.pitch_bend_range = self._defaults.pitch_bend_range
            cfg.pitch_bend = self._defaults.pitch_bend
            cfg.onset_detection = self._defaults.onset_detection
            cfg.onset_threshold = self._defaults.onset_threshold
            cfg.scale_key = self._defaults.scale_key
            cfg.scale_name = self._defaults.scale_name
            cfg.legato = self._defaults.legato
            self._pitch_shift = 0
            self._knob_gate.setValue(int(cfg.gate_db))
            self._knob_clarity.setValue(int(cfg.clarity_threshold * 100))
            self._knob_stability.setValue(cfg.note_stability_frames)
            self._knob_noteoff.setValue(cfg.note_off_silence_ms)
            self._knob_attack.setValue(int(cfg.attack_ms))
            self._knob_oct.setValue(int(cfg.output_octave_shift))
            self._combo_key.setCurrentIndex(cfg.scale_key)
            self._combo_scale.setCurrentText(cfg.scale_name)
            self._chk_legato.setChecked(cfg.legato)
            self._chk_pb.setChecked(cfg.pitch_bend)
            self._chk_onset.setChecked(cfg.onset_detection)
        elif key == Qt.Key.Key_X:
            self._pitch_shift = int(max(-24, min(24, self._pitch_shift + 12)))
            self._stop_active_note()
        else:
            super().keyPressEvent(event)

    def _populate_audio_devices(self) -> None:
        self._combo_device.blockSignals(True)
        self._combo_device.clear()
        self._combo_device.addItem("Default input", None)
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                self._combo_device.addItem(dev["name"], i)
        self._combo_device.setCurrentIndex(0)
        self._combo_device.blockSignals(False)

    def _refresh_audio_devices(self) -> None:
        self._populate_audio_devices()

    def _on_device_changed(self, index: int) -> None:
        device_id = self._combo_device.itemData(index)
        monitoring_was = self._engine.monitoring
        self._engine.monitoring = False
        self._stream.stop()
        self._stream.close()
        try:
            self._stream = sd.Stream(
                device=(device_id, None),
                channels=1,
                samplerate=self._cfg.sample_rate,
                blocksize=self._cfg.blocksize,
                callback=self._engine.audio_callback,
            )
            self._stream.start()
            self._engine.monitoring = monitoring_was
        except Exception as exc:
            print(f"Audio device switch failed: {exc}")
            self._listening = False
            self._engine.monitoring = False
            self._btn_listen.setText("▶  Listen")
            self._btn_listen.setStyleSheet("")

    def _toggle_listen(self) -> None:
        if self._listening:
            self._engine.monitoring = False
            self._listening = False
            self._btn_listen.setText("▶  Listen")
            self._btn_listen.setStyleSheet("")
        else:
            self._engine.monitoring = True
            self._listening = True
            self._btn_listen.setText("■  Stop")
            self._btn_listen.setStyleSheet(
                "background: #2e5c38; color: #90f090; font-weight: bold;"
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._timer.stop()
        self._stream.stop()
        self._stream.close()
        self._stop_active_note()
        self._midi_out.close()
        event.accept()


def create_app() -> QApplication:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(18, 18, 20))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Base, QColor(28, 28, 32))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 38, 42))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(28, 28, 32))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Text, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Button, QColor(38, 38, 42))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.BrightText, QColor(255, 100, 100))
    palette.setColor(QPalette.ColorRole.Link, QColor(78, 120, 200))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(78, 120, 200))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(235, 235, 240))
    app.setPalette(palette)

    app.setStyleSheet(
        """
        * { font-size: 11px; }

        QWidget       { background: #0d0d14; color: #c0c0d0; }
        QMainWindow   { background: #0d0d14; }

        QComboBox {
            background: #18182a;
            border: 1px solid #2c2c44;
            border-radius: 4px;
            padding: 4px 8px;
            color: #b0b0c8;
        }
        QComboBox:hover { border-color: #4a4a68; }
        QComboBox::drop-down { border: none; width: 18px; }
        QComboBox QAbstractItemView {
            background: #18182a;
            border: 1px solid #36365a;
            selection-background-color: #262650;
            color: #b0b0c8;
        }

        QPushButton {
            background: #1c1c30;
            border: 1px solid #36365a;
            border-radius: 4px;
            padding: 4px 14px;
            color: #9898b8;
        }
        QPushButton:hover  { background: #242440; border-color: #505080; color: #d0d0ec; }
        QPushButton:pressed { background: #10101e; }

        QCheckBox          { color: #808098; spacing: 6px; }
        QCheckBox::indicator {
            width: 14px; height: 14px;
            border: 1px solid #36365a;
            border-radius: 3px;
            background: #12121e;
        }
        QCheckBox::indicator:checked {
            background: #286098;
            border-color: #3878c0;
        }
        QCheckBox::indicator:hover { border-color: #50507a; }

        QLabel { color: #888898; background: transparent; }

        QFrame[frameShape="4"],
        QFrame[frameShape="5"] { color: #1e1e34; background: transparent; }

        QProgressBar {
            border: none;
            background: #12121e;
            border-radius: 3px;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #1a5835, stop:0.65 #3dd890, stop:1 #60ffaa);
            border-radius: 3px;
        }
        QProgressBar#velMeter::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #182860, stop:0.65 #4070d8, stop:1 #60a0ff);
            border-radius: 3px;
        }

        QScrollBar:vertical { width: 8px; background: #10101a; }
        QScrollBar::handle:vertical { background: #303050; border-radius: 4px; }
        """
    )

    return app
