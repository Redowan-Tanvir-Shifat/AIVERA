"""Futuristic Sci-Fi Command Deck HUD + Holographic Neural Gyroscope & Voice Wave (Step 3B)."""

import math
import random
from typing import Callable

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

STATE_COLORS: dict[str, str] = {
    "restricted": "#FF1744",  # Crimson Red — Locked / Restriction Mode
    "denied": "#FF1744",      # Crimson Red — Access Denied
    "dark_room": "#FFB300",   # Amber Gold — Voice Passphrase Challenge
    "idle": "#00E5FF",        # Bright Electric Blue — Ready
    "listening": "#00E5FF",   # Bright Electric Blue — Listening
    "thinking": "#A855F7",    # Electric Violet — Thinking (Core + Badge only)
    "speaking": "#00FF9D",    # Neon Emerald — Speaking (Core + Badge only)
}

STATE_LABELS: dict[str, tuple[str, str]] = {
    "restricted": ("LOCKED", "RESTRICTED // VERIFY OWNER"),
    "denied": ("DENIED", "ACCESS DENIED // LOCKED"),
    "dark_room": ("CHALLENGE", "VOICE PASSPHRASE REQUIRED"),
    "idle": ("STANDBY", "ONLINE // READY"),
    "listening": ("LISTENING", "MIC ACTIVE // SPEAK ENGLISH"),
    "thinking": ("THINKING", "NEURAL CORE // PROCESSING"),
    "speaking": ("SPEAKING", "VOICE OUTPUT // ACTIVE"),
}


class FuturisticCardFrame(QFrame):
    """Glassmorphic HUD frame with subtle cyber-grid and glowing tactical corner brackets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent = QColor("#FF1744")

    def set_accent(self, hex_color: str) -> None:
        self._accent = QColor(hex_color)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        # Subtle tactical grid lines
        grid_col = QColor(self._accent)
        grid_col.setAlpha(12)
        painter.setPen(QPen(grid_col, 1.0))
        step = 38
        for x in range(step, w, step):
            painter.drawLine(x, 12, x, h - 12)
        for y in range(step, h, step):
            painter.drawLine(12, y, w - 12, y)

        # Glowing corner reticle brackets
        bracket_col = QColor(self._accent)
        bracket_col.setAlpha(235)
        painter.setPen(QPen(bracket_col, 2.5, Qt.SolidLine, Qt.RoundCap))
        m = 10
        arm = 24
        painter.drawLine(m, m, m + arm, m)
        painter.drawLine(m, m, m, m + arm)
        painter.drawLine(w - m, m, w - m - arm, m)
        painter.drawLine(w - m, m, w - m, m + arm)
        painter.drawLine(m, h - m, m + arm, h - m)
        painter.drawLine(m, h - m, m, h - m - arm)
        painter.drawLine(w - m, h - m, w - m - arm, h - m)
        painter.drawLine(w - m, h - m, w - m, h - m - arm)


class NeuralOrbWidget(QWidget):
    """Holographic cyber-gyroscope + harmonic plasma wave + mirrored spectrum."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(244, 260)
        self._angle_outer = 0.0
        self._angle_mid = 0.0
        self._angle_inner = 0.0
        self._phase = 0.0
        self._state = "restricted"
        self._rng = random.Random(42)
        self._eq_bars: list[float] = [0.12] * 21

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 FPS

    def set_state(self, state: str) -> None:
        self._state = state if state in STATE_COLORS else "listening"
        self.update()

    def _tick(self) -> None:
        if self._state == "thinking":
            spd, p_step = 5.0, 0.24
        elif self._state == "speaking":
            spd, p_step = 3.2, 0.30
        elif self._state in ("listening", "idle"):
            spd, p_step = 1.4, 0.10
        else:
            spd, p_step = 0.6, 0.05

        self._angle_outer = (self._angle_outer + spd) % 360.0
        self._angle_mid = (self._angle_mid - spd * 1.35) % 360.0
        self._angle_inner = (self._angle_inner + spd * 2.1) % 360.0
        self._phase = (self._phase + p_step) % (2.0 * math.pi)

        mid_idx = len(self._eq_bars) // 2
        for i in range(len(self._eq_bars)):
            dist = 1.0 - (abs(i - mid_idx) / max(1, mid_idx)) * 0.55
            if self._state == "speaking":
                target = dist * (0.25 + 0.75 * abs(math.sin(self._phase * 1.7 + i * 0.48)) * self._rng.uniform(0.6, 1.0))
            elif self._state == "thinking":
                target = dist * (0.18 + 0.55 * (0.5 + 0.5 * math.sin(self._phase * 2.1 - i * 0.4)))
            elif self._state in ("listening", "idle"):
                target = dist * (0.14 + 0.22 * (0.5 + 0.5 * math.sin(self._phase + i * 0.35)))
            else:
                target = 0.08 + 0.04 * abs(math.sin(self._phase + i * 0.25))
            self._eq_bars[i] = self._eq_bars[i] * 0.45 + target * 0.55

        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        cx = self.width() / 2.0
        cy = 104.0
        col = QColor(STATE_COLORS.get(self._state, "#00E5FF"))
        pulse = 1.0 + (0.08 if self._state in ("speaking", "thinking") else 0.04) * math.sin(self._phase)

        # 1. Soft holographic ambient glow
        aura_r = 96.0 * pulse
        grad = QRadialGradient(cx, cy, aura_r)
        c0 = QColor(col)
        c0.setAlpha(75 if self._state in ("speaking", "thinking") else 50)
        c1 = QColor(col)
        c1.setAlpha(18)
        c2 = QColor(col)
        c2.setAlpha(0)
        grad.setColorAt(0.0, c0)
        grad.setColorAt(0.6, c1)
        grad.setColorAt(1.0, c2)
        painter.setBrush(grad)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # 2. Outer precision compass ring with degree ticks
        tick_col = QColor(col)
        tick_col.setAlpha(95)
        painter.setPen(QPen(tick_col, 1.1))
        for deg in range(0, 360, 10):
            rad = math.radians(deg + self._angle_outer * 0.25)
            r1 = 86.0
            r2 = 93.0 if deg % 30 == 0 else 89.0
            painter.drawLine(
                QPointF(cx + r1 * math.cos(rad), cy + r1 * math.sin(rad)),
                QPointF(cx + r2 * math.cos(rad), cy + r2 * math.sin(rad)),
            )

        # 3. Three sleek concentric cyber-gyroscope arcs
        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(col, 2.2, Qt.SolidLine, Qt.RoundCap))
        for offset in (0, 120, 240):
            painter.drawArc(
                int(cx - 78), int(cy - 78), 156, 156,
                int((self._angle_outer + offset) * 16), 70 * 16,
            )

        mid_col = QColor(col)
        mid_col.setAlpha(185)
        painter.setPen(QPen(mid_col, 1.6, Qt.SolidLine, Qt.RoundCap))
        for offset in (0, 90, 180, 270):
            painter.drawArc(
                int(cx - 64), int(cy - 64), 128, 128,
                int((self._angle_mid + offset) * 16), 46 * 16,
            )

        in_col = QColor(col)
        in_col.setAlpha(140)
        painter.setPen(QPen(in_col, 1.3, Qt.DashLine))
        painter.drawEllipse(QPointF(cx, cy), 50.0, 50.0)

        # 4. Inner Holographic Core: Harmonic Siri/Jarvis Wave Iris
        painter.save()
        clip = QPainterPath()
        clip.addEllipse(QPointF(cx, cy), 46.0, 46.0)
        painter.setClipPath(clip)

        wave_amp = (
            18.0 if self._state == "speaking"
            else (12.0 if self._state == "thinking" else (7.0 if self._state in ("listening", "idle") else 3.0))
        )
        for layer, (freq, speed_mul, alpha) in enumerate(
            ((2.2, 1.8, 235), (3.4, -2.4, 155), (1.5, 1.1, 95))
        ):
            path = QPainterPath()
            steps = 44
            for i in range(steps + 1):
                t = i / steps
                x = (cx - 46.0) + t * 92.0
                env = math.sin(t * math.pi) ** 1.4
                y = cy + env * wave_amp * math.sin(t * math.pi * freq + self._phase * speed_mul + layer)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            w_col = QColor("#FFFFFF") if layer == 0 else QColor(col)
            w_col.setAlpha(alpha)
            painter.setPen(QPen(w_col, 2.0 if layer == 0 else 1.5, Qt.SolidLine, Qt.RoundCap))
            painter.drawPath(path)

        painter.restore()

        # Orbiting scanner nodes when THINKING
        if self._state == "thinking":
            for idx in range(3):
                ang = math.radians(self._angle_inner + idx * 120.0)
                nx = cx + 64.0 * math.cos(ang)
                ny = cy + 64.0 * math.sin(ang)
                painter.setBrush(QColor("#FFFFFF"))
                painter.setPen(QPen(col, 1.5))
                painter.drawEllipse(QPointF(nx, ny), 3.2, 3.2)

        # 5. Sleek 21-bar mirrored neon equalizer at bottom
        bar_w = 4.0
        gap = 4.5
        total_w = len(self._eq_bars) * bar_w + (len(self._eq_bars) - 1) * gap
        start_x = cx - total_w / 2.0
        mid_y = 232.0
        max_h = 34.0
        painter.setPen(Qt.NoPen)
        for idx, level in enumerate(self._eq_bars):
            bh = max(4.0, level * max_h)
            bx = start_x + idx * (bar_w + gap)
            bar_col = QColor(col)
            bar_col.setAlpha(int(130 + 125 * level))
            painter.setBrush(bar_col)
            painter.drawRoundedRect(int(bx), int(mid_y - bh / 2.0), int(bar_w), int(bh), 2, 2)


class AiveraHUD(QWidget):
    """Frameless, translucent rectangular futuristic command console HUD."""

    sig_state = Signal(str, str)         # (state, badge_text)
    sig_message = Signal(str, str, str)  # (sender, text, meta)
    sig_show_hud = Signal()
    sig_hide_hud = Signal()

    def __init__(
        self,
        on_text_submit: Callable[[str], None] | None = None,
        on_sleep_click: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._on_text_submit = on_text_submit
        self._on_sleep_click = on_sleep_click
        self._drag_pos: QPoint | None = None

        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.resize(920, 560)
        self._center_on_screen()
        self._build_ui()

        self.sig_state.connect(self._apply_state)
        self.sig_message.connect(self._append_message)
        self.sig_show_hud.connect(self.wake_show)
        self.sig_hide_hud.connect(self.sleep_hide)

    def _center_on_screen(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            w = min(920, max(640, int(geo.width() * 0.78)))
            h = min(560, max(420, int(geo.height() * 0.78)))
            if (w, h) != (self.width(), self.height()):
                self.resize(w, h)
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + (geo.height() - self.height()) // 2
            self.move(x, y)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_pos is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_pos = None

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self._card = FuturisticCardFrame(self)
        self._card.setObjectName("HudCard")
        outer_row = QHBoxLayout(self._card)
        outer_row.setContentsMargins(20, 18, 20, 18)
        outer_row.setSpacing(18)

        # Left Reactor Panel: Holographic Core + Clear State Banner
        self._left_panel = QFrame()
        self._left_panel.setFixedWidth(284)
        left_layout = QVBoxLayout(self._left_panel)
        left_layout.setContentsMargins(12, 14, 12, 14)
        left_layout.setSpacing(8)

        self._core_header = QLabel("SYSTEM // LOCKED")
        self._core_header.setAlignment(Qt.AlignCenter)
        self._core_header.setFont(QFont("Bahnschrift", 10, QFont.Bold))

        self._orb = NeuralOrbWidget()

        self._state_banner = QLabel("● LOCKED")
        self._state_banner.setAlignment(Qt.AlignCenter)
        self._state_banner.setFont(QFont("Bahnschrift", 13, QFont.Bold))

        self._core_telemetry = QLabel("RESTRICTED // VERIFY OWNER")
        self._core_telemetry.setAlignment(Qt.AlignCenter)
        self._core_telemetry.setFont(QFont("Consolas", 8, QFont.Bold))

        left_layout.addWidget(self._core_header)
        left_layout.addStretch()
        left_layout.addWidget(self._orb, alignment=Qt.AlignCenter)
        left_layout.addStretch()
        left_layout.addWidget(self._state_banner)
        left_layout.addWidget(self._core_telemetry)

        # Right Command Deck: Header + Chat Feed + Input
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        top_row = QHBoxLayout()
        self._title_lbl = QLabel("A.I.V.E.R.A.  //  NEURAL COMMAND DECK")
        self._title_lbl.setFont(QFont("Bahnschrift", 13, QFont.Bold))

        self._badge = QLabel("RESTRICTED · LOCKED")
        self._badge.setFont(QFont("Consolas", 9, QFont.Bold))
        sleep_btn = QPushButton("SLEEP")
        sleep_btn.setFixedWidth(72)
        sleep_btn.setFont(QFont("Bahnschrift", 9, QFont.Bold))
        sleep_btn.clicked.connect(self._handle_sleep)

        top_row.addWidget(self._title_lbl)
        top_row.addStretch()
        top_row.addWidget(self._badge)
        top_row.addWidget(sleep_btn)
        right_layout.addLayout(top_row)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self._feed_container = QWidget()
        self._feed_container.setStyleSheet("background: transparent;")
        self._feed_layout = QVBoxLayout(self._feed_container)
        self._feed_layout.setAlignment(Qt.AlignTop)
        self._feed_layout.setSpacing(8)
        self._scroll.setWidget(self._feed_container)
        right_layout.addWidget(self._scroll, stretch=1)

        input_row = QHBoxLayout()
        self._input = QLineEdit()
        self._input.setFont(QFont("Segoe UI", 10))
        self._input.setPlaceholderText("Speak in English, or type in English / Banglish...")
        self._input.returnPressed.connect(self._handle_submit)
        send_btn = QPushButton("SEND")
        send_btn.setFixedWidth(80)
        send_btn.setFont(QFont("Bahnschrift", 10, QFont.Bold))
        send_btn.clicked.connect(self._handle_submit)
        input_row.addWidget(self._input, stretch=1)
        input_row.addWidget(send_btn)
        right_layout.addLayout(input_row)

        outer_row.addWidget(self._left_panel)
        outer_row.addLayout(right_layout, stretch=1)

        root.addWidget(self._card)
        self._apply_state("restricted", "RESTRICTED · LOCKED")

    def _apply_state(self, state: str, badge_text: str) -> None:
        self._orb.set_state(state)
        state_color = STATE_COLORS.get(state, "#00E5FF")
        short_label, sub_label = STATE_LABELS.get(state, ("ACTIVE", "SYSTEM ONLINE"))

        # Whole-window theme only changes between Restriction Mode (Red) and Working Mode (Electric Blue).
        # Listening / Thinking / Speaking only change the core & status indicator!
        is_locked = state in ("restricted", "denied")
        if is_locked:
            theme_color = "#FF1744"
            card_bg = "rgba(22, 6, 12, 238)"
            panel_bg = "rgba(40, 10, 20, 175)"
            input_bg = "rgba(38, 12, 20, 225)"
            btn_bg = "rgba(255, 23, 68, 45)"
            btn_hover = "rgba(255, 23, 68, 90)"
        else:
            theme_color = "#FFB300" if state == "dark_room" else "#00E5FF"
            card_bg = "rgba(6, 14, 28, 236)"
            panel_bg = "rgba(10, 26, 48, 175)"
            input_bg = "rgba(12, 28, 52, 225)"
            btn_bg = "rgba(0, 229, 255, 38)"
            btn_hover = "rgba(0, 229, 255, 80)"

        self._card.set_accent(theme_color)
        self._title_lbl.setStyleSheet(f"color: {theme_color}; letter-spacing: 2.2px;")
        self._left_panel.setStyleSheet(
            f"background-color: {panel_bg}; border: 1px solid {theme_color}; border-radius: 14px;"
        )

        # Local indicator portion reflects Listening / Thinking / Speaking cleanly
        self._core_header.setText(f"SYSTEM // {short_label}")
        self._core_header.setStyleSheet(f"color: {state_color}; letter-spacing: 1.8px;")
        self._state_banner.setText(f"● {short_label}")
        self._state_banner.setStyleSheet(
            f"color: {state_color}; background-color: rgba(8, 12, 20, 185); "
            f"border: 1px solid {state_color}; border-radius: 8px; padding: 4px 10px; letter-spacing: 2px;"
        )
        self._core_telemetry.setText(sub_label)
        self._core_telemetry.setStyleSheet(f"color: {state_color};")

        self._badge.setText(badge_text.upper())
        self._badge.setStyleSheet(
            f"background-color: rgba(10, 16, 28, 205); color: {state_color}; "
            f"border: 1px solid {state_color}; border-radius: 8px; "
            "padding: 4px 10px; font-size: 10px; font-weight: bold;"
        )
        self._card.setStyleSheet(
            f"""
            #HudCard {{
                background-color: {card_bg};
                border: 1.5px solid {theme_color};
                border-radius: 18px;
            }}
            QLabel {{ color: #E6F1FF; font-family: 'Segoe UI', sans-serif; }}
            QLineEdit {{
                background-color: {input_bg};
                color: #F0F7FF;
                border: 1px solid {theme_color};
                border-radius: 10px;
                padding: 9px 12px;
                font-size: 12px;
            }}
            QPushButton {{
                background-color: {btn_bg};
                color: {theme_color};
                border: 1px solid {theme_color};
                border-radius: 9px;
                padding: 7px 12px;
                font-weight: bold;
                letter-spacing: 1px;
            }}
            QPushButton:hover {{ background-color: {btn_hover}; }}
            """
        )

    def _append_message(self, sender: str, text: str, meta: str) -> None:
        bubble = QLabel()
        bubble.setWordWrap(True)
        is_user = sender.lower() == "you"
        bg = "rgba(0, 229, 255, 22)" if is_user else "rgba(56, 189, 248, 18)"
        accent = "#00E5FF" if is_user else "#00FF9D"
        meta_html = f"<br><span style='color:#8BA3C7; font-size:10px;'>{meta}</span>" if meta else ""
        bubble.setText(f"<b style='color:{accent};'>{sender}:</b> {text}{meta_html}")
        bubble.setStyleSheet(
            f"background-color: {bg}; border-radius: 10px; padding: 9px 12px; font-size: 12.5px;"
        )
        self._feed_layout.addWidget(bubble)
        QTimer.singleShot(
            30,
            lambda: self._scroll.verticalScrollBar().setValue(
                self._scroll.verticalScrollBar().maximum()
            ),
        )

    def _handle_submit(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        if self._on_text_submit is not None:
            self._on_text_submit(text)

    def _handle_sleep(self) -> None:
        if self._on_sleep_click is not None:
            self._on_sleep_click()
        else:
            self.sleep_hide()

    def wake_show(self) -> None:
        self._center_on_screen()
        self.show()
        self.raise_()
        self.activateWindow()

    def sleep_hide(self) -> None:
        self.hide()
