"""
ui/hud_window.py — Interfaz HUD Always-on-Top

Ventana flotante siempre visible que muestra el análisis de Stockfish:
  - Jugada recomendada (grande, destacada).
  - Top-3 jugadas alternativas con evaluación.
  - Barra de evaluación vertical animada (–10 a +10).
  - Indicador de turno (♔ / ♚).
  - Métricas de rendimiento (FPS, latencia).
  - Botones: Toggle modo, Pausar/Reanudar, Cerrar.

La ventana es arrastrable, semitransparente y siempre visible.
NO intercepta clics sobre el área de juego (salvo en sus propios widgets).
"""

from __future__ import annotations

import sys
from typing import Callable, Dict, List, Optional

from PyQt6.QtCore import (
    Qt, QPropertyAnimation, QEasingCurve, pyqtSignal, QThread, QTimer
)
from PyQt6.QtGui import (
    QColor, QFont, QLinearGradient, QPainter, QPen, QBrush, QFontDatabase
)
from PyQt6.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QSizePolicy, QVBoxLayout, QWidget, QGraphicsOpacityEffect
)
from loguru import logger


# ---------------------------------------------------------------------------
# Constantes de diseño
# ---------------------------------------------------------------------------

DARK_BG         = "#0F1117"
DARK_SURFACE    = "#1A1D27"
DARK_BORDER     = "#2A2D3A"
ACCENT_GREEN    = "#00D68F"
ACCENT_BLUE     = "#4F8EF7"
ACCENT_ORANGE   = "#F7974F"
TEXT_PRIMARY    = "#EAEAEA"
TEXT_SECONDARY  = "#8A8FA8"
TEXT_DIM        = "#4A4D60"
WIN_WIDTH       = 220
WIN_MIN_HEIGHT  = 480


# ---------------------------------------------------------------------------
# Widget: Barra de evaluación
# ---------------------------------------------------------------------------

class EvalBar(QWidget):
    """
    Barra vertical de evaluación de posición (–10 a +10 centipawns en escala).

    Muestra una barra bicolor: blanco para ventaja blancas arriba,
    negro para ventaja negras abajo. Animación suave al cambiar evaluación.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(18, 220)
        self._eval_value: float = 0.0       # Centipawns divididos /100
        self._display_value: float = 0.0    # Valor animado

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate_step)
        self._timer.start(16)  # ~60 FPS

    def set_eval(self, value: float) -> None:
        """
        Actualiza la evaluación mostrada.

        Args:
            value: Evaluación en pawns (ej. 1.45 = ventaja de 1.45 peones para blancas).
                   Rango significativo: –10 a +10.
        """
        self._eval_value = max(-10.0, min(10.0, value))

    def _animate_step(self) -> None:
        """Interpolación suave hacia el valor objetivo."""
        diff = self._eval_value - self._display_value
        if abs(diff) > 0.01:
            self._display_value += diff * 0.12
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        # Centrar en 0: 0 = mitad de la barra
        ratio = (self._display_value + 10.0) / 20.0  # 0.0 (negro) → 1.0 (blancas)
        white_height = int(h * ratio)
        black_height = h - white_height

        # Zona negras (arriba)
        painter.fillRect(0, 0, w, black_height, QColor("#1A1A1A"))
        # Zona blancas (abajo)
        painter.fillRect(0, black_height, w, white_height, QColor("#E8E8E8"))

        # Línea de equilibrio
        painter.setPen(QPen(QColor(ACCENT_GREEN), 1))
        painter.drawLine(0, h // 2, w, h // 2)

        # Borde redondeado
        painter.setPen(QPen(QColor(DARK_BORDER), 1))
        painter.drawRoundedRect(0, 0, w - 1, h - 1, 4, 4)

        painter.end()


# ---------------------------------------------------------------------------
# Widget: Tarjeta de jugada
# ---------------------------------------------------------------------------

class MoveCard(QFrame):
    """Tarjeta que muestra una jugada con su evaluación."""

    def __init__(self, rank: int, parent=None):
        super().__init__(parent)
        self._rank = rank
        self.setFixedHeight(44 if rank == 1 else 32)
        self.setStyleSheet(f"""
            QFrame {{
                background: {"#1E2130" if rank == 1 else "#181B25"};
                border-radius: 8px;
                border: 1px solid {"#2E3348" if rank == 1 else "#1E2130"};
            }}
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(6)

        # Número de ranking
        rank_label = QLabel(f"#{rank}")
        rank_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 10px; font-weight: 500;")
        rank_label.setFixedWidth(22)

        # Jugada
        self._move_label = QLabel("—")
        self._move_label.setStyleSheet(f"""
            color: {TEXT_PRIMARY if rank == 1 else TEXT_SECONDARY};
            font-size: {"18px" if rank == 1 else "13px"};
            font-weight: {"700" if rank == 1 else "500"};
            font-family: 'JetBrains Mono', 'Courier New', monospace;
        """)

        # Evaluación
        self._eval_label = QLabel("?")
        self._eval_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._eval_label.setStyleSheet(f"""
            color: {ACCENT_GREEN};
            font-size: {"13px" if rank == 1 else "11px"};
            font-weight: 600;
        """)

        layout.addWidget(rank_label)
        layout.addWidget(self._move_label, stretch=1)
        layout.addWidget(self._eval_label)

    def update_move(self, move_san: str, score: str, pv_preview: str = "") -> None:
        """
        Actualiza el contenido de la tarjeta.

        Args:
            move_san: Jugada en notación SAN (ej. "Nf3").
            score: Evaluación (ej. "+0.45", "Mate en 3").
            pv_preview: Preview de línea principal (opcional).
        """
        self._move_label.setText(move_san)
        self._eval_label.setText(score)

        # Color de evaluación según ventaja
        try:
            val = float(score.replace("+", ""))
            color = ACCENT_GREEN if val >= 0 else ACCENT_ORANGE
        except ValueError:
            color = ACCENT_BLUE if "Mate" in score else ACCENT_GREEN
        self._eval_label.setStyleSheet(
            self._eval_label.styleSheet().replace(self._eval_label.styleSheet().split("color:")[1].split(";")[0], f" {color}")
        )

    def clear(self) -> None:
        """Limpia el contenido de la tarjeta."""
        self._move_label.setText("—")
        self._eval_label.setText("—")


# ---------------------------------------------------------------------------
# Ventana HUD principal
# ---------------------------------------------------------------------------

class HUDWindow(QMainWindow):
    """
    Ventana HUD flotante always-on-top para ChessVision AI.

    Características:
      - Siempre visible (Qt.WindowStaysOnTopHint).
      - Sin bordes (Qt.FramelessWindowHint), arrastrable por el usuario.
      - Semitransparente.
      - Muestra análisis Stockfish en tiempo real.

    Signals:
        mode_toggled: Emitido cuando el usuario cambia entre screen/webcam.
        pause_toggled: Emitido cuando el usuario pausa/reanuda el análisis.
    """

    mode_toggled = pyqtSignal(str)    # "screen" o "webcam"
    pause_toggled = pyqtSignal(bool)  # True = pausado

    def __init__(
        self,
        config: Dict,
        on_mode_toggle: Optional[Callable[[str], None]] = None,
        on_pause_toggle: Optional[Callable[[bool], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._on_mode_toggle = on_mode_toggle
        self._on_pause_toggle = on_pause_toggle

        self._current_mode = config.get("mode", "screen")
        self._paused = False
        self._current_fen = ""
        self._drag_pos = None

        self._setup_window()
        self._build_ui()
        self._apply_initial_position()

    # ------------------------------------------------------------------
    # Configuración de ventana
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        """Configura los flags y atributos de la ventana flotante."""
        ui_cfg = self._config.get("ui", {})

        flags = (
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.Tool |
            Qt.WindowType.WindowDoesNotAcceptFocus
        )
        if ui_cfg.get("always_on_top", True):
            flags |= Qt.WindowType.WindowStaysOnTopHint

        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(WIN_WIDTH)
        self.setMinimumHeight(WIN_MIN_HEIGHT)
        self.setWindowOpacity(0.96)
        self.setWindowTitle("ChessVision AI")

    def _apply_initial_position(self) -> None:
        """Posiciona la ventana en la esquina configurada."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        sg = screen.availableGeometry()
        ui_cfg = self._config.get("ui", {})

        x_cfg = ui_cfg.get("hud_x")
        y_cfg = ui_cfg.get("hud_y")

        if x_cfg is not None and y_cfg is not None:
            self.move(x_cfg, y_cfg)
        elif ui_cfg.get("hud_position", "right") == "right":
            self.move(sg.right() - WIN_WIDTH - 16, sg.top() + 60)
        else:
            self.move(sg.left() + 16, sg.top() + 60)

    # ------------------------------------------------------------------
    # Construcción de UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Construye todos los widgets del HUD."""
        central = QWidget(self)
        self.setCentralWidget(central)
        central.setStyleSheet(f"""
            QWidget {{
                background-color: {DARK_BG};
                border-radius: 14px;
                border: 1px solid {DARK_BORDER};
            }}
        """)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Header ----
        header = self._build_header()
        outer.addWidget(header)

        # ---- Separador ----
        sep1 = self._make_separator()
        outer.addWidget(sep1)

        # ---- Cuerpo principal ----
        body = QHBoxLayout()
        body.setContentsMargins(12, 12, 12, 12)
        body.setSpacing(10)

        # Barra de evaluación
        self._eval_bar = EvalBar()
        body.addWidget(self._eval_bar, alignment=Qt.AlignmentFlag.AlignTop)

        # Panel de jugadas
        moves_panel = self._build_moves_panel()
        body.addLayout(moves_panel, stretch=1)

        outer.addLayout(body)

        # ---- Separador ----
        sep2 = self._make_separator()
        outer.addWidget(sep2)

        # ---- Footer: métricas ----
        footer = self._build_footer()
        outer.addWidget(footer)

        # ---- Botones ----
        buttons = self._build_buttons()
        outer.addWidget(buttons)

    def _build_header(self) -> QWidget:
        """Construye el encabezado con logo, título e indicador de turno."""
        header = QWidget()
        header.setFixedHeight(52)
        header.setStyleSheet(f"background: {DARK_SURFACE}; border-radius: 14px 14px 0 0;")

        layout = QHBoxLayout(header)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)

        # Icono de ajedrez (Unicode)
        icon = QLabel("♟")
        icon.setStyleSheet(f"color: {ACCENT_GREEN}; font-size: 22px; background: transparent;")

        # Título
        title = QLabel("ChessVision AI")
        title.setStyleSheet(f"""
            color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 700;
            background: transparent;
        """)

        layout.addWidget(icon)
        layout.addWidget(title, stretch=1)

        # Indicador de turno
        self._turn_label = QLabel("♔ Blancas")
        self._turn_label.setStyleSheet(f"""
            color: {ACCENT_GREEN}; font-size: 11px; font-weight: 600;
            background: #1E2A20; border-radius: 6px;
            padding: 3px 8px;
        """)
        layout.addWidget(self._turn_label)

        return header

    def _build_moves_panel(self) -> QVBoxLayout:
        """Construye el panel con las tarjetas de jugadas."""
        layout = QVBoxLayout()
        layout.setSpacing(6)

        lbl = QLabel("ANÁLISIS")
        lbl.setStyleSheet(f"color: {TEXT_DIM}; font-size: 9px; font-weight: 700; letter-spacing: 1px; background: transparent;")
        layout.addWidget(lbl)

        # Tarjetas de jugadas (top-3)
        self._move_cards: List[MoveCard] = []
        for i in range(1, 4):
            card = MoveCard(rank=i)
            self._move_cards.append(card)
            layout.addWidget(card)

        # PV line
        self._pv_label = QLabel("")
        self._pv_label.setWordWrap(True)
        self._pv_label.setStyleSheet(f"""
            color: {TEXT_DIM}; font-size: 10px;
            background: transparent;
            padding: 4px 0 0 0;
        """)
        layout.addWidget(self._pv_label)
        layout.addStretch()

        return layout

    def _build_footer(self) -> QWidget:
        """Construye el footer con métricas de rendimiento."""
        footer = QWidget()
        footer.setFixedHeight(28)
        footer.setStyleSheet(f"background: transparent;")

        layout = QHBoxLayout(footer)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(0)

        self._metrics_label = QLabel("FPS: — | Det: — | E2E: —")
        self._metrics_label.setStyleSheet(f"color: {TEXT_DIM}; font-size: 9px; background: transparent;")
        layout.addWidget(self._metrics_label, stretch=1)

        # Modo activo
        self._mode_indicator = QLabel("● PANTALLA")
        self._mode_indicator.setStyleSheet(f"color: {ACCENT_BLUE}; font-size: 9px; font-weight: 600; background: transparent;")
        layout.addWidget(self._mode_indicator)

        return footer

    def _build_buttons(self) -> QWidget:
        """Construye los botones de control."""
        container = QWidget()
        container.setFixedHeight(52)
        container.setStyleSheet(f"background: {DARK_SURFACE}; border-radius: 0 0 14px 14px;")

        layout = QHBoxLayout(container)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        # Botón: Toggle modo screen ↔ webcam
        self._mode_btn = self._make_button("📷 Webcam", ACCENT_BLUE)
        self._mode_btn.clicked.connect(self._toggle_mode)
        layout.addWidget(self._mode_btn)

        # Botón: Pausa / Reanudar
        self._pause_btn = self._make_button("⏸ Pausar", ACCENT_ORANGE)
        self._pause_btn.clicked.connect(self._toggle_pause)
        layout.addWidget(self._pause_btn)

        # Botón: Cerrar
        close_btn = self._make_button("✕", "#5A3040")
        close_btn.setFixedWidth(28)
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

        return container

    def _make_button(self, text: str, color: str) -> QPushButton:
        """Crea un botón estilizado."""
        btn = QPushButton(text)
        btn.setFixedHeight(32)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(f"""
            QPushButton {{
                background: {color}22;
                color: {color};
                border: 1px solid {color}44;
                border-radius: 8px;
                font-size: 11px;
                font-weight: 600;
                padding: 0 8px;
            }}
            QPushButton:hover {{
                background: {color}44;
                border: 1px solid {color}88;
            }}
            QPushButton:pressed {{
                background: {color}66;
            }}
        """)
        return btn

    def _make_separator(self) -> QFrame:
        """Crea una línea separadora."""
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background: {DARK_BORDER}; border: none;")
        return sep

    # ------------------------------------------------------------------
    # Actualización de datos
    # ------------------------------------------------------------------

    def update_analysis(self, result) -> None:
        """
        Actualiza el HUD con el resultado del pipeline.

        Debe llamarse desde el hilo principal (conectado vía Qt signal o
        QMetaObject.invokeMethod para thread-safety).

        Args:
            result: PipelineResult del pipeline asíncrono.
        """
        moves = result.moves
        metrics = result.metrics_snapshot
        fen = result.fen

        # Actualizar tarjetas de jugadas
        for i, card in enumerate(self._move_cards):
            if i < len(moves):
                m = moves[i]
                card.update_move(m.move_san, m.score, m.pv_line)
            else:
                card.clear()

        # PV de la mejor jugada
        if moves:
            pv = moves[0].pv_line
            if pv:
                self._pv_label.setText(f"PV: {pv}")

        # Barra de evaluación
        if moves:
            self._update_eval_bar(moves[0].score)

        # Turno
        self._update_turn_indicator(fen)

        # Métricas
        fps = metrics.get("fps")
        e2e = metrics.get("e2e_ms")
        det = metrics.get("detect_ms")
        fps_str = f"{fps:.0f}" if fps else "—"
        e2e_str = f"{e2e:.0f}ms" if e2e else "—"
        det_str = f"{det:.0f}ms" if det else "—"
        self._metrics_label.setText(f"FPS: {fps_str} | Det: {det_str} | E2E: {e2e_str}")

    def show_no_board(self) -> None:
        """Muestra el mensaje de tablero no encontrado."""
        for card in self._move_cards:
            card.clear()
        self._pv_label.setText("🔍 Tablero no detectado")
        self._metrics_label.setText("Esperando tablero...")

    def show_no_engine(self) -> None:
        """Muestra el mensaje de motor no disponible."""
        self._pv_label.setText("⚠ Stockfish no encontrado")

    def _update_eval_bar(self, score: str) -> None:
        """Actualiza la barra de evaluación desde el string de score."""
        try:
            if "Mate" in score:
                val = 10.0 if "+" in score or not score.startswith("-") else -10.0
                if "-" in score.split("Mate en")[-1]:
                    val = -10.0
            else:
                val = float(score.replace("+", ""))
            self._eval_bar.set_eval(val)
        except Exception:
            pass

    def _update_turn_indicator(self, fen: str) -> None:
        """Actualiza el indicador de turno desde el FEN."""
        try:
            parts = fen.split()
            turn = parts[1] if len(parts) > 1 else "w"
            if turn == "w":
                self._turn_label.setText("♔ Blancas")
                self._turn_label.setStyleSheet(self._turn_label.styleSheet().replace("color: #", f"color: {ACCENT_GREEN}; background: #1E2A20; color: #").split("background")[0] + f"color: {ACCENT_GREEN}; background: #1E2A20; border-radius: 6px; padding: 3px 8px;")
            else:
                self._turn_label.setText("♚ Negras")
                self._turn_label.setStyleSheet(f"color: {TEXT_SECONDARY}; background: #252530; border-radius: 6px; padding: 3px 8px; font-size: 11px; font-weight: 600;")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Acciones de botones
    # ------------------------------------------------------------------

    def _toggle_mode(self) -> None:
        """Alterna entre modo pantalla y webcam."""
        if self._current_mode == "screen":
            self._current_mode = "webcam"
            self._mode_btn.setText("🖥 Pantalla")
            self._mode_indicator.setText("● WEBCAM")
            self._mode_indicator.setStyleSheet(f"color: {ACCENT_ORANGE}; font-size: 9px; font-weight: 600; background: transparent;")
        else:
            self._current_mode = "screen"
            self._mode_btn.setText("📷 Webcam")
            self._mode_indicator.setText("● PANTALLA")
            self._mode_indicator.setStyleSheet(f"color: {ACCENT_BLUE}; font-size: 9px; font-weight: 600; background: transparent;")

        self.mode_toggled.emit(self._current_mode)
        if self._on_mode_toggle:
            self._on_mode_toggle(self._current_mode)

    def _toggle_pause(self) -> None:
        """Alterna entre pausar y reanudar el análisis."""
        self._paused = not self._paused
        if self._paused:
            self._pause_btn.setText("▶ Reanudar")
        else:
            self._pause_btn.setText("⏸ Pausar")

        self.pause_toggled.emit(self._paused)
        if self._on_pause_toggle:
            self._on_pause_toggle(self._paused)

    # ------------------------------------------------------------------
    # Drag (arrastrar ventana)
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is not None and event.buttons() == Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None
