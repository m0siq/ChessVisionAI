"""
ui/overlay.py — Overlay transparente para dibujo de flechas

Ventana PyQt6 fullscreen completamente transparente que superpone flechas
de colores sobre el tablero de ajedrez para indicar las jugadas recomendadas.

  - Flecha principal: verde brillante, gruesa.
  - Jugadas alternativas: azul semitransparente, más finas.
  - Click-through: no intercepta eventos de ratón del usuario.
  - Siempre visible (WindowStaysOnTopHint).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import Qt, QPoint, QPointF, QRectF, QTimer
from PyQt6.QtGui import (
    QColor, QPainter, QPen, QBrush, QPainterPath, QPolygonF
)
from PyQt6.QtWidgets import QApplication, QWidget
from loguru import logger


# ---------------------------------------------------------------------------
# Colores de flechas
# ---------------------------------------------------------------------------

ARROW_BEST_COLOR  = QColor(0, 214, 143, 210)   # Verde brillante, casi opaco
ARROW_ALT_COLOR   = QColor(79, 142, 247, 130)  # Azul semitransparente
ARROW_WIDTH_BEST  = 8
ARROW_WIDTH_ALT   = 4
ARROW_HEAD_SIZE   = 20


# ---------------------------------------------------------------------------
# Clase Overlay
# ---------------------------------------------------------------------------

class ArrowOverlay(QWidget):
    """
    Ventana transparente fullscreen para dibujar flechas sobre el tablero.

    Diseñada para superponerse a la pantalla sin interceptar eventos de ratón.
    Las flechas se dibujan desde la casilla origen a la casilla destino
    usando las coordenadas de píxel del tablero en pantalla.

    Args:
        board_region: Dict {left, top, width, height} del tablero en pantalla.
        opacity: Opacidad global de las flechas (0.0–1.0). Default: 0.75.
    """

    def __init__(
        self,
        board_region: Optional[Dict] = None,
        opacity: float = 0.75,
        parent=None,
    ) -> None:
        super().__init__(parent)

        self._board_region = board_region
        self._opacity = opacity
        self._arrows: List[Dict] = []  # Lista de flechas a dibujar

        self._setup_window()

    def _setup_window(self) -> None:
        """Configura la ventana como overlay transparente click-through."""
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool |
            Qt.WindowType.WindowTransparentForInput |
            Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setWindowOpacity(self._opacity)

        # Tamaño: pantalla completa
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.geometry()
            self.setGeometry(geo)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def set_board_region(self, region: Dict) -> None:
        """
        Actualiza la región del tablero en pantalla.

        Args:
            region: Dict {left, top, width, height} en píxeles de pantalla.
        """
        self._board_region = region

    def draw_moves(self, moves, board_region: Optional[Dict] = None) -> None:
        """
        Actualiza las flechas a dibujar desde la lista de jugadas.

        Args:
            moves: Lista de MoveResult del pipeline.
            board_region: Región del tablero (opcional, sobreescribe la guardada).
        """
        if board_region:
            self._board_region = board_region

        self._arrows = []
        for i, move in enumerate(moves[:3]):  # Máximo 3 flechas
            arrow = {
                "from_sq": move.from_sq,
                "to_sq": move.to_sq,
                "is_best": (i == 0),
            }
            self._arrows.append(arrow)

        self.update()  # Forzar repintado

    def clear(self) -> None:
        """Elimina todas las flechas del overlay."""
        self._arrows = []
        self.update()

    # ------------------------------------------------------------------
    # Pintado
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        if not self._board_region or not self._arrows:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        for arrow_data in self._arrows:
            try:
                from_sq = arrow_data["from_sq"]
                to_sq = arrow_data["to_sq"]
                is_best = arrow_data["is_best"]

                from_px = self._square_to_pixel(from_sq)
                to_px = self._square_to_pixel(to_sq)

                if from_px and to_px:
                    color = ARROW_BEST_COLOR if is_best else ARROW_ALT_COLOR
                    width = ARROW_WIDTH_BEST if is_best else ARROW_WIDTH_ALT
                    self._draw_arrow(painter, from_px, to_px, color, width)
            except Exception as exc:
                logger.debug(f"ArrowOverlay: error dibujando flecha: {exc}")

        painter.end()

    def _square_to_pixel(self, square: str) -> Optional[Tuple[float, float]]:
        """
        Convierte una casilla algebraica a coordenadas de píxel del centro.

        Args:
            square: Casilla en notación algebraica (ej. "e4").

        Returns:
            Tupla (x, y) en píxeles de pantalla, o None si falla.
        """
        if not self._board_region or len(square) < 2:
            return None

        region = self._board_region
        bx = region["left"]
        by = region["top"]
        bw = region["width"]
        bh = region["height"]

        cell_w = bw / 8
        cell_h = bh / 8

        file_char = square[0].lower()
        rank_char = square[1]

        file_idx = ord(file_char) - ord("a")   # 0–7 (a=0, h=7)
        rank_idx = int(rank_char) - 1           # 0–7 (rank1=0, rank8=7)

        # Asumiendo perspectiva blancas abajo (rank8 arriba, rank1 abajo)
        col = file_idx
        row = 7 - rank_idx

        cx = bx + col * cell_w + cell_w / 2
        cy = by + row * cell_h + cell_h / 2
        return (cx, cy)

    def _draw_arrow(
        self,
        painter: QPainter,
        from_pt: Tuple[float, float],
        to_pt: Tuple[float, float],
        color: QColor,
        width: int,
    ) -> None:
        """
        Dibuja una flecha desde from_pt hasta to_pt.

        Args:
            painter: QPainter activo.
            from_pt: Punto origen (x, y).
            to_pt: Punto destino (x, y).
            color: QColor de la flecha.
            width: Ancho de la línea en píxeles.
        """
        fx, fy = from_pt
        tx, ty = to_pt

        # Vector dirección
        dx = tx - fx
        dy = ty - fy
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1:
            return

        # Acortar la línea para que no llegue al borde de la casilla destino
        shorten = ARROW_HEAD_SIZE * 0.8
        ratio = (length - shorten) / length
        ex = fx + dx * ratio
        ey = fy + dy * ratio

        # Dibujar línea
        pen = QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(fx, fy), QPointF(ex, ey))

        # Dibujar cabeza de flecha (triángulo)
        angle = math.atan2(dy, dx)
        head_size = ARROW_HEAD_SIZE

        # Puntos del triángulo
        p1 = QPointF(tx, ty)
        p2 = QPointF(
            tx - head_size * math.cos(angle - math.pi / 6),
            ty - head_size * math.sin(angle - math.pi / 6),
        )
        p3 = QPointF(
            tx - head_size * math.cos(angle + math.pi / 6),
            ty - head_size * math.sin(angle + math.pi / 6),
        )

        triangle = QPolygonF([p1, p2, p3])
        path = QPainterPath()
        path.addPolygon(triangle)
        path.closeSubpath()

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(path)
