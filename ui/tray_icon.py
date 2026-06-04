"""
ui/tray_icon.py — Icono en bandeja del sistema

Proporciona un QSystemTrayIcon con menú contextual para:
  - Mostrar/Ocultar el HUD.
  - Iniciar/Pausar el análisis.
  - Cambiar entre modo pantalla y webcam.
  - Salir de la aplicación.
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtGui import QAction, QIcon, QPixmap, QColor, QPainter
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon
from PyQt6.QtCore import Qt
from loguru import logger


def _create_chess_icon(size: int = 32) -> QIcon:
    """
    Crea un icono de ajedrez en memoria (sin archivos externos).

    Dibuja un peón estilizado sobre fondo verde oscuro.

    Args:
        size: Tamaño del icono en píxeles.

    Returns:
        QIcon con el icono generado.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # Fondo circular verde
    painter.setBrush(QColor("#00D68F"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(2, 2, size - 4, size - 4)

    # Símbolo ♟
    painter.setPen(QColor("#0F1117"))
    font = painter.font()
    font.setPixelSize(size - 10)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "♟")

    painter.end()
    return QIcon(pixmap)


class TrayIcon(QSystemTrayIcon):
    """
    Icono en bandeja del sistema con menú contextual.

    Args:
        on_show_hud: Callback para mostrar/ocultar el HUD.
        on_pause: Callback para pausar/reanudar el análisis.
        on_mode_toggle: Callback para cambiar de modo.
        on_quit: Callback para salir de la aplicación.

    Example:
        >>> tray = TrayIcon(
        ...     on_show_hud=hud.show,
        ...     on_quit=app.quit,
        ... )
        >>> tray.show()
    """

    def __init__(
        self,
        on_show_hud: Optional[Callable] = None,
        on_pause: Optional[Callable[[bool], None]] = None,
        on_mode_toggle: Optional[Callable[[str], None]] = None,
        on_quit: Optional[Callable] = None,
        parent=None,
    ) -> None:
        icon = _create_chess_icon(32)
        super().__init__(icon, parent)

        self._on_show_hud = on_show_hud
        self._on_pause = on_pause
        self._on_mode_toggle = on_mode_toggle
        self._on_quit = on_quit

        self._paused = False
        self._hud_visible = True
        self._current_mode = "screen"

        self._build_menu()
        self.setToolTip("ChessVision AI Assistant")
        self.activated.connect(self._on_activated)

    def _build_menu(self) -> None:
        """Construye el menú contextual de la bandeja."""
        menu = QMenu()
        menu.setStyleSheet("""
            QMenu {
                background: #1A1D27;
                color: #EAEAEA;
                border: 1px solid #2A2D3A;
                border-radius: 8px;
                padding: 4px;
                font-size: 13px;
            }
            QMenu::item {
                padding: 8px 20px;
                border-radius: 6px;
            }
            QMenu::item:selected {
                background: #2A2D3A;
            }
            QMenu::separator {
                height: 1px;
                background: #2A2D3A;
                margin: 4px 8px;
            }
        """)

        # Título (no clickable)
        title_action = QAction("♟ ChessVision AI", menu)
        title_action.setEnabled(False)
        menu.addAction(title_action)
        menu.addSeparator()

        # Mostrar/Ocultar HUD
        self._show_action = QAction("👁 Ocultar HUD", menu)
        self._show_action.triggered.connect(self._toggle_hud)
        menu.addAction(self._show_action)

        # Pausar/Reanudar
        self._pause_action = QAction("⏸ Pausar análisis", menu)
        self._pause_action.triggered.connect(self._toggle_pause)
        menu.addAction(self._pause_action)

        menu.addSeparator()

        # Cambiar modo
        self._mode_action = QAction("📷 Cambiar a Webcam", menu)
        self._mode_action.triggered.connect(self._toggle_mode)
        menu.addAction(self._mode_action)

        menu.addSeparator()

        # Salir
        quit_action = QAction("✕ Salir", menu)
        quit_action.triggered.connect(self._quit)
        menu.addAction(quit_action)

        self.setContextMenu(menu)

    # ------------------------------------------------------------------
    # Acciones
    # ------------------------------------------------------------------

    def _toggle_hud(self) -> None:
        """Alterna la visibilidad del HUD."""
        self._hud_visible = not self._hud_visible
        self._show_action.setText("👁 Mostrar HUD" if not self._hud_visible else "👁 Ocultar HUD")
        if self._on_show_hud:
            self._on_show_hud()

    def _toggle_pause(self) -> None:
        """Alterna pausa/reanudación del análisis."""
        self._paused = not self._paused
        self._pause_action.setText(
            "▶ Reanudar análisis" if self._paused else "⏸ Pausar análisis"
        )
        if self._on_pause:
            self._on_pause(self._paused)

    def _toggle_mode(self) -> None:
        """Cambia entre modo pantalla y webcam."""
        if self._current_mode == "screen":
            self._current_mode = "webcam"
            self._mode_action.setText("🖥 Cambiar a Pantalla")
        else:
            self._current_mode = "screen"
            self._mode_action.setText("📷 Cambiar a Webcam")

        if self._on_mode_toggle:
            self._on_mode_toggle(self._current_mode)

    def _quit(self) -> None:
        """Sale de la aplicación."""
        if self._on_quit:
            self._on_quit()
        else:
            QApplication.quit()

    def _on_activated(self, reason) -> None:
        """Doble clic en el icono de bandeja: mostrar/ocultar HUD."""
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._toggle_hud()

    # ------------------------------------------------------------------
    # Notificaciones
    # ------------------------------------------------------------------

    def notify(self, title: str, message: str) -> None:
        """
        Muestra una notificación de burbuja desde la bandeja.

        Args:
            title: Título de la notificación.
            message: Texto del mensaje.
        """
        self.showMessage(
            title,
            message,
            QSystemTrayIcon.MessageIcon.Information,
            3000,  # 3 segundos
        )
