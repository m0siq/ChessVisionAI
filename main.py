"""
main.py — Punto de Entrada Principal de ChessVision AI Assistant

Inicializa la aplicación PyQt6, el pipeline asíncrono de análisis,
el HUD always-on-top, el overlay de flechas y el icono de bandeja.

Uso:
    python main.py                     # Modo pantalla (defecto en config.yaml)
    python main.py --mode webcam       # Modo webcam
    python main.py --select-region     # Seleccionar región del tablero manualmente
    python main.py --no-arrows         # Sin overlay de flechas
    python main.py --depth 20          # Profundidad Stockfish personalizada
    python main.py --config mi_cfg.yaml

Requisitos:
    Ver requirements.txt y README.md para instalación de Stockfish y YOLO.
"""

from __future__ import annotations

import argparse
import io
import os
import sys

# Asegurar que el directorio raíz está en el path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Forzar UTF-8 en stdout/stderr para evitar errores de encoding en Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from loguru import logger
from rich.console import Console
from rich.panel import Panel

console = Console(force_terminal=True)


# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------

def setup_logging(level: str = "INFO") -> None:
    """
    Configura loguru para escritura en consola y archivo.

    Args:
        level: Nivel de logging (DEBUG, INFO, WARNING, ERROR). Default: INFO.
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - {message}",
        colorize=True,
    )
    os.makedirs("logs", exist_ok=True)
    logger.add(
        "logs/chessvision.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parsea los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="ChessVision AI Assistant — Análisis de ajedrez en tiempo real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py                     # Modo pantalla automático
  python main.py --mode webcam       # Detección con webcam y YOLOv8
  python main.py --select-region     # Seleccionar región del tablero manualmente
  python main.py --depth 20 --multipv 5  # Análisis profundo
        """
    )
    parser.add_argument("--config", default="config.yaml",
                        help="Ruta al archivo de configuración YAML (default: config.yaml)")
    parser.add_argument("--mode", choices=["screen", "webcam"],
                        help="Modo de captura. Sobreescribe config.yaml.")
    parser.add_argument("--select-region", action="store_true",
                        help="Seleccionar región del tablero manualmente al arrancar.")
    parser.add_argument("--no-arrows", action="store_true",
                        help="Deshabilitar el overlay de flechas.")
    parser.add_argument("--depth", type=int,
                        help="Profundidad de análisis Stockfish (ej. 15, 20).")
    parser.add_argument("--multipv", type=int,
                        help="Número de jugadas candidatas (default: 3).")
    parser.add_argument("--skill", type=int,
                        help="Nivel de habilidad Stockfish 0–20 (default: 20).")
    parser.add_argument("--no-tray", action="store_true",
                        help="No mostrar icono en la bandeja del sistema.")
    parser.add_argument("--debug", action="store_true",
                        help="Activar modo debug (logging detallado).")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Banner de inicio
# ---------------------------------------------------------------------------

def print_banner() -> None:
    """Muestra el banner de bienvenida en consola."""
    try:
        console.print(Panel.fit(
            "[bold green]ChessVision AI Assistant[/bold green]\n"
            "[dim]Analisis de ajedrez en tiempo real con Stockfish y YOLOv8[/dim]\n\n"
            "[cyan]Proyecto de Master en IA & Big Data[/cyan]",
            border_style="green",
            padding=(1, 4),
        ))
    except (UnicodeEncodeError, UnicodeDecodeError):
        print("=== ChessVision AI Assistant ===")
        print("Analisis de ajedrez en tiempo real")


# ---------------------------------------------------------------------------
# Aplicación principal
# ---------------------------------------------------------------------------

def main() -> int:
    """
    Punto de entrada principal. Inicializa y ejecuta la aplicación.

    Returns:
        Código de salida (0 = éxito, 1 = error).
    """
    args = parse_args()
    setup_logging("DEBUG" if args.debug else "INFO")
    print_banner()

    # ------------------------------------------------------------------
    # Cargar configuración
    # ------------------------------------------------------------------
    from core.pipeline import load_config
    config = load_config(args.config)

    # Sobreescribir con argumentos CLI
    if args.mode:
        config["mode"] = args.mode
    if args.depth:
        config.setdefault("stockfish", {})["depth"] = args.depth
    if args.multipv:
        config.setdefault("stockfish", {})["multipv"] = args.multipv
    if args.skill is not None:
        config.setdefault("stockfish", {})["skill_level"] = args.skill
    if args.no_arrows:
        config.setdefault("ui", {})["show_arrows"] = False

    # ------------------------------------------------------------------
    # Inicializar PyQt6
    # ------------------------------------------------------------------
    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setApplicationName("ChessVision AI")
    app.setApplicationDisplayName("ChessVision AI Assistant")
    app.setQuitOnLastWindowClosed(False)  # Mantener vivo por la bandeja

    # ------------------------------------------------------------------
    # Selección manual de región (si se solicita)
    # ------------------------------------------------------------------
    if args.select_region:
        _safe_print("[yellow]Abre el tablero de ajedrez y luego selecciona la region.[/yellow]")
        try:
            from utils.board_locator import select_region_interactive
            region = select_region_interactive()
            if region:
                config.setdefault("capture", {})["board_region"] = [
                    region["left"], region["top"], region["width"], region["height"]
                ]
                _safe_print(f"[green]Region seleccionada: {region}[/green]")
            else:
                _safe_print("[yellow]No se selecciono region. Usando auto-deteccion.[/yellow]")
        except Exception as exc:
            logger.error(f"Error en selección manual: {exc}")

    # ------------------------------------------------------------------
    # Crear HUD
    # ------------------------------------------------------------------
    from ui.hud_window import HUDWindow
    hud = HUDWindow(config=config)

    # ------------------------------------------------------------------
    # Crear overlay de flechas
    # ------------------------------------------------------------------
    overlay = None
    if config.get("ui", {}).get("show_arrows", True):
        try:
            from ui.overlay import ArrowOverlay
            opacity = config.get("ui", {}).get("arrow_opacity", 0.75)
            overlay = ArrowOverlay(opacity=opacity)
            overlay.show()
        except Exception as exc:
            logger.warning(f"No se pudo crear el overlay de flechas: {exc}")

    # ------------------------------------------------------------------
    # Callback de resultado del pipeline → actualización del HUD
    # ------------------------------------------------------------------
    def on_pipeline_result(result) -> None:
        """Actualiza el HUD y el overlay en el hilo principal de Qt."""
        try:
            # Usar invokeMethod para thread-safety con Qt
            from PyQt6.QtCore import QMetaObject, Qt as QtCore
            # Actualizar HUD directamente (si estamos en hilo principal)
            hud.update_analysis(result)

            # Actualizar overlay de flechas
            if overlay and result.moves:
                board_region = config.get("capture", {}).get("_detected_region")
                if isinstance(board_region, dict):
                    overlay.draw_moves(result.moves, board_region)
                else:
                    overlay.draw_moves(result.moves)
        except Exception as exc:
            logger.error(f"on_pipeline_result error: {exc}")

    # ------------------------------------------------------------------
    # Inicializar pipeline
    # ------------------------------------------------------------------
    from core.pipeline import RealtimePipeline
    pipeline = RealtimePipeline(config=config, on_result=on_pipeline_result)

    # Callbacks del HUD → pipeline
    def on_mode_toggle(mode: str) -> None:
        pipeline.set_mode(mode)

    def on_pause_toggle(paused: bool) -> None:
        if paused:
            pipeline.pause()
            if overlay:
                overlay.clear()
        else:
            pipeline.resume()

    hud._on_mode_toggle = on_mode_toggle
    hud._on_pause_toggle = on_pause_toggle

    # ------------------------------------------------------------------
    # Bandeja del sistema
    # ------------------------------------------------------------------
    tray = None
    if not args.no_tray:
        try:
            from ui.tray_icon import TrayIcon
            tray = TrayIcon(
                on_show_hud=lambda: hud.setVisible(not hud.isVisible()),
                on_pause=on_pause_toggle,
                on_mode_toggle=on_mode_toggle,
                on_quit=lambda: _shutdown(pipeline, tray, app),
            )
            tray.show()
            tray.notify("ChessVision AI", "Asistente activo. Abre un tablero de ajedrez.")
        except Exception as exc:
            logger.warning(f"No se pudo crear el icono de bandeja: {exc}")

    # ------------------------------------------------------------------
    # Iniciar pipeline y mostrar HUD
    # ------------------------------------------------------------------
    if not pipeline.start():
        _safe_print("[red]Error al iniciar el pipeline. Revisa los logs.[/red]")
        hud.show_no_board()
    else:
        _safe_print(f"[green]Pipeline iniciado en modo '{config['mode']}'.[/green]")
        if not pipeline.engine.is_ready:
            _safe_print("[yellow]Stockfish no encontrado. Solo visualizacion disponible.[/yellow]")
            hud.show_no_engine()

    hud.show()

    # Conectar cierre de app al shutdown del pipeline
    app.aboutToQuit.connect(lambda: _shutdown(pipeline, tray, None))

    # ------------------------------------------------------------------
    # Event loop de Qt
    # ------------------------------------------------------------------
    try:
        exit_code = app.exec()
    except KeyboardInterrupt:
        _safe_print("\n[yellow]Interrumpido por el usuario.[/yellow]")
        exit_code = 0
    finally:
        _shutdown(pipeline, tray, None)

    return exit_code


def _shutdown(pipeline, tray, app) -> None:
    """Cierre limpio de todos los componentes."""
    logger.info("Cerrando ChessVision AI...")
    try:
        pipeline.stop()
    except Exception as exc:
        logger.error(f"Error al detener pipeline: {exc}")
    if tray:
        try:
            tray.hide()
        except Exception:
            pass
    if app:
        try:
            app.quit()
        except Exception:
            pass
    _safe_print("[green]ChessVision AI cerrado.[/green]")


def _safe_print(msg: str) -> None:
    """Imprime un mensaje Rich con fallback seguro si falla el encoding."""
    try:
        console.print(msg)
    except (UnicodeEncodeError, UnicodeDecodeError, OSError):
        # Fallback: limpiar tags Rich e imprimir texto plano
        import re
        plain = re.sub(r"\[.*?\]", "", msg)
        print(plain)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
