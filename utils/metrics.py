"""
utils/metrics.py — Métricas de rendimiento del pipeline

Registra y expone métricas en tiempo real: FPS de captura, latencia
de detección, latencia de Stockfish y latencia end-to-end del pipeline.

Las métricas se calculan como medias móviles y se exportan a CSV
para análisis académico.
"""

from __future__ import annotations

import csv
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

from loguru import logger


class MetricsTracker:
    """
    Registra métricas de rendimiento del pipeline en tiempo real.

    Mantiene ventanas deslizantes para calcular medias móviles de:
      - FPS de captura (frames/segundo procesados).
      - Latencia de detección (ms).
      - Latencia de análisis Stockfish (ms).
      - Latencia end-to-end (ms, desde captura hasta resultado en HUD).

    Args:
        window_size: Número de muestras para la media móvil. Default: 30.
        csv_path: Ruta del archivo CSV de exportación. None para deshabilitar.
        csv_interval: Intervalo en segundos para escribir en CSV. Default: 5.0.

    Example:
        >>> tracker = MetricsTracker(csv_path="logs/metrics.csv")
        >>> tracker.start()
        >>> tracker.record_capture_fps(28.5)
        >>> tracker.record_detection_latency(85.2)
        >>> snapshot = tracker.snapshot()
    """

    def __init__(
        self,
        window_size: int = 30,
        csv_path: Optional[str] = None,
        csv_interval: float = 5.0,
    ) -> None:
        self._window = window_size
        self._csv_path = Path(csv_path) if csv_path else None
        self._csv_interval = csv_interval

        self._fps_window: deque = deque(maxlen=window_size)
        self._detect_window: deque = deque(maxlen=window_size)
        self._engine_window: deque = deque(maxlen=window_size)
        self._e2e_window: deque = deque(maxlen=window_size)
        self._fen_accuracy_samples: list = []

        self._lock = threading.RLock()
        self._last_frame_time: Optional[float] = None
        self._total_frames = 0
        self._start_time = time.monotonic()

        self._csv_thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        """Inicia el hilo de exportación CSV si se configuró ruta."""
        self._running = True
        if self._csv_path:
            self._csv_path.parent.mkdir(parents=True, exist_ok=True)
            self._csv_thread = threading.Thread(
                target=self._csv_export_loop, daemon=True, name="MetricsCSV"
            )
            self._csv_thread.start()
            logger.info(f"MetricsTracker: exportando a {self._csv_path}")

    def stop(self) -> None:
        """Detiene la exportación CSV."""
        self._running = False

    # ------------------------------------------------------------------
    # Registro de métricas
    # ------------------------------------------------------------------

    def record_frame(self) -> None:
        """
        Registra la llegada de un nuevo frame para calcular FPS.
        Debe llamarse cada vez que el hilo de captura produce un frame.
        """
        now = time.monotonic()
        with self._lock:
            if self._last_frame_time is not None:
                delta = now - self._last_frame_time
                if delta > 0:
                    self._fps_window.append(1.0 / delta)
            self._last_frame_time = now
            self._total_frames += 1

    def record_detection_latency(self, ms: float) -> None:
        """
        Registra la latencia del bloque de detección.

        Args:
            ms: Tiempo de detección en milisegundos.
        """
        with self._lock:
            self._detect_window.append(ms)

    def record_engine_latency(self, ms: float) -> None:
        """
        Registra la latencia del motor Stockfish.

        Args:
            ms: Tiempo de análisis del motor en milisegundos.
        """
        with self._lock:
            self._engine_window.append(ms)

    def record_e2e_latency(self, ms: float) -> None:
        """
        Registra la latencia end-to-end del pipeline completo.

        Args:
            ms: Tiempo total desde captura hasta jugada mostrada, en ms.
        """
        with self._lock:
            self._e2e_window.append(ms)

    def record_fen_accuracy(self, correct: bool) -> None:
        """
        Registra una muestra de precisión de FEN para análisis académico.

        Args:
            correct: True si el FEN generado coincide con el FEN real anotado.
        """
        with self._lock:
            self._fen_accuracy_samples.append(1 if correct else 0)

    # ------------------------------------------------------------------
    # Consulta de métricas
    # ------------------------------------------------------------------

    def snapshot(self) -> dict:
        """
        Devuelve un snapshot de todas las métricas actuales.

        Returns:
            Dict con:
              - fps: float — FPS medio de captura.
              - detect_ms: float — latencia media de detección (ms).
              - engine_ms: float — latencia media de Stockfish (ms).
              - e2e_ms: float — latencia media end-to-end (ms).
              - total_frames: int — frames procesados desde el inicio.
              - uptime_s: float — segundos de ejecución.
              - fen_accuracy: float | None — precisión FEN (0–1) o None.
        """
        with self._lock:
            fps = _mean(self._fps_window)
            detect = _mean(self._detect_window)
            engine = _mean(self._engine_window)
            e2e = _mean(self._e2e_window)
            acc = _mean(self._fen_accuracy_samples) if self._fen_accuracy_samples else None
            return {
                "fps": fps,
                "detect_ms": detect,
                "engine_ms": engine,
                "e2e_ms": e2e,
                "total_frames": self._total_frames,
                "uptime_s": time.monotonic() - self._start_time,
                "fen_accuracy": acc,
            }

    def format_hud(self) -> str:
        """
        Devuelve una cadena de texto compacta para mostrar en el HUD.

        Returns:
            String formateado, ej. "FPS: 28.3 | Det: 85ms | E2E: 612ms"
        """
        s = self.snapshot()
        fps_str = f"{s['fps']:.1f}" if s["fps"] else "—"
        det_str = f"{s['detect_ms']:.0f}ms" if s["detect_ms"] else "—"
        e2e_str = f"{s['e2e_ms']:.0f}ms" if s["e2e_ms"] else "—"
        return f"FPS: {fps_str} | Det: {det_str} | E2E: {e2e_str}"

    # ------------------------------------------------------------------
    # Exportación CSV
    # ------------------------------------------------------------------

    def _csv_export_loop(self) -> None:
        """Escribe métricas al CSV cada ``_csv_interval`` segundos."""
        write_header = not self._csv_path.exists()
        while self._running:
            time.sleep(self._csv_interval)
            try:
                s = self.snapshot()
                with open(self._csv_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(s.keys()))
                    if write_header:
                        writer.writeheader()
                        write_header = False
                    writer.writerow(s)
            except Exception as exc:
                logger.error(f"MetricsTracker: error al escribir CSV: {exc}")


def _mean(data) -> Optional[float]:
    """Media de una secuencia, o None si está vacía."""
    if not data:
        return None
    return sum(data) / len(data)
