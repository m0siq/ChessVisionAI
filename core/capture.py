"""
core/capture.py — Bloque 0: Fuente de Entrada

Provee dos fuentes de captura intercambiables:
  - ScreenCapture: captura de región de pantalla con mss (<10ms/frame).
  - WebcamCapture: captura de cámara física con OpenCV a 30 FPS.

Ambas clases heredan de CaptureSource y producen numpy arrays RGB
normalizados a 800×800 píxeles.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Optional, Tuple

import cv2
import mss
import numpy as np
from loguru import logger


# ---------------------------------------------------------------------------
# Interfaz base
# ---------------------------------------------------------------------------

class CaptureSource(ABC):
    """Interfaz abstracta para fuentes de captura de imagen."""

    @abstractmethod
    def get_frame(self) -> Optional[np.ndarray]:
        """Captura y devuelve un frame RGB de 800×800px, o None si falla."""

    @abstractmethod
    def stop(self) -> None:
        """Libera los recursos asociados a la fuente."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Nombre identificador de la fuente."""


# ---------------------------------------------------------------------------
# Captura de pantalla
# ---------------------------------------------------------------------------

class ScreenCapture(CaptureSource):
    """
    Captura una región de la pantalla usando mss (baja latencia, <10ms).

    Args:
        region: Diccionario mss con keys {left, top, width, height},
                o None para auto-detección mediante auto_detect_board().
        monitor_index: Índice del monitor (1-indexed). Default: 1 (primario).
    """

    OUTPUT_SIZE = 800

    def __init__(
        self,
        region: Optional[dict] = None,
        monitor_index: int = 1,
    ) -> None:
        self._region = region
        self._monitor_index = monitor_index
        self._sct: Optional[mss.mss] = None
        self._lock = threading.Lock()
        self._last_autodetect_time: float = 0.0
        self._autodetect_cooldown: float = 5.0  # Segundos entre intentos

    @property
    def name(self) -> str:
        return "ScreenCapture"

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Captura el frame actual de la región configurada.

        Returns:
            Array numpy uint8 RGB de shape (800, 800, 3), o None si
            la región no está configurada o ocurre un error.
        """
        if self._region is None:
            # Evitar re-intentar auto-detección demasiado frecuentemente
            now = time.monotonic()
            if now - self._last_autodetect_time < self._autodetect_cooldown:
                return None
            self._last_autodetect_time = now
            logger.debug("ScreenCapture: intentando auto-deteccion de tablero...")
            self._region = self.auto_detect_board()
            if self._region is None:
                return None

        try:
            with self._lock:
                if self._sct is None:
                    self._sct = mss.mss()
                screenshot = self._sct.grab(self._region)
            # mss devuelve BGRA; convertir a RGB
            frame_bgra = np.array(screenshot)
            frame_rgb = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2RGB)
            return cv2.resize(frame_rgb, (self.OUTPUT_SIZE, self.OUTPUT_SIZE),
                              interpolation=cv2.INTER_LINEAR)
        except Exception as exc:
            logger.error(f"ScreenCapture.get_frame falló: {exc}")
            return None

    def set_region(self, region: dict) -> None:
        """
        Configura la región de captura manualmente.

        Args:
            region: Dict con keys {left, top, width, height} en píxeles.
        """
        self._region = region
        logger.info(f"ScreenCapture: región establecida en {region}")

    def get_full_screenshot(self) -> Optional[np.ndarray]:
        """Captura la pantalla completa para análisis de detección."""
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[self._monitor_index]
                screenshot = sct.grab(monitor)
            frame_bgra = np.array(screenshot)
            return cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2RGB)
        except Exception as exc:
            logger.error(f"ScreenCapture.get_full_screenshot falló: {exc}")
            return None

    def auto_detect_board(self) -> Optional[dict]:
        """
        Detecta automáticamente el tablero de ajedrez en pantalla.

        Estrategia:
          1. Captura pantalla completa.
          2. Convierte a escala de grises.
          3. Aplica detección de bordes Canny.
          4. Encuentra contornos y filtra por:
             - Área > 10% de la pantalla.
             - Ratio de aspecto próximo a 1:1 (cuadrado).
          5. Selecciona el contorno cuadrado más grande.

        Returns:
            Dict {left, top, width, height} o None si no se encuentra.
        """
        logger.debug("ScreenCapture: buscando tablero automaticamente...")
        full = self.get_full_screenshot()
        if full is None:
            return None

        gray = cv2.cvtColor(full, cv2.COLOR_RGB2GRAY)
        # Normalizar iluminación
        gray = cv2.equalizeHist(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h_screen, w_screen = full.shape[:2]
        min_area = w_screen * h_screen * 0.05  # al menos 5% de la pantalla
        best = None
        best_area = 0

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area < min_area:
                continue
            # Verificar que sea aproximadamente cuadrado (ratio entre 0.8 y 1.2)
            ratio = w / h if h > 0 else 0
            if not (0.80 <= ratio <= 1.20):
                continue
            if area > best_area:
                best_area = area
                best = {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}

        if best:
            logger.info(f"ScreenCapture: tablero detectado en {best}")
        else:
            logger.warning("ScreenCapture: no se encontró tablero. Usa set_region() manualmente.")
        return best

    def stop(self) -> None:
        """Libera el contexto mss."""
        with self._lock:
            if self._sct:
                self._sct.close()
                self._sct = None


# ---------------------------------------------------------------------------
# Captura de webcam
# ---------------------------------------------------------------------------

class WebcamCapture(CaptureSource):
    """
    Captura frames de una cámara física con OpenCV en un hilo dedicado.

    Ejecuta la captura a ``fps_target`` FPS. Si el consumidor es más lento,
    los frames intermedios se descartan (siempre se entrega el más reciente).

    Args:
        camera_index: Índice de la cámara (0 = predeterminada).
        fps_target: FPS objetivo de captura. Default: 30.
        apply_perspective: Si True, aplica corrección de perspectiva automática.
    """

    OUTPUT_SIZE = 800

    def __init__(
        self,
        camera_index: int = 0,
        fps_target: int = 30,
        apply_perspective: bool = False,
    ) -> None:
        self._camera_index = camera_index
        self._fps_target = fps_target
        self._apply_perspective = apply_perspective

        self._cap: Optional[cv2.VideoCapture] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._connected = False

    @property
    def name(self) -> str:
        return f"WebcamCapture(cam={self._camera_index})"

    @property
    def is_connected(self) -> bool:
        """Indica si la cámara está activa y recibiendo frames."""
        return self._connected

    def start(self) -> bool:
        """
        Inicia el hilo de captura de webcam.

        Returns:
            True si la cámara se abrió correctamente, False en caso contrario.
        """
        try:
            self._cap = cv2.VideoCapture(self._camera_index)
            if not self._cap.isOpened():
                logger.error(f"WebcamCapture: no se pudo abrir la cámara {self._camera_index}")
                return False

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._cap.set(cv2.CAP_PROP_FPS, self._fps_target)

            self._running = True
            self._connected = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="WebcamThread")
            self._thread.start()
            logger.info(f"WebcamCapture: iniciada en cámara {self._camera_index} @ {self._fps_target} FPS")
            return True
        except Exception as exc:
            logger.error(f"WebcamCapture.start falló: {exc}")
            return False

    def _capture_loop(self) -> None:
        """Bucle de captura en hilo dedicado. Descarta frames si el consumidor es lento."""
        interval = 1.0 / self._fps_target
        while self._running:
            t_start = time.monotonic()
            try:
                ret, frame_bgr = self._cap.read()
                if not ret:
                    logger.warning("WebcamCapture: no se recibió frame. ¿Cámara desconectada?")
                    self._connected = False
                    time.sleep(0.5)
                    continue

                self._connected = True
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                if self._apply_perspective:
                    frame_rgb = self._correct_perspective(frame_rgb)

                resized = cv2.resize(frame_rgb, (self.OUTPUT_SIZE, self.OUTPUT_SIZE),
                                     interpolation=cv2.INTER_LINEAR)

                with self._frame_lock:
                    self._latest_frame = resized

            except Exception as exc:
                logger.error(f"WebcamCapture._capture_loop error: {exc}")
                self._connected = False

            elapsed = time.monotonic() - t_start
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Devuelve el frame más reciente capturado por el hilo de webcam.

        Returns:
            Array numpy uint8 RGB de shape (800, 800, 3), o None si no hay frame.
        """
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _correct_perspective(self, frame: np.ndarray) -> np.ndarray:
        """
        Aplica corrección de perspectiva si el tablero no es completamente cenital.

        Usa detección de contornos para encontrar las cuatro esquinas del tablero
        y aplicar una homografía.

        Args:
            frame: Frame RGB de la cámara.

        Returns:
            Frame con perspectiva corregida, o el frame original si falla.
        """
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)
            edges = cv2.Canny(blurred, 30, 120)

            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return frame

            # Encontrar el contorno cuadrilátero más grande
            largest = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

            if len(approx) != 4:
                return frame

            pts = approx.reshape(4, 2).astype(np.float32)
            # Ordenar puntos: top-left, top-right, bottom-right, bottom-left
            rect = self._order_points(pts)
            dst = np.array([[0, 0], [self.OUTPUT_SIZE - 1, 0],
                             [self.OUTPUT_SIZE - 1, self.OUTPUT_SIZE - 1],
                             [0, self.OUTPUT_SIZE - 1]], dtype=np.float32)

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(frame, M, (self.OUTPUT_SIZE, self.OUTPUT_SIZE))
            return warped
        except Exception as exc:
            logger.debug(f"_correct_perspective falló: {exc}")
            return frame

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Ordena 4 puntos: TL, TR, BR, BL."""
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]   # TL
        rect[2] = pts[np.argmax(s)]   # BR
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # TR
        rect[3] = pts[np.argmax(diff)]  # BL
        return rect

    def stop(self) -> None:
        """Detiene el hilo de captura y libera la cámara."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        self._connected = False
        logger.info("WebcamCapture: detenida.")
