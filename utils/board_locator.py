"""
utils/board_locator.py — Auto-localización del tablero en pantalla

Detecta automáticamente la posición y tamaño del tablero de ajedrez
en una captura de pantalla completa mediante análisis de patrones
de cuadrícula ajedrezada.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from loguru import logger


def auto_locate_board(screenshot: np.ndarray) -> Optional[dict]:
    """
    Detecta el tablero de ajedrez en una imagen de pantalla completa.

    Combina dos estrategias complementarias:
      1. Detección de patrón ajedrezado (cuadros alternos claros/oscuros).
      2. Detección de contorno cuadrado grande vía Canny + findContours.

    Args:
        screenshot: Array numpy RGB de la pantalla completa.

    Returns:
        Dict {left, top, width, height} en píxeles de pantalla,
        o None si no se detectó ningún tablero.

    Example:
        >>> import mss, numpy as np
        >>> with mss.mss() as sct:
        ...     raw = np.array(sct.grab(sct.monitors[1]))
        ... rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
        >>> region = auto_locate_board(rgb)
        >>> region  # {'left': 300, 'top': 100, 'width': 640, 'height': 640}
    """
    h, w = screenshot.shape[:2]

    # ---------------------------------------------------------------
    # Estrategia 1: patrón de cuadrícula ajedrezada
    # ---------------------------------------------------------------
    result = _locate_by_chessboard_pattern(screenshot)
    if result:
        logger.info(f"board_locator: tablero encontrado por patrón: {result}")
        return result

    # ---------------------------------------------------------------
    # Estrategia 2: contorno cuadrado grande
    # ---------------------------------------------------------------
    result = _locate_by_contour(screenshot)
    if result:
        logger.info(f"board_locator: tablero encontrado por contorno: {result}")
        return result

    logger.warning("board_locator: no se encontró tablero en la pantalla.")
    return None


def _locate_by_chessboard_pattern(img: np.ndarray) -> Optional[dict]:
    """
    Detecta tablero buscando patrones de alternancia de luminosidad.

    Escanea ventanas cuadradas de distintos tamaños en la imagen y evalúa
    si exhiben el patrón característico de cuadros alternos.

    Args:
        img: Imagen RGB.

    Returns:
        Dict {left, top, width, height} o None.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Tamaños de tablero a probar (% del ancho de pantalla)
    sizes = [int(w * f) for f in (0.6, 0.5, 0.4, 0.3)]
    best_score = 0.0
    best_region = None

    for size in sizes:
        step = max(size // 4, 50)
        for y in range(0, h - size, step):
            for x in range(0, w - size, step):
                roi = gray[y : y + size, x : x + size]
                score = _chessboard_score(roi)
                if score > best_score:
                    best_score = score
                    best_region = {"left": x, "top": y, "width": size, "height": size}

    # Umbral empírico: score > 0.45 indica patrón ajedrezado
    if best_score > 0.45:
        return best_region
    return None


def _chessboard_score(roi: np.ndarray) -> float:
    """
    Calcula una puntuación de "similitud a tablero ajedrezado" para una ROI.

    Divide la ROI en una cuadrícula 8×8 y mide la varianza de la luminosidad
    media entre casillas contiguas (alta varianza = patrón ajedrezado).

    Args:
        roi: ROI en escala de grises de shape (N, N).

    Returns:
        Score entre 0.0 y 1.0.
    """
    h, w = roi.shape
    cell_h, cell_w = h // 8, w // 8
    if cell_h < 4 or cell_w < 4:
        return 0.0

    means = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            cell = roi[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            means[r, c] = cell.mean()

    # Patrón alternante: diferencia entre celdas contiguas debe ser alta
    diffs_h = np.abs(np.diff(means, axis=1))
    diffs_v = np.abs(np.diff(means, axis=0))
    mean_diff = (diffs_h.mean() + diffs_v.mean()) / 2.0
    # Normalizar a rango [0, 1] asumiendo diferencia máxima de 128 grises
    return float(min(mean_diff / 128.0, 1.0))


def _locate_by_contour(img: np.ndarray) -> Optional[dict]:
    """
    Detecta tablero buscando el contorno cuadrado más grande en la imagen.

    Args:
        img: Imagen RGB.

    Returns:
        Dict {left, top, width, height} o None.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = img.shape[:2]
    min_area = w_img * h_img * 0.04
    best = None
    best_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < min_area:
            continue
        ratio = w / h if h > 0 else 0
        if not (0.78 <= ratio <= 1.28):
            continue
        if area > best_area:
            best_area = area
            # Usar el lado menor para garantizar cuadrado
            side = min(w, h)
            best = {"left": int(x), "top": int(y), "width": side, "height": side}

    return best


def select_region_interactive() -> Optional[dict]:
    """
    Muestra la pantalla y permite al usuario seleccionar la región del tablero
    mediante clic y arrastre (interfaz OpenCV).

    Returns:
        Dict {left, top, width, height} con la región seleccionada, o None.

    Note:
        Esta función es bloqueante y requiere entorno gráfico disponible.
    """
    import mss

    with mss.mss() as sct:
        monitor = sct.monitors[1]
        raw = np.array(sct.grab(monitor))

    frame_bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    # Escalar para que quepa en pantalla
    scale = 0.6
    preview = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale)

    roi = cv2.selectROI(
        "Selecciona el tablero (Enter para confirmar, Esc para cancelar)",
        preview,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()

    if roi == (0, 0, 0, 0):
        return None

    x, y, w, h = [int(v / scale) for v in roi]
    return {"left": x, "top": y, "width": w, "height": h}
