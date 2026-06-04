"""
core/detection_screen.py — Bloque 1a: Detección en Tablero Digital

Detecta piezas de ajedrez en una imagen de tablero digital (chess.com,
lichess, etc.) mediante dos estrategias complementarias:

  1. Template matching con sprites PNG pre-procesados por tema visual.
  2. Detector genérico por análisis de color/luminosidad de cada celda
     (funciona sin templates, solo con la estructura de la imagen).

Función principal: detect_pieces_screen()
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BOARD_SIZE = 800              # Resolución de entrada (normalizada por capture.py)
CELL_SIZE = BOARD_SIZE // 8   # 100px por casilla

# Mapeo de nombres de archivo a código de pieza FEN
PIECE_FILENAME_MAP: Dict[str, str] = {
    "white-king":   "K", "white-queen":  "Q", "white-rook":   "R",
    "white-bishop": "B", "white-knight": "N", "white-pawn":   "P",
    "black-king":   "k", "black-queen":  "q", "black-rook":   "r",
    "black-bishop": "b", "black-knight": "n", "black-pawn":   "p",
}

ASSETS_DIR = Path(__file__).parent.parent / "assets" / "pieces"


# ---------------------------------------------------------------------------
# Carga de templates
# ---------------------------------------------------------------------------

def load_templates(theme: str = "generic") -> Dict[str, np.ndarray]:
    """
    Carga los sprites de piezas del tema indicado y los redimensiona a CELL_SIZE.

    Los templates deben estar en ``assets/pieces/<theme>/`` con nombres como
    ``white-king.png``, ``black-pawn.png``, etc.

    Args:
        theme: Nombre del tema. "chess_com" | "lichess" | "generic".
               Si el tema no existe o no tiene sprites, devuelve dict vacío.

    Returns:
        Dict mapeando nombre de pieza → array BGRA/RGB del sprite.

    Example:
        >>> templates = load_templates("chess_com")
        >>> "white-king" in templates
        True
    """
    theme_dir = ASSETS_DIR / theme
    templates: Dict[str, np.ndarray] = {}

    if not theme_dir.exists():
        logger.warning(f"Templates: directorio {theme_dir} no encontrado. Usando modo genérico.")
        return templates

    for piece_name in PIECE_FILENAME_MAP:
        for ext in (".png", ".jpg", ".svg"):
            img_path = theme_dir / f"{piece_name}{ext}"
            if img_path.exists():
                img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    img_resized = cv2.resize(img, (CELL_SIZE, CELL_SIZE),
                                             interpolation=cv2.INTER_AREA)
                    templates[piece_name] = img_resized
                    break
        else:
            logger.debug(f"Templates: sprite no encontrado para {piece_name} en tema {theme!r}")

    logger.info(f"Templates: cargados {len(templates)}/{len(PIECE_FILENAME_MAP)} sprites para tema '{theme}'")
    return templates


# ---------------------------------------------------------------------------
# Detección principal
# ---------------------------------------------------------------------------

def detect_pieces_screen(
    board_img: np.ndarray,
    templates: Dict[str, np.ndarray],
    threshold: float = 0.75,
    perspective: str = "white",
) -> List[Dict]:
    """
    Detecta las piezas en un tablero digital dado su imagen y los templates.

    Divide la imagen en una cuadrícula 8×8 y, para cada celda:
      - Si hay templates disponibles: aplica template matching.
      - Si no hay templates o el score es bajo: aplica detector genérico.

    Args:
        board_img: Array numpy RGB 800×800 del tablero recortado.
        templates: Dict de templates cargados con ``load_templates()``.
        threshold: Score mínimo de correlación para template matching (0–1).
                   Default: 0.75.
        perspective: "white" si las blancas están abajo, "black" si están arriba.

    Returns:
        Lista de dicts: [{"pieza": "white-rook", "casilla": "a1"}, ...]
        Las celdas vacías no se incluyen en la lista.

    Example:
        >>> templates = load_templates("generic")
        >>> detections = detect_pieces_screen(board_img, templates)
        >>> detections[0]
        {'pieza': 'white-rook', 'casilla': 'a1'}
    """
    if board_img.shape[:2] != (BOARD_SIZE, BOARD_SIZE):
        board_img = cv2.resize(board_img, (BOARD_SIZE, BOARD_SIZE))

    detections: List[Dict] = []
    use_templates = bool(templates)

    for row in range(8):
        for col in range(8):
            y1, y2 = row * CELL_SIZE, (row + 1) * CELL_SIZE
            x1, x2 = col * CELL_SIZE, (col + 1) * CELL_SIZE
            cell = board_img[y1:y2, x1:x2]

            square = _cell_to_square(row, col, perspective)

            piece = None
            if use_templates:
                piece = _match_template(cell, templates, threshold)

            if piece is None:
                piece = _detect_generic(cell, row, col)

            if piece:
                detections.append({"pieza": piece, "casilla": square})

    logger.debug(f"detect_pieces_screen: {len(detections)} piezas detectadas")
    return detections


def detect_orientation(board_img: np.ndarray, templates: Dict[str, np.ndarray]) -> str:
    """
    Intenta inferir si el tablero muestra las blancas abajo o arriba.

    Estrategia: compara el color medio de las piezas en la fila 0 (top)
    vs la fila 7 (bottom) — la fila con más luminosidad suele contener piezas blancas.

    Args:
        board_img: Array numpy RGB 800×800.
        templates: Templates cargados (pueden estar vacíos).

    Returns:
        "white" si las blancas están abajo, "black" si están arriba.
    """
    top_row_mean = board_img[:CELL_SIZE, :, :].mean()
    bot_row_mean = board_img[7 * CELL_SIZE:, :, :].mean()

    if bot_row_mean > top_row_mean:
        return "white"   # fila inferior más clara = piezas blancas abajo
    return "black"


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _cell_to_square(row: int, col: int, perspective: str) -> str:
    """
    Convierte coordenadas de celda (row, col) a notación de casilla (ej. "e4").

    Args:
        row: Índice de fila (0 = arriba, 7 = abajo).
        col: Índice de columna (0 = izquierda, 7 = derecha).
        perspective: "white" (blancas abajo) o "black" (blancas arriba).

    Returns:
        String de casilla algebraica, ej. "a8", "h1".
    """
    if perspective == "white":
        file_idx = col          # columna 0 → archivo 'a'
        rank_idx = 7 - row      # fila 0 → rango 8
    else:
        file_idx = 7 - col
        rank_idx = row

    file_char = chr(ord("a") + file_idx)
    rank_char = str(rank_idx + 1)
    return file_char + rank_char


def _match_template(
    cell: np.ndarray,
    templates: Dict[str, np.ndarray],
    threshold: float,
) -> Optional[str]:
    """
    Aplica template matching para identificar la pieza en una celda.

    Args:
        cell: Imagen RGB 100×100 de la celda.
        templates: Templates pre-cargados.
        threshold: Score mínimo de correlación.

    Returns:
        Nombre de la pieza (ej. "white-rook") o None si no hay coincidencia.
    """
    cell_gray = cv2.cvtColor(cell, cv2.COLOR_RGB2GRAY)
    best_score = -1.0
    best_piece = None

    for piece_name, tmpl in templates.items():
        # Convertir template a escala de grises si es necesario
        if tmpl.ndim == 3:
            if tmpl.shape[2] == 4:
                tmpl_gray = cv2.cvtColor(tmpl, cv2.COLOR_BGRA2GRAY)
            else:
                tmpl_gray = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
        else:
            tmpl_gray = tmpl

        try:
            result = cv2.matchTemplate(cell_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = max_val
                best_piece = piece_name
        except cv2.error:
            continue

    if best_score >= threshold:
        return best_piece
    return None


def _detect_generic(cell: np.ndarray, row: int, col: int) -> Optional[str]:
    """
    Detector genérico basado en luminosidad y saturación de color.

    Determina si la celda contiene una pieza y, si es así, si es blanca o negra.
    No distingue el tipo de pieza (limitación del modo genérico).

    Estrategia:
      1. Calcula el color de fondo esperado (claro/oscuro según posición).
      2. Extrae el centro de la celda (zona de la pieza).
      3. Si la diferencia de luminosidad entre centro y fondo es significativa,
         asume que hay una pieza y la clasifica por color.

    Args:
        cell: Array RGB 100×100 de la celda.
        row: Fila (0–7).
        col: Columna (0–7).

    Returns:
        Nombre de pieza genérico (ej. "white-pawn", "black-pawn") o None.

    Note:
        Este detector no puede distinguir tipos de piezas (rey, dama, etc.),
        solo color. Útil como fallback cuando no hay templates disponibles.
    """
    hsv = cv2.cvtColor(cell, cv2.COLOR_RGB2HSV)
    h_ch, w_ch = cell.shape[:2]

    # Centro de la celda (60% central)
    margin = int(h_ch * 0.2)
    center = hsv[margin:-margin, margin:-margin]

    # Esquinas (fondo del tablero)
    corner_size = int(h_ch * 0.15)
    corners = np.concatenate([
        hsv[:corner_size, :corner_size].reshape(-1, 3),
        hsv[:corner_size, -corner_size:].reshape(-1, 3),
        hsv[-corner_size:, :corner_size].reshape(-1, 3),
        hsv[-corner_size:, -corner_size:].reshape(-1, 3),
    ], axis=0)

    center_val = float(center[:, :, 2].mean())   # Value (luminosidad)
    bg_val = float(corners[:, 2].mean())

    diff = abs(center_val - bg_val)

    # Si la diferencia de luminosidad es pequeña, la celda está vacía
    if diff < 25:
        return None

    # Determinar color de la pieza por luminosidad del centro
    if center_val > 140:
        return "white-pawn"   # placeholder — tipo desconocido en modo genérico
    else:
        return "black-pawn"
