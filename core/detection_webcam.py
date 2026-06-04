"""
core/detection_webcam.py — Bloque 1b: Detección con YOLOv8 (Tablero Físico)

Detecta y clasifica piezas de ajedrez en imágenes de tableros físicos
capturadas por webcam, usando un modelo YOLOv8 especializado en piezas
de ajedrez (12 clases).

Función principal: detect_pieces_webcam()
Descarga del modelo: ver models/README.md
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger

# YOLOv8 se importa de forma lazy para evitar errores de importación
# cuando el usuario no lo tiene instalado
_YOLO_AVAILABLE = False
_yolo_module = None

try:
    from ultralytics import YOLO as _YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    logger.warning("ultralytics no disponible. Modo webcam requiere: pip install ultralytics")


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

BOARD_SIZE = 800
CELL_SIZE = BOARD_SIZE // 8  # 100px

# 12 clases del modelo especializado
YOLO_CLASSES = [
    "white-king", "white-queen", "white-rook",
    "white-bishop", "white-knight", "white-pawn",
    "black-king", "black-queen", "black-rook",
    "black-bishop", "black-knight", "black-pawn",
]

DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "chess_yolov8.pt"


# ---------------------------------------------------------------------------
# Carga del modelo
# ---------------------------------------------------------------------------

def load_yolo_model(model_path: Optional[str] = None):
    """
    Carga el modelo YOLOv8 de detección de piezas de ajedrez.

    Args:
        model_path: Ruta al archivo .pt del modelo. Si es None, usa la ruta
                    predeterminada (``models/chess_yolov8.pt``).

    Returns:
        Objeto YOLO cargado, o None si el modelo no está disponible.

    Raises:
        FileNotFoundError: Si el archivo .pt no existe (loggea el error,
                           no lanza excepción para no crashear el pipeline).

    Example:
        >>> model = load_yolo_model("models/chess_yolov8.pt")
        >>> model is not None
        True
    """
    if not _YOLO_AVAILABLE:
        logger.error("ultralytics no instalado. Instala con: pip install ultralytics")
        return None

    path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    if not path.exists():
        logger.error(
            f"Modelo YOLOv8 no encontrado en {path}. "
            "Descárgalo desde: https://huggingface.co/spaces/Roboflow/chess-piece-detector "
            "o desde models/README.md"
        )
        return None

    try:
        model = _YOLO(str(path))
        logger.info(f"Modelo YOLOv8 cargado desde {path}")
        return model
    except Exception as exc:
        logger.error(f"Error cargando modelo YOLO: {exc}")
        return None


# ---------------------------------------------------------------------------
# Detección principal
# ---------------------------------------------------------------------------

def detect_pieces_webcam(
    board_img: np.ndarray,
    model,
    confidence: float = 0.50,
    iou_threshold: float = 0.45,
    perspective: str = "white",
) -> List[Dict]:
    """
    Detecta piezas de ajedrez en una imagen de tablero físico usando YOLOv8.

    Args:
        board_img: Array numpy RGB 800×800 del tablero físico.
        model: Modelo YOLOv8 cargado con ``load_yolo_model()``.
        confidence: Umbral mínimo de confianza para aceptar una detección.
                    Default: 0.50.
        iou_threshold: Umbral IoU para NMS (Non-Maximum Suppression).
                       Default: 0.45.
        perspective: "white" si las blancas están abajo, "black" si arriba.

    Returns:
        Lista de dicts:
            [{"pieza": "white-pawn", "casilla": "e4", "confianza": 0.94}, ...]

        Las detecciones con confianza inferior al umbral se descartan.
        Si dos detecciones caen en la misma casilla, se conserva la de mayor
        confianza (conflict resolution).

    Raises:
        No lanza excepciones — errores se loggean y devuelven lista vacía.

    Example:
        >>> model = load_yolo_model()
        >>> dets = detect_pieces_webcam(board_img, model)
        >>> dets[0]
        {'pieza': 'white-pawn', 'casilla': 'e2', 'confianza': 0.93}
    """
    if model is None:
        logger.warning("detect_pieces_webcam: modelo no disponible, devolviendo lista vacía.")
        return []

    if board_img.shape[:2] != (BOARD_SIZE, BOARD_SIZE):
        import cv2
        board_img = cv2.resize(board_img, (BOARD_SIZE, BOARD_SIZE))

    try:
        results = model(
            board_img,
            conf=confidence,
            iou=iou_threshold,
            verbose=False,
        )
    except Exception as exc:
        logger.error(f"detect_pieces_webcam: inferencia YOLO falló: {exc}")
        return []

    raw_detections = _parse_yolo_results(results, perspective)
    resolved = _resolve_conflicts(raw_detections)

    logger.debug(f"detect_pieces_webcam: {len(resolved)} piezas detectadas")
    return resolved


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _parse_yolo_results(results, perspective: str) -> List[Dict]:
    """
    Convierte la salida de YOLOv8 a lista de detecciones estandarizada.

    Args:
        results: Resultado de ``model(img)``.
        perspective: Orientación del tablero.

    Returns:
        Lista de dicts con "pieza", "casilla", "confianza", "cx", "cy".
    """
    detections = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            cx = (xyxy[0] + xyxy[2]) / 2.0
            cy = (xyxy[1] + xyxy[3]) / 2.0

            # Mapear coordenada central a casilla
            col = int(cx // CELL_SIZE)
            row = int(cy // CELL_SIZE)
            col = max(0, min(7, col))
            row = max(0, min(7, row))
            square = _cell_to_square(row, col, perspective)

            # Obtener nombre de clase
            if cls_id < len(YOLO_CLASSES):
                piece_name = YOLO_CLASSES[cls_id]
            else:
                # Intentar obtener nombre del modelo
                piece_name = result.names.get(cls_id, f"unknown-{cls_id}")

            detections.append({
                "pieza": piece_name,
                "casilla": square,
                "confianza": round(conf, 4),
                "_row": row,
                "_col": col,
            })

    return detections


def _resolve_conflicts(detections: List[Dict]) -> List[Dict]:
    """
    Resuelve conflictos cuando dos piezas se detectan en la misma casilla.

    Conserva la detección con mayor confianza para cada casilla.

    Args:
        detections: Lista con posibles duplicados por casilla.

    Returns:
        Lista sin duplicados, con solo la detección de mayor confianza por casilla.
    """
    best: Dict[str, Dict] = {}
    for det in detections:
        sq = det["casilla"]
        if sq not in best or det["confianza"] > best[sq]["confianza"]:
            best[sq] = det

    # Limpiar campos internos antes de devolver
    result = []
    for det in best.values():
        result.append({
            "pieza": det["pieza"],
            "casilla": det["casilla"],
            "confianza": det["confianza"],
        })
    return result


def _cell_to_square(row: int, col: int, perspective: str) -> str:
    """
    Convierte coordenadas de celda a notación algebraica.

    Args:
        row: Índice de fila (0 = arriba).
        col: Índice de columna (0 = izquierda).
        perspective: "white" o "black".

    Returns:
        String de casilla, ej. "e4".
    """
    if perspective == "white":
        file_idx = col
        rank_idx = 7 - row
    else:
        file_idx = 7 - col
        rank_idx = row
    return chr(ord("a") + file_idx) + str(rank_idx + 1)
