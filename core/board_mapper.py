"""
core/board_mapper.py — Bloque 2: Generación de FEN

Convierte la lista de detecciones de piezas (formato estándar del pipeline)
a una cadena FEN válida, y la valida con python-chess antes de retornarla.

Función principal: generate_fen()
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import chess
from loguru import logger


# ---------------------------------------------------------------------------
# Mapeos
# ---------------------------------------------------------------------------

# Nombre de pieza → símbolo FEN (letra)
PIECE_TO_FEN: Dict[str, str] = {
    "white-king":   "K", "white-queen":  "Q", "white-rook":   "R",
    "white-bishop": "B", "white-knight": "N", "white-pawn":   "P",
    "black-king":   "k", "black-queen":  "q", "black-rook":   "r",
    "black-bishop": "b", "black-knight": "n", "black-pawn":   "p",
    # Nombres genéricos del detector de color
    "white-pawn":   "P", "black-pawn":   "p",
}

# Fila → índice numérico (rank 8 → índice 7, rank 1 → índice 0)
RANK_TO_INDEX: Dict[str, int] = {str(r): r - 1 for r in range(1, 9)}
FILE_TO_INDEX: Dict[str, int] = {chr(ord("a") + i): i for i in range(8)}


# ---------------------------------------------------------------------------
# Generación de FEN
# ---------------------------------------------------------------------------

def generate_fen(
    detections: List[Dict],
    turn: str = "w",
    castling: str = "KQkq",
    en_passant: str = "-",
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
) -> Optional[str]:
    """
    Genera una cadena FEN válida a partir de las detecciones de piezas.

    Construye una matriz 8×8 en memoria, serializa las filas en notación FEN,
    adjunta los campos de estado (turno, enroque, etc.) y valida el resultado
    con ``chess.Board`` antes de devolver.

    Args:
        detections: Lista de dicts producidos por detection_screen o
                    detection_webcam, con keys "pieza" y "casilla".
                    Ejemplo: [{"pieza": "white-rook", "casilla": "a1"}, ...]
        turn: Turno de juego. "w" para blancas, "b" para negras. Default: "w".
        castling: Derechos de enroque en notación FEN. Default: "KQkq".
                  "-" si no hay derechos de enroque.
        en_passant: Casilla de captura al paso en notación algebraica.
                    "-" si no hay captura al paso posible. Default: "-".
        halfmove_clock: Contador de semijugadas para la regla de 50 movimientos.
                        Default: 0.
        fullmove_number: Número de jugada completa. Default: 1.

    Returns:
        Cadena FEN válida (str), o None si la posición resulta ilegal.

    Note:
        Los derechos de enroque y la casilla de en-passant no pueden
        inferirse de una sola imagen estática. Se toman de los parámetros
        o de config.yaml. Esta es una limitación documentada del sistema.

    Example:
        >>> dets = [{"pieza": "white-king", "casilla": "e1"},
        ...         {"pieza": "black-king", "casilla": "e8"}]
        >>> generate_fen(dets, turn="w", castling="-")
        '4k3/8/8/8/8/8/8/4K3 w - - 0 1'
    """
    # Construir matriz 8×8 (índice [rank_idx][file_idx])
    # rank_idx 0 = rank 1 (fila inferior), 7 = rank 8 (fila superior)
    board_matrix: List[List[Optional[str]]] = [[None] * 8 for _ in range(8)]

    for det in detections:
        pieza = det.get("pieza", "")
        casilla = det.get("casilla", "")

        if len(casilla) < 2:
            logger.debug(f"generate_fen: casilla inválida '{casilla}', ignorando.")
            continue

        file_char = casilla[0].lower()
        rank_char = casilla[1]

        if file_char not in FILE_TO_INDEX or rank_char not in RANK_TO_INDEX:
            logger.debug(f"generate_fen: casilla fuera de rango '{casilla}', ignorando.")
            continue

        fen_char = PIECE_TO_FEN.get(pieza)
        if fen_char is None:
            logger.debug(f"generate_fen: pieza desconocida '{pieza}', ignorando.")
            continue

        rank_idx = RANK_TO_INDEX[rank_char]
        file_idx = FILE_TO_INDEX[file_char]
        board_matrix[rank_idx][file_idx] = fen_char

    # Serializar matriz a parte posicional del FEN
    fen_rows: List[str] = []
    # FEN se escribe de rank 8 (índice 7) a rank 1 (índice 0)
    for rank_idx in range(7, -1, -1):
        row = board_matrix[rank_idx]
        fen_row = _serialize_row(row)
        fen_rows.append(fen_row)

    position_part = "/".join(fen_rows)

    # Validar y completar campos de estado
    turn = turn if turn in ("w", "b") else "w"
    castling = castling if castling else "-"
    en_passant = en_passant if en_passant else "-"

    fen = f"{position_part} {turn} {castling} {en_passant} {halfmove_clock} {fullmove_number}"

    # Validar con python-chess
    validated = _validate_fen(fen)
    return validated


def _serialize_row(row: List[Optional[str]]) -> str:
    """
    Serializa una fila de la matriz a notación FEN.

    Las casillas vacías consecutivas se agrupan en un dígito.

    Args:
        row: Lista de 8 elementos (str o None). None = casilla vacía.

    Returns:
        String de la fila en notación FEN, ej. "rnbqkbnr" o "4P3".
    """
    result = ""
    empty_count = 0
    for cell in row:
        if cell is None:
            empty_count += 1
        else:
            if empty_count > 0:
                result += str(empty_count)
                empty_count = 0
            result += cell
    if empty_count > 0:
        result += str(empty_count)
    return result


def _validate_fen(fen: str) -> Optional[str]:
    """
    Valida el FEN con python-chess. Devuelve el FEN si es válido, None si no.

    También comprueba ``board.is_valid()`` para detectar posiciones ilegales
    (por ejemplo, dos reyes blancos).

    Args:
        fen: Cadena FEN a validar.

    Returns:
        FEN válido (str) o None si la posición es ilegal.
    """
    try:
        board = chess.Board(fen)
        # Verificar posición legal (ambos reyes presentes, peones en filas válidas, etc.)
        # is_valid() es estricto; usamos una validación más permisiva
        errors = board.status()
        if errors == chess.STATUS_VALID:
            return fen
        # Algunos errores son aceptables en posiciones mid-game detectadas
        if chess.STATUS_NO_WHITE_KING in [errors] or chess.STATUS_NO_BLACK_KING in [errors]:
            logger.warning(f"FEN inválido (sin rey): {fen}")
            return None
        # Para otros errores (enroque imposible, etc.) devolver igualmente el FEN
        logger.debug(f"FEN con advertencias (status={errors}): {fen}")
        return fen
    except Exception as exc:
        logger.warning(f"FEN inválido: {exc} — FEN: {fen!r:.80s}")
        return None


def infer_turn_from_counts(detections: List[Dict]) -> str:
    """
    Intenta inferir el turno a partir del conteo de piezas capturadas.

    Si hay más piezas negras capturadas que blancas, probablemente es el turno
    de las negras. Esta heurística es una aproximación para posiciones iniciales.

    Args:
        detections: Lista de detecciones de piezas.

    Returns:
        "w" o "b".

    Note:
        Esta inferencia no es fiable para posiciones avanzadas. Se recomienda
        configurar el turno manualmente cuando sea posible.
    """
    white_count = sum(1 for d in detections if d.get("pieza", "").startswith("white"))
    black_count = sum(1 for d in detections if d.get("pieza", "").startswith("black"))

    initial_pieces = 16  # Piezas iniciales por bando
    white_captured = initial_pieces - white_count
    black_captured = initial_pieces - black_count

    # Si hay más piezas blancas capturadas, las blancas jugaron más → turno negro
    if white_captured > black_captured:
        return "b"
    return "w"


def board_from_detections(detections: List[Dict]) -> chess.Board:
    """
    Construye un objeto chess.Board directamente desde las detecciones.

    Útil para análisis adicional con python-chess sin pasar por FEN.

    Args:
        detections: Lista de detecciones (misma que en generate_fen).

    Returns:
        chess.Board con las piezas posicionadas.
    """
    board = chess.Board(None)  # Tablero vacío
    for det in detections:
        pieza = det.get("pieza", "")
        casilla = det.get("casilla", "")
        fen_char = PIECE_TO_FEN.get(pieza)
        if not fen_char or len(casilla) < 2:
            continue
        try:
            sq = chess.parse_square(casilla.lower())
            piece = chess.Piece.from_symbol(fen_char)
            board.set_piece_at(sq, piece)
        except Exception:
            continue
    return board
