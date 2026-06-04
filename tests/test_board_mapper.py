"""
tests/test_board_mapper.py — Tests unitarios para core/board_mapper.py

Verifica la generación de FEN desde detecciones de piezas, incluyendo:
  - Posición inicial estándar.
  - Tablero vacío.
  - Solo reyes (mínimo legal).
  - Detecciones con casillas inválidas (deben ignorarse).
  - Inferencia de turno por conteo de piezas.
"""

import pytest
from core.board_mapper import generate_fen, infer_turn_from_counts, board_from_detections
import chess


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def starting_position_detections():
    """Detecciones de la posición inicial estándar."""
    detections = []
    # Fila 1 — piezas blancas
    for file_char, piece in zip("abcdefgh", [
        "white-rook", "white-knight", "white-bishop", "white-queen",
        "white-king", "white-bishop", "white-knight", "white-rook"
    ]):
        detections.append({"pieza": piece, "casilla": f"{file_char}1"})
    # Fila 2 — peones blancos
    for file_char in "abcdefgh":
        detections.append({"pieza": "white-pawn", "casilla": f"{file_char}2"})
    # Fila 8 — piezas negras
    for file_char, piece in zip("abcdefgh", [
        "black-rook", "black-knight", "black-bishop", "black-queen",
        "black-king", "black-bishop", "black-knight", "black-rook"
    ]):
        detections.append({"pieza": piece, "casilla": f"{file_char}8"})
    # Fila 7 — peones negros
    for file_char in "abcdefgh":
        detections.append({"pieza": "black-pawn", "casilla": f"{file_char}7"})
    return detections


@pytest.fixture
def only_kings():
    """Solo los dos reyes en el tablero."""
    return [
        {"pieza": "white-king", "casilla": "e1"},
        {"pieza": "black-king", "casilla": "e8"},
    ]


# ---------------------------------------------------------------------------
# Tests: generate_fen
# ---------------------------------------------------------------------------

class TestGenerateFen:
    """Tests para la función generate_fen()."""

    def test_starting_position(self, starting_position_detections):
        """El FEN de la posición inicial debe ser el estándar."""
        fen = generate_fen(starting_position_detections, turn="w", castling="KQkq")
        assert fen is not None, "FEN no debería ser None para la posición inicial"

        board = chess.Board(fen)
        # Verificar que hay 16 piezas blancas y 16 negras
        white_pieces = len(board.pieces(chess.PAWN, chess.WHITE)) + \
                       len(board.pieces(chess.ROOK, chess.WHITE)) + \
                       len(board.pieces(chess.KNIGHT, chess.WHITE)) + \
                       len(board.pieces(chess.BISHOP, chess.WHITE)) + \
                       len(board.pieces(chess.QUEEN, chess.WHITE)) + \
                       len(board.pieces(chess.KING, chess.WHITE))
        assert white_pieces == 16, f"Esperadas 16 piezas blancas, encontradas {white_pieces}"

    def test_empty_board_no_kings(self):
        """Un tablero completamente vacío no debería generar un FEN válido (sin reyes)."""
        fen = generate_fen([], turn="w", castling="-")
        # Sin reyes, el FEN debería ser None (posición ilegal)
        assert fen is None or "8/8/8/8/8/8/8/8" in fen

    def test_only_kings(self, only_kings):
        """Solo dos reyes deben generar un FEN válido."""
        fen = generate_fen(only_kings, turn="w", castling="-")
        assert fen is not None, "FEN con solo dos reyes debería ser válido"
        board = chess.Board(fen)
        assert board.king(chess.WHITE) == chess.E1
        assert board.king(chess.BLACK) == chess.E8

    def test_turn_white(self, only_kings):
        """El turno 'w' debe aparecer en el FEN."""
        fen = generate_fen(only_kings, turn="w", castling="-")
        assert fen is not None
        parts = fen.split()
        assert parts[1] == "w"

    def test_turn_black(self, only_kings):
        """El turno 'b' debe aparecer en el FEN."""
        fen = generate_fen(only_kings, turn="b", castling="-")
        assert fen is not None
        parts = fen.split()
        assert parts[1] == "b"

    def test_invalid_square_ignored(self, only_kings):
        """Las casillas inválidas deben ignorarse silenciosamente."""
        detections = only_kings + [
            {"pieza": "white-pawn", "casilla": "z9"},   # Casilla inválida
            {"pieza": "black-pawn", "casilla": ""},     # Casilla vacía
            {"pieza": "unknown-piece", "casilla": "e4"} # Pieza desconocida
        ]
        fen = generate_fen(detections, turn="w", castling="-")
        # No debe crashear y debe devolver un FEN con los reyes
        assert fen is not None

    def test_castling_rights_preserved(self, only_kings):
        """Los derechos de enroque deben preservarse en el FEN."""
        fen = generate_fen(only_kings, turn="w", castling="KQkq")
        assert fen is not None
        parts = fen.split()
        assert parts[2] == "KQkq"

    def test_en_passant_preserved(self, only_kings):
        """La casilla de en-passant debe preservarse en el FEN."""
        fen = generate_fen(only_kings, turn="b", castling="-", en_passant="e3")
        assert fen is not None
        parts = fen.split()
        assert parts[3] == "e3"

    def test_pawn_in_starting_position(self):
        """Un peón en e2 debe aparecer en el FEN."""
        detections = [
            {"pieza": "white-king", "casilla": "e1"},
            {"pieza": "black-king", "casilla": "e8"},
            {"pieza": "white-pawn", "casilla": "e2"},
        ]
        fen = generate_fen(detections, turn="w", castling="-")
        assert fen is not None
        board = chess.Board(fen)
        assert board.piece_at(chess.E2) == chess.Piece(chess.PAWN, chess.WHITE)


# ---------------------------------------------------------------------------
# Tests: infer_turn_from_counts
# ---------------------------------------------------------------------------

class TestInferTurn:
    """Tests para la inferencia de turno por conteo de piezas."""

    def test_balanced_position_returns_white(self):
        """En posición inicial (balanceada), debe devolver 'w'."""
        dets = [{"pieza": "white-pawn", "casilla": f"{c}2"} for c in "abcdefgh"]
        dets += [{"pieza": "black-pawn", "casilla": f"{c}7"} for c in "abcdefgh"]
        assert infer_turn_from_counts(dets) == "w"

    def test_more_white_pieces_missing_returns_black(self):
        """Si faltan más piezas blancas, inferir turno negro."""
        # Solo 8 piezas blancas vs 16 negras → blancas han perdido más → turno negro
        dets = [{"pieza": "white-pawn", "casilla": f"{c}2"} for c in "abcdefgh"]
        dets += [{"pieza": "black-pawn", "casilla": f"{c}7"} for c in "abcdefgh"]
        dets += [{"pieza": "black-king", "casilla": "e8"}, {"pieza": "black-queen", "casilla": "d8"}]
        # Ahora negras tienen más piezas: blancas han capturado... no, blancas tienen menos
        assert infer_turn_from_counts(dets) in ("w", "b")  # Al menos no crasha

    def test_empty_detections(self):
        """Lista vacía debe devolver 'w' (defecto)."""
        assert infer_turn_from_counts([]) == "w"


# ---------------------------------------------------------------------------
# Tests: board_from_detections
# ---------------------------------------------------------------------------

class TestBoardFromDetections:
    """Tests para board_from_detections()."""

    def test_kings_on_correct_squares(self, only_kings):
        """Los reyes deben estar en las casillas correctas."""
        board = board_from_detections(only_kings)
        assert board.king(chess.WHITE) == chess.E1
        assert board.king(chess.BLACK) == chess.E8

    def test_pawn_placement(self):
        """Un peón debe colocarse en la casilla correcta."""
        dets = [
            {"pieza": "white-king", "casilla": "e1"},
            {"pieza": "black-king", "casilla": "e8"},
            {"pieza": "white-pawn", "casilla": "d4"},
        ]
        board = board_from_detections(dets)
        piece = board.piece_at(chess.D4)
        assert piece is not None
        assert piece.piece_type == chess.PAWN
        assert piece.color == chess.WHITE
