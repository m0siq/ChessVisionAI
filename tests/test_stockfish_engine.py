"""
tests/test_stockfish_engine.py — Tests para core/stockfish_engine.py

Verifica el comportamiento del StockfishAnalyzer, incluyendo:
  - Estructura de MoveResult.
  - Parsing de evaluación (centipawns, mate).
  - Manejo de Stockfish no disponible.
  - Caché FEN.

Nota: Los tests que requieren Stockfish instalado se marcan con @pytest.mark.skipif
y se saltan automáticamente si el motor no está disponible.
"""

import pytest
from core.stockfish_engine import (
    MoveResult,
    StockfishAnalyzer,
    find_stockfish_path,
    _parse_score,
    _uci_to_san,
    _format_pv,
)

# Verificar si Stockfish está disponible en el sistema
STOCKFISH_AVAILABLE = find_stockfish_path() is not None
STOCKFISH_MARK = pytest.mark.skipif(
    not STOCKFISH_AVAILABLE,
    reason="Stockfish no está instalado en este sistema"
)

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
MIDGAME_FEN  = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


# ---------------------------------------------------------------------------
# Tests: MoveResult dataclass
# ---------------------------------------------------------------------------

class TestMoveResult:
    """Tests para la estructura de MoveResult."""

    def test_move_result_fields(self):
        """MoveResult debe tener todos los campos requeridos."""
        move = MoveResult(
            rank=1,
            move_san="Nf3",
            move_uci="g1f3",
            from_sq="g1",
            to_sq="f3",
            score="+0.25",
            pv_line="Nf3 Nc6 Bb5",
            depth=18,
        )
        assert move.rank == 1
        assert move.move_san == "Nf3"
        assert move.move_uci == "g1f3"
        assert move.from_sq == "g1"
        assert move.to_sq == "f3"
        assert move.score == "+0.25"
        assert move.pv_line == "Nf3 Nc6 Bb5"
        assert move.depth == 18
        assert move.promotion is None

    def test_move_result_promotion(self):
        """MoveResult debe soportar el campo de promoción."""
        move = MoveResult(
            rank=1, move_san="e8=Q", move_uci="e7e8q",
            from_sq="e7", to_sq="e8", score="+15.00",
            pv_line="", depth=20, promotion="q"
        )
        assert move.promotion == "q"


# ---------------------------------------------------------------------------
# Tests: _parse_score
# ---------------------------------------------------------------------------

class TestParseScore:
    """Tests para la función de parseo de evaluación."""

    def test_positive_centipawns(self):
        """Score positivo debe mostrar '+' y dos decimales."""
        move_info = {"Centipawn": 45, "Mate": None}
        score = _parse_score(move_info)
        assert score == "+0.45"

    def test_negative_centipawns(self):
        """Score negativo debe mostrar '-' y dos decimales."""
        move_info = {"Centipawn": -120, "Mate": None}
        score = _parse_score(move_info)
        assert score == "-1.20"

    def test_zero_centipawns(self):
        """Score cero debe mostrar '+0.00'."""
        move_info = {"Centipawn": 0, "Mate": None}
        score = _parse_score(move_info)
        assert score == "+0.00"

    def test_mate_in_n_positive(self):
        """Mate positivo (para el jugador activo)."""
        move_info = {"Centipawn": None, "Mate": 3}
        score = _parse_score(move_info)
        assert "Mate" in score
        assert "3" in score

    def test_mate_in_n_negative(self):
        """Mate negativo (siendo mateado)."""
        move_info = {"Centipawn": None, "Mate": -2}
        score = _parse_score(move_info)
        assert "Mate" in score
        assert "-2" in score or "2" in score

    def test_empty_move_info(self):
        """Info vacía debe devolver '?'."""
        assert _parse_score({}) == "?"


# ---------------------------------------------------------------------------
# Tests: _uci_to_san
# ---------------------------------------------------------------------------

class TestUciToSan:
    """Tests para la conversión UCI → SAN."""

    def test_e2e4_to_san(self):
        """e2e4 debe convertirse a 'e4' desde posición inicial."""
        import chess
        board = chess.Board()
        san = _uci_to_san("e2e4", board)
        assert san == "e4"

    def test_no_board_returns_uci(self):
        """Sin board, debe devolver el UCI original."""
        san = _uci_to_san("g1f3", None)
        assert san == "g1f3"

    def test_invalid_uci_returns_uci(self):
        """UCI inválido debe devolver el propio UCI."""
        import chess
        board = chess.Board()
        san = _uci_to_san("a1a1", board)  # Movimiento ilegal
        assert san == "a1a1"


# ---------------------------------------------------------------------------
# Tests: find_stockfish_path
# ---------------------------------------------------------------------------

class TestFindStockfishPath:
    """Tests para la detección automática de Stockfish."""

    def test_returns_string_or_none(self):
        """find_stockfish_path debe devolver str o None."""
        result = find_stockfish_path()
        assert result is None or isinstance(result, str)

    @STOCKFISH_MARK
    def test_path_exists(self):
        """Si Stockfish está instalado, la ruta debe existir."""
        import os
        path = find_stockfish_path()
        assert os.path.isfile(path), f"Stockfish path no existe: {path}"


# ---------------------------------------------------------------------------
# Tests: StockfishAnalyzer (requieren Stockfish instalado)
# ---------------------------------------------------------------------------

@STOCKFISH_MARK
class TestStockfishAnalyzer:
    """Tests de integración para StockfishAnalyzer (requiere Stockfish)."""

    @pytest.fixture
    def engine(self):
        """Crea y devuelve un StockfishAnalyzer para los tests."""
        eng = StockfishAnalyzer(depth=10, multipv=3, threads=1, hash_mb=64)
        yield eng
        eng.shutdown()

    def test_is_ready(self, engine):
        """El motor debe estar listo tras la inicialización."""
        assert engine.is_ready is True

    def test_analyze_returns_list(self, engine):
        """analyze() debe devolver una lista de MoveResult."""
        results = engine.analyze(STARTING_FEN, time_limit=1.0)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_analyze_move_result_structure(self, engine):
        """Cada resultado debe tener los campos correctos."""
        results = engine.analyze(STARTING_FEN, time_limit=1.0)
        assert len(results) >= 1
        move = results[0]
        assert isinstance(move, MoveResult)
        assert move.rank == 1
        assert len(move.move_uci) >= 4
        assert len(move.from_sq) == 2
        assert len(move.to_sq) == 2
        assert move.score != ""

    def test_analyze_multipv(self, engine):
        """Con multipv=3, debe devolver hasta 3 jugadas."""
        results = engine.analyze(STARTING_FEN, time_limit=1.0)
        assert len(results) <= 3
        if len(results) >= 2:
            assert results[0].rank < results[1].rank

    def test_cache_hit(self, engine):
        """La segunda llamada con el mismo FEN debe ser un caché hit."""
        engine.analyze(STARTING_FEN, time_limit=0.5)
        engine.analyze(STARTING_FEN, time_limit=0.5)
        stats = engine.cache_stats
        assert stats["hits"] >= 1

    def test_invalid_fen_returns_empty(self, engine):
        """Un FEN inválido debe devolver lista vacía sin crashear."""
        results = engine.analyze("invalid fen string", time_limit=0.3)
        assert results == []

    def test_get_evaluation(self, engine):
        """get_evaluation() debe devolver un string no vacío."""
        eval_str = engine.get_evaluation(STARTING_FEN)
        assert isinstance(eval_str, str)
        assert len(eval_str) > 0

    def test_set_skill_level(self, engine):
        """set_skill_level() no debe lanzar excepciones."""
        engine.set_skill_level(5)
        engine.set_skill_level(20)
        engine.set_skill_level(-1)  # Debe clampear a 0
        engine.set_skill_level(99)  # Debe clampear a 20

    def test_shutdown_graceful(self):
        """shutdown() debe completarse sin errores."""
        eng = StockfishAnalyzer(depth=5, multipv=1)
        if eng.is_ready:
            eng.shutdown()
            assert eng.is_ready is False
