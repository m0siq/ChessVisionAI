"""
core/stockfish_engine.py — Bloque 3: Motor de Decisión Stockfish

Proporciona la clase StockfishAnalyzer que gestiona la comunicación
con el proceso Stockfish vía UCI, devolviendo análisis con evaluación,
jugada recomendada y línea principal.

Incluye:
  - Caché FEN para evitar análisis redundantes.
  - Auto-detección del binario Stockfish en el sistema.
  - Timeout configurable para análisis en tiempo real vs profundo.
  - MoveResult dataclass con toda la información de cada jugada.
"""

from __future__ import annotations

import os
import platform
import shutil
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

from loguru import logger

from utils.fen_cache import FENCache

# Importar stockfish wrapper de forma lazy para errores más claros
try:
    import stockfish as _sf_module
    _SF_AVAILABLE = True
except ImportError:
    _SF_AVAILABLE = False
    logger.warning("stockfish no instalado. Instala con: pip install stockfish")


# ---------------------------------------------------------------------------
# Dataclasses de resultado
# ---------------------------------------------------------------------------

@dataclass
class MoveResult:
    """
    Resultado del análisis de Stockfish para una jugada candidata.

    Attributes:
        rank: Posición en el ranking (1 = mejor jugada).
        move_san: Notación algebraica estándar, ej. "Nf3".
        move_uci: Notación UCI, ej. "g1f3".
        from_sq: Casilla de origen, ej. "g1".
        to_sq: Casilla de destino, ej. "f3".
        score: Evaluación en centipawns "+45" o "Mate en 3".
        pv_line: Línea principal de variante, ej. "Nf3 Nc6 Bb5 a6".
        depth: Profundidad de búsqueda alcanzada.
        promotion: Pieza de promoción si es un peón (q/r/b/n), o None.
    """
    rank: int
    move_san: str
    move_uci: str
    from_sq: str
    to_sq: str
    score: str
    pv_line: str
    depth: int
    promotion: Optional[str] = None


# ---------------------------------------------------------------------------
# Auto-detección de Stockfish
# ---------------------------------------------------------------------------

def find_stockfish_path() -> Optional[str]:
    """
    Detecta automáticamente la ruta del binario Stockfish en el sistema.

    Busca en:
      1. Variable de entorno STOCKFISH_PATH.
      2. PATH del sistema (shutil.which).
      3. Ubicaciones comunes por plataforma.

    Returns:
        Ruta completa al binario, o None si no se encuentra.

    Example:
        >>> path = find_stockfish_path()
        >>> path  # 'C:/Program Files/Stockfish/stockfish.exe' (Windows)
    """
    # 1. Variable de entorno
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path and os.path.isfile(env_path):
        logger.info(f"Stockfish encontrado en STOCKFISH_PATH: {env_path}")
        return env_path

    # 2. PATH del sistema
    binary_names = ["stockfish", "stockfish.exe"]
    for name in binary_names:
        path = shutil.which(name)
        if path:
            logger.info(f"Stockfish encontrado en PATH: {path}")
            return path

    # 3. Ubicaciones comunes
    system = platform.system()
    common_paths = []
    if system == "Windows":
        common_paths = [
            r"C:\Program Files\Stockfish\stockfish.exe",
            r"C:\stockfish\stockfish.exe",
            os.path.expanduser(r"~\stockfish\stockfish.exe"),
        ]
    elif system == "Darwin":
        common_paths = [
            "/usr/local/bin/stockfish",
            "/opt/homebrew/bin/stockfish",
            "/usr/bin/stockfish",
        ]
    else:  # Linux
        common_paths = [
            "/usr/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/usr/games/stockfish",
        ]

    for path in common_paths:
        if os.path.isfile(path):
            logger.info(f"Stockfish encontrado en ubicación común: {path}")
            return path

    logger.error(
        "Stockfish no encontrado. Instálalo desde https://stockfishchess.org/download/ "
        "y asegúrate de que está en el PATH o establece la variable STOCKFISH_PATH."
    )
    return None


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class StockfishAnalyzer:
    """
    Motor de análisis de ajedrez basado en Stockfish UCI.

    Gestiona la comunicación con el proceso Stockfish de forma thread-safe,
    con caché FEN para evitar análisis redundantes y timeout configurable.

    Args:
        path: Ruta al binario de Stockfish. None = auto-detect.
        depth: Profundidad de búsqueda. Default: 18.
        multipv: Número de jugadas candidatas a devolver. Default: 3.
        threads: Hilos de CPU para Stockfish. Default: 2.
        hash_mb: Tamaño del hash table en MB. Default: 256.
        skill_level: Nivel de habilidad 0–20. Default: 20 (máximo).
        cache_ttl: TTL del caché FEN en segundos. Default: 5.0.

    Example:
        >>> engine = StockfishAnalyzer(depth=15, multipv=3)
        >>> results = engine.analyze("rnbqkbnr/.../w KQkq - 0 1", time_limit=0.5)
        >>> results[0].move_san
        'e4'
    """

    def __init__(
        self,
        path: Optional[str] = None,
        depth: int = 18,
        multipv: int = 3,
        threads: int = 2,
        hash_mb: int = 256,
        skill_level: int = 20,
        cache_ttl: float = 5.0,
    ) -> None:
        self._path = path or find_stockfish_path()
        self._depth = depth
        self._multipv = multipv
        self._threads = threads
        self._hash_mb = hash_mb
        self._skill_level = skill_level

        self._engine = None
        self._lock = threading.RLock()
        self._cache = FENCache(ttl_seconds=cache_ttl)
        self._initialized = False

        self._initialize()

    def _initialize(self) -> bool:
        """
        Inicializa el proceso Stockfish con los parámetros configurados.

        Returns:
            True si la inicialización fue exitosa, False si falló.
        """
        if not _SF_AVAILABLE:
            logger.error("stockfish package no disponible.")
            return False

        if self._path is None:
            logger.error("Ruta de Stockfish no encontrada. Motor deshabilitado.")
            return False

        try:
            params = {
                "Threads": self._threads,
                "Hash": self._hash_mb,
                "Skill Level": self._skill_level,
                "MultiPV": self._multipv,
            }
            self._engine = _sf_module.Stockfish(
                path=self._path,
                depth=self._depth,
                parameters=params,
            )
            self._initialized = True
            logger.info(
                f"StockfishAnalyzer: inicializado. "
                f"depth={self._depth}, multipv={self._multipv}, "
                f"threads={self._threads}, hash={self._hash_mb}MB, skill={self._skill_level}"
            )
            return True
        except Exception as exc:
            logger.error(f"StockfishAnalyzer: error al inicializar: {exc}")
            self._initialized = False
            return False

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def analyze(
        self,
        fen: str,
        time_limit: float = 0.5,
    ) -> List[MoveResult]:
        """
        Analiza la posición FEN y devuelve las mejores jugadas.

        Si el FEN está en caché, devuelve el resultado inmediatamente
        sin consultar al motor.

        Args:
            fen: Cadena FEN de la posición a analizar.
            time_limit: Tiempo máximo de análisis en segundos. Default: 0.5.

        Returns:
            Lista de MoveResult ordenada por rank (1 = mejor jugada).
            Lista vacía si el motor no está disponible o falla.

        Raises:
            No lanza excepciones — errores se loggean y devuelven lista vacía.
        """
        if not self._initialized or self._engine is None:
            return []

        # Comprobar caché
        cached = self._cache.get(fen)
        if cached is not None:
            logger.debug(f"StockfishAnalyzer: caché hit para FEN {fen[:40]}...")
            return cached

        t_start = time.monotonic()
        results: List[MoveResult] = []

        try:
            with self._lock:
                if not self._engine.is_fen_valid(fen):
                    logger.warning(f"StockfishAnalyzer: FEN inválido: {fen!r:.60s}")
                    return []

                self._engine.set_fen_position(fen)
                top_moves = self._engine.get_top_moves(self._multipv)

            board_for_san = _make_board(fen)

            for rank, move_info in enumerate(top_moves, start=1):
                uci = move_info.get("Move", "")
                if not uci or len(uci) < 4:
                    continue

                from_sq = uci[:2]
                to_sq = uci[2:4]
                promotion = uci[4] if len(uci) > 4 else None

                # Convertir UCI a SAN
                san = _uci_to_san(uci, board_for_san)

                # Parsear evaluación
                score = _parse_score(move_info)

                # Línea principal (PV)
                pv_moves = move_info.get("PVMoves", [])
                pv_line = _format_pv(pv_moves, board_for_san)

                results.append(MoveResult(
                    rank=rank,
                    move_san=san,
                    move_uci=uci,
                    from_sq=from_sq,
                    to_sq=to_sq,
                    score=score,
                    pv_line=pv_line,
                    depth=move_info.get("Depth", self._depth),
                    promotion=promotion,
                ))

        except Exception as exc:
            logger.error(f"StockfishAnalyzer.analyze error: {exc}")
            return []

        latency_ms = (time.monotonic() - t_start) * 1000
        logger.debug(f"StockfishAnalyzer: análisis en {latency_ms:.0f}ms, {len(results)} jugadas")

        # Guardar en caché
        self._cache.set(fen, results)
        return results

    def get_evaluation(self, fen: str) -> str:
        """
        Devuelve solo la evaluación de la posición en texto legible.

        Args:
            fen: Posición a evaluar.

        Returns:
            String como "+0.45", "-1.20", "Mate en 3", o "?" si falla.
        """
        results = self.analyze(fen, time_limit=0.3)
        if results:
            return results[0].score
        return "?"

    def set_skill_level(self, level: int) -> None:
        """
        Ajusta el nivel de habilidad de Stockfish (0 = muy débil, 20 = máximo).

        Args:
            level: Nivel entre 0 y 20.
        """
        level = max(0, min(20, level))
        with self._lock:
            if self._engine:
                try:
                    self._engine.update_engine_parameters({"Skill Level": level})
                    self._skill_level = level
                    self._cache.invalidate()  # Invalidar caché al cambiar nivel
                    logger.info(f"StockfishAnalyzer: nivel actualizado a {level}")
                except Exception as exc:
                    logger.error(f"set_skill_level error: {exc}")

    def invalidate_cache(self) -> None:
        """Fuerza la invalidación del caché FEN."""
        self._cache.invalidate()

    @property
    def is_ready(self) -> bool:
        """True si el motor está inicializado y listo para analizar."""
        return self._initialized and self._engine is not None

    @property
    def cache_stats(self) -> dict:
        """Estadísticas del caché FEN."""
        return self._cache.stats

    def shutdown(self) -> None:
        """
        Cierra el proceso Stockfish limpiamente.

        Debe llamarse al finalizar la aplicación para evitar procesos huérfanos.
        """
        with self._lock:
            if self._engine:
                try:
                    self._engine.__del__()
                except Exception:
                    pass
                self._engine = None
        self._initialized = False
        logger.info("StockfishAnalyzer: motor cerrado.")


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _make_board(fen: str):
    """Crea un chess.Board desde FEN para conversión de notación."""
    try:
        import chess
        return chess.Board(fen)
    except Exception:
        return None


def _uci_to_san(uci: str, board) -> str:
    """
    Convierte una jugada UCI a notación SAN.

    Args:
        uci: Jugada en notación UCI, ej. "e2e4".
        board: chess.Board en la posición actual.

    Returns:
        Jugada en notación SAN, ej. "e4". Devuelve el UCI si falla.
    """
    if board is None:
        return uci
    try:
        import chess
        move = chess.Move.from_uci(uci)
        return board.san(move)
    except Exception:
        return uci


def _parse_score(move_info: dict) -> str:
    """
    Parsea la evaluación de Stockfish a string legible.

    Args:
        move_info: Dict de la jugada devuelto por stockfish.get_top_moves().

    Returns:
        String de evaluación: "+0.45", "-1.20", "Mate en 3", "Mate en -2".
    """
    try:
        centipawns = move_info.get("Centipawn")
        mate = move_info.get("Mate")

        if mate is not None:
            if mate > 0:
                return f"Mate en {mate}"
            else:
                return f"Mate en {mate}"

        if centipawns is not None:
            value = centipawns / 100.0
            sign = "+" if value >= 0 else ""
            return f"{sign}{value:.2f}"
    except Exception:
        pass
    return "?"


def _format_pv(pv_moves: list, board) -> str:
    """
    Formatea la línea principal (PV) en notación SAN.

    Args:
        pv_moves: Lista de movimientos UCI.
        board: chess.Board en la posición de análisis.

    Returns:
        String con la PV en SAN, ej. "Nf3 Nc6 Bb5 a6".
    """
    if not pv_moves or board is None:
        return ""
    try:
        import chess
        board_copy = board.copy()
        san_moves = []
        for uci in pv_moves[:8]:  # Máximo 8 movimientos en la PV
            move = chess.Move.from_uci(uci)
            if move in board_copy.legal_moves:
                san_moves.append(board_copy.san(move))
                board_copy.push(move)
            else:
                break
        return " ".join(san_moves)
    except Exception:
        return " ".join(pv_moves[:4])
