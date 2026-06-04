"""
utils/fen_cache.py — Caché de posiciones FEN

Evita análisis redundantes con Stockfish cuando la posición no ha cambiado
entre frames consecutivos. Mantiene el último FEN analizado y su resultado.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional
from loguru import logger


class FENCache:
    """
    Caché de resultado de análisis Stockfish para una posición FEN.

    Almacena el último FEN analizado y su resultado. Si el FEN no ha
    cambiado y no ha expirado el TTL, devuelve el resultado cacheado.

    Args:
        ttl_seconds: Tiempo máximo en segundos para considerar el resultado
                     válido. Default: 5.0 (None = sin expiración).

    Example:
        >>> cache = FENCache(ttl_seconds=5.0)
        >>> cache.set("rnbqkbnr/pp.../w KQkq - 0 1", some_result)
        >>> result = cache.get("rnbqkbnr/pp.../w KQkq - 0 1")
        >>> result is not None  # True — cache hit
        True
    """

    def __init__(self, ttl_seconds: Optional[float] = 5.0) -> None:
        self._fen: Optional[str] = None
        self._result: Optional[Any] = None
        self._timestamp: float = 0.0
        self._ttl = ttl_seconds
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, fen: str) -> Optional[Any]:
        """
        Devuelve el resultado cacheado si el FEN coincide y no ha expirado.

        Args:
            fen: Cadena FEN a consultar.

        Returns:
            El resultado previamente almacenado, o None si es un cache miss.
        """
        with self._lock:
            if self._fen != fen:
                self._misses += 1
                return None

            if self._ttl is not None:
                age = time.monotonic() - self._timestamp
                if age > self._ttl:
                    logger.debug(f"FENCache: expirado (edad={age:.2f}s > TTL={self._ttl}s)")
                    self._misses += 1
                    return None

            self._hits += 1
            return self._result

    def set(self, fen: str, result: Any) -> None:
        """
        Almacena un nuevo resultado para el FEN dado.

        Args:
            fen: Cadena FEN de la posición analizada.
            result: Resultado del análisis a cachear (cualquier tipo).
        """
        with self._lock:
            self._fen = fen
            self._result = result
            self._timestamp = time.monotonic()

    def invalidate(self) -> None:
        """Fuerza la invalidación del caché (siguiente consulta siempre es miss)."""
        with self._lock:
            self._fen = None
            self._result = None

    def is_cached(self, fen: str) -> bool:
        """
        Comprueba si el FEN está en caché y es válido (sin consumir el hit).

        Args:
            fen: Cadena FEN a verificar.

        Returns:
            True si el resultado está disponible y no ha expirado.
        """
        with self._lock:
            if self._fen != fen:
                return False
            if self._ttl is not None:
                return (time.monotonic() - self._timestamp) <= self._ttl
            return True

    @property
    def stats(self) -> dict:
        """
        Estadísticas de uso del caché.

        Returns:
            Dict con 'hits', 'misses' y 'hit_rate' (float 0–1).
        """
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0.0
            return {"hits": self._hits, "misses": self._misses, "hit_rate": hit_rate}

    def __repr__(self) -> str:
        with self._lock:
            s = self.stats
            return (
                f"FENCache(fen={self._fen!r:.40s}..., "
                f"hits={s['hits']}, misses={s['misses']}, "
                f"hit_rate={s['hit_rate']:.1%})"
            )
