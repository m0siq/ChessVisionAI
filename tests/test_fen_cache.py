"""
tests/test_fen_cache.py — Tests unitarios para utils/fen_cache.py

Verifica el comportamiento del caché FEN: hits, misses, TTL,
invalidación y estadísticas.
"""

import time
import pytest
from utils.fen_cache import FENCache


FEN_1 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
FEN_2 = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
RESULT_1 = [{"rank": 1, "move_san": "e4", "score": "+0.30"}]
RESULT_2 = [{"rank": 1, "move_san": "Nf3", "score": "+0.25"}]


class TestFENCache:
    """Tests para FENCache."""

    def test_cache_miss_on_empty(self):
        """Un caché vacío debe devolver None."""
        cache = FENCache()
        assert cache.get(FEN_1) is None

    def test_set_and_get(self):
        """Después de set(), get() debe devolver el mismo resultado."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        result = cache.get(FEN_1)
        assert result is RESULT_1

    def test_different_fen_miss(self):
        """Un FEN diferente al almacenado debe ser un miss."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        assert cache.get(FEN_2) is None

    def test_overwrite(self):
        """Sobrescribir con set() debe actualizar el resultado."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        cache.set(FEN_1, RESULT_2)
        assert cache.get(FEN_1) is RESULT_2

    def test_invalidate(self):
        """Después de invalidate(), get() debe devolver None."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        cache.invalidate()
        assert cache.get(FEN_1) is None

    def test_is_cached_true(self):
        """is_cached() debe devolver True si el FEN está en caché."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        assert cache.is_cached(FEN_1) is True

    def test_is_cached_false_different_fen(self):
        """is_cached() debe devolver False para un FEN diferente."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        assert cache.is_cached(FEN_2) is False

    def test_ttl_expiry(self):
        """El caché debe expirar tras el TTL."""
        cache = FENCache(ttl_seconds=0.1)  # TTL muy corto: 100ms
        cache.set(FEN_1, RESULT_1)
        assert cache.get(FEN_1) is RESULT_1  # Hit inmediato

        time.sleep(0.15)  # Esperar expiración
        assert cache.get(FEN_1) is None  # Debe ser miss tras TTL

    def test_no_ttl_never_expires(self):
        """Con ttl_seconds=None el caché nunca expira."""
        cache = FENCache(ttl_seconds=None)
        cache.set(FEN_1, RESULT_1)
        # No hay forma de hacer que expire, solo invalidar manualmente
        time.sleep(0.05)
        assert cache.get(FEN_1) is RESULT_1

    def test_stats_initial(self):
        """Las estadísticas iniciales deben tener hits=0, misses=0."""
        cache = FENCache()
        stats = cache.stats
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 0.0

    def test_stats_after_hits_and_misses(self):
        """Las estadísticas deben contar hits y misses correctamente."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)

        cache.get(FEN_1)   # Hit
        cache.get(FEN_1)   # Hit
        cache.get(FEN_2)   # Miss

        stats = cache.stats
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert abs(stats["hit_rate"] - 2/3) < 0.01

    def test_thread_safety(self):
        """El caché debe ser thread-safe bajo acceso concurrente."""
        import threading
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        errors = []

        def read_write():
            for _ in range(50):
                try:
                    cache.get(FEN_1)
                    cache.set(FEN_1, RESULT_1)
                    cache.is_cached(FEN_1)
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=read_write) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Errores en acceso concurrente: {errors}"

    def test_repr(self):
        """__repr__ debe devolver una cadena descriptiva."""
        cache = FENCache()
        cache.set(FEN_1, RESULT_1)
        r = repr(cache)
        assert "FENCache" in r
        assert "hits" in r
