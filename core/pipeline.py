"""
core/pipeline.py — Bloque Orquestador: Pipeline Asíncrono de 4 Hilos

Coordina los 4 bloques del pipeline mediante hilos y colas:

  Thread-1 (capture):  CaptureSource → frame_queue (maxsize=2)
  Thread-2 (detect):   frame_queue → detect() → fen_queue (maxsize=2)
  Thread-3 (engine):   fen_queue → stockfish.analyze() → result_queue
  Thread-4 (UI):       result_queue → callback de actualización del HUD

Incluye:
  - Debounce de 300ms antes de enviar FEN al motor.
  - Métricas end-to-end con MetricsTracker.
  - Start/stop/pause sin reiniciar los hilos.
  - Manejo de errores sin crashes: cada bloque tiene su propio try/except.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import yaml
from loguru import logger

from core.capture import CaptureSource, ScreenCapture, WebcamCapture
from core.board_mapper import generate_fen, infer_turn_from_counts
from core.stockfish_engine import StockfishAnalyzer, MoveResult
from utils.metrics import MetricsTracker


# ---------------------------------------------------------------------------
# Tipos de dato internos
# ---------------------------------------------------------------------------

@dataclass
class PipelineFrame:
    """Frame de datos que fluye entre los bloques del pipeline."""
    frame_id: int
    image: object          # numpy.ndarray RGB 800×800
    capture_time: float    # time.monotonic() al momento de captura


@dataclass
class PipelineDetection:
    """Detecciones + FEN producidos por el bloque de detección."""
    frame_id: int
    fen: Optional[str]
    detections: List[Dict]
    detect_time: float
    capture_time: float


@dataclass
class PipelineResult:
    """Resultado final del pipeline listo para el HUD."""
    frame_id: int
    fen: str
    moves: List[MoveResult]
    metrics_snapshot: Dict
    capture_time: float


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

class RealtimePipeline:
    """
    Orquestador asíncrono del pipeline de ChessVision AI.

    Gestiona 4 hilos de procesamiento independientes comunicados mediante
    colas con maxsize=2 para evitar acumulación de frames obsoletos.

    Args:
        config: Dict de configuración cargado desde config.yaml.
        on_result: Callback invocado en el hilo principal cuando hay un
                   nuevo resultado listo. Firma: (PipelineResult) -> None.

    Example:
        >>> pipeline = RealtimePipeline(config, on_result=hud.update)
        >>> pipeline.start()
        >>> ...
        >>> pipeline.stop()
    """

    QUEUE_MAXSIZE = 2  # Descartar frames si el pipeline está ocupado

    def __init__(
        self,
        config: Dict,
        on_result: Optional[Callable[[PipelineResult], None]] = None,
    ) -> None:
        self._config = config
        self._on_result = on_result

        # Colas entre bloques
        self._frame_queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._fen_queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._result_queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_MAXSIZE)

        # Estado del pipeline
        self._running = False
        self._paused = False
        self._mode = config.get("mode", "screen")
        self._frame_counter = 0
        self._lock = threading.Lock()

        # Fuente de captura
        self._capture_source: Optional[CaptureSource] = None

        # Motor de análisis
        sf_cfg = config.get("stockfish", {})
        self._engine = StockfishAnalyzer(
            path=sf_cfg.get("path"),
            depth=sf_cfg.get("depth", 18),
            multipv=sf_cfg.get("multipv", 3),
            threads=sf_cfg.get("threads", 2),
            hash_mb=sf_cfg.get("hash_mb", 256),
            skill_level=sf_cfg.get("skill_level", 20),
        )

        # Detección
        self._templates: Dict = {}
        self._yolo_model = None
        self._load_detection_assets()

        # Métricas
        log_cfg = config.get("logging", {})
        self._metrics = MetricsTracker(
            csv_path=log_cfg.get("metrics_file"),
            csv_interval=5.0,
        )

        # Hilos
        self._threads: List[threading.Thread] = []

        # Debounce FEN
        self._last_fen: Optional[str] = None
        self._fen_stable_since: float = 0.0
        self._debounce_ms: float = config.get("board", {}).get("debounce_ms", 300)

    # ------------------------------------------------------------------
    # Inicialización de assets
    # ------------------------------------------------------------------

    def _load_detection_assets(self) -> None:
        """Carga templates y modelo YOLO según el modo activo."""
        from core.detection_screen import load_templates
        det_cfg = self._config.get("detection", {})
        cap_cfg = self._config.get("capture", {})
        theme = cap_cfg.get("site_theme", "generic")
        self._templates = load_templates(theme)

        if self._mode == "webcam":
            from core.detection_webcam import load_yolo_model
            model_path = det_cfg.get("model_path")
            self._yolo_model = load_yolo_model(model_path)

    # ------------------------------------------------------------------
    # Ciclo de vida
    # ------------------------------------------------------------------

    def start(self) -> bool:
        """
        Inicia los 4 hilos del pipeline y la fuente de captura.

        Returns:
            True si el pipeline arrancó correctamente.
        """
        if self._running:
            logger.warning("Pipeline ya está en ejecución.")
            return True

        # Inicializar fuente de captura
        if not self._init_capture():
            return False

        self._running = True
        self._paused = False
        self._metrics.start()

        # Crear y arrancar hilos
        thread_specs = [
            (self._capture_loop,  "Thread-Capture"),
            (self._detect_loop,   "Thread-Detect"),
            (self._engine_loop,   "Thread-Engine"),
            (self._result_loop,   "Thread-Result"),
        ]
        self._threads = []
        for target, name in thread_specs:
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

        logger.info(f"Pipeline iniciado en modo '{self._mode}'. Motor: {'OK' if self._engine.is_ready else 'NO DISPONIBLE'}")
        return True

    def stop(self) -> None:
        """Detiene todos los hilos y libera recursos."""
        self._running = False
        self._paused = False

        # Debloquear colas con sentinels
        for q in [self._frame_queue, self._fen_queue, self._result_queue]:
            try:
                q.put_nowait(None)
            except queue.Full:
                pass

        # Esperar hilos
        for t in self._threads:
            t.join(timeout=3.0)

        if self._capture_source:
            self._capture_source.stop()

        self._engine.shutdown()
        self._metrics.stop()
        logger.info("Pipeline detenido.")

    def pause(self) -> None:
        """Pausa el análisis (mantiene la captura activa)."""
        self._paused = True
        logger.info("Pipeline pausado.")

    def resume(self) -> None:
        """Reanuda el análisis tras una pausa."""
        self._paused = False
        self._engine.invalidate_cache()
        logger.info("Pipeline reanudado.")

    def set_mode(self, mode: str) -> None:
        """
        Cambia entre modo 'screen' y 'webcam' en caliente.

        Args:
            mode: "screen" o "webcam".
        """
        if mode not in ("screen", "webcam"):
            logger.warning(f"Modo desconocido: {mode!r}")
            return

        self._mode = mode
        self._config["mode"] = mode
        self._load_detection_assets()

        # Reiniciar captura
        if self._capture_source:
            self._capture_source.stop()
        self._init_capture()
        logger.info(f"Pipeline: modo cambiado a '{mode}'")

    # ------------------------------------------------------------------
    # Inicialización de captura
    # ------------------------------------------------------------------

    def _init_capture(self) -> bool:
        """Inicializa la fuente de captura según el modo actual."""
        cap_cfg = self._config.get("capture", {})

        if self._mode == "webcam":
            cam = WebcamCapture(
                camera_index=cap_cfg.get("camera_index", 0),
                fps_target=cap_cfg.get("fps_target", 30),
                apply_perspective=True,
            )
            if not cam.start():
                logger.error("No se pudo iniciar la webcam. Cambiando a modo pantalla.")
                self._mode = "screen"
                self._config["mode"] = "screen"
                return self._init_screen_capture(cap_cfg)
            self._capture_source = cam
            return True
        else:
            return self._init_screen_capture(cap_cfg)

    def _init_screen_capture(self, cap_cfg: Dict) -> bool:
        """Inicializa la captura de pantalla."""
        region_cfg = cap_cfg.get("board_region", "auto")
        region = None if region_cfg == "auto" else {
            "left": region_cfg[0], "top": region_cfg[1],
            "width": region_cfg[2], "height": region_cfg[3],
        }
        self._capture_source = ScreenCapture(region=region)
        return True

    # ------------------------------------------------------------------
    # Thread-1: Captura
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """Hilo de captura: obtiene frames y los envía a frame_queue."""
        fps_target = self._config.get("capture", {}).get("fps_target", 30)
        interval = 1.0 / fps_target

        while self._running:
            if self._paused:
                time.sleep(0.1)
                continue

            t_start = time.monotonic()

            try:
                frame = self._capture_source.get_frame()
                if frame is None:
                    time.sleep(0.5)
                    continue

                self._metrics.record_frame()
                with self._lock:
                    self._frame_counter += 1
                    fid = self._frame_counter

                pipeline_frame = PipelineFrame(
                    frame_id=fid,
                    image=frame,
                    capture_time=time.monotonic(),
                )

                # Descartar frame si la cola está llena (frames obsoletos)
                try:
                    self._frame_queue.put_nowait(pipeline_frame)
                except queue.Full:
                    pass  # Descartar frame obsoleto

            except Exception as exc:
                logger.error(f"Thread-Capture error: {exc}")

            elapsed = time.monotonic() - t_start
            sleep = interval - elapsed
            if sleep > 0:
                time.sleep(sleep)

    # ------------------------------------------------------------------
    # Thread-2: Detección
    # ------------------------------------------------------------------

    def _detect_loop(self) -> None:
        """Hilo de detección: procesa frames y genera FEN."""
        det_cfg = self._config.get("detection", {})
        threshold = det_cfg.get("screen_threshold", 0.75)
        yolo_conf = det_cfg.get("yolo_confidence", 0.50)
        perspective = self._config.get("board", {}).get("perspective", "white")

        while self._running:
            try:
                item = self._frame_queue.get(timeout=1.0)
                if item is None:
                    break

                t_detect_start = time.monotonic()

                # Detección según modo activo
                if self._mode == "screen":
                    from core.detection_screen import detect_pieces_screen, detect_orientation
                    if perspective == "auto":
                        perspective = detect_orientation(item.image, self._templates)
                    detections = detect_pieces_screen(
                        item.image, self._templates, threshold, perspective
                    )
                else:
                    from core.detection_webcam import detect_pieces_webcam
                    detections = detect_pieces_webcam(
                        item.image, self._yolo_model, yolo_conf, perspective=perspective
                    )

                # Generar FEN
                board_cfg = self._config.get("board", {})
                turn = infer_turn_from_counts(detections)
                castling = board_cfg.get("castling", "KQkq")
                fen = generate_fen(detections, turn=turn, castling=castling)

                detect_latency_ms = (time.monotonic() - t_detect_start) * 1000
                self._metrics.record_detection_latency(detect_latency_ms)

                if fen is None:
                    logger.debug("FEN inválido generado, descartando frame.")
                    continue

                detection = PipelineDetection(
                    frame_id=item.frame_id,
                    fen=fen,
                    detections=detections,
                    detect_time=time.monotonic(),
                    capture_time=item.capture_time,
                )

                try:
                    self._fen_queue.put_nowait(detection)
                except queue.Full:
                    pass

            except queue.Empty:
                continue
            except Exception as exc:
                logger.error(f"Thread-Detect error: {exc}")

    # ------------------------------------------------------------------
    # Thread-3: Motor Stockfish
    # ------------------------------------------------------------------

    def _engine_loop(self) -> None:
        """Hilo del motor: analiza FEN con Stockfish y emite resultados."""
        sf_cfg = self._config.get("stockfish", {})
        analysis_time = sf_cfg.get("analysis_time", 0.5)
        last_sent_fen: Optional[str] = None
        last_fen_time: float = 0.0

        while self._running:
            try:
                item = self._fen_queue.get(timeout=1.0)
                if item is None:
                    break

                fen = item.fen

                # Debounce: esperar que el FEN sea estable antes de analizar
                now = time.monotonic()
                if fen != last_sent_fen:
                    last_sent_fen = fen
                    last_fen_time = now

                debounce_s = self._debounce_ms / 1000.0
                age = time.monotonic() - last_fen_time
                if age < debounce_s:
                    time.sleep(debounce_s - age)

                t_engine_start = time.monotonic()
                moves = self._engine.analyze(fen, time_limit=analysis_time)
                engine_latency_ms = (time.monotonic() - t_engine_start) * 1000
                self._metrics.record_engine_latency(engine_latency_ms)

                e2e_ms = (time.monotonic() - item.capture_time) * 1000
                self._metrics.record_e2e_latency(e2e_ms)

                result = PipelineResult(
                    frame_id=item.frame_id,
                    fen=fen,
                    moves=moves,
                    metrics_snapshot=self._metrics.snapshot(),
                    capture_time=item.capture_time,
                )

                try:
                    self._result_queue.put_nowait(result)
                except queue.Full:
                    pass

            except queue.Empty:
                continue
            except Exception as exc:
                logger.error(f"Thread-Engine error: {exc}")

    # ------------------------------------------------------------------
    # Thread-4: Resultado → HUD
    # ------------------------------------------------------------------

    def _result_loop(self) -> None:
        """Hilo de resultado: invoca el callback del HUD con cada resultado."""
        while self._running:
            try:
                item = self._result_queue.get(timeout=1.0)
                if item is None:
                    break

                if self._on_result:
                    try:
                        self._on_result(item)
                    except Exception as exc:
                        logger.error(f"Thread-Result: error en callback HUD: {exc}")

            except queue.Empty:
                continue
            except Exception as exc:
                logger.error(f"Thread-Result error: {exc}")

    # ------------------------------------------------------------------
    # Propiedades públicas
    # ------------------------------------------------------------------

    @property
    def metrics(self) -> MetricsTracker:
        """Referencia al tracker de métricas del pipeline."""
        return self._metrics

    @property
    def engine(self) -> StockfishAnalyzer:
        """Referencia directa al motor Stockfish."""
        return self._engine

    @property
    def mode(self) -> str:
        """Modo actual del pipeline: 'screen' o 'webcam'."""
        return self._mode

    @property
    def is_running(self) -> bool:
        """True si el pipeline está activo."""
        return self._running

    @property
    def is_paused(self) -> bool:
        """True si el pipeline está en pausa."""
        return self._paused


# ---------------------------------------------------------------------------
# Función de utilidad para cargar configuración
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> Dict:
    """
    Carga la configuración desde el archivo YAML.

    Args:
        config_path: Ruta al archivo config.yaml. Default: "config.yaml".

    Returns:
        Dict con toda la configuración. Si el archivo no existe,
        devuelve configuración por defecto.
    """
    import os
    if not os.path.exists(config_path):
        logger.warning(f"config.yaml no encontrado en {config_path}. Usando configuración por defecto.")
        return _default_config()

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuración cargada desde {config_path}")
        return config
    except Exception as exc:
        logger.error(f"Error al cargar config.yaml: {exc}. Usando configuración por defecto.")
        return _default_config()


def _default_config() -> Dict:
    """Devuelve la configuración por defecto si config.yaml no existe."""
    return {
        "mode": "screen",
        "capture": {"fps_target": 30, "board_region": "auto", "site_theme": "generic", "camera_index": 0},
        "detection": {"screen_threshold": 0.75, "yolo_confidence": 0.50, "yolo_iou": 0.45,
                      "model_path": "models/chess_yolov8.pt"},
        "stockfish": {"path": None, "analysis_time": 0.5, "deep_analysis_time": 3.0,
                      "depth": 18, "multipv": 3, "threads": 2, "hash_mb": 256, "skill_level": 20},
        "board": {"perspective": "auto", "castling": "KQkq", "debounce_ms": 300},
        "ui": {"hud_position": "right", "show_arrows": True, "arrow_opacity": 0.75,
               "always_on_top": True, "dark_mode": True},
        "logging": {"level": "INFO", "metrics_file": "logs/metrics.csv"},
    }
