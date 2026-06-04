# ChessVision AI Assistant

> **Asistente inteligente de ajedrez en tiempo real** con visión artificial y análisis Stockfish.  
> Proyecto de Máster en Inteligencia Artificial y Big Data.

---

## ¿Qué hace?

ChessVision AI captura el estado de tu tablero de ajedrez (digital o físico) en tiempo real,
genera la posición FEN automáticamente y muestra las mejores jugadas calculadas por Stockfish
en un HUD flotante siempre visible sobre tu pantalla.

```
[Tablero chess.com/lichess] → [Captura de pantalla] → [Detección de piezas]
           ↓
    [Generación FEN] → [Stockfish MultiPV] → [HUD always-on-top con flechas]
```

---

## Características

| Característica | Detalle |
|---|---|
| 🖥 Modo Pantalla | Template matching · chess.com · lichess · genérico |
| 📷 Modo Webcam | YOLOv8 · 12 clases · 30 FPS |
| ♟ Motor | Stockfish UCI · MultiPV · centipawns · mate en N |
| 🎯 HUD | Always-on-top · flechas · eval bar · arrastrable |
| ⚡ Pipeline | 4 hilos · queues · debounce · <800ms latencia |
| 📊 Métricas | FPS · latencia · precisión FEN · export CSV |

---

## Instalación

### 1. Requisitos previos

- Python 3.10 o superior
- Git
- Stockfish (ver instrucciones más abajo)

### 2. Clonar e instalar

```bash
git clone https://github.com/tu-usuario/chess-vision-ai.git
cd chess-vision-ai

# Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# Instalar dependencias
pip install -r requirements.txt
```

### 3. Instalar Stockfish

#### Windows
1. Descarga desde https://stockfishchess.org/download/
2. Extrae el ZIP
3. Añade la carpeta al PATH, **o** establece la variable de entorno:
   ```powershell
   $env:STOCKFISH_PATH = "C:\stockfish\stockfish.exe"
   ```

#### macOS (Homebrew)
```bash
brew install stockfish
```

#### Linux (Ubuntu/Debian)
```bash
sudo apt install stockfish
```

### 4. (Opcional) Modelo YOLOv8 para modo webcam

Ver [`models/README.md`](models/README.md) para instrucciones de descarga.
El modo pantalla funciona **sin** el modelo YOLO.

### 5. (Opcional) Templates de piezas

Para mejor precisión en modo pantalla, extrae templates de tu sitio favorito:

```bash
python assets/extract_templates.py --theme chess_com
```

---

## Uso

### Inicio rápido

```bash
# Modo pantalla (auto-detección del tablero)
python main.py

# Modo webcam (requiere modelo YOLO)
python main.py --mode webcam

# Seleccionar región del tablero manualmente
python main.py --select-region

# Análisis profundo (sin límite de tiempo real)
python main.py --depth 20

# Ver todas las opciones
python main.py --help
```

### Opciones de línea de comandos

```
--config PATH        Archivo de configuración YAML (default: config.yaml)
--mode MODO          screen | webcam
--select-region      Seleccionar región del tablero manualmente
--no-arrows          Deshabilitar overlay de flechas
--depth N            Profundidad de análisis Stockfish (ej. 15, 20)
--multipv N          Número de jugadas candidatas (default: 3)
--skill N            Nivel de habilidad 0–20 (default: 20)
--no-tray            Sin icono en bandeja del sistema
--debug              Logging detallado
```

### Controles del HUD

| Elemento | Acción |
|---|---|
| Arrastrar | Mover el HUD a cualquier posición |
| 📷 Webcam / 🖥 Pantalla | Alternar modo de captura |
| ⏸ Pausar / ▶ Reanudar | Pausar el análisis |
| ✕ | Cerrar el HUD |
| Icono de bandeja | Menú contextual completo |

---

## Configuración

Edita `config.yaml` para personalizar el comportamiento:

```yaml
mode: screen              # "screen" | "webcam"

stockfish:
  depth: 18               # Profundidad de análisis
  multipv: 3              # Top-N jugadas
  skill_level: 20         # 0=débil, 20=máximo
  analysis_time: 0.5      # Segundos por jugada (tiempo real)

ui:
  show_arrows: true       # Flechas sobre el tablero
  always_on_top: true     # HUD siempre visible
  dark_mode: true

capture:
  site_theme: generic     # "chess_com" | "lichess" | "generic"
  fps_target: 30
```

---

## Arquitectura

```
chess-vision-ai/
├── main.py                    # Punto de entrada
├── config.yaml                # Configuración global
├── requirements.txt
│
├── core/
│   ├── capture.py             # Bloque 0: captura pantalla/webcam
│   ├── detection_screen.py    # Bloque 1a: template matching
│   ├── detection_webcam.py    # Bloque 1b: YOLOv8
│   ├── board_mapper.py        # Bloque 2: FEN
│   ├── stockfish_engine.py    # Bloque 3: análisis
│   └── pipeline.py            # Orquestador 4 hilos
│
├── ui/
│   ├── hud_window.py          # HUD flotante PyQt6
│   ├── overlay.py             # Overlay de flechas
│   └── tray_icon.py           # Icono de bandeja
│
├── utils/
│   ├── fen_cache.py           # Caché de posiciones FEN
│   ├── metrics.py             # Métricas de rendimiento
│   └── board_locator.py       # Auto-localización del tablero
│
├── assets/
│   ├── pieces/                # Templates PNG de piezas
│   └── extract_templates.py   # Extractor de templates
│
├── models/
│   └── chess_yolov8.pt        # Modelo YOLOv8 (descargar)
│
└── tests/
    ├── test_board_mapper.py
    ├── test_fen_cache.py
    └── test_stockfish_engine.py
```

### Pipeline asíncrono

```
Thread-1 (Capture)  ──→ frame_queue ──→ Thread-2 (Detect)
                                                │
                                          fen_queue
                                                │
                                        Thread-3 (Engine)
                                                │
                                         result_queue
                                                │
                                         Thread-4 (UI) ──→ HUD.update()
```

---

## Tests

```bash
# Ejecutar todos los tests
pytest tests/ -v

# Solo tests sin Stockfish (sin motor instalado)
pytest tests/ -v -k "not TestStockfishAnalyzer"

# Con cobertura
pip install pytest-cov
pytest tests/ --cov=core --cov=utils --cov-report=term-missing
```

---

## Métricas y Evaluación Académica

Ver [`evaluation.ipynb`](evaluation.ipynb) para el notebook Jupyter con:

- Benchmark de latencia end-to-end
- Curva latencia vs profundidad Stockfish
- Comparativa modo pantalla vs webcam
- Evaluación de precisión FEN (dataset anotado)
- Resultados mAP@0.5 del modelo YOLOv8

---

## Limitaciones conocidas

| Limitación | Impacto | Solución propuesta |
|---|---|---|
| Enroque y en-passant no inferibles de imagen | Configuración manual | `config.yaml → board.castling` |
| Templates copyrighted no incluidos | Solo modo genérico por defecto | Extractor + instrucciones |
| Animaciones de piezas | Debounce 300ms | `config.yaml → board.debounce_ms` |
| Condiciones de iluminación webcam | Precisión variable | Calibración de cámara |

---

## Licencia

MIT License — ver [LICENSE](LICENSE).

---

## Créditos

- [Stockfish](https://stockfishchess.org/) — motor de ajedrez de código abierto
- [python-chess](https://python-chess.readthedocs.io/) — librería de lógica de ajedrez
- [Ultralytics YOLOv8](https://docs.ultralytics.com/) — detección de objetos
- [PyQt6](https://pypi.org/project/PyQt6/) — interfaz gráfica
