# models/README.md — Modelo YOLOv8 para Detección de Piezas

El modelo YOLOv8 (`chess_yolov8.pt`) es necesario únicamente para el **modo webcam**.
El modo pantalla (template matching) funciona sin este archivo.

## Descarga del modelo

### Opción 1 — Roboflow Universe (recomendado)

Modelo entrenado en ~5.000 imágenes de tableros físicos:

```bash
# Instalar Roboflow CLI
pip install roboflow

# Descargar modelo
python -c "
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_API_KEY')
project = rf.workspace().project('chess-pieces-detector-zjl2g')
model = project.version(1).download('yolov8')
"
```

URL: https://universe.roboflow.com/chess-pieces-detector-zjl2g

### Opción 2 — Kaggle Dataset

```bash
# Con la CLI de Kaggle configurada:
kaggle datasets download -d anatolii24/chess-pieces-dataset
```

### Opción 3 — Entrenar el propio modelo

```bash
# Descargar dataset y entrenar con YOLOv8
pip install ultralytics
yolo train data=chess_dataset.yaml model=yolov8n.pt epochs=50 imgsz=640
```

## Clases esperadas (12 clases)

El modelo debe estar entrenado para reconocer exactamente estas 12 clases:

| ID | Clase         | ID | Clase         |
|----|---------------|----|---------------|
|  0 | white-king    |  6 | black-king    |
|  1 | white-queen   |  7 | black-queen   |
|  2 | white-rook    |  8 | black-rook    |
|  3 | white-bishop  |  9 | black-bishop  |
|  4 | white-knight  | 10 | black-knight  |
|  5 | white-pawn    | 11 | black-pawn    |

## Ubicación del modelo

Coloca el archivo `.pt` en este directorio:

```
chess-vision-ai/
└── models/
    └── chess_yolov8.pt   ← aquí
```

O cambia la ruta en `config.yaml`:

```yaml
detection:
  model_path: /ruta/absoluta/a/mi_modelo.pt
```

## Verificar el modelo

```python
from ultralytics import YOLO
model = YOLO("models/chess_yolov8.pt")
print(model.info())
```
