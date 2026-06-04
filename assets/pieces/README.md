# assets/pieces/README.md — Templates de Piezas de Ajedrez

Los templates son imágenes PNG de cada pieza de ajedrez (100×100px) usadas
para el template matching en modo pantalla.

## Estructura de directorios

```
assets/pieces/
├── generic/        ← Detector genérico (no requiere templates)
├── chess_com/      ← Tema "Neo" de chess.com (añadir manualmente)
└── lichess/        ← Tema "cburnett" de lichess (añadir manualmente)
```

## Nombres de archivo esperados

Cada tema debe tener los siguientes 12 archivos PNG:

```
white-king.png    black-king.png
white-queen.png   black-queen.png
white-rook.png    black-rook.png
white-bishop.png  black-bishop.png
white-knight.png  black-knight.png
white-pawn.png    black-pawn.png
```

## Cómo extraer templates de chess.com

1. Abre chess.com y entra en una partida con el tema "Neo".
2. Usa la captura de pantalla: `python assets/extract_templates.py`
3. Haz clic en cada pieza cuando se te pida.

## Cómo extraer templates de lichess

1. Abre lichess.org con el tema "cburnett".
2. Descarga los SVG oficiales desde:
   https://github.com/ornicar/lila/tree/master/public/piece/cburnett
3. Conviértelos a PNG con Inkscape o GIMP (100×100px).

## Modo genérico (sin templates)

El modo genérico detecta piezas por luminosidad de celda (sin templates).
**Limitación:** solo detecta si hay pieza y su color (blanca/negra),
no el tipo de pieza (rey, dama, etc.). Suficiente para probar el pipeline.

Para análisis real, se recomiendan templates de alta calidad.
