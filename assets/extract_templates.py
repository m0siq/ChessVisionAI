"""
assets/extract_templates.py — Extractor de Templates de Piezas

Script interactivo para capturar y guardar sprites de piezas de ajedrez
directamente desde la pantalla.

Uso:
    python assets/extract_templates.py --theme chess_com
    python assets/extract_templates.py --theme lichess

El script abre la pantalla, detecta el tablero y permite al usuario
hacer clic en cada celda para guardar el sprite de la pieza.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Asegurar que el directorio raíz está en el path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
from rich.console import Console
from rich.prompt import Prompt

console = Console()

PIECE_NAMES = [
    "white-king", "white-queen", "white-rook",
    "white-bishop", "white-knight", "white-pawn",
    "black-king", "black-queen", "black-rook",
    "black-bishop", "black-knight", "black-pawn",
]

CELL_SIZE = 100


def capture_screenshot() -> np.ndarray:
    """Captura la pantalla completa."""
    import mss
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        raw = np.array(sct.grab(monitor))
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)


def main():
    parser = argparse.ArgumentParser(description="Extractor de templates de piezas")
    parser.add_argument("--theme", default="chess_com",
                        help="Nombre del tema (chess_com, lichess, etc.)")
    parser.add_argument("--cell-size", type=int, default=CELL_SIZE,
                        help="Tamaño de celda en píxeles (default: 100)")
    args = parser.parse_args()

    output_dir = Path(__file__).parent / "pieces" / args.theme
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[green]Extractor de templates — Tema: {args.theme}[/green]")
    console.print(f"[dim]Los templates se guardarán en: {output_dir}[/dim]\n")
    console.print("[yellow]Instrucciones:[/yellow]")
    console.print("1. Abre el tablero en el navegador con el tema deseado.")
    console.print("2. Cuando se abra la ventana, haz clic en cada pieza indicada.")
    console.print("3. Presiona Enter en la terminal para continuar con la siguiente pieza.\n")

    input("Presiona Enter cuando el tablero esté visible en pantalla...")

    screenshot = capture_screenshot()

    # Seleccionar región del tablero
    console.print("\n[yellow]Selecciona la región del tablero completo:[/yellow]")
    scale = 0.6
    preview = cv2.resize(
        cv2.cvtColor(screenshot, cv2.COLOR_RGB2BGR),
        (0, 0), fx=scale, fy=scale
    )
    roi = cv2.selectROI("Selecciona el tablero completo", preview, fromCenter=False)
    cv2.destroyAllWindows()

    if roi == (0, 0, 0, 0):
        console.print("[red]No se seleccionó región. Saliendo.[/red]")
        return

    x, y, w, h = [int(v / scale) for v in roi]
    board_img = screenshot[y:y+h, x:x+w]
    board_img = cv2.resize(board_img, (800, 800))

    captured = 0
    for piece_name in PIECE_NAMES:
        console.print(f"\n[cyan]Pieza: {piece_name}[/cyan]")
        console.print("Haz clic en la casilla que contiene esta pieza en la ventana.")

        clicked_cell = [None]

        def mouse_callback(event, cx, cy, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                col = max(0, min(7, int(cx / 100)))
                row = max(0, min(7, int(cy / 100)))
                clicked_cell[0] = (row, col)

        preview_board = cv2.cvtColor(board_img, cv2.COLOR_RGB2BGR).copy()
        # Dibujar cuadrícula
        for i in range(1, 8):
            cv2.line(preview_board, (i * 100, 0), (i * 100, 800), (0, 255, 0), 1)
            cv2.line(preview_board, (0, i * 100), (800, i * 100), (0, 255, 0), 1)

        cv2.putText(preview_board, f"Haz clic en: {piece_name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.namedWindow("Extractor")
        cv2.setMouseCallback("Extractor", mouse_callback)
        cv2.imshow("Extractor", preview_board)

        while clicked_cell[0] is None:
            key = cv2.waitKey(30)
            if key == 27:  # Esc = saltar
                console.print(f"[yellow]Saltando {piece_name}[/yellow]")
                break

        cv2.destroyAllWindows()

        if clicked_cell[0] is None:
            continue

        row, col = clicked_cell[0]
        y1, y2 = row * 100, (row + 1) * 100
        x1, x2 = col * 100, (col + 1) * 100
        cell = board_img[y1:y2, x1:x2]

        out_path = output_dir / f"{piece_name}.png"
        cv2.imwrite(str(out_path), cv2.cvtColor(cell, cv2.COLOR_RGB2BGR))
        captured += 1
        console.print(f"[green]✓ Guardado: {out_path}[/green]")

    console.print(f"\n[bold green]Extracción completada: {captured}/{len(PIECE_NAMES)} templates guardados.[/bold green]")
    console.print(f"[dim]Directorio: {output_dir}[/dim]")


if __name__ == "__main__":
    main()
