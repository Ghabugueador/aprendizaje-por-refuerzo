"""Utilidades compartidas para contrastar los experimentos A, B y C."""
import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
SALIDA = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"


def escribir_csv(ruta, encabezado, filas):
    ruta.parent.mkdir(exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(encabezado)
        w.writerows(filas)


def guardar_json(ruta, objeto):
    ruta.parent.mkdir(exist_ok=True)
    ruta.write_text(json.dumps(objeto, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def actualizar(fila, accion, recompensa, siguiente, terminal, alfa, gamma):
    """Q-learning fuera de política. Un corte externo no es un estado terminal."""
    objetivo = recompensa if terminal else recompensa + gamma * max(siguiente)
    fila[accion] += alfa * (objetivo - fila[accion])


def media_movil(valores, n=100):
    """Cada punto se alinea con el último episodio de una ventana completa."""
    if n < 1 or len(valores) < n:
        raise ValueError("Se necesita al menos una ventana completa.")
    suma = sum(valores[:n])
    medias = [suma / n]
    for i in range(n, len(valores)):
        suma += valores[i] - valores[i - n]
        medias.append(suma / n)
    return medias


def resumen(serie):
    return {"media": sum(serie) / len(serie), "maxima": max(serie),
            "minima": min(serie), "n": len(serie)}
