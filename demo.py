"""Episodio en vivo de la parte C. Sin paquetes externos, ni acceso a red."""
import argparse
import json
from time import sleep

from comun import SALIDA
from parte_c import DIAS, episodio, leer_datos


def cargar_q():
    archivo = SALIDA / "C_Q.json"
    return {tuple(map(int, clave.split(","))): fila
            for clave, fila in json.loads(archivo.read_text(encoding="utf-8")).items()}


def mostrar(semana=1, pausa=0.0, manual=False):
    q, datos = cargar_q(), leer_datos("prueba")
    if not 1 <= semana <= len(datos):
        raise ValueError(f"La semana debe estar entre 1 y {len(datos)}.")
    print(f"Cafetería | Semana de prueba {semana} | Estado = (día, stock) | reset → (0, 0), 0, False")
    print("Día    Estado   Pide  Recibe  Demanda  Vende  Faltan  Sobran     R (USD)  Siguiente")
    total = 0.0
    for t in episodio(q, datos[semana - 1]):
        if manual:
            input("Enter para decidir el pedido...")
        elif pausa:
            sleep(pausa)
        total += t["recompensa"]
        nombre = DIAS[t["estado"][0]]
        print(f"{nombre}    {str(t['estado']):<8} {t['pedido']:>3} {t['recibidas']:>7} "
              f"{t['demanda']:>8} {t['ventas']:>6} {t['faltan']:>7} {t['sobran']:>7} "
              f"{t['recompensa']:>10.2f}   {t['siguiente']}", flush=True)
    print(f"Fin de semana | done = {t['fin']} | Retorno = {total:.2f} | Costo = USD {-total:.2f}")
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--semana", type=int, default=1)
    p.add_argument("--pausa", type=float, default=0, help="segundos entre acciones")
    p.add_argument("--manual", action="store_true", help="avanza un día al pulsar Enter")
    opciones = p.parse_args()
    mostrar(opciones.semana, opciones.pausa, opciones.manual)
