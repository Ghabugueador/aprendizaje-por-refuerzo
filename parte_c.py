"""C. Inventario semanal de jugos en una cafetería. Solo biblioteca estándar."""
import csv
import random
from collections import defaultdict

from comun import DATOS, SALIDA, actualizar, escribir_csv, guardar_json, media_movil

DIAS = ("Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom")
BASES = (2, 3, 3, 4, 5, 2, 1)
ACCIONES = (0, 2, 4, 6)
CAPACIDAD = 8
ALFA, GAMMA = 0.12, 1.0
N_TRAIN, N_TEST = 8000, 1000


def semana_aleatoria(rng):
    """Ruido diario independiente: -1, 0, 1 con probabilidades 1/4, 1/2, 1/4."""
    return tuple(base + rng.choice((-1, 0, 0, 1)) for base in BASES)


def preparar_datos():
    """Se guarda el conjunto sintético y se lee el mismo archivo en los experimentos."""
    for nombre, n, semilla in (("entrenamiento", N_TRAIN, 17), ("prueba", N_TEST, 70017)):
        rng = random.Random(semilla)
        escribir_csv(DATOS / f"demanda_{nombre}.csv", ["semana", *DIAS],
                     ((i + 1, *semana_aleatoria(rng)) for i in range(n)))


def leer_datos(nombre):
    with (DATOS / f"demanda_{nombre}.csv").open(encoding="utf-8", newline="") as f:
        return [tuple(int(fila[d]) for d in DIAS) for fila in csv.DictReader(f)]


class Cafeteria:
    """Estado (día 0..6, stock 0..8), terminal (7,0). La demanda se revela al vender."""

    def __init__(self, penalizar_faltantes=True, semilla=17):
        self.penalizar = penalizar_faltantes
        self.rng = random.Random(semilla)
        self.fin = True

    def reset(self, demandas=None):
        self._demandas = tuple(demandas) if demandas is not None else semana_aleatoria(self.rng)
        if len(self._demandas) != 7 or any(d < 0 or not isinstance(d, int) for d in self._demandas):
            raise ValueError("Se requieren siete demandas enteras no negativas.")
        self.dia, self.stock, self.fin = 0, 0, False
        self.detalle = {}
        return (self.dia, self.stock), 0.0, self.fin

    def step(self, action):
        if self.fin:
            raise RuntimeError("Llame a reset() antes de iniciar otra semana.")
        if action not in ACCIONES:
            raise ValueError("Pida 0, 2, 4 o 6 unidades.")
        recibidas = min(action, CAPACIDAD - self.stock)
        disponible = self.stock + recibidas
        demanda = self._demandas[self.dia]
        ventas = min(disponible, demanda)
        faltan = demanda - ventas
        self.stock = disponible - ventas
        # Costos en USD: compra, conservación por unidad sobrante y venta perdida.
        costo = 0.50 * recibidas + 0.25 * self.stock
        costo_real = costo + 2.0 * faltan
        recompensa = -(costo_real if self.penalizar else costo)
        self.detalle = dict(recibidas=recibidas, demanda=demanda, ventas=ventas,
                            faltan=faltan, sobran=self.stock, costo=costo_real)
        self.dia += 1
        self.fin = self.dia == 7
        estado = (7, 0) if self.fin else (self.dia, self.stock)
        return estado, recompensa, self.fin


def mejor(fila):
    """En un empate, escoger el pedido más pequeño."""
    return max(range(len(ACCIONES)), key=fila.__getitem__)


def entrenar(semanas, penalizar=True, semilla=2718):
    rng, env = random.Random(semilla), Cafeteria(penalizar)
    q = defaultdict(lambda: [0.0] * len(ACCIONES))
    curva = []
    for i, semana in enumerate(semanas):
        s, total, fin = env.reset(semana)
        eps = max(0.02, 0.9 * 0.9993 ** i)
        while not fin:
            j = rng.randrange(4) if rng.random() < eps else mejor(q[s])
            s2, r, fin = env.step(ACCIONES[j])
            actualizar(q[s], j, r, q[s2], fin, ALFA, GAMMA)
            total += r
            s = s2
        curva.append(total)
    return dict(q), curva


def episodio(q, semana, fijo=None):
    """Ejecuta sin exploración. La evaluación siempre usa el costo completo."""
    env = Cafeteria()
    s, _, fin = env.reset(semana)
    while not fin:
        a = fijo if fijo is not None else ACCIONES[mejor(q.get(s, [0.0] * len(ACCIONES)))]
        s2, r, fin = env.step(a)
        yield dict(estado=s, pedido=a, **env.detalle, recompensa=r, siguiente=s2, fin=fin)
        s = s2


def evaluar(q, semanas, fijo=None):
    costos, faltantes, demanda = [], 0, 0
    for semana in semanas:
        costo = 0.0
        for t in episodio(q, semana, fijo):
            costo += t["costo"]
            faltantes += t["faltan"]
            demanda += t["demanda"]
        costos.append(costo)
    return {"costo_medio": sum(costos) / len(semanas), "faltantes_medios": faltantes / len(semanas),
            "servicio_pct": 100 * (1 - faltantes / demanda)}, costos


def ejecutar():
    preparar_datos()
    train, test = leer_datos("entrenamiento"), leer_datos("prueba")
    q, curva = entrenar(train)
    q_incompleta, _ = entrenar(train, penalizar=False)
    evaluaciones = {"primeros_100": media_movil(curva)[0], "ultimos_100": media_movil(curva)[-1]}
    detalle = {}
    for nombre, tabla, accion in (("sin_penalizacion", q_incompleta, None),
                                  ("fijo_4", None, 4), ("aprendido", q, None)):
        evaluaciones[nombre], detalle[nombre] = evaluar(tabla, test, accion)
    escribir_csv(SALIDA / "C_entrenamiento.csv", ["episodio", "retorno"],
                 enumerate(curva, 1))
    escribir_csv(SALIDA / "C_evaluacion.csv", ["semana", *detalle],
                 zip(range(1, len(test) + 1), *detalle.values()))
    guardar_json(SALIDA / "C_resumen.json", evaluaciones)
    guardar_json(SALIDA / "C_Q.json", {f"{d},{s}": v for (d, s), v in sorted(q.items())})
    print("Cafetería | 1000 semanas de prueba", evaluaciones)
    return evaluaciones


if __name__ == "__main__":
    ejecutar()
