"""A. CartPole-v1. El notebook también contiene el fragmento literal de la guía."""
from bisect import bisect_right

import gymnasium as gym
import numpy as np

from comun import SALIDA, actualizar, escribir_csv, guardar_json, media_movil, resumen

N_BINS, N_EP = 10, 3000
LIMITES = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
CORTES = [np.linspace(l, h, N_BINS - 1) for l, h in LIMITES]
ALFA, GAMMA, EPS_MIN, DECAIMIENTO = 0.10, 0.98, 0.02, 0.9975


def discretizar(obs):
    # Con límites crecientes, bisect_right equivale a np.digitize(..., right=False).
    return tuple(bisect_right(b, x) for b, x in zip(CORTES, obs))


def epsilon(ep):
    """ep empieza en 1."""
    return max(EPS_MIN, DECAIMIENTO ** (ep - 1))


def entrenar(roto=False, n=N_EP, semilla=17):
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(semilla)
    q = np.zeros((N_BINS,) * 4 + (2,))
    curva = []
    try:
        for ep in range(1, n + 1):
            obs, _ = env.reset(seed=semilla + ep - 1)
            s = discretizar(obs)
            total, eps = 0.0, epsilon(ep)
            while True:
                if not roto and rng.random() < eps:
                    a = int(rng.integers(2))
                else:
                    a = int(np.argmax(q[s]))
                obs, r, termino, limite, _ = env.step(a)
                s2 = discretizar(obs)
                if roto:
                    # Réplica instrumentada de la fórmula de la consigna, con gamma = 0.
                    q[s][a] = ALFA * (r + 0.0 * np.max(q[s2]) - q[s][a])
                else:
                    actualizar(q[s], a, r, q[s2], termino, ALFA, GAMMA)
                total += r
                s = s2
                if termino or limite:
                    break
            curva.append(float(total))
    finally:
        env.close()
    return q, curva


def evaluar(q, n=20, semilla=50000):
    """Política codiciosa, sin escrituras en Q. Mismas semillas en las dos pruebas."""
    env = gym.make("CartPole-v1")
    totales = []
    try:
        for i in range(n):
            obs, _ = env.reset(seed=semilla + i)
            total = 0.0
            while True:
                a = int(np.argmax(q[discretizar(obs)]))
                obs, r, termino, limite, _ = env.step(a)
                total += r
                if termino or limite:
                    break
            totales.append(float(total))
    finally:
        env.close()
    return totales


def hito(curva, umbral=50, duracion=50):
    """Referencia descriptiva: primera de 50 ventanas consecutivas con MM100 >= 50."""
    medias = media_movil(curva)
    return next((j + 100 for j in range(len(medias) - duracion + 1)
                 if min(medias[j:j + duracion]) >= umbral), None)


def ejecutar():
    qr, roto = entrenar(roto=True)
    qc, corregido = entrenar()
    pr, pc = evaluar(qr), evaluar(qc)
    ep = hito(corregido)
    resultados = {"roto": resumen(pr), "corregido": resumen(pc), "hito": ep,
                  "epsilon_hito": epsilon(ep) if ep else None,
                  "mm_hito": media_movil(corregido)[ep - 100] if ep else None,
                  "ultimos_100": [media_movil(x)[-1] for x in (roto, corregido)]}
    escribir_csv(SALIDA / "A_entrenamiento.csv", ["episodio", "roto", "corregido", "epsilon"],
                 ((i, int(r), int(c), round(epsilon(i), 7)) for i, (r, c)
                  in enumerate(zip(roto, corregido), 1)))
    escribir_csv(SALIDA / "A_evaluacion.csv", ["semilla", "roto", "corregido"],
                 zip(range(50000, 50020), pr, pc))
    guardar_json(SALIDA / "A_resumen.json", resultados)
    np.savez_compressed(SALIDA / "A_tablas.npz", roto=qr, corregido=qc)
    print("CartPole | 20 episodios sin exploración por agente", resultados)
    return resultados


if __name__ == "__main__":
    ejecutar()
