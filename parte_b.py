"""B. Q-learning tabular para MountainCar-v0 con la recompensa original."""
import gymnasium as gym
import numpy as np

from comun import SALIDA, actualizar, escribir_csv, guardar_json, media_movil, resumen

BINS = 24
N_EP = 10000
ALFA, GAMMA = 0.15, 0.995
EPS_INI, EPS_MIN, DECAIMIENTO = 0.8, 0.015, 0.9995


def discretizar(obs):
    # Extremos exactos y eventuales redondeos de float32 se saturan en 0..23.
    x, v = map(float, obs)
    i = min(BINS - 1, max(0, int((x + 1.2) * BINS / 1.8)))
    j = min(BINS - 1, max(0, int((v + 0.07) * BINS / 0.14)))
    return i, j


def epsilon(ep):
    return max(EPS_MIN, EPS_INI * DECAIMIENTO ** (ep - 1))


def probar(q=None, n=5, semilla=40000):
    """Una tabla ausente indica acciones al azar. Con Q se usa argmax sin aprender."""
    env = gym.make("MountainCar-v0")
    env.action_space.seed(semilla)
    if q is None:
        print("Observaciones:", env.observation_space, "| Acciones:", env.action_space)
    resultados = []
    try:
        for i in range(n):
            obs, _ = env.reset(seed=semilla + i)
            total = 0
            while True:
                a = env.action_space.sample() if q is None else int(np.argmax(q[discretizar(obs)]))
                obs, r, termino, limite, _ = env.step(a)
                total += int(r)
                if termino or limite:
                    break
            # Una meta justo en el paso 200 también es un éxito.
            resultados.append((semilla + i, total, int(termino)))
    finally:
        env.close()
    return resultados


def entrenar(n=N_EP, semilla=17):
    env = gym.make("MountainCar-v0")
    rng = np.random.default_rng(semilla)
    # Ejes: posición, velocidad y acción (izquierda, sin aceleración, derecha).
    q = np.zeros((BINS, BINS, env.action_space.n))
    historia = []
    try:
        for ep in range(1, n + 1):
            obs, _ = env.reset(seed=semilla + ep - 1)
            s, eps, total = discretizar(obs), epsilon(ep), 0
            while True:
                a = int(rng.integers(3)) if rng.random() < eps else int(np.argmax(q[s]))
                obs, r, termino, limite, _ = env.step(a)
                s2 = discretizar(obs)
                actualizar(q[s], a, r, q[s2], termino, ALFA, GAMMA)
                s, total = s2, total + int(r)
                if termino or limite:
                    break
            historia.append((ep, total, int(termino), round(eps, 7)))
    finally:
        env.close()
    return q, historia


def ejecutar():
    azar = probar()
    print("Cinco retornos aleatorios:", [x[1] for x in azar])
    q, historia = entrenar()
    prueba = probar(q, n=100, semilla=50000)
    print("Forma de Q:", q.shape, "| Entradas:", q.size, "| Q[9, 12, :] =", q[9, 12, :])
    curva = [fila[1] for fila in historia]
    metricas = {"azar": [x[1] for x in azar], "metas_azar": sum(x[2] for x in azar),
                "primera_meta": next((i for i, _, ok, _ in historia if ok), None),
                "primeros_100": media_movil(curva)[0], "ultimos_100": media_movil(curva)[-1],
                "metas_ultimos_100": sum(x[2] for x in historia[-100:]),
                "evaluacion": resumen([x[1] for x in prueba]),
                "metas_prueba": sum(x[2] for x in prueba)}
    print("MountainCar", metricas)
    for nombre, lista in [("azar", azar), ("evaluacion", prueba)]:
        escribir_csv(SALIDA / f"B_{nombre}.csv", ["semilla", "retorno", "meta"], lista)
    escribir_csv(SALIDA / "B_entrenamiento.csv", ["episodio", "retorno", "meta", "epsilon"], historia)
    np.save(SALIDA / "B_Q.npy", q)
    guardar_json(SALIDA / "B_resumen.json", metricas)
    return metricas


if __name__ == "__main__":
    ejecutar()
