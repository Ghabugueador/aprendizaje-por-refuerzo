"""Pruebas de límites, transiciones, aprendizaje y archivos finales."""
import csv
import json
import unittest

import numpy as np

from comun import SALIDA, actualizar, media_movil
import parte_a as a
import parte_b as b
import parte_c as c
from demo import cargar_q


class TestAlgoritmo(unittest.TestCase):
    def test_actualizacion_y_terminal(self):
        q = [5.0, 99.0]
        actualizar(q, 0, 2, [10, 7], False, 0.1, 0.9)
        self.assertAlmostEqual(q[0], 5.6)
        actualizar(q, 1, 2, [10, 7], True, 1, 0.9)
        self.assertEqual(q[1], 2)

    def test_media_derecha(self):
        self.assertEqual(media_movil([4, 6, 10, 8], 2), [5, 8, 9])
        with self.assertRaises(ValueError):
            media_movil([1], 2)

    def test_bins_cartpole(self):
        for obs in list(zip(*a.CORTES)) + [(-8, 7, -1, 0.5), (0, 0, 0, 0)]:
            self.assertEqual(a.discretizar(obs), tuple(int(np.digitize(x, lim))
                                                      for x, lim in zip(obs, a.CORTES)))

    def test_saturacion_mountaincar(self):
        self.assertEqual(b.discretizar((-1.2, -0.07)), (0, 0))
        self.assertEqual(b.discretizar((0.6, 0.07)), (23, 23))
        self.assertEqual(b.discretizar((-2, 1)), (0, 23))

    def test_exploracion(self):
        self.assertLess(a.epsilon(1000), b.epsilon(1000))
        self.assertEqual(a.epsilon(3000), 0.02)
        self.assertEqual(b.epsilon(10000), 0.015)

    def test_evaluacion_congelada(self):
        q = np.load(SALIDA / "A_tablas.npz")["corregido"]
        original = q.copy()
        self.assertEqual(a.evaluar(q, 2), a.evaluar(q, 2))
        np.testing.assert_array_equal(q, original)


class TestCafeteria(unittest.TestCase):
    def test_transicion(self):
        e = c.Cafeteria()
        self.assertEqual(e.reset([3] * 7), ((0, 0), 0, False))
        self.assertEqual(e.step(4), ((1, 1), -2.25, False))
        self.assertEqual(e.step(0), ((2, 0), -4, False))
        self.assertEqual(e.detalle["faltan"], 2)

    def test_capacidad_y_fin(self):
        e = c.Cafeteria()
        e.reset([0] * 7)
        e.step(6)
        self.assertEqual(e.step(6), ((2, 8), -3, False))
        self.assertEqual(e.detalle["recibidas"], 2)
        for _ in range(5):
            s, r, fin = e.step(0)
        self.assertEqual((s, r, fin), ((7, 0), -2, True))
        with self.assertRaises(RuntimeError):
            e.step(0)

    def test_accion_invalida(self):
        e = c.Cafeteria()
        e.reset()
        with self.assertRaises(ValueError):
            e.step(1)

    def test_recompensa_incompleta(self):
        e = c.Cafeteria(penalizar_faltantes=False)
        e.reset([4] * 7)
        self.assertEqual(e.step(0)[1], 0)
        self.assertEqual(e.detalle["costo"], 8)

    def test_semanas_y_demo(self):
        for nombre, n in [("entrenamiento", 8000), ("prueba", 1000)]:
            datos = c.leer_datos(nombre)
            self.assertEqual(len(datos), n)
            self.assertTrue(all(len(f) == 7 and all(abs(d - u) <= 1
                                for d, u in zip(f, c.BASES)) for f in datos))
        pasos = list(c.episodio(cargar_q(), datos[0]))
        self.assertEqual(len(pasos), 7)
        self.assertTrue(pasos[-1]["fin"])
        self.assertEqual(sum(t["recompensa"] for t in pasos), -12.25)

    def test_experimentos(self):
        for parte, n in [("A", 3000), ("B", 10000), ("C", 8000)]:
            with (SALIDA / f"{parte}_entrenamiento.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), n)
        q = np.load(SALIDA / "B_Q.npy")
        self.assertEqual(q.shape, (24, 24, 3))
        self.assertTrue(np.isfinite(q).all())
        with (SALIDA / "B_evaluacion.csv").open() as f:
            metas = sum(int(row["meta"]) for row in csv.DictReader(f))
        self.assertEqual(metas, json.loads((SALIDA / "B_resumen.json").read_text())["metas_prueba"])
        m = json.loads((SALIDA / "C_resumen.json").read_text())
        self.assertGreater(m["ultimos_100"], m["primeros_100"])
        self.assertLess(m["aprendido"]["costo_medio"], m["fijo_4"]["costo_medio"])


if __name__ == "__main__":
    unittest.main()
