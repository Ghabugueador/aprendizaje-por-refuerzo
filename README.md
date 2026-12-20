# Aprendizaje por refuerzo con Q-learning

Tres experimentos de Base de Conocimiento, Ingeniería de Software, ESPOCH. El [cuaderno ejecutado](Tarea_3.ipynb) incluye el código original de la guía, las correcciones, los datos generados y los tres gráficos con media móvil de 100 episodios.

| Parte | Entrenamiento | Prueba sin exploración |
|---|---|---|
| A · CartPole-v1 | 3 000 episodios por agente | 9,35 puntos con el agente roto y 87,45 con el corregido en 20 inicios emparejados |
| B · MountainCar-v0 | 10 000 episodios | 99 metas en 100 intentos y recompensa media de −154,99 |
| C · Cafetería | 8 000 semanas por política entrenada | Costo de 13,032 USD por semana y 98,17 % de la demanda atendida en 1 000 semanas nuevas |

## Ejecución rápida

Para demostrar una semana con la política ya aprendida solo se necesita Python 3. Desde la raíz del proyecto se puede ejecutar cualquiera de estos comandos.

```bash
python3 demo.py
python3 demo.py --semana 1 --manual
python3 demo.py --semana 2 --pausa 3
```

En modo manual, pulsar Enter ejecuta un día. El agente consulta el día y las existencias antes de conocer la demanda. El archivo [C_Q.json](resultados/C_Q.json) guarda los cuatro valores por estado, en el orden de pedidos 0, 2, 4 y 6.

## Reproducir el entrenamiento

Se probó en Python 3.12 con Gymnasium 1.2.3, NumPy 2.3.5 y Matplotlib 3.10.8. Usar Python 3.11, 3.12 o 3.13 para las versiones fijadas. En Fedora o Linux, desde esta carpeta, ejecutar lo siguiente.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ejecutar.py
python -m unittest discover -s tests -v
```

En Windows se puede sustituir la activación por el uso directo de `.venv\Scripts\python.exe` en los tres últimos comandos. Si el Python del sistema es más reciente, crear el entorno con `python3.12 -m venv .venv`. Para Jupyter o Colab también se puede abrir [Tarea_3.ipynb](Tarea_3.ipynb) por separado y ejecutar sus celdas en orden. El cuaderno reconstruye sus propios archivos.

## A · Diagnóstico de CartPole

[parte_a.py](parte_a.py) compara dos agentes con las mismas discretizaciones e inicios. La celda literal de la consigna se mantiene aparte porque no registra retornos. En la réplica instrumentada se conservan la selección codiciosa, el descuento cero y la actualización que pierde la estimación anterior. La variante corregida usa ε-greedy, reduce ε por episodio, fija γ en 0,98 y suma la corrección temporal a Q. [comun.py](comun.py) separa el fin natural de un corte de tiempo.

![La curva corregida supera la del agente roto.](figuras/A_cartpole.png)

El hito del episodio 354 marca la primera de 50 ventanas seguidas con media de al menos 50. Es una referencia descriptiva. Los 20 pares de evaluación se pueden auditar en [A_evaluacion.csv](resultados/A_evaluacion.csv). Los dos agentes se entrenaron con semillas de inicio 17 a 3016 y se probaron con 50000 a 50019.

## B · MountainCar

[parte_b.py](parte_b.py) imprime los espacios y ejecuta cinco episodios aleatorios antes de entrenar. Posición y velocidad se dividen en 24 intervalos por eje. Las tres acciones son acelerar a la izquierda, no acelerar y acelerar a la derecha. La [tabla Q](resultados/B_Q.npy) tiene 1 728 valores. El reloj corta a los 200 pasos. El éxito se identifica con la señal de terminación, incluso si coincide con ese último paso.

![Recompensa de MountainCar durante 10 000 episodios.](figuras/B_mountaincar.png)

```bash
python -c "import numpy as np; q=np.load('resultados/B_Q.npy'); print(q.shape, q.size, q[9,12,:])"
```

Los inicios de entrenamiento usan las semillas 17 a 10016, las acciones aleatorias de referencia parten de 40000 y las 100 pruebas de 50000 a 50099. [Evaluación completa](resultados/B_evaluacion.csv).

## C · Cafetería

[parte_c.py](parte_c.py) usa únicamente la biblioteca estándar. Cada fila de [entrenamiento](datos/demanda_entrenamiento.csv) y [prueba](datos/demanda_prueba.csv) contiene una semana simulada. Los escenarios se generan con semillas independientes, 17 y 70017. La demanda base de lunes a domingo es 2, 3, 3, 4, 5, 2 y 1 unidades, con perturbaciones independientes de −1, 0 o +1 y probabilidades de 25 %, 50 % y 25 %. No hay datos de clientes reales.

La capacidad es de ocho unidades. Se cobra 0,50 USD por unidad recibida, 0,25 por sobrante y 2 por unidad no atendida. La recompensa es el costo negativo y el descuento semanal es 1. Los pedidos se reducen al espacio disponible. El domingo se contabilizan los sobrantes y termina el episodio.

![La recompensa semanal aumenta al reducirse el costo.](figuras/C_cafeteria.png)

[Evaluación por semana](resultados/C_evaluacion.csv) compara, con el mismo costo completo, un agente entrenado sin penalizar faltantes, un pedido fijo de cuatro y el agente entrenado con el costo completo. El ahorro de 34,35 % frente al pedido fijo implica una pequeña reducción del nivel de servicio. Las conclusiones describen una semilla de entrenamiento y las condiciones simuladas.

## Archivos y referencias

- [ejecutar.py](ejecutar.py) reconstruye las tres partes. [graficas.py](graficas.py) regenera solo las curvas desde los CSV.
- [resultados](resultados) contiene los retornos, evaluaciones, tablas Q y resúmenes JSON. [tests](tests) incluye las pruebas automatizadas.
- [Gymnasium, CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/), [MountainCar](https://gymnasium.farama.org/environments/classic_control/mountain_car/) y [tratamiento del límite temporal](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
- Watkins, C. J. C. H., y Dayan, P. (1992). [Q-learning](https://doi.org/10.1007/BF00992698). Machine Learning, 8, 279–292.
