"""Curvas alineadas al extremo derecho de cada ventana de 100 episodios."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from comun import SALIDA, FIGURAS, media_movil

TINTA, VERDE, ROJO, AZUL = "#162e43", "#00765e", "#bc422c", "#145996"


def formatter(v, _pos=None):
    return f"{v:,.0f}".replace(",", " ").replace("-", "−")


def panel(letra, ylabel, limite, ticks_x, ticks_y):
    FIGURAS.mkdir(exist_ok=True)
    with (SALIDA / f"{letra}_entrenamiento.csv").open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    resumen = json.loads((SALIDA / f"{letra}_resumen.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(9.5, 3.72))
    fig.subplots_adjust(left=0.105, right=0.965, top=0.85, bottom=0.21)
    ax.set(xticks=ticks_x, yticks=ticks_y, xlim=(0, len(filas)), ylim=limite)
    for eje in (ax.xaxis, ax.yaxis):
        eje.set_major_formatter(FuncFormatter(formatter))
    ax.tick_params(length=0, colors=TINTA, labelsize=11.2, pad=7)
    ax.set_ylabel(ylabel, color=TINTA, fontsize=11.5, labelpad=7)
    ax.set_xlabel("Episodio de entrenamiento", color=TINTA, fontsize=11.5, labelpad=7)
    ax.grid(axis="y", color="#d6e1e4", lw=0.9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax, filas, resumen


def trazar(ax, filas, campo, color, etiqueta, estilo="-"):
    y = media_movil([float(f[campo]) for f in filas])
    x = range(100, len(filas) + 1)
    ax.plot(x, y, lw=1.9, color=color, label=etiqueta, linestyle=estilo)
    ax.scatter([x[-1]], [y[-1]], color=color, s=28, clip_on=False, zorder=6)
    return y


def terminar(fig, ax, nombre):
    ax.legend(loc="lower left", ncols=2, fontsize=11.5, frameon=False, labelcolor=TINTA,
              bbox_to_anchor=(0, 1.04), borderaxespad=0, handlelength=2.4, columnspacing=2)
    ax.text(1, 1.105, "Media móvil de 100 episodios", color="#466173",
            transform=ax.transAxes, ha="right", va="center", fontsize=11)
    archivo = FIGURAS / f"{nombre}.png"
    fig.savefig(archivo, dpi=190, facecolor="white")
    plt.close(fig)
    return archivo


def cartpole():
    fig, ax, filas, info = panel("A", "Recompensa", (0, 150), range(0, 3001, 500), range(0, 151, 30))
    y = trazar(ax, filas, "corregido", VERDE, "Corregido")
    trazar(ax, filas, "roto", ROJO, "Roto", "--")
    ep = info["hito"]
    if ep:
        punto = (ep, y[ep - 100])
        ax.scatter(*punto, color=VERDE, s=60, edgecolors="white", zorder=5)
        etiqueta = f"Episodio {ep}  ·  ε = {info['epsilon_hito']:.3f}".replace(".", ",")
        ax.annotate(etiqueta, punto, xytext=(730, 47), color=TINTA, va="center", fontsize=11.5,
                    arrowprops=dict(arrowstyle="-", color="#597180"))
    return terminar(fig, ax, "A_cartpole")


def mountaincar():
    fig, ax, filas, info = panel("B", "Recompensa", (-204, -130), range(0, 10001, 2000),
                                  range(-200, -129, 10))
    y = trazar(ax, filas, "retorno", AZUL, "MountainCar")
    ep = info["primera_meta"]
    if ep:
        punto = (ep, y[ep - 100])
        ax.scatter(*punto, s=50, color=AZUL, edgecolors="white", zorder=6)
        ax.annotate(f"Primera meta\nEpisodio {ep:,}".replace(",", " "), punto,
                    xytext=(420, -166), fontsize=11.3, color=TINTA,
                    arrowprops=dict(arrowstyle="-", color="#597180"))
    return terminar(fig, ax, "B_mountaincar")


def cafeteria():
    fig, ax, filas, info = panel("C", "Recompensa (USD)", (-22.5, -12), range(0, 8001, 1000),
                                  range(-22, -11, 2))
    y = trazar(ax, filas, "retorno", VERDE, "Cafetería")
    ax.annotate(f"Últimas 100 semanas\n{y[-1]:.2f} USD".replace(".", ",").replace("-", "−"),
                (len(filas), y[-1]), xytext=(7400, -18.4), fontsize=11.3,
                ha="right", color=TINTA, arrowprops=dict(arrowstyle="-", color="#597180"))
    return terminar(fig, ax, "C_cafeteria")


if __name__ == "__main__":
    for grafica in (cartpole, mountaincar, cafeteria):
        print(grafica())
