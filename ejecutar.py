"""Reconstruye los tres experimentos y sus gráficas desde la raíz del proyecto."""
import parte_a
import parte_b
import parte_c
import graficas

if __name__ == "__main__":
    for parte, grafica in [(parte_a, graficas.cartpole), (parte_b, graficas.mountaincar),
                           (parte_c, graficas.cafeteria)]:
        print(f"\n--- {parte.__doc__} ---", flush=True)
        parte.ejecutar()
        print(grafica(), flush=True)
