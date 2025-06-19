
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from base import IGameOfLife, ParallelGameOfLife, GameOfLife
import numpy as np


def animate_game(game: IGameOfLife, steps: int = 50, interval: int = 200):
    """
    Crea y retorna una animación de Matplotlib para el Juego de la Vida.

    Args:
        game (IGameOfLife): Instancia del juego a animar.
        steps (int): Número de generaciones a mostrar en la animación.
        interval (int): Milisegundos entre fotogramas.

    Returns:
        matplotlib.animation.FuncAnimation: Objeto de animación.
    """
    fig, ax = plt.subplots()
    img = ax.imshow(game.get_state(), cmap='binary')
    ax.set_title("Conway's Game of Life")

    def _update(frame):
        """
        Función interna para actualizar cada fotograma.

        Args:
            frame (int): Índice del fotograma (no usado directamente).

        Returns:
            tuple: Elemento(s) actualizados para Matplotlib.
        """
        game.step()
        img.set_data(game.get_state())
        return (img,)

    return animation.FuncAnimation(
        fig, _update, frames=steps, interval=interval, blit=True
    )


def measure_performance(sizes, steps: int = 10):
    """
    Mide el tiempo de ejecución de la función `step()` para versiones secuencial y paralela.

    Args:
        sizes (list[int]): Lista de dimensiones n para tableros n x n.
        steps (int): Número de iteraciones a medir por tamaño.

    Returns:
        tuple[list[float], list[float]]: Tiempos promedio por paso para secuencial y paralelo.
    """
    seq_times = []
    par_times = []

    for n in sizes:
        init = np.random.choice([0, 1], size=(n, n))

        # Versión secuencial
        g_seq = GameOfLife(n, n, init)
        for _ in range(steps):
            g_seq.step()
        seq_times.append(g_seq.step.last_duration)

        # Versión paralela
        g_par = ParallelGameOfLife(n, n, init)
        for _ in range(steps):
            g_par.step()
        par_times.append(g_par.step.last_duration)

    return seq_times, par_times


def snapshot_sequence(game: IGameOfLife, steps: int = 5):
    """
    Muestra una serie de instantáneas del estado del juego a lo largo de varias generaciones.

    Args:
        game (IGameOfLife): Instancia del juego.
        steps (int): Número de generaciones a capturar.
    """
    states = [game.get_state()]
    for _ in range(steps):
        game.step()
        states.append(game.get_state())

    fig, axes = plt.subplots(1, len(states), figsize=(len(states)*2, 2))
    for ax, st in zip(axes, states):
        ax.imshow(st, cmap='binary')
        ax.axis('off')
    plt.show()
