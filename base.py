import numpy as np
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

def timer(func):
    """Decorador que registra la duración de la última ejecución en `func.last_duration`."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        wrapper.last_duration = end - start
        return result
    return wrapper


class IGameOfLife(ABC):
    """Interfaz para definir la API del Juego de la Vida."""

    @abstractmethod
    def step(self):
        """Avanza una generación del juego."""
        pass

    @abstractmethod
    def run(self, steps: int):
        """
        Ejecuta varias generaciones.

        Args:
            steps (int): Número de generaciones a simular.
        """
        pass

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """
        Devuelve una copia del tablero.

        Returns:
            np.ndarray: Matriz binaria con 1 = vivo, 0 = muerto.
        """
        pass


class GameOfLife(IGameOfLife):
    """Implementación secuencial del Juego de la Vida de Conway."""

    def __init__(self, rows: int, cols: int, initial_state: np.ndarray = None):
        """
        Inicia el tablero.

        Args:
            rows (int): Número de filas.
            cols (int): Número de columnas.
            initial_state (np.ndarray, opcional): Estado inicial personalizado.
        """
        self.rows = rows
        self.cols = cols
        if initial_state is not None:
            assert initial_state.shape == (rows, cols), "El estado inicial no coincide con las dimensiones"
            self.state = initial_state.copy()
        else:
            # Genera un tablero aleatorio de 0 y 1
            self.state = np.random.choice([0, 1], size=(rows, cols))

    @timer
    def step(self):
        """Calcula y aplica las reglas para avanzar una generación."""
        # Cuenta vecinos usando desplazamientos de la matriz
        neighbors = sum(
            np.roll(np.roll(self.state, dr, axis=0), dc, axis=1)
            for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        )
        # Aplica reglas de Conway
        self.state = np.where(
            (self.state == 1) & ((neighbors == 2) | (neighbors == 3)) |
            (self.state == 0) & (neighbors == 3),
            1, 0
        )

    def run(self, steps: int):
        """
        Ejecuta múltiples pasos de simulación.

        Args:
            steps (int): Cantidad de generaciones a simular.
        """
        for _ in range(steps):
            self.step()

    def get_state(self) -> np.ndarray:
        """
        Obtiene el estado tablero.

        Returns:
            np.ndarray: Copia del tablero actual.
        """
        return self.state.copy()


class ParallelGameOfLife(GameOfLife):
    """Implementación paralela del Juego de la Vida usando hilos."""

    def __init__(self, rows: int, cols: int, initial_state: np.ndarray = None, workers: int = 4):
        """
        Args:
            rows (int): Número de filas.
            cols (int): Número de columnas.
            initial_state (np.ndarray, opcional): Estado inicial.
            workers (int): Cantidad de hilos para el paralelismo.
        """
        super().__init__(rows, cols, initial_state)
        self.workers = workers

    @timer
    def step(self):
        """Calcula una generación usando múltiples hilos para acelerar el procesamiento."""
        # Cuenta vecinos una única vez
        neighbors = sum(
            np.roll(np.roll(self.state, dr, axis=0), dc, axis=1)
            for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if not (dr == 0 and dc == 0)
        )

        def update_slice(idx_pair):
            """
            Actualiza un segmento de filas.

            Args:
                idx_pair (tuple): Par (start, end) de índices de fila.
            Returns:
                np.ndarray: Submatriz actualizada para ese rango de filas.
            """
            start, end = idx_pair
            sub = self.state[start:end]
            neigh = neighbors[start:end]
            return np.where(
                (sub == 1) & ((neigh == 2) | (neigh == 3)) |
                (sub == 0) & (neigh == 3),
                1, 0
            )

        # Divide las filas en ~chunks iguales
        chunk = int(np.ceil(self.rows / self.workers))
        slices = [(i, min(i + chunk, self.rows)) for i in range(0, self.rows, chunk)]

        new_state = np.zeros_like(self.state)
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            for (start, end), updated in zip(slices, executor.map(update_slice, slices)):
                new_state[start:end] = updated

        # Reemplaza el estado con la nueva generación
        self.state = new_state
