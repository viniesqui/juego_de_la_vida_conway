from base import GameOfLife
from benchmark import snapshot_sequence, measure_performance, animate_game
import numpy as np
import matplotlib.pyplot as plt


if __name__ == "__main__":
    # 1) Snapshot a glider pattern
    glider = np.zeros((32, 32), dtype=int)
    for r, c in [(1,0),(2,1),(0,2),(1,2),(2,2)]:
        glider[r+1, c+1] = 1
    sim = GameOfLife(32, 32, glider)
    snapshot_sequence(sim, steps=4)

    ani = animate_game(GameOfLife(32, 32), steps=50, interval=200)
    plt.show()

    # 2) Measure & plot performance
    sizes = [32, 64, 128, 256, 512, 1024]
    seq, par = measure_performance(sizes)
    plt.figure()
    plt.loglog(sizes, seq, marker='o', label='Sequential')
    plt.loglog(sizes, par, marker='o', label='Parallel')
    # Reference O(n^2) curve
    ref = np.array(sizes)**2
    plt.loglog(sizes, ref/ref[0] * seq[0], '--', label='O(n^2)')
    plt.xlabel('Grid size (n)')
    plt.ylabel('Time per step (s)')
    plt.legend()
    plt.title('Game of Life Performance')
    plt.grid(True, which="both", ls="--")
    plt.show()
