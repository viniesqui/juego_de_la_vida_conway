"""
Script for line_profiler analysis of Conway's Game of Life.
This script is designed to be run with kernprof.

Usage:
    pip install line_profiler
    kernprof -l -v line_profiler_script.py > line_profile_results.txt
"""

import numpy as np
from base import GameOfLife, ParallelGameOfLife


@profile
def profile_sequential_step():
    """Profile the sequential step method."""
    # Create a reasonably sized game for profiling
    size = 256
    steps = 50
    
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(size, size))
    game = GameOfLife(size, size, initial_state)
    
    # Run multiple steps to get meaningful statistics
    for _ in range(steps):
        game.step()


@profile
def profile_parallel_step():
    """Profile the parallel step method."""
    # Create a reasonably sized game for profiling
    size = 256
    steps = 50
    workers = 4
    
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(size, size))
    game = ParallelGameOfLife(size, size, initial_state, workers=workers)
    
    # Run multiple steps to get meaningful statistics
    for _ in range(steps):
        game.step()


if __name__ == "__main__":
    print("Running line profiler analysis...")
    print("Sequential version:")
    profile_sequential_step()
    
    print("\nParallel version:")
    profile_parallel_step()
    
    print("Analysis complete!")
