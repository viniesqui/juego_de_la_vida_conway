import cProfile
import pstats
import io
from pstats import SortKey
import time
import numpy as np
from base import GameOfLife, ParallelGameOfLife
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def profile_with_cprofile(game_class, size=512, steps=100, workers=None, output_file="profile_results.txt"):
    """
    Profile a Game of Life implementation using cProfile.
    
    Args:
        game_class: GameOfLife or ParallelGameOfLife class
        size (int): Grid size (size x size)
        steps (int): Number of simulation steps
        workers (int): Number of workers for parallel version
        output_file (str): Output file for profile results
    
    Returns:
        pstats.Stats: Profile statistics object
    """
    print(f"Profiling {game_class.__name__} with {size}x{size} grid for {steps} steps...")
    
    # Create profiler
    profiler = cProfile.Profile()
    
    # Setup game
    initial_state = np.random.choice([0, 1], size=(size, size))
    if workers and hasattr(game_class, '__init__') and 'workers' in game_class.__init__.__code__.co_varnames:
        game = game_class(size, size, initial_state, workers=workers)
    else:
        game = game_class(size, size, initial_state)
    
    # Profile the simulation
    profiler.enable()
    game.run(steps)
    profiler.disable()
    
    # Create stats object
    stats = pstats.Stats(profiler)
    
    # Save to file
    with open(output_file, 'w') as f:
        f.write(f"Profile Results for {game_class.__name__}\n")
        f.write(f"Grid size: {size}x{size}, Steps: {steps}\n")
        if workers:
            f.write(f"Workers: {workers}\n")
        f.write("="*50 + "\n\n")
        
        # Use StringIO to capture stats output
        import sys
        from io import StringIO
        
        # Capture all stats
        output_buffer = StringIO()
        old_stdout = sys.stdout
        sys.stdout = output_buffer
        stats.print_stats()
        sys.stdout = old_stdout
        f.write(output_buffer.getvalue())
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by cumulative time:\n")
        output_buffer = StringIO()
        sys.stdout = output_buffer
        stats.sort_stats(SortKey.CUMULATIVE).print_stats(20)
        sys.stdout = old_stdout
        f.write(output_buffer.getvalue())
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by total time:\n")
        output_buffer = StringIO()
        sys.stdout = output_buffer
        stats.sort_stats(SortKey.TIME).print_stats(20)
        sys.stdout = old_stdout
        f.write(output_buffer.getvalue())
    
    print(f"Profile results saved to {output_file}")
    return stats


def run_line_profiler_analysis():
    """
    Instructions for running line_profiler analysis.
    This function provides the commands needed to run line profiler.
    """
    instructions = """
    To run line_profiler analysis:
    
    1. Install line_profiler:
       pip install line_profiler
    
    2. Add @profile decorator to methods you want to analyze in base.py:
       - Add @profile above the step() method in GameOfLife class
       - Add @profile above the step() method in ParallelGameOfLife class
    
    3. Run line profiler:
       kernprof -l -v main.py > line_profile_results.txt
    
    4. Or run specific profiling script:
       kernprof -l -v profiling_script.py > line_profile_results.txt
    """
    print(instructions)
    return instructions


def measure_strong_scaling(grid_size=512, steps=50, max_workers=None):
    """
    Measure strong scaling: fixed problem size, varying number of workers.
    
    Args:
        grid_size (int): Fixed grid size
        steps (int): Number of simulation steps
        max_workers (int): Maximum number of workers to test
    
    Returns:
        dict: Results containing worker counts, times, speedup, and efficiency
    """
    if max_workers is None:
        max_workers = mp.cpu_count()
    
    print(f"Running strong scaling analysis with {grid_size}x{grid_size} grid...")
    
    # Generate consistent initial state
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(grid_size, grid_size))
    
    # Test sequential version first
    print("Testing sequential version...")
    game_seq = GameOfLife(grid_size, grid_size, initial_state.copy())
    start_time = time.perf_counter()
    game_seq.run(steps)
    sequential_time = time.perf_counter() - start_time
    
    # Test parallel versions with different worker counts
    worker_counts = [1, 2, 4, 6, 8, 12, 16]
    worker_counts = [w for w in worker_counts if w <= max_workers]
    
    times = []
    speedups = []
    efficiencies = []
    
    for workers in worker_counts:
        print(f"Testing with {workers} workers...")
        game_par = ParallelGameOfLife(grid_size, grid_size, initial_state.copy(), workers=workers)
        
        start_time = time.perf_counter()
        game_par.run(steps)
        parallel_time = time.perf_counter() - start_time
        
        speedup = sequential_time / parallel_time
        efficiency = speedup / workers
        
        times.append(parallel_time)
        speedups.append(speedup)
        efficiencies.append(efficiency)
        
        print(f"  Time: {parallel_time:.4f}s, Speedup: {speedup:.2f}, Efficiency: {efficiency:.2f}")
    
    results = {
        'sequential_time': sequential_time,
        'worker_counts': worker_counts,
        'times': times,
        'speedups': speedups,
        'efficiencies': efficiencies
    }
    
    return results


def measure_weak_scaling(cells_per_worker=10000, max_workers=None, steps=50):
    """
    Measure weak scaling: constant load per worker, scaling both workers and problem size.
    
    Args:
        cells_per_worker (int): Number of cells per worker (constant load)
        max_workers (int): Maximum number of workers to test
        steps (int): Number of simulation steps
    
    Returns:
        dict: Results containing worker counts, grid sizes, times, and efficiency
    """
    if max_workers is None:
        max_workers = mp.cpu_count()
    
    print(f"Running weak scaling analysis with {cells_per_worker} cells per worker...")
    
    worker_counts = [1, 2, 4, 6, 8, 12, 16]
    worker_counts = [w for w in worker_counts if w <= max_workers]
    
    times = []
    grid_sizes = []
    efficiencies = []
    baseline_time = None
    
    for workers in worker_counts:
        # Calculate grid size to maintain constant load per worker
        total_cells = workers * cells_per_worker
        grid_size = int(np.sqrt(total_cells))
        grid_sizes.append(grid_size)
        
        print(f"Testing {workers} workers with {grid_size}x{grid_size} grid...")
        
        # Generate initial state
        np.random.seed(42)
        initial_state = np.random.choice([0, 1], size=(grid_size, grid_size))
        
        # Run simulation
        game = ParallelGameOfLife(grid_size, grid_size, initial_state, workers=workers)
        start_time = time.perf_counter()
        game.run(steps)
        execution_time = time.perf_counter() - start_time
        
        times.append(execution_time)
        
        # Calculate efficiency (relative to single worker performance)
        if baseline_time is None:
            baseline_time = execution_time
            efficiency = 1.0
        else:
            efficiency = baseline_time / execution_time
        
        efficiencies.append(efficiency)
        
        print(f"  Time: {execution_time:.4f}s, Efficiency: {efficiency:.2f}")
    
    results = {
        'worker_counts': worker_counts,
        'grid_sizes': grid_sizes,
        'times': times,
        'efficiencies': efficiencies,
        'baseline_time': baseline_time
    }
    
    return results


def plot_scaling_results(strong_results, weak_results, save_plots=True):
    """
    Create visualizations for strong and weak scaling results.
    
    Args:
        strong_results (dict): Results from measure_strong_scaling
        weak_results (dict): Results from measure_weak_scaling
        save_plots (bool): Whether to save plots to files
    """
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Conway\'s Game of Life - Scalability Analysis', fontsize=16)
    
    # Strong Scaling - Speedup
    ax1 = axes[0, 0]
    workers = strong_results['worker_counts']
    speedups = strong_results['speedups']
    
    ax1.plot(workers, speedups, 'o-', linewidth=2, markersize=8, label='Actual Speedup')
    ax1.plot(workers, workers, '--', alpha=0.7, label='Ideal Speedup')
    ax1.set_xlabel('Number of Workers')
    ax1.set_ylabel('Speedup')
    ax1.set_title('Strong Scaling - Speedup')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xlim(0, max(workers) + 1)
    
    # Strong Scaling - Efficiency
    ax2 = axes[0, 1]
    efficiencies = strong_results['efficiencies']
    
    ax2.plot(workers, efficiencies, 'o-', linewidth=2, markersize=8, color='orange')
    ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Efficiency')
    ax2.set_xlabel('Number of Workers')
    ax2.set_ylabel('Efficiency')
    ax2.set_title('Strong Scaling - Efficiency')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    ax2.set_xlim(0, max(workers) + 1)
    ax2.set_ylim(0, max(1.1, max(efficiencies) * 1.1))
    
    # Weak Scaling - Execution Time
    ax3 = axes[1, 0]
    weak_workers = weak_results['worker_counts']
    weak_times = weak_results['times']
    
    ax3.plot(weak_workers, weak_times, 'o-', linewidth=2, markersize=8, color='green')
    ax3.axhline(y=weak_results['baseline_time'], color='red', linestyle='--', alpha=0.7, label='Baseline Time')
    ax3.set_xlabel('Number of Workers')
    ax3.set_ylabel('Execution Time (s)')
    ax3.set_title('Weak Scaling - Execution Time')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_xlim(0, max(weak_workers) + 1)
    
    # Weak Scaling - Efficiency
    ax4 = axes[1, 1]
    weak_efficiencies = weak_results['efficiencies']
    
    ax4.plot(weak_workers, weak_efficiencies, 'o-', linewidth=2, markersize=8, color='purple')
    ax4.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Perfect Efficiency')
    ax4.set_xlabel('Number of Workers')
    ax4.set_ylabel('Efficiency')
    ax4.set_title('Weak Scaling - Efficiency')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.set_xlim(0, max(weak_workers) + 1)
    ax4.set_ylim(0, max(1.1, max(weak_efficiencies) * 1.1))
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('scaling_analysis.png', dpi=300, bbox_inches='tight')
        print("Scaling analysis plots saved to 'scaling_analysis.png'")
    
    plt.show()
    
    return fig


def save_scaling_results_to_file(strong_results, weak_results, filename="scaling_results.txt"):
    """
    Save scaling results to a text file.
    
    Args:
        strong_results (dict): Results from strong scaling analysis
        weak_results (dict): Results from weak scaling analysis
        filename (str): Output filename
    """
    with open(filename, 'w') as f:
        f.write("Conway's Game of Life - Scalability Analysis Results\n")
        f.write("="*60 + "\n\n")
        
        # Strong Scaling Results
        f.write("STRONG SCALING RESULTS\n")
        f.write("-"*30 + "\n")
        f.write(f"Sequential time: {strong_results['sequential_time']:.4f}s\n\n")
        f.write("Workers\tTime(s)\t\tSpeedup\t\tEfficiency\n")
        f.write("-"*50 + "\n")
        
        for i, workers in enumerate(strong_results['worker_counts']):
            time_val = strong_results['times'][i]
            speedup = strong_results['speedups'][i]
            efficiency = strong_results['efficiencies'][i]
            f.write(f"{workers}\t{time_val:.4f}\t\t{speedup:.2f}\t\t{efficiency:.2f}\n")
        
        f.write("\n" + "="*60 + "\n\n")
        
        # Weak Scaling Results
        f.write("WEAK SCALING RESULTS\n")
        f.write("-"*30 + "\n")
        f.write(f"Baseline time: {weak_results['baseline_time']:.4f}s\n\n")
        f.write("Workers\tGrid Size\tTime(s)\t\tEfficiency\n")
        f.write("-"*50 + "\n")
        
        for i, workers in enumerate(weak_results['worker_counts']):
            grid_size = weak_results['grid_sizes'][i]
            time_val = weak_results['times'][i]
            efficiency = weak_results['efficiencies'][i]
            f.write(f"{workers}\t{grid_size}x{grid_size}\t\t{time_val:.4f}\t\t{efficiency:.2f}\n")
    
    print(f"Scaling results saved to {filename}")


if __name__ == "__main__":
    # Example usage
    print("Running profiling and scaling analysis...")
    
    # Profile sequential version
    profile_with_cprofile(GameOfLife, size=256, steps=50, output_file="sequential_profile.txt")
    
    # Profile parallel version
    profile_with_cprofile(ParallelGameOfLife, size=256, steps=50, workers=4, output_file="parallel_profile.txt")
    
    # Run scaling analysis
    strong_results = measure_strong_scaling(grid_size=512, steps=30)
    weak_results = measure_weak_scaling(cells_per_worker=8000, steps=30)
    
    # Save results
    save_scaling_results_to_file(strong_results, weak_results)
    
    # Create plots
    plot_scaling_results(strong_results, weak_results)
    
    print("\nAnalysis complete!")
