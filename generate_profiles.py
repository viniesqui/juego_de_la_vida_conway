import cProfile
import pstats
from base import GameOfLife, ParallelGameOfLife
import numpy as np

def generate_profile_files():
    """Generate proper profile files with complete data."""
    
    # Sequential profiling
    print("Generating sequential profile...")
    profiler = cProfile.Profile()
    
    # Setup sequential game
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(256, 256))
    game_seq = GameOfLife(256, 256, initial_state)
    
    # Profile sequential version
    profiler.enable()
    game_seq.run(50)
    profiler.disable()
    
    # Save sequential results
    stats = pstats.Stats(profiler)
    with open('sequential_profile.txt', 'w') as f:
        f.write("Profile Results for GameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("="*50 + "\n\n")
        
        # Redirect stdout temporarily
        import sys
        old_stdout = sys.stdout
        sys.stdout = f
        
        stats.print_stats()
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by cumulative time:\n")
        stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(20)
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by total time:\n")
        stats.sort_stats(pstats.SortKey.TIME).print_stats(20)
        
        # Restore stdout
        sys.stdout = old_stdout
    
    print("Sequential profile saved to sequential_profile.txt")
    
    # Parallel profiling
    print("Generating parallel profile...")
    profiler = cProfile.Profile()
    
    # Setup parallel game
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(256, 256))
    game_par = ParallelGameOfLife(256, 256, initial_state, workers=4)
    
    # Profile parallel version
    profiler.enable()
    game_par.run(50)
    profiler.disable()
    
    # Save parallel results
    stats = pstats.Stats(profiler)
    with open('parallel_profile.txt', 'w') as f:
        f.write("Profile Results for ParallelGameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("Workers: 4\n")
        f.write("="*50 + "\n\n")
        
        # Redirect stdout temporarily
        import sys
        old_stdout = sys.stdout
        sys.stdout = f
        
        stats.print_stats()
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by cumulative time:\n")
        stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(20)
        
        f.write("\n" + "="*50 + "\n")
        f.write("Top 20 functions by total time:\n")
        stats.sort_stats(pstats.SortKey.TIME).print_stats(20)
        
        # Restore stdout
        sys.stdout = old_stdout
    
    print("Parallel profile saved to parallel_profile.txt")

if __name__ == "__main__":
    generate_profile_files()
