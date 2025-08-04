import cProfile
import pstats
from base import GameOfLife, ParallelGameOfLife
import numpy as np

def create_simple_profiles():
    """Create profile files using a simpler approach."""
    
    print("Creating sequential profile...")
    # Sequential profiling
    profiler = cProfile.Profile()
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(256, 256))
    game_seq = GameOfLife(256, 256, initial_state)
    
    profiler.enable()
    game_seq.run(50)
    profiler.disable()
    
    # Save to .pstats and create text version
    profiler.dump_stats('sequential.pstats')
    stats = pstats.Stats('sequential.pstats')
    
    with open('sequential_profile.txt', 'w') as f:
        f.write("Profile Results for GameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total function calls: {stats.total_calls}\n")
        f.write(f"Total time: {stats.total_tt:.3f} seconds\n\n")
        
        # Use string capture for stats output
        import sys
        from io import StringIO
        
        # Capture cumulative stats
        f.write("TOP FUNCTIONS BY CUMULATIVE TIME:\n")
        f.write("-" * 50 + "\n")
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        stats.sort_stats('cumulative').print_stats(20)
        sys.stdout = old_stdout
        f.write(mystdout.getvalue())
        
        f.write("\n" + "="*50 + "\n")
        f.write("TOP FUNCTIONS BY TOTAL TIME:\n")
        f.write("-" * 50 + "\n")
        sys.stdout = mystdout = StringIO()
        stats.sort_stats('tottime').print_stats(20)
        sys.stdout = old_stdout
        f.write(mystdout.getvalue())
    
    print("Sequential profile saved to sequential_profile.txt")
    
    print("Creating parallel profile...")
    # Parallel profiling
    profiler = cProfile.Profile()
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(256, 256))
    game_par = ParallelGameOfLife(256, 256, initial_state, workers=4)
    
    profiler.enable()
    game_par.run(50)
    profiler.disable()
    
    # Save to .pstats and create text version
    profiler.dump_stats('parallel.pstats')
    stats = pstats.Stats('parallel.pstats')
    
    with open('parallel_profile.txt', 'w') as f:
        f.write("Profile Results for ParallelGameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("Workers: 4\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total function calls: {stats.total_calls}\n")
        f.write(f"Total time: {stats.total_tt:.3f} seconds\n\n")
        
        # Use string capture for stats output
        import sys
        from io import StringIO
        
        # Capture cumulative stats
        f.write("TOP FUNCTIONS BY CUMULATIVE TIME:\n")
        f.write("-" * 50 + "\n")
        old_stdout = sys.stdout
        sys.stdout = mystdout = StringIO()
        stats.sort_stats('cumulative').print_stats(20)
        sys.stdout = old_stdout
        f.write(mystdout.getvalue())
        
        f.write("\n" + "="*50 + "\n")
        f.write("TOP FUNCTIONS BY TOTAL TIME:\n")
        f.write("-" * 50 + "\n")
        sys.stdout = mystdout = StringIO()
        stats.sort_stats('tottime').print_stats(20)
        sys.stdout = old_stdout
        f.write(mystdout.getvalue())
    
    print("Parallel profile saved to parallel_profile.txt")

if __name__ == "__main__":
    create_simple_profiles()
