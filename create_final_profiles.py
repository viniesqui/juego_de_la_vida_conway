import cProfile
import pstats
from base import GameOfLife, ParallelGameOfLife
import numpy as np

def create_profile_files():
    """Create comprehensive profile files with all data."""
    
    print("Creating sequential profile...")
    # Sequential profiling
    profiler = cProfile.Profile()
    np.random.seed(42)
    initial_state = np.random.choice([0, 1], size=(256, 256))
    game_seq = GameOfLife(256, 256, initial_state)
    
    profiler.enable()
    game_seq.run(50)
    profiler.disable()
    
    # Save sequential profile to .pstats file first
    profiler.dump_stats('sequential.pstats')
    
    # Create readable text file
    with open('sequential_profile.txt', 'w') as f:
        f.write("Profile Results for GameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("="*50 + "\n\n")
        
        stats = pstats.Stats('sequential.pstats')
        
        # Get basic stats
        f.write(f"Total function calls: {stats.total_calls}\n")
        f.write(f"Total time: {stats.total_tt:.3f} seconds\n\n")
        
        # Top functions by cumulative time
        f.write("TOP 20 FUNCTIONS BY CUMULATIVE TIME:\n")
        f.write("-" * 50 + "\n")
        stats.sort_stats('cumulative')
        
        # Manually extract and write top functions
        func_list = stats.get_stats_profile().func_profiles
        sorted_funcs = sorted(func_list.items(), key=lambda x: x[1].cumtime, reverse=True)[:20]
        
        f.write(f"{'Function':<50} {'Calls':<8} {'TotTime':<8} {'CumTime':<8}\n")
        f.write("-" * 80 + "\n")
        
        for func_key, func_stats in sorted_funcs:
            filename, line, func_name = func_key
            calls = func_stats.callcount
            tottime = func_stats.totaltime
            cumtime = func_stats.cumtime
            
            func_display = f"{filename}:{line}({func_name})"
            if len(func_display) > 49:
                func_display = "..." + func_display[-46:]
            
            f.write(f"{func_display:<50} {calls:<8} {tottime:<8.3f} {cumtime:<8.3f}\n")
        
        f.write("\n" + "="*50 + "\n")
        f.write("TOP 20 FUNCTIONS BY TOTAL TIME:\n")
        f.write("-" * 50 + "\n")
        
        sorted_funcs_time = sorted(func_list.items(), key=lambda x: x[1].totaltime, reverse=True)[:20]
        
        f.write(f"{'Function':<50} {'Calls':<8} {'TotTime':<8} {'CumTime':<8}\n")
        f.write("-" * 80 + "\n")
        
        for func_key, func_stats in sorted_funcs_time:
            filename, line, func_name = func_key
            calls = func_stats.callcount
            tottime = func_stats.totaltime
            cumtime = func_stats.cumtime
            
            func_display = f"{filename}:{line}({func_name})"
            if len(func_display) > 49:
                func_display = "..." + func_display[-46:]
            
            f.write(f"{func_display:<50} {calls:<8} {tottime:<8.3f} {cumtime:<8.3f}\n")
    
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
    
    # Save parallel profile to .pstats file first
    profiler.dump_stats('parallel.pstats')
    
    # Create readable text file
    with open('parallel_profile.txt', 'w') as f:
        f.write("Profile Results for ParallelGameOfLife\n")
        f.write("Grid size: 256x256, Steps: 50\n")
        f.write("Workers: 4\n")
        f.write("="*50 + "\n\n")
        
        stats = pstats.Stats('parallel.pstats')
        
        # Get basic stats
        f.write(f"Total function calls: {stats.total_calls}\n")
        f.write(f"Total time: {stats.total_tt:.3f} seconds\n\n")
        
        # Top functions by cumulative time
        f.write("TOP 20 FUNCTIONS BY CUMULATIVE TIME:\n")
        f.write("-" * 50 + "\n")
        
        # Manually extract and write top functions
        func_list = stats.get_stats_profile().func_profiles
        sorted_funcs = sorted(func_list.items(), key=lambda x: x[1].cumtime, reverse=True)[:20]
        
        f.write(f"{'Function':<50} {'Calls':<8} {'TotTime':<8} {'CumTime':<8}\n")
        f.write("-" * 80 + "\n")
        
        for func_key, func_stats in sorted_funcs:
            filename, line, func_name = func_key
            calls = func_stats.callcount
            tottime = func_stats.totaltime
            cumtime = func_stats.cumtime
            
            func_display = f"{filename}:{line}({func_name})"
            if len(func_display) > 49:
                func_display = "..." + func_display[-46:]
            
            f.write(f"{func_display:<50} {calls:<8} {tottime:<8.3f} {cumtime:<8.3f}\n")
        
        f.write("\n" + "="*50 + "\n")
        f.write("TOP 20 FUNCTIONS BY TOTAL TIME:\n")
        f.write("-" * 50 + "\n")
        
        sorted_funcs_time = sorted(func_list.items(), key=lambda x: x[1].totaltime, reverse=True)[:20]
        
        f.write(f"{'Function':<50} {'Calls':<8} {'TotTime':<8} {'CumTime':<8}\n")
        f.write("-" * 80 + "\n")
        
        for func_key, func_stats in sorted_funcs_time:
            filename, line, func_name = func_key
            calls = func_stats.callcount
            tottime = func_stats.totaltime
            cumtime = func_stats.cumtime
            
            func_display = f"{filename}:{line}({func_name})"
            if len(func_display) > 49:
                func_display = "..." + func_display[-46:]
            
            f.write(f"{func_display:<50} {calls:<8} {tottime:<8.3f} {cumtime:<8.3f}\n")
    
    print("Parallel profile saved to parallel_profile.txt")

if __name__ == "__main__":
    create_profile_files()
