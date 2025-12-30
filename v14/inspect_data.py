import h5py
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

def inspect_h5_file(filename):
    if not os.path.exists(filename):
        print(f"Error: File {filename} not found.")
        return

    print(f"--- Inspecting: {filename} ---")
    
    with h5py.File(filename, 'r') as f:
        # 1. Check Attributes (Metadata)
        print("\n[Metadata / Attributes]")
        for key, val in f.attrs.items():
            print(f"  {key}: {val}")

        # 2. Check Datasets (Shapes & Stats)
        print("\n[Datasets]")
        
        # Helper to print stats
        def print_stats(name, data):
            print(f"  {name:<18} | Shape: {str(data.shape):<15} | Type: {data.dtype}")
            if np.issubdtype(data.dtype, np.number):
                print(f"       -> Min: {np.min(data):.4f}, Max: {np.max(data):.4f}, Mean: {np.mean(data):.4f}")
                # Check for NaNs
                if np.isnan(data).any():
                    print(f"       -> WARNING: Contains {np.isnan(data).sum()} NaNs!")
            
            # Specific checks
            if name == 'rewards':
                unique_rewards = np.unique(data)
                print(f"       -> Unique Rewards: {unique_rewards} (Should be [0.] or [100.] usually)")
            
            if name == 'sigma_bounds':
                # Check if bounds are within expected [0.5, 3.0]
                print(f"       -> Sample [0,0]: {data[0,0]}") # First timestep, first obstacle

        # Iterate through all keys
        for key in f.keys():
            print_stats(key, f[key][:])

        # 3. Visual Sanity Check
        visualize_trajectory(f)

def visualize_trajectory(f):
    """Plots robot path vs obstacles from the log file."""
    print("\n[Visualizing Data...]")
    
    robot_states = f['robot_states'][:] # (T, 5)
    obs_states = f['obstacle_states'][:] # (T, K, 4)
    goal_states = f['goal_states'][:]    # (T, 2)
    
    plt.figure(figsize=(10, 10))
    plt.title(f"Reconstructed Trajectory (Steps: {len(robot_states)})")
    
    # Plot Goal (Initial)
    plt.scatter(goal_states[0, 0], goal_states[0, 1], c='g', s=200, label='Goal', marker='*')
    
    # Plot Robot Path
    plt.plot(robot_states[:, 0], robot_states[:, 1], 'b-', linewidth=2, label='Robot Path')
    plt.scatter(robot_states[0, 0], robot_states[0, 1], c='b', label='Start')
    
    # Plot Obstacles (Just the first and last position to avoid clutter)
    n_obs = obs_states.shape[1]
    cmap = plt.get_cmap("Reds")
    
    for k in range(n_obs):
        # Path of obstacle k
        path_x = obs_states[:, k, 0]
        path_y = obs_states[:, k, 1]
        plt.plot(path_x, path_y, color=cmap(0.5), linestyle=':', alpha=0.7)
        # End position
        plt.scatter(path_x[-1], path_y[-1], color='r', s=50)

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect H5 log file.")
    parser.add_argument('file', type=str, help="Path to the .h5 file")
    args = parser.parse_args()

    inspect_h5_file(args.file)


    # python inspect_data.py log_10000_20250501_120000.h5