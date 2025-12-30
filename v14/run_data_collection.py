import subprocess
import argparse
import sys
import time
import os

def run_simulation(seed, data_dir):
    """Runs a single simulation sequentially in headless mode."""
    # Force Headless + Logging, and pass the specific Log Directory
    cmd = [
        sys.executable, "main.py", 
        "--seed", str(seed), 
        "--headless", 
        "--logging", 
        "--log_dir", data_dir
    ]
    
    try:
        result = subprocess.run(
            cmd, 
            capture_output=True,
            text=True, 
            check=True
        )
        return True, None
    except subprocess.CalledProcessError as e:
        return False, e.stderr

def main():
    parser = argparse.ArgumentParser(description="Run sequential data collection.")
    parser.add_argument('--episodes', type=int, default=10, help="Total number of episodes to run.")
    # New argument for the directory
    parser.add_argument('--data_dir', type=str, default='data_logs', help="Directory to save log files.")
    args = parser.parse_args()

    # Create directory if it doesn't exist
    if not os.path.exists(args.data_dir):
        print(f"Directory '{args.data_dir}' does not exist. Creating it...")
        os.makedirs(args.data_dir, exist_ok=True)
    else:
        print(f"Using existing directory: '{args.data_dir}'")

    start_seed = 10000
    seeds = [start_seed + i for i in range(args.episodes)]

    print(f"--- Starting Sequential Data Collection: {args.episodes} episodes ---")
    print(f"Target Directory: {args.data_dir}")
    print("Forcing: HEADLESS=True, LOGGING=True")
    
    successful = 0
    failed = 0
    start_time = time.time()

    for i, seed in enumerate(seeds):
        print(f"[{i+1}/{len(seeds)}] Running Seed {seed}...", end='', flush=True)
        
        # Pass the directory to the runner
        success, error_msg = run_simulation(seed, args.data_dir)
        
        if success:
            print(" DONE.")
            successful += 1
        else:
            print(f" FAILED.")
            print(f"    Error: {error_msg}")
            failed += 1

    total_time = time.time() - start_time
    print(f"\n--- Collection Complete ---")
    print(f"Total Time:      {total_time:.2f}s")
    print(f"Successful logs: {successful}")
    print(f"Failed runs:     {failed}")
    print(f"Data saved in:   {os.path.abspath(args.data_dir)}")

if __name__ == "__main__":
    main()


# python run_data_collection.py --episodes 100 --data_dir "my_new_dataset"