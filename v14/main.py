import numpy as np
import os
import random
import argparse
from datetime import datetime
from utils import Grid
from nmpc_utils import nmpc_solver
from visibility_planner import VisibilityPlanner
from data_logger import DataLogger
import constants as const

# --- Simulation Classes ---
class Robot:
    def __init__(self, x, y, theta):
        self.state = np.array([x, y, theta, 0.1, 0.0]) # [x, y, theta, v, w]
        self.radius = const.ROBOT_RADIUS
        self.trajectory = [self.state.copy()]

    def update_state(self, u, dt):
        v = self.state[3]
        w = self.state[4]
        self.state[0] += dt * v * np.cos(self.state[2])
        self.state[1] += dt * v * np.sin(self.state[2])
        self.state[2] += dt * w
        self.state[3] += dt * u[0]
        self.state[4] += dt * u[1]
        self.state[3] = np.clip(self.state[3], 0, const.MAX_LINEAR_VEL)
        self.state[4] = np.clip(self.state[4], -const.MAX_ANGULAR_VEL, const.MAX_ANGULAR_VEL)
        self.trajectory.append(self.state.copy())

class Goal:
    def __init__(self, x, y):
        self.state = np.array([x, y])
        self.radius = const.GOAL_RADIUS

class DynamicObstacle:
    def __init__(self, x, y):
        self.true_state = np.array([x, y, np.random.uniform(-np.pi, np.pi)])
        self.velocity = np.random.uniform(0.5, 2.0)
        self.radius = const.D_OBS_R
        self.measured_state = self.true_state.copy()
        self.cov = np.diag([const.OBSTACLE_POS_NOISE_STD**2, const.OBSTACLE_POS_NOISE_STD**2])
        self.predicted_path = np.zeros((2, const.N + 1))
        self.predicted_cov = [np.zeros((2,2)) for _ in range(const.N + 1)]
        self.sigma_bounds = np.zeros(const.N + 1)
        self.true_trajectory = [self.true_state.copy()]
        self.measure()
        self.measured_trajectory = [self.measured_state.copy()]

    def measure(self):
        noise = np.random.normal(0, const.OBSTACLE_POS_NOISE_STD, 2)
        self.measured_state[:2] = self.true_state[:2] + noise
        self.measured_state[2] = self.true_state[2]
        self.cov = np.diag([const.OBSTACLE_POS_NOISE_STD**2, const.OBSTACLE_POS_NOISE_STD**2])

    def update_state(self, dt, static_obstacles, x_lim, y_lim):
        next_x = self.true_state[0] + dt * self.velocity * np.cos(self.true_state[2])
        next_y = self.true_state[1] + dt * self.velocity * np.sin(self.true_state[2])
        if not (self.radius < next_x < x_lim-self.radius and self.radius < next_y < y_lim-self.radius):
            self.true_state[2] += np.pi + np.random.uniform(-const.HEADING_NOISE_RANGE, const.HEADING_NOISE_RANGE)
            return
        for obs in static_obstacles:
            closest_x=np.clip(next_x, obs.center[0]-obs.width/2, obs.center[0]+obs.width/2)
            closest_y=np.clip(next_y, obs.center[1]-obs.height/2, obs.center[1]+obs.height/2)
            if np.sqrt((next_x-closest_x)**2 + (next_y-closest_y)**2) < self.radius:
                self.true_state[2] += np.pi + np.random.uniform(-const.HEADING_NOISE_RANGE, const.HEADING_NOISE_RANGE)
                return
        self.true_state[0], self.true_state[1] = next_x, next_y
        self.measure()
        self.true_trajectory.append(self.true_state.copy())
        self.measured_trajectory.append(self.measured_state.copy())

    def predict_future_path(self):
        self.predicted_path[:, 0] = self.measured_state[:2]
        self.predicted_cov[0] = self.cov
        self.sigma_bounds = np.random.uniform(const.SIGMA_BOUND_LOWER, const.SIGMA_BOUND_UPPER, const.N + 1)
        for i in range(1, const.N + 1):
            self.predicted_path[0, i] = self.predicted_path[0, i-1] + const.DT * self.velocity * np.cos(self.measured_state[2])
            self.predicted_path[1, i] = self.predicted_path[1, i-1] + const.DT * self.velocity * np.sin(self.measured_state[2])
            added_variance = const.UNCERTAINTY_GROWTH_RATE * (i * const.DT)
            self.predicted_cov[i] = self.cov + np.diag([added_variance, added_variance])

class StaticObstacle:
    def __init__(self, x, y, w, h):
        self.center = np.array([x, y]); self.width = w; self.height = h

def setup_environment(grid):
    spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + 0.5
    static_obstacles = []
    for _ in range(const.L):
        w,h = np.random.uniform(5.0, 10.0), np.random.uniform(5.0, 10.0)
        w_cells, h_cells = int(np.ceil(w/grid.resolution)), int(np.ceil(h/grid.resolution))
        pos = grid.find_free_rect_space(w_cells, h_cells)
        if pos:
            x_start,y_start=pos; center_x=(x_start+w_cells/2)*grid.resolution; center_y=(y_start+h_cells/2)*grid.resolution
            obstacle = StaticObstacle(center_x, center_y, w, h); static_obstacles.append(obstacle)
            grid.mark_rect_as_occupied(x_start, y_start, w_cells, h_cells, spawn_margin)
            
    dynamic_obstacles = []
    for _ in range(const.K):
        obs_pos = grid.find_random_free_cell()
        if obs_pos is not None:
            ox,oy=(obs_pos+0.5)*grid.resolution
            dynamic_obstacles.append(DynamicObstacle(ox,oy))
            grid.mark_circle_as_occupied(ox,oy,const.D_OBS_R, spawn_margin)
            
    goal_pos = grid.find_random_free_cell()
    if goal_pos is None: raise Exception("No space for goal.")
    gx,gy=(goal_pos+0.5)*grid.resolution; goal=Goal(gx,gy)
    grid.mark_circle_as_occupied(gx,gy,goal.radius, spawn_margin)
    
    robot=None
    for _ in range(100):
        robot_pos = grid.find_random_free_cell()
        if robot_pos is not None:
            rx,ry=(robot_pos+0.5)*grid.resolution
            temp_robot_state = np.array([rx, ry, np.random.uniform(-np.pi, np.pi), 0.0, 0.0])
            if (np.linalg.norm([rx-gx,ry-gy]) >= const.MIN_START_GOAL_DIST):
                robot=Robot(rx,ry,temp_robot_state[2])
                grid.mark_circle_as_occupied(rx,ry,robot.radius, spawn_margin)
                break
    if robot is None: raise Exception("Could not place robot in a safe location.")
    return robot, goal, static_obstacles, dynamic_obstacles

def generate_reference_path(robot_state, full_path):
    ref_path = np.zeros((2, const.N + 1))
    current_pos = robot_state[:2]
    distances = np.linalg.norm(full_path - current_pos, axis=1)
    closest_idx = np.argmin(distances)
    for i in range(const.N + 1):
        lookahead_idx = min(closest_idx + i, len(full_path) - 1)
        ref_path[:, i] = full_path[lookahead_idx]
    return ref_path

def check_collision(robot, dynamic_obstacles, static_obstacles):
    for obs in dynamic_obstacles:
        if np.linalg.norm(robot.state[:2] - obs.true_state[:2]) < robot.radius + obs.radius:
            return True, "dynamic"
    for obs in static_obstacles:
        closest_x = np.clip(robot.state[0], obs.center[0] - obs.width/2, obs.center[0] + obs.width/2)
        closest_y = np.clip(robot.state[1], obs.center[1] - obs.height/2, obs.center[1] + obs.height/2)
        if np.linalg.norm(robot.state[:2] - np.array([closest_x, closest_y])) < robot.radius:
            return True, "static"
    return False, None

def get_planner(robot, goal, static_obstacles, dynamic_obstacles):
    return VisibilityPlanner(start=robot.state[:2], goal=goal.state,
                             obstacles_static=static_obstacles,
                             obstacles_dynamic=dynamic_obstacles,
                             bounds=[0, const.X_LIM, 0, const.Y_LIM])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int)
    
    # Arguments to override constants.py settings
    parser.add_argument('--headless', action='store_true', help='Force headless mode (no GUI/Plots)')
    parser.add_argument('--gui', action='store_true', help='Force GUI/Plotting mode')
    
    parser.add_argument('--logging', action='store_true', help='Force logging ENABLED')
    parser.add_argument('--no-logging', action='store_true', help='Force logging DISABLED')
    
    # NEW ARGUMENT: Where to save the log file
    parser.add_argument('--log_dir', type=str, default='.', help='Directory to store log files')

    args = parser.parse_args()
    
    # 1. Apply overrides to Constants
    if args.headless:
        const.HEADLESS_MODE = True
    elif args.gui:
        const.HEADLESS_MODE = False
        
    if args.logging:
        const.LOGGING_ENABLED = True
    elif args.no_logging:
        const.LOGGING_ENABLED = False

    # 2. Conditional Import based on final HEADLESS_MODE state
    if not const.HEADLESS_MODE:
        try:
            import imageio.v2 as imageio
            from plotting import plot_environment
        except ImportError:
            print("Warning: imageio or matplotlib not found. Falling back to headless.")
            const.HEADLESS_MODE = True
            imageio = None
            plot_environment = None
    else:
        imageio = None
        plot_environment = None

    # 3. Setup Random Seed
    seed = args.seed if args.seed is not None else random.randint(0, 10000)
    random.seed(seed); np.random.seed(seed)
    
    # 4. Setup Filenames with Directory
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Construct the full path using the provided log_dir
    filename_base = f"log_{seed}_{current_time}.h5"
    log_filename = os.path.join(args.log_dir, filename_base)
    
    anim_filename = f"simulation_{seed}_{current_time}.gif"

    if not const.HEADLESS_MODE:
        print(f"--- Setting up Episode (Seed: {seed}) [Visualization ON] ---")
        os.makedirs('frames', exist_ok=True)
    else:
        print(f"--- Setting up Episode (Seed: {seed}) [Headless Mode] ---")

    try:
        grid = Grid(const.X_LIM, const.Y_LIM, const.GRID_RESOLUTION, border_width=3)
        robot, goal, static_obstacles, dynamic_obstacles = setup_environment(grid)
        
        # Logger initializes based on const.LOGGING_ENABLED
        logger = DataLogger(log_filename)
        if const.LOGGING_ENABLED:
            # print(f"Logging to: {log_filename}")
            pass
        
        planner = get_planner(robot, goal, static_obstacles, dynamic_obstacles)
        path = planner.plan()
        
        if path is None:
            raise Exception("Planner failed to find an initial path.")

        last_successful_solve = None
        goal_reached = False 

        # Histories (only needed if plotting is enabled)
        control_history, h_dyn_history, h_stat_history, cost_history = [], [], [], []

        for t in range(const.MAX_SIM_STEPS):
            if const.HEADLESS_MODE and t % 50 == 0:
                print(f"Step {t}/{const.MAX_SIM_STEPS}...", end='\r')

            for obs in dynamic_obstacles:
                obs.update_state(const.DT, static_obstacles, const.X_LIM, const.Y_LIM)
                obs.predict_future_path()
            
            # --- Replanning ---
            dist_from_path = np.min(np.linalg.norm(path - robot.state[:2], axis=1))
            deviation = dist_from_path > const.PATH_DEVIATION_THRESHOLD
            path_blocked = planner.check_dynamic_collision(path)
            
            if deviation or path_blocked:
                planner.start = robot.state[:2]
                new_path = planner.plan()
                if new_path is not None:
                    path = new_path

            x_ref = generate_reference_path(robot.state, path)
            
            u_optimal, x_predicted, h_dyn, h_stat, w_opt, cost_val = nmpc_solver(
                robot.state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=last_successful_solve
            )

            if u_optimal is None:
                u_optimal = np.array([const.BRAKING_ACCELERATION, 0.0])
                cost_val = 1000.0
            else:
                last_successful_solve = w_opt

            robot.update_state(u_optimal, const.DT)

            collided, obs_type = check_collision(robot, dynamic_obstacles, static_obstacles)
            if collided:
                print(f"Collision with {obs_type} at step {t}!")
                logger.log_timestep(t, robot, goal, dynamic_obstacles, u_optimal, 
                                    min(h_dyn) if h_dyn else -1.0, 
                                    min(h_stat) if h_stat else -1.0, 
                                    cost_val)
                goal_reached = False
                break

            h_dyn_val = min(h_dyn) if h_dyn else 0.0
            h_stat_val = min(h_stat) if h_stat else 0.0
            
            logger.log_timestep(t, robot, goal, dynamic_obstacles, u_optimal, h_dyn_val, h_stat_val, cost_val)

            if not const.HEADLESS_MODE:
                control_history.append(u_optimal)
                h_dyn_history.append(h_dyn_val)
                h_stat_history.append(h_stat_val)
                cost_history.append(cost_val)
                
                plot_environment(robot, goal, static_obstacles, dynamic_obstacles,
                                 x_predicted, path, control_history, 
                                 h_dyn_history, h_stat_history, cost_history, 
                                 save_path=f"frames/frame_{t:03d}.png")

            if np.linalg.norm(robot.state[:2] - goal.state) < goal.radius:
                print(f"Goal reached at timestep {t}!")
                goal_reached = True
                break

        logger.assign_episode_reward(goal_reached)
        logger.close()
        
        if not const.HEADLESS_MODE and imageio is not None:
            print("Generating animation...")
            frames = [imageio.imread(f"frames/frame_{i:03d}.png") for i in range(t+1)]
            imageio.mimsave(anim_filename, frames, fps=10)
            print(f"Saved {anim_filename}")

    except Exception as e:
        print(f"Error in main loop: {e}")