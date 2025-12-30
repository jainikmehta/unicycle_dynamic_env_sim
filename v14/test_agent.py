import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import os
import random
import imageio.v2 as imageio
from datetime import datetime

# Import simulation components
from utils import Grid
from plotting import plot_environment
from nmpc_utils import nmpc_solver
from visibility_planner import VisibilityPlanner
import constants as const

# --- Re-define Network Architecture ---
HIDDEN_DIM = 256
K_OBSTACLES = 5
PREDICTION_HORIZON = 21 
STATE_DIM = 47
ACTION_DIM = 105

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, HIDDEN_DIM)
        self.fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.mean = nn.Linear(HIDDEN_DIM, action_dim)
        self.log_std = nn.Linear(HIDDEN_DIM, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        mean = self.mean(x)
        return mean 

# --- Helper Functions ---
def load_normalization_stats(scaler_path='scaler.pt'):
    if not os.path.exists(scaler_path):
        print("WARNING: scaler.pt not found! Network will receive unnormalized inputs.")
        return None, None
    
    # --- FIX 1: Add weights_only=False to allow loading numpy arrays ---
    checkpoint = torch.load(scaler_path, weights_only=False)
    return checkpoint['mean'], checkpoint['std']

def get_model_action(model, robot, goal, dynamic_obstacles, norm_mean=None, norm_std=None):
    """Constructs state vector, normalizes it, queries model, and parses sigma bounds."""
    # 1. Build State Vector 
    state_vec = list(robot.state)
    state_vec.extend(list(goal.state))
    
    sorted_obs = sorted(dynamic_obstacles, key=lambda obs: np.linalg.norm(robot.state[:2] - obs.measured_state[:2]))
    
    for obs in sorted_obs:
        state_vec.extend([obs.measured_state[0], obs.measured_state[1], obs.measured_state[2], obs.velocity])
    
    for obs in sorted_obs:
        state_vec.extend(obs.cov.flatten().tolist())
        
    state_np = np.array(state_vec)

    # Normalize Input
    if norm_mean is not None and norm_std is not None:
        state_np = (state_np - norm_mean) / norm_std

    state_tensor = torch.FloatTensor(state_np).unsqueeze(0) 
    
    # 2. Query Model
    with torch.no_grad():
        action_mean = model(state_tensor)
        
    # 3. Post-Process Action
    raw_mean = action_mean
    scaled_action = 0.5 + (torch.tanh(raw_mean) + 1.0) * 1.25
    
    flat_sigmas = scaled_action.numpy().flatten()
    reshaped_sigmas = flat_sigmas.reshape(K_OBSTACLES, PREDICTION_HORIZON)
    
    for i, obs in enumerate(sorted_obs):
        obs.sigma_bounds = reshaped_sigmas[i]

# --- Simulation Classes (Copied for standalone execution) ---
class Robot:
    def __init__(self, x, y, theta):
        self.state = np.array([x, y, theta, 0.1, 0.0])
        self.radius = const.ROBOT_RADIUS
        self.trajectory = [self.state.copy()]

    def update_state(self, u, dt):
        v = self.state[3]; w = self.state[4]
        self.state[0] += dt * v * np.cos(self.state[2])
        self.state[1] += dt * v * np.sin(self.state[2])
        self.state[2] += dt * w
        self.state[3] = np.clip(self.state[3] + dt*u[0], 0, const.MAX_LINEAR_VEL)
        self.state[4] = np.clip(self.state[4] + dt*u[1], -const.MAX_ANGULAR_VEL, const.MAX_ANGULAR_VEL)
        self.trajectory.append(self.state.copy())

class Goal:
    def __init__(self, x, y):
        self.state = np.array([x, y]); self.radius = const.GOAL_RADIUS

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
            temp = np.array([rx, ry, np.random.uniform(-np.pi, np.pi), 0.0, 0.0])
            if (np.linalg.norm([rx-gx,ry-gy]) >= const.MIN_START_GOAL_DIST):
                robot=Robot(rx,ry,temp[2])
                grid.mark_circle_as_occupied(rx,ry,robot.radius, spawn_margin)
                break
    return robot, goal, static_obstacles, dynamic_obstacles

# --- Main Test Loop ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='sac_actor.pth', help='Path to trained model')
    parser.add_argument('--scaler', type=str, default='scaler.pt', help='Path to normalization stats')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()

    # Load Normalization Stats
    norm_mean, norm_std = load_normalization_stats(args.scaler)

    # Load Model
    print(f"Loading model from {args.model}...")
    try:
        model = PolicyNetwork(STATE_DIM, ACTION_DIM)
        
        # --- FIX 2: Add weights_only=False here as well just in case ---
        model.load_state_dict(torch.load(args.model, weights_only=False))
        model.eval()
    except Exception as e:
        print(f"Failed to load model: {e}")
        exit()

    seed = args.seed if args.seed is not None else random.randint(0, 10000)
    random.seed(seed); np.random.seed(seed)
    
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    anim_filename = f"test_simulation_{seed}_{current_time}.gif"
    
    print(f"--- Running Test (Seed: {seed}) ---")

    if not args.headless:
        os.makedirs('test_frames', exist_ok=True)

    try:
        grid = Grid(const.X_LIM, const.Y_LIM, const.GRID_RESOLUTION, border_width=3)
        robot, goal, static_obstacles, dynamic_obstacles = setup_environment(grid)
        
        planner = VisibilityPlanner(robot.state[:2], goal.state, static_obstacles, dynamic_obstacles, [0, const.X_LIM, 0, const.Y_LIM])
        path = planner.plan()
        
        last_successful_solve = None
        
        def generate_reference_path(robot_state, full_path):
            ref_path = np.zeros((2, const.N + 1))
            current_pos = robot_state[:2]
            distances = np.linalg.norm(full_path - current_pos, axis=1)
            closest_idx = np.argmin(distances)
            for i in range(const.N + 1):
                idx = min(closest_idx + i, len(full_path) - 1)
                ref_path[:, i] = full_path[idx]
            return ref_path

        control_history, h_dyn_h, h_stat_h, cost_h = [], [], [], []
        final_timestep = 0

        for t in range(const.MAX_SIM_STEPS):
            final_timestep = t
            for obs in dynamic_obstacles:
                obs.update_state(const.DT, static_obstacles, const.X_LIM, const.Y_LIM)
                obs.predict_future_path() 

            # RL AGENT: Pass normalization stats
            get_model_action(model, robot, goal, dynamic_obstacles, norm_mean, norm_std)

            dist_from_path = np.min(np.linalg.norm(path - robot.state[:2], axis=1))
            path_blocked = planner.check_dynamic_collision(path)
            if dist_from_path > const.PATH_DEVIATION_THRESHOLD or path_blocked:
                planner.start = robot.state[:2]
                new_path = planner.plan()
                if new_path is not None: path = new_path
            
            x_ref = generate_reference_path(robot.state, path)
            
            u_opt, x_pred, h_dyn, h_stat, w_opt, cost = nmpc_solver(
                robot.state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=last_successful_solve
            )

            if u_opt is None:
                u_opt = np.array([const.BRAKING_ACCELERATION, 0.0])
            else:
                last_successful_solve = w_opt
            
            robot.update_state(u_opt, const.DT)
            
            if not args.headless:
                control_history.append(u_opt)
                h_dyn_h.append(min(h_dyn) if h_dyn else 0)
                h_stat_h.append(min(h_stat) if h_stat else 0)
                cost_h.append(cost)
                plot_environment(robot, goal, static_obstacles, dynamic_obstacles, x_pred, path, 
                                 control_history, h_dyn_h, h_stat_h, cost_h, 
                                 save_path=f"test_frames/frame_{t:03d}.png")

            if np.linalg.norm(robot.state[:2] - goal.state) < goal.radius:
                print(f"Goal Reached at step {t}!")
                break
                
            print(f"Step {t} | Cost: {cost:.2f} | Min Sigma: {dynamic_obstacles[0].sigma_bounds[0]:.2f}", end='\r')
        
        print("\n")

        if not args.headless:
            print("Generating GIF from test frames...")
            frames = []
            for i in range(final_timestep + 1):
                filename = f"test_frames/frame_{i:03d}.png"
                if os.path.exists(filename):
                    frames.append(imageio.imread(filename))
            
            if frames:
                imageio.mimsave(anim_filename, frames, fps=10)
                print(f"Animation saved to: {anim_filename}")
            else:
                print("No frames found to generate GIF.")

    except Exception as e:
        print(f"Error: {e}")