"""Constants for the v14 unicycle dynamic environment simulation.

This module centralizes tunable parameters used across the simulation
including dynamics, NMPC, obstacle and environment settings.
"""

import numpy as np

# --- System Settings ---
# Defaults (Can be overridden by main.py arguments)
LOGGING_ENABLED = False     # Set to True to save .h5 logs
HEADLESS_MODE = False       # Set to True to disable plotting/animation

# --- Simulation Parameters ---
MAX_SIM_STEPS = 500
DT = 0.1
N = 20  # Prediction horizon

# --- Obstacle Parameters ---
K = 5 # Number of dynamic obstacles
L = 3 # Number of static obstacles
D_OBS_R = 1.0 # Dynamic obstacle radius in meters. Same as robot radius.

# --- Uncertainty Parameters ---
OBSTACLE_POS_NOISE_STD = 0.15  # meters = 15 cm
UNCERTAINTY_GROWTH_RATE = 0.1 # How much variance is added per second
HEADING_NOISE_RANGE = np.pi / 18 # +/- 10 degrees in radians
SIGMA_BOUND_LOWER = 0.5
SIGMA_BOUND_UPPER = 3.0

# --- Robot and Goal Parameters ---
GOAL_RADIUS = 1.5 # meters
ROBOT_RADIUS = 1.0 # meters
MIN_START_GOAL_DIST = 25.0 # meters
MAX_LINEAR_VEL = 5.0 # m/s
MAX_ANGULAR_VEL = np.pi / 2 # rad/s
MAX_LINEAR_ACCEL = 5.0  # m/s^2
MAX_ANGULAR_ACCEL = np.pi / 4  # rad/s^2
BRAKING_ACCELERATION = -2.5 # m/s^2, used for safety stop

# --- NMPC Parameters ---
Q_path = np.diag([0.5, 0.5]) # Weight for path tracking error
Q_vel = 1 # Weight for maximizing forward velocity
R = np.diag([0.001, 0.01]) # Weight for control inputs
D_SAFE = 1.0 # Safety distance
CBF_GAMMA = 1.0 # CBF parameter (alpha in h_dot + alpha * h >= 0)

# --- Environment Parameters ---
X_LIM = 50.0 # meters
Y_LIM = 50.0 # meters
GRID_RESOLUTION = 1.0 # meters per grid cell (No need to change)
BORDER_WIDTH = 3 # cells (No need to change)
MIN_SPAWN_H_VALUE = 2.0

# --- Planner Parameters (Visibility Graph) ---
PATH_DEVIATION_THRESHOLD = 5.0 # Threshold for replanning
VISIBILITY_BUF = 0.2 # Extra buffer for visibility graph nodes beyond D_SAFE
PATH_RESOLUTION = 0.5 # Distance between interpolated points in reference path