import numpy as np
import random
import matplotlib.pyplot as plt
import constants as const

class Grid:
    def __init__(self, x_lim, y_lim, resolution, border_width=1):
        self.resolution = resolution
        self.x_lim = x_lim
        self.y_lim = y_lim
        self.grid_width = int(x_lim / resolution)
        self.grid_height = int(y_lim / resolution)
        self.cells = np.zeros((self.grid_width, self.grid_height), dtype=int)
        
        # Initialize a grid of resolution 1m by 1m (cell size is defined in constants.py) with a border buffer to prevent spawning near walls
        if border_width > 0:
            self.cells[0:border_width, :] = 1  # Left
            self.cells[-border_width:, :] = 1 # Right
            self.cells[:, 0:border_width] = 1  # Bottom
            self.cells[:, -border_width:] = 1 # Top

    def mark_rect_as_occupied(self, x_start, y_start, w_cells, h_cells, spawn_margin):
        # spawn_margin = const.ROBOT_RADIUS + const.D_SAFE + 0.5
        """Marks a rectangle plus a safety buffer as occupied."""
        buffer_cells = int(np.ceil(spawn_margin / self.resolution))
        
        x_start_buf = max(0, x_start - buffer_cells)
        y_start_buf = max(0, y_start - buffer_cells)
        x_end_buf = min(self.grid_width, x_start + w_cells + buffer_cells)
        y_end_buf = min(self.grid_height, y_start + h_cells + buffer_cells)
        
        self.cells[x_start_buf:x_end_buf, y_start_buf:y_end_buf] = 1

    def mark_circle_as_occupied(self, x, y, radius, spawn_margin):
        """Marks a circular area plus a safety buffer as occupied."""
        total_radius = radius + spawn_margin
        x_min_cell = int((x - total_radius) / self.resolution)
        x_max_cell = int((x + total_radius) / self.resolution)
        y_min_cell = int((y - total_radius) / self.resolution)
        y_max_cell = int((y + total_radius) / self.resolution)

        for i in range(max(0, x_min_cell), min(self.grid_width, x_max_cell + 1)):
            for j in range(max(0, y_min_cell), min(self.grid_height, y_max_cell + 1)):
                if 0 <= i < self.grid_width and 0 <= j < self.grid_height:
                    self.cells[i, j] = 1
    
    def find_free_rect_space(self, w_cells, h_cells):
        """Finds a top-left cell index for a free rectangular area."""
        candidates = []
        # grid_width and grid_height are number of cells in x and y directions
        # w_cells and h_cells are width and height of rectangular obstacles in cells
        for r in range(self.grid_width - w_cells + 1):
            for c in range(self.grid_height - h_cells + 1):
                if not np.any(self.cells[r:r+w_cells, c:c+h_cells]):
                    candidates.append((r, c))
        # Each candidate is a (x_start_pos, y_start_pos) tuple
        return random.choice(candidates) if candidates else None

    def find_random_free_cell(self):
        """Finds the indices of a random free cell."""
        free_cells = np.argwhere(self.cells == 0)
        return random.choice(free_cells) if len(free_cells) > 0 else None

    def plot(self):
        """Utility to visualize the grid occupancy."""
        plt.imshow(self.cells.T, origin='lower', cmap='Greys',
                   extent=(0, self.x_lim, 0, self.y_lim))
        plt.title('Grid Occupancy')
        plt.show()