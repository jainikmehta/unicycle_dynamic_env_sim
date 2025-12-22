import numpy as np
import heapq
import constants as const

class VisibilityPlanner:
    def __init__(self, start, goal, obstacles_static, obstacles_dynamic, bounds):
        self.start = np.array(start)
        self.goal = np.array(goal)
        self.static_obs = obstacles_static
        # Dynamic obstacles are ignored for the global static path (NMPC handles them locally)
        # unless we want to do path biasing, but standard practice is static-only for global plan.
        self.dynamic_obs = obstacles_dynamic 
        self.bounds = bounds
        self.nodes = []
        self.graph = {}

    def plan(self):
        """Constructs a complete visibility graph and returns a dense path."""
        # 1. Collect all Nodes (Start, Goal, Obstacle Corners)
        self.nodes = [tuple(self.start), tuple(self.goal)]
        
        # Inflation: Robot Radius + Safety + Small Buffer to avoid grazing exact edges
        inflation = const.ROBOT_RADIUS + const.D_SAFE + 0.15
        
        for obs in self.static_obs:
            cx, cy = obs.center
            w, h = obs.width, obs.height
            # Add 4 corners of the inflated rectangle
            corners = [
                (cx + w/2 + inflation, cy + h/2 + inflation),
                (cx - w/2 - inflation, cy + h/2 + inflation),
                (cx - w/2 - inflation, cy - h/2 - inflation),
                (cx + w/2 + inflation, cy - h/2 - inflation)
            ]
            for p in corners:
                if self.is_valid_point(p):
                    self.nodes.append(p)

        # 2. Build Edges (All-to-All Connection)
        # Naive O(N^3) approach is fine for N < 50 nodes
        num_nodes = len(self.nodes)
        for i in range(num_nodes):
            self.graph[i] = []
        
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                p1 = self.nodes[i]
                p2 = self.nodes[j]
                
                # Check if connection is valid
                if self.is_line_safe(p1, p2):
                    dist = np.linalg.norm(np.array(p1) - np.array(p2))
                    self.graph[i].append((j, dist))
                    self.graph[j].append((i, dist))

        # 3. Dijkstra Search
        path_indices = self.dijkstra(0, 1) # 0 is Start, 1 is Goal
        
        if not path_indices:
            print("Planner: No visibility path found!")
            return None

        # 4. Convert to Waypoints
        waypoints = [np.array(self.nodes[i]) for i in path_indices]
        
        # 5. Densify (Interpolate) for NMPC Reference
        return self.densify_path(waypoints)

    def is_valid_point(self, p):
        # Must be within map bounds
        if not (0 <= p[0] <= const.X_LIM and 0 <= p[1] <= const.Y_LIM):
            return False
        # Must not be INSIDE any obstacle (inflated)
        for obs in self.static_obs:
            if self.point_in_rect(p, obs, margin=const.ROBOT_RADIUS + const.D_SAFE):
                return False
        return True

    def is_line_safe(self, p1, p2):
        # Check intersection with ALL static obstacles
        for obs in self.static_obs:
            # We use a slightly smaller margin for line checks to allow the line 
            # to "ride" along the edge of the inflated boundary (valid in visibility graphs)
            if self.line_intersects_rect(p1, p2, obs, margin=const.ROBOT_RADIUS + const.D_SAFE - 0.05):
                return False
        return True
    
    def point_in_rect(self, p, obs, margin):
        return (abs(p[0] - obs.center[0]) < (obs.width/2 + margin) and 
                abs(p[1] - obs.center[1]) < (obs.height/2 + margin))

    def line_intersects_rect(self, p1, p2, obs, margin):
        # Liang-Barsky algorithm for line-rectangle intersection
        min_x = obs.center[0] - obs.width/2 - margin
        max_x = obs.center[0] + obs.width/2 + margin
        min_y = obs.center[1] - obs.height/2 - margin
        max_y = obs.center[1] + obs.height/2 + margin

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        
        p = [-dx, dx, -dy, dy]
        q = [p1[0] - min_x, max_x - p1[0], p1[1] - min_y, max_y - p1[1]]
        
        u1, u2 = 0.0, 1.0
        
        for k in range(4):
            if p[k] == 0: # Line is parallel to boundary
                if q[k] < 0: return False # Line is outside
            else:
                u = q[k] / p[k]
                if p[k] < 0: # Entering
                    u1 = max(u1, u)
                else: # Exiting
                    u2 = min(u2, u)
        
        # If u1 < u2, there is an intersection segment
        # We also check if the intersection is within the segment length (0 to 1)
        if u1 < u2:
            return True
        return False

    def dijkstra(self, start_idx, goal_idx):
        pq = [(0, start_idx)]
        visited = set()
        parents = {start_idx: None}
        costs = {start_idx: 0}

        while pq:
            cost, u = heapq.heappop(pq)
            if u == goal_idx:
                path = []
                while u is not None:
                    path.append(u)
                    u = parents[u]
                return path[::-1]

            if u in visited: continue
            visited.add(u)

            if u in self.graph:
                for v, dist in self.graph[u]:
                    if v not in visited:
                        new_cost = costs[u] + dist
                        if v not in costs or new_cost < costs[v]:
                            costs[v] = new_cost
                            parents[v] = u
                            heapq.heappush(pq, (new_cost, v))
        return None

    def densify_path(self, waypoints):
        """Interpolates points between waypoints to create a dense reference path."""
        dense_path = []
        for i in range(len(waypoints) - 1):
            p1 = waypoints[i]
            p2 = waypoints[i+1]
            dist = np.linalg.norm(p2 - p1)
            # Ensure at least one point every 0.5m
            num_steps = max(2, int(dist / const.PATH_RESOLUTION)) 
            for t in np.linspace(0, 1, num_steps, endpoint=False):
                dense_path.append(p1 + t * (p2 - p1))
        dense_path.append(waypoints[-1])
        return np.array(dense_path)
    
    def check_dynamic_collision(self, path):
        # If a dynamic obstacle blocks the path, we might need to replan
        for p in path:
            for obs in self.dynamic_obs:
                dist = np.linalg.norm(p - obs.measured_state[:2])
                if dist < (obs.radius + const.ROBOT_RADIUS + const.D_SAFE):
                    return True
        return False