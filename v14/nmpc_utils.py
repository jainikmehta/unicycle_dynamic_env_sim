import casadi as ca
import numpy as np
import constants as const

def nmpc_solver(robot_state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=None):
    """
    Build and solve the NMPC optimization problem with HOCBF.
    """
    # --- Decision Variables ---
    X = ca.MX.sym('X', 5, const.N + 1)  # [x, y, theta, v, w]
    U = ca.MX.sym('U', 2, const.N)      # [accel, alpha]
    opt_variables = ca.vertcat(ca.reshape(X, -1, 1), ca.reshape(U, -1, 1))

    # --- Cost Function ---
    cost = 0
    # Path tracking
    for k in range(const.N):
        error = X[:2, k] - x_ref[:, k]
        cost += ca.mtimes([error.T, const.Q_path, error])
        if hasattr(const, 'Q_vel'):
            cost -= const.Q_vel * X[3, k] # Maximize velocity
        cost += ca.mtimes([U[:, k].T, const.R, U[:, k]]) # Minimize control effort
    
    # Terminal cost
    term_error = X[:2, const.N] - x_ref[:, const.N]
    cost += ca.mtimes([term_error.T, const.Q_path, term_error])

    # --- Constraints ---
    g = []
    lbg = []
    ubg = []

    # 1. Initial State
    g.append(X[:, 0] - robot_state)
    lbg.extend([0]*5)
    ubg.extend([0]*5)

    # 2. Dynamics (Unicycle)
    for k in range(const.N):
        x, y, theta, v, w = X[0, k], X[1, k], X[2, k], X[3, k], X[4, k]
        a, alpha = U[0, k], U[1, k]
        x_next = ca.vertcat(
            x + const.DT * v * ca.cos(theta),
            y + const.DT * v * ca.sin(theta),
            theta + const.DT * w,
            v + const.DT * a,
            w + const.DT * alpha
        )
        g.append(X[:, k+1] - x_next)
        lbg.extend([0]*5)
        ubg.extend([0]*5)

    # --- Helper: Static Obstacle HOCBF Function ---
    # We define this symbolically to allow Jacobian calculation
    p_sym = ca.MX.sym('p', 2)     # Position
    v_sym = ca.MX.sym('v', 2)     # Velocity vector
    rect_sym = ca.MX.sym('r', 4)  # [cx, cy, w, h]
    
    # Distance to rectangle "Safety Box" (Rectangle + Robot Radius + Margin)
    # We compute distance to the *edge* of the rectangle
    dx = p_sym[0] - rect_sym[0]
    dy = p_sym[1] - rect_sym[1]
    
    # Distance outside the rectangle (0 if inside)
    # effective_w = rect_sym[2]/2.0 
    dist_x = ca.fmax(0.0, ca.fabs(dx) - rect_sym[2]/2.0)
    dist_y = ca.fmax(0.0, ca.fabs(dy) - rect_sym[3]/2.0)
    
    # Squared Euclidean distance to the rectangle boundary
    dist_sq = dist_x**2 + dist_y**2
    
    # We want this distance to be > (RobotRadius + Safety)^2
    safe_dist_sq = (const.ROBOT_RADIUS + const.D_SAFE)**2
    
    h_stat = dist_sq - safe_dist_sq
    
    # HOCBF: h_dot + gamma * h >= 0
    # h_dot = (grad_h) * v
    J_h = ca.jacobian(h_stat, p_sym)
    h_dot_stat = ca.mtimes(J_h, v_sym)
    
    # Create CasADi function
    cbf_static_fun = ca.Function('cbf_static', [p_sym, v_sym, rect_sym], [h_stat, h_dot_stat])

    # --- 3. Apply Static Constraints ---
    h_values_stat_expr = []
    for obs in static_obstacles:
        obs_p = ca.vertcat(obs.center[0], obs.center[1], obs.width, obs.height)
        for k in range(const.N + 1):
            p_k = X[:2, k]
            v_k = ca.vertcat(X[3, k] * ca.cos(X[2, k]), X[3, k] * ca.sin(X[2, k]))
            
            h, h_dot = cbf_static_fun(p_k, v_k, obs_p)
            
            g.append(h_dot + const.CBF_GAMMA * h)
            lbg.append(0)
            ubg.append(ca.inf)
            h_values_stat_expr.append(h)

    # --- 4. Apply Dynamic Constraints ---
    h_values_dyn_expr = []
    for obs in dynamic_obstacles:
        for k in range(const.N + 1):
            rx, ry = X[0, k], X[1, k]
            rv, rtheta = X[3, k], X[2, k]
            rx_dot = rv * ca.cos(rtheta)
            ry_dot = rv * ca.sin(rtheta)
            
            # Prediction
            ox, oy = obs.predicted_path[0, k], obs.predicted_path[1, k]
            obs_v = obs.velocity
            obs_theta = obs.measured_state[2]
            ox_dot = obs_v * ca.cos(obs_theta)
            oy_dot = obs_v * ca.sin(obs_theta)
            
            # Uncertainty
            cov = obs.predicted_cov[k]
            sigma = obs.sigma_bounds[k]
            uncertainty = sigma * ca.sqrt(ca.trace(cov))
            
            # CBF
            min_dist = const.ROBOT_RADIUS + obs.radius + uncertainty + const.D_SAFE
            dist_sq = (rx - ox)**2 + (ry - oy)**2
            h = dist_sq - min_dist**2
            h_dot = 2*(rx - ox)*(rx_dot - ox_dot) + 2*(ry - oy)*(ry_dot - oy_dot)
            
            g.append(h_dot + const.CBF_GAMMA * h)
            lbg.append(0)
            ubg.append(ca.inf)
            h_values_dyn_expr.append(h)

    # --- Bounds ---
    lbx = []
    ubx = []
    for k in range(const.N + 1):
        # x, y, theta, v, w
        lbx.extend([0, 0, -ca.inf, 0, -const.MAX_ANGULAR_VEL])
        ubx.extend([const.X_LIM, const.Y_LIM, ca.inf, const.MAX_LINEAR_VEL, const.MAX_ANGULAR_VEL])
    for k in range(const.N):
        # a, alpha
        lbx.extend([-const.MAX_LINEAR_ACCEL, -const.MAX_ANGULAR_ACCEL])
        ubx.extend([const.MAX_LINEAR_ACCEL, const.MAX_ANGULAR_ACCEL])

    # --- Solve ---
    nlp = {'x': opt_variables, 'f': cost, 'g': ca.vertcat(*g)}
    opts = {'ipopt.print_level': 0, 'print_time': 0, 'ipopt.sb': 'yes'}
    solver = ca.nlpsol('solver', 'ipopt', nlp, opts)
    
    f_cost = ca.Function('f_cost', [opt_variables], [cost])

    if initial_guess is None:
        initial_guess = np.zeros(opt_variables.shape[0])
        for k in range(const.N + 1):
            initial_guess[k*5:(k+1)*5] = robot_state

    try:
        sol = solver(x0=initial_guess, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        w_opt = sol['x'].full().flatten()
        cost_val = f_cost(w_opt).full()[0,0]
        
        X_sol = w_opt[:5*(const.N+1)].reshape((5, const.N+1), order='F')
        U_sol = w_opt[5*(const.N+1):].reshape((2, const.N), order='F')
        
        # Recover h values for plotting
        h_dyn = []
        if h_values_dyn_expr:
            h_dyn = ca.Function('h_dyn_eval', [opt_variables], [ca.vertcat(*h_values_dyn_expr)])(w_opt).full().flatten().tolist()
        
        h_stat = []
        if h_values_stat_expr:
            h_stat = ca.Function('h_stat_eval', [opt_variables], [ca.vertcat(*h_values_stat_expr)])(w_opt).full().flatten().tolist()

        return U_sol[:, 0], X_sol, h_dyn, h_stat, w_opt, cost_val

    except Exception:
        return None, None, [], [], None, 0