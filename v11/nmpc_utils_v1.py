"""NMPC utilities with Fatrop Solver.

This module provides a single entry function `nmpc_solver` that builds and
solves an optimization problem using CasADi/Fatrop.
It includes a repulsive potential field to prevent "freezing" near obstacles.
"""

import casadi as ca
import numpy as np
import constants as const

def nmpc_solver(robot_state, x_ref, dynamic_obstacles, static_obstacles, initial_guess=None):
    """
    NMPC solver using Fatrop with explicit structure detection hints.
    
    Includes a soft repulsive potential field to encourage early avoidance.
    """
    
    # --- 1. Setup Symbolics (Use SX for fast structure detection) ---
    w = []       # Decision variables [x0, u0, x1, u1, ...]
    w0 = []      # Initial guess values
    lbw = []     # Lower bounds on variables
    ubw = []     # Upper bounds on variables
    J = 0        # Cost function
    g = []       # Constraints [dyn0, path0, dyn1, path1, ...]
    lbg = []     # Lower bounds on constraints
    ubg = []     # Upper bounds on constraints
    
    # Fatrop requires explicit flagging of equality constraints
    equality_mask = [] 

    # Helper to unpack guess if provided
    # Guess format expected: Block [X_states (5*(N+1)), U_controls (2*N)]
    guess_x = None
    guess_u = None
    if initial_guess is not None:
        n_x_total = 5 * (const.N + 1)
        guess_x = initial_guess[:n_x_total].reshape((5, const.N + 1), order='F')
        guess_u = initial_guess[n_x_total:].reshape((2, const.N), order='F')

    # --- 2. Build the OCP Stage by Stage ---
    
    # x0 (Fixed to current state)
    Xk = ca.SX.sym('X_0', 5)
    w.append(Xk)
    lbw.extend(robot_state)
    ubw.extend(robot_state)
    w0.extend(robot_state)

    # Tuning for Repulsive Potential
    # Higher W_rep makes the robot "scared" of obstacles from further away
    W_rep = 5.0 

    for k in range(const.N):
        # --- Decision Variables for Control (Stage k) ---
        Uk = ca.SX.sym(f'U_{k}', 2)
        w.append(Uk)
        lbw.extend([-const.MAX_LINEAR_ACCEL, -const.MAX_ANGULAR_ACCEL])
        ubw.extend([const.MAX_LINEAR_ACCEL, const.MAX_ANGULAR_ACCEL])
        
        if guess_u is not None:
            w0.extend(guess_u[:, k])
        else:
            w0.extend([0.0, 0.0])

        # --- Cost Calculation (Stage k) ---
        # 1. Path Tracking
        error = Xk[:2] - x_ref[:, k]
        J += ca.mtimes([error.T, const.Q_path, error])
        
        # 2. Velocity Reward (optional)
        if hasattr(const, 'Q_vel'):
            J -= const.Q_vel * Xk[3]
            
        # 3. Control Effort
        J += ca.mtimes([Uk.T, const.R, Uk])

        # 4. NEW: Repulsive Potential (Soft Avoidance)
        # Adds cost 1/distance to encourage early swerving
        for obs in dynamic_obstacles:
            obs_pred_pos = obs.predicted_path[:, k]
            dist_sq = (Xk[0] - obs_pred_pos[0])**2 + (Xk[1] - obs_pred_pos[1])**2
            # Add cost: Weight / (Distance^2 + epsilon)
            # Epsilon (0.1) prevents division by zero or infinite spikes
            J += W_rep / (dist_sq + 0.1)

        # --- Dynamics (Equality Constraint) ---
        Xk_next = ca.SX.sym(f'X_{k+1}', 5)
        w.append(Xk_next)
        
        # Bounds for Next State
        lbw.extend([0, 0, -ca.inf, 0, -const.MAX_ANGULAR_VEL])
        ubw.extend([const.X_LIM, const.Y_LIM, ca.inf, const.MAX_LINEAR_VEL, const.MAX_ANGULAR_VEL])
        
        if guess_x is not None:
            w0.extend(guess_x[:, k+1])
        else:
            w0.extend(robot_state) # Fallback

        # Dynamics Model (Discrete Time)
        x, y, theta, v, w_ang = Xk[0], Xk[1], Xk[2], Xk[3], Xk[4]
        a, alpha = Uk[0], Uk[1]
        
        x_next_calc = ca.vertcat(
            x + const.DT * v * ca.cos(theta),
            y + const.DT * v * ca.sin(theta),
            theta + const.DT * w_ang,
            v + const.DT * a,
            w_ang + const.DT * alpha,
        )
        
        # Gap constraint: X_{k+1} - f(X_k, U_k) == 0
        g.append(Xk_next - x_next_calc)
        lbg.extend([0]*5)
        ubg.extend([0]*5)
        equality_mask.extend([True]*5) # <--- Marked as Equality

        # --- Path/Safety Constraints (Inequality) ---
        # 1. Dynamic Obstacles
        for obs in dynamic_obstacles:
            obs_pred_pos = obs.predicted_path[:, k]
            cov = obs.predicted_cov[k]
            sigma_bound = obs.sigma_bounds[k]
            uncertainty_radius = sigma_bound * np.sqrt(np.trace(cov)) 
            effective_radius = obs.radius + uncertainty_radius

            dist_sq = (Xk[0] - obs_pred_pos[0]) ** 2 + (Xk[1] - obs_pred_pos[1]) ** 2
            h = dist_sq - (const.ROBOT_RADIUS + effective_radius + const.D_SAFE) ** 2
            
            g.append(h)
            lbg.append(0.0)
            ubg.append(ca.inf)
            equality_mask.append(False) # <--- Marked as Inequality

        # 2. Static Obstacles
        for obs in static_obstacles:
            dist_x = ca.fabs(Xk[0] - obs.center[0]) - obs.width / 2
            dist_y = ca.fabs(Xk[1] - obs.center[1]) - obs.height / 2
            h_outside_sq = (ca.fmax(0, dist_x)) ** 2 + (ca.fmax(0, dist_y)) ** 2
            h = h_outside_sq - (const.ROBOT_RADIUS + const.D_SAFE) ** 2
            
            g.append(h)
            lbg.append(0.0)
            ubg.append(ca.inf)
            equality_mask.append(False) # <--- Marked as Inequality
            
        # Update Xk for next iteration
        Xk = Xk_next

    # --- 3. Terminal Stage ---
    # Terminal Cost
    term_error = Xk[:2] - x_ref[:, const.N]
    J += ca.mtimes([term_error.T, const.Q_path, term_error])

    # Terminal Safety Constraints
    for obs in dynamic_obstacles:
        obs_pred_pos = obs.predicted_path[:, const.N]
        cov = obs.predicted_cov[const.N]
        sigma_bound = obs.sigma_bounds[const.N]
        uncertainty_radius = sigma_bound * np.sqrt(np.trace(cov))
        effective_radius = obs.radius + uncertainty_radius
        dist_sq = (Xk[0] - obs_pred_pos[0]) ** 2 + (Xk[1] - obs_pred_pos[1]) ** 2
        
        g.append(dist_sq - (const.ROBOT_RADIUS + effective_radius + const.D_SAFE) ** 2)
        lbg.append(0.0)
        ubg.append(ca.inf)
        equality_mask.append(False) # <--- Marked as Inequality

    for obs in static_obstacles:
        dist_x = ca.fabs(Xk[0] - obs.center[0]) - obs.width / 2
        dist_y = ca.fabs(Xk[1] - obs.center[1]) - obs.height / 2
        h_outside_sq = (ca.fmax(0, dist_x)) ** 2 + (ca.fmax(0, dist_y)) ** 2
        
        g.append(h_outside_sq - (const.ROBOT_RADIUS + const.D_SAFE) ** 2)
        lbg.append(0.0)
        ubg.append(ca.inf)
        equality_mask.append(False) # <--- Marked as Inequality

    # --- 4. Create Solver ---
    # Create the NLP dictionary (flatten lists)
    vars_flat = ca.vertcat(*w)
    g_flat = ca.vertcat(*g)
    
    nlp = {'x': vars_flat, 'f': J, 'g': g_flat}
    
    # FATROP Options
    opts = {
        'structure_detection': 'auto',  # Automatically find block-sparse structure
        'equality': equality_mask,      # Required for auto detection
        'fatrop.max_iter': 100,
        'fatrop.tol': 1e-4,
        'fatrop.print_level': 0,
        'fatrop.mu_init': 0.1,          # Initial barrier parameter
    }

    try:
        if not ca.has_nlpsol('fatrop'):
            raise RuntimeError("Fatrop plugin not found in CasADi installation.")

        solver = ca.nlpsol('solver', 'fatrop', nlp, opts)
        
        # Solve
        sol = solver(x0=w0, lbx=lbw, ubx=ubw, lbg=lbg, ubg=ubg)
        
        # Print Cost for debugging
        print(f"Solver Cost J: {float(sol['f']):.4f}")

        # --- 5. Unpack and Reformat ---
        # 1. Get the raw interleaved result [x0, u0, x1, u1... ]
        w_interleaved = sol['x'].full().flatten()
        
        # 2. Extract X and U separately
        # Pattern: x0(5), u0(2), x1(5), u1(2), ..., xN(5)
        X_sol = np.zeros((5, const.N + 1))
        U_sol = np.zeros((2, const.N))
        
        idx = 0
        for k in range(const.N):
            X_sol[:, k] = w_interleaved[idx : idx+5]
            idx += 5
            U_sol[:, k] = w_interleaved[idx : idx+2]
            idx += 2
        X_sol[:, const.N] = w_interleaved[idx : idx+5] # Last state
        
        # 3. FIX: Re-construct the "Block" format w_opt [All States, All Controls]
        # This mimics the output format of the original IPOPT solver
        # We use order='F' (Fortran/Column-major) to match CasADi's default flattening
        w_opt_block = np.concatenate((X_sol.flatten(order='F'), U_sol.flatten(order='F')))

        # Return w_opt_block instead of w_interleaved to fix visualization
        return U_sol[:, 0], X_sol, [], [], w_opt_block

    except Exception as e:
        print(f"Fatrop Solver failed: {e}")
        return None, None, [], [], None