import h5py
import numpy as np
import constants as const

class DataLogger:
    """
    Efficiently logs simulation data to an HDF5 binary file for ML training.
    """

    def __init__(self, filename):
        self.enabled = const.LOGGING_ENABLED
        self.filename = filename.replace('.txt', '.h5')
        
        # Buffers
        self.robot_states = []    
        self.goal_states = []     
        self.controls = []        
        self.obs_states = []      
        self.obs_covs = []        
        self.sigma_bounds = []    
        
        # Metrics
        self.min_h_dyn = []
        self.min_h_stat = []
        self.costs = []
        
        # Reward Buffer (will be filled at end of episode)
        self.rewards = [] 

    def log_timestep(self, t, robot, goal, dynamic_obstacles, control, h_dyn, h_stat, cost):
        if not self.enabled: return

        # 1. Log Robot & Goal
        self.robot_states.append(robot.state.copy())
        self.goal_states.append(goal.state.copy())
        self.controls.append(control if control is not None else np.zeros(2))

        # 2. Log Obstacles
        current_obs_states = []
        current_obs_covs = []
        current_sigmas = []

        for obs in dynamic_obstacles:
            s = np.array([obs.measured_state[0], obs.measured_state[1], 
                          obs.measured_state[2], obs.velocity])
            current_obs_states.append(s)
            current_obs_covs.append(obs.cov.flatten())
            current_sigmas.append(obs.sigma_bounds.copy())

        self.obs_states.append(np.array(current_obs_states))
        self.obs_covs.append(np.array(current_obs_covs))
        self.sigma_bounds.append(np.array(current_sigmas))

        # 3. Log Metrics
        self.min_h_dyn.append(h_dyn)
        self.min_h_stat.append(h_stat)
        self.costs.append(cost)

    def assign_episode_reward(self, success):
        """
        Backfills the reward buffer based on the episode outcome.
        success (bool): True if goal reached, False if collision or timeout.
        """
        if not self.enabled: return
        
        num_steps = len(self.robot_states)
        final_reward = 100.0 if success else 0.0
        
        # Assign this reward to ALL timesteps in the episode
        self.rewards = [final_reward] * num_steps
        
        print(f"Episode finished. Success: {success}. Assigned reward {final_reward} to all {num_steps} steps.")

    def close(self):
        if not self.enabled: return

        print(f"Saving data to {self.filename}...")
        
        with h5py.File(self.filename, 'w') as f:
            f.attrs['dt'] = const.DT
            f.attrs['N'] = const.N
            f.attrs['n_obstacles'] = const.K

            f.create_dataset('robot_states', data=np.array(self.robot_states), compression='gzip')
            f.create_dataset('goal_states', data=np.array(self.goal_states), compression='gzip')
            f.create_dataset('controls', data=np.array(self.controls), compression='gzip')
            
            f.create_dataset('obstacle_states', data=np.array(self.obs_states), compression='gzip')
            f.create_dataset('obstacle_covs', data=np.array(self.obs_covs), compression='gzip')
            f.create_dataset('sigma_bounds', data=np.array(self.sigma_bounds), compression='gzip')

            f.create_dataset('min_h_dyn', data=np.array(self.min_h_dyn))
            f.create_dataset('min_h_stat', data=np.array(self.min_h_stat))
            f.create_dataset('costs', data=np.array(self.costs))
            
            # Save the backfilled rewards
            f.create_dataset('rewards', data=np.array(self.rewards))
            
        print("Log saved successfully.")