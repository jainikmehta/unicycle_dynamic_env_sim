import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import glob
import os
import argparse

# --- Configuration ---
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
GAMMA = 0.99
TAU = 0.005
ALPHA = 0.2
HIDDEN_DIM = 256
EPOCHS = 100 

# Dimensions
K_OBSTACLES = 5
PREDICTION_HORIZON = 20 + 1 
STATE_DIM = 5 + 2 + (K_OBSTACLES * 4) + (K_OBSTACLES * 4) 
ACTION_DIM = K_OBSTACLES * PREDICTION_HORIZON 

class Normalizer:
    def __init__(self, state_dim):
        self.mean = np.zeros(state_dim)
        self.std = np.ones(state_dim)

    def fit(self, states):
        """Compute mean and std from the dataset."""
        self.mean = np.mean(states, axis=0)
        self.std = np.std(states, axis=0) + 1e-6 # Prevent div by zero

    def normalize(self, state):
        return (state - self.mean) / self.std

class SimulationDataset(Dataset):
    def __init__(self, data_dir='./', normalizer=None):
        search_path = os.path.join(data_dir, 'log_*.h5')
        self.file_list = glob.glob(search_path)
        
        # Temporary lists
        all_states = []
        all_actions = []
        all_rewards = []
        all_next_states = []
        all_dones = []

        print(f"Looking for logs in: {data_dir}")
        print(f"Found {len(self.file_list)} log files. Loading data...")
        
        for fname in self.file_list:
            try:
                with h5py.File(fname, 'r') as f:
                    robot = f['robot_states'][:]      # (T, 5)
                    goal = f['goal_states'][:]        # (T, 2)
                    obs_s = f['obstacle_states'][:]   # (T, K, 4)
                    obs_c = f['obstacle_covs'][:]     # (T, K, 4)
                    sigmas = f['sigma_bounds'][:]     # (T, K, N+1)
                    
                    # Load COSTS and sparse REWARDS to compute Dense Reward
                    costs = f['costs'][:]             # (T,)
                    raw_rewards = f['rewards'][:]     # (T,) - contains 100.0 or 0.0
                    
                    T = robot.shape[0]
                    if T < 2: continue

                    # 1. Flatten Observations
                    flat_obs_s = obs_s.reshape(T, -1)
                    flat_obs_c = obs_c.reshape(T, -1)
                    state_matrix = np.concatenate([robot, goal, flat_obs_s, flat_obs_c], axis=1)

                    # 2. Flatten Actions
                    action_matrix = sigmas.reshape(T, -1)

                    # 3. Compute CUSTOM REWARDS
                    # A. Efficiency Term: Negative NMPC Cost (Scaled down)
                    reward_efficiency = -costs * 0.005
                    
                    # B. Anti-Conservatism Term: Penalty for high Sigma values
                    mean_sigmas = np.mean(sigmas, axis=(1, 2))
                    reward_conservatism = -mean_sigmas * 10.0 
                    
                    dense_rewards = reward_efficiency + reward_conservatism
                    
                    # --- FIX: Distributed Success Bonus ---
                    # If original log says we succeeded (reward > 50), 
                    # distribute the total bonus (e.g. 50.0) across the ENTIRE episode.
                    # Shorter episodes = Higher reward per step (encourages speed).
                    if raw_rewards[-1] > 50.0:
                        total_bonus = 50.0
                        step_bonus = total_bonus / T
                        dense_rewards += step_bonus
                    
                    # 4. Store transitions
                    all_states.append(state_matrix[:-1])
                    all_actions.append(action_matrix[:-1])
                    all_rewards.append(dense_rewards[:-1])
                    all_next_states.append(state_matrix[1:])
                    
                    # Done flag
                    dones = np.zeros(T-1)
                    dones[-1] = 1.0 
                    all_dones.append(dones)

            except Exception as e:
                print(f"Error loading {fname}: {e}")

        # Concatenate everything
        if all_states:
            self.states = np.concatenate(all_states, axis=0)
            self.actions = np.concatenate(all_actions, axis=0)
            self.rewards = np.concatenate(all_rewards, axis=0)
            self.next_states = np.concatenate(all_next_states, axis=0)
            self.dones = np.concatenate(all_dones, axis=0)
            
            # Normalization
            if normalizer is None:
                self.normalizer = Normalizer(STATE_DIM)
                self.normalizer.fit(self.states)
            else:
                self.normalizer = normalizer

            self.states = self.normalizer.normalize(self.states)
            self.next_states = self.normalizer.normalize(self.next_states)
            
            print(f"Dataset Loaded. Transitions: {self.states.shape[0]}")
            print(f"Reward Stats -> Min: {self.rewards.min():.2f}, Max: {self.rewards.max():.2f}, Mean: {self.rewards.mean():.2f}")
        else:
            print("No valid data found!")
            self.states = []

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.states[idx]),
            torch.FloatTensor(self.actions[idx]),
            torch.FloatTensor([self.rewards[idx]]),
            torch.FloatTensor(self.next_states[idx]),
            torch.FloatTensor([self.dones[idx]])
        )

# --- Networks ---
class SoftQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(SoftQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, HIDDEN_DIM)
        self.fc2 = nn.Linear(HIDDEN_DIM, HIDDEN_DIM)
        self.fc3 = nn.Linear(HIDDEN_DIM, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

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
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, min=-20, max=2)
        return mean, log_std

    def sample(self, state):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        # Scale to [0.5, 3.0]
        action = 0.5 + (y_t + 1.0) * 1.25
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1.25 * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

# --- Training Loop ---
def train(data_dir):
    dataset = SimulationDataset(data_dir=data_dir)
    if len(dataset) == 0: return
    
    print("Saving normalization statistics to 'scaler.pt'...")
    torch.save({
        'mean': dataset.normalizer.mean,
        'std': dataset.normalizer.std
    }, "scaler.pt")

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    actor = PolicyNetwork(STATE_DIM, ACTION_DIM).to(DEVICE)
    q1 = SoftQNetwork(STATE_DIM, ACTION_DIM).to(DEVICE)
    q2 = SoftQNetwork(STATE_DIM, ACTION_DIM).to(DEVICE)
    q1_target = SoftQNetwork(STATE_DIM, ACTION_DIM).to(DEVICE)
    q2_target = SoftQNetwork(STATE_DIM, ACTION_DIM).to(DEVICE)

    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())

    q_optimizer = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=LEARNING_RATE)
    actor_optimizer = optim.Adam(actor.parameters(), lr=LEARNING_RATE)

    print(f"--- Starting Training on {DEVICE} ---")

    for epoch in range(EPOCHS):
        total_q_loss = 0
        total_actor_loss = 0
        
        for batch_idx, (state, action, reward, next_state, done) in enumerate(dataloader):
            state, action, reward, next_state, done = state.to(DEVICE), action.to(DEVICE), reward.to(DEVICE), next_state.to(DEVICE), done.to(DEVICE)

            # Critic Update
            with torch.no_grad():
                next_action, next_log_prob = actor.sample(next_state)
                target_q1 = q1_target(next_state, next_action)
                target_q2 = q2_target(next_state, next_action)
                min_target_q = torch.min(target_q1, target_q2) - ALPHA * next_log_prob
                target_q = reward + (1 - done) * GAMMA * min_target_q

            current_q1 = q1(state, action)
            current_q2 = q2(state, action)
            q_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)
            
            q_optimizer.zero_grad()
            q_loss.backward()
            q_optimizer.step()

            # Actor Update
            new_action, log_prob = actor.sample(state)
            q1_new = q1(state, new_action)
            q2_new = q2(state, new_action)
            min_q_new = torch.min(q1_new, q2_new)
            actor_loss = (ALPHA * log_prob - min_q_new).mean()
            
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Soft Targets
            for param, target_param in zip(q1.parameters(), q1_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)
            for param, target_param in zip(q2.parameters(), q2_target.parameters()):
                target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

            total_q_loss += q_loss.item()
            total_actor_loss += actor_loss.item()

        avg_q_loss = total_q_loss / len(dataloader)
        avg_actor_loss = total_actor_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{EPOCHS} | Q Loss: {avg_q_loss:.4f} | Actor Loss: {avg_actor_loss:.4f}")

    torch.save(actor.state_dict(), "sac_actor_4.pth")
    print("Training Complete. Model saved as 'sac_actor_4.pth'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Offline SAC Agent")
    parser.add_argument('--data_dir', type=str, default='./my_new_dataset', help='Directory containing the .h5 logging data')
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"Directory {args.data_dir} does not exist. Creating it.")
        os.makedirs(args.data_dir, exist_ok=True)
        
    train(args.data_dir)

