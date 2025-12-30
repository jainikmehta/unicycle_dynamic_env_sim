import torch
import numpy as np
import matplotlib.pyplot as plt
from train_offline_rl import PolicyNetwork, STATE_DIM, ACTION_DIM

# Configuration
MODEL_PATH = 'sac_actor_3.pth'
K_OBSTACLES = 5
PREDICTION_HORIZON = 21

def verify_model():
    # 1. Load Model
    model = PolicyNetwork(STATE_DIM, ACTION_DIM)
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # 2. Create a Dummy State (Robot at 0,0, Goal at 10,10)
    # We will simulate an obstacle moving closer to the robot
    # State structure: [Robot(5), Goal(2), ObsStates(K*4), ObsCovs(K*4)]
    
    robot = [0, 0, 0, 0, 0]
    goal = [10, 10]
    
    # We will vary the X position of the first obstacle
    test_positions = np.linspace(1.0, 10.0, 20)
    sigma_outputs = []

    print("\n--- Sensitivity Test: Moving Obstacle 1 away from Robot ---")
    
    for obs_x in test_positions:
        # Construct state
        obs_states = []
        obs_covs = []
        
        # Obstacle 1: Moving away
        obs_states.extend([obs_x, 0, 0, 0]) 
        obs_covs.extend([0.02, 0, 0, 0.02])
        
        # Obstacles 2-5: Far away
        for _ in range(K_OBSTACLES - 1):
            obs_states.extend([50, 50, 0, 0])
            obs_covs.extend([0.02, 0, 0, 0.02])
            
        state_vec = np.concatenate([robot, goal, obs_states, obs_covs])
        state_tensor = torch.FloatTensor(state_vec).unsqueeze(0)
        
        # Query Model
        with torch.no_grad():
            action_mean, _ = model(state_tensor)
            
            # Apply the same scaling as training
            y_t = torch.tanh(action_mean)
            action = 0.5 + (y_t + 1.0) * 1.25
            
        # Extract sigma for Obstacle 1, Time step 0
        # Action is flattened: [Obs1_t0...tN, Obs2...]
        flat_action = action.numpy().flatten()
        obs1_sigma_t0 = flat_action[0]
        sigma_outputs.append(obs1_sigma_t0)
        
        print(f"Obs Dist: {obs_x:.1f}m | Network Sigma Output: {obs1_sigma_t0:.4f}")

    # 3. Analyze Results
    std_dev = np.std(sigma_outputs)
    print(f"\nStandard Deviation of outputs: {std_dev:.5f}")
    
    if std_dev < 0.01:
        print(">> DIAGNOSIS: MODE COLLAPSE. The network gives the same output regardless of input.")
    else:
        print(">> DIAGNOSIS: Network is reactive! (This is good)")

    plt.figure()
    plt.plot(test_positions, sigma_outputs, marker='o')
    plt.xlabel("Distance to Obstacle (m)")
    plt.ylabel("Predicted Sigma Bound")
    plt.title("Network Sensitivity Check")
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    verify_model()