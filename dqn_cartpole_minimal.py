import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import random
from collections import deque

# --- Environment ---
env = gym.make('CartPole-v1')

# --- Neural Network ---
class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),    # 4 state inputs
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)     # 2 actions: left or right
        )

    def forward(self, x):
        return self.net(x)

# --- Two networks: main and target ---
main_net   = QNetwork()
target_net = QNetwork()
target_net.load_state_dict(main_net.state_dict())  # copy weights
target_net.eval()                                   # frozen

optimizer = torch.optim.Adam(main_net.parameters(), lr=0.001)
loss_fn   = nn.MSELoss()

# --- Replay Buffer ---
replay_buffer = deque(maxlen=10000)  # stores last 10000 experiences

# --- Hyperparameters ---
gamma              = 0.99
epsilon            = 1.0
epsilon_decay      = 0.995
epsilon_min        = 0.01
batch_size         = 64
target_update_freq = 10    # update target network every 10 episodes
episodes           = 500

# --- Helper: store experience ---
def store(state, action, reward, next_state, done):
    replay_buffer.append((state, action, reward, next_state, done))

# --- Helper: train on random batch ---
def train():
    if len(replay_buffer) < batch_size:
        return   # wait until buffer has enough experiences

    batch = random.sample(replay_buffer, batch_size)
    states, actions, rewards, next_states, dones = zip(*batch)

    states      = torch.tensor(np.array(states),      dtype=torch.float32)
    actions     = torch.tensor(actions,                dtype=torch.long)
    rewards     = torch.tensor(rewards,                dtype=torch.float32)
    next_states = torch.tensor(np.array(next_states), dtype=torch.float32)
    dones       = torch.tensor(dones,                  dtype=torch.float32)

    # Current Q values
    pred_q = main_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    # Target Q values using frozen target network
    with torch.no_grad():
        target_q = rewards + gamma * target_net(next_states).max(1)[0] * (1 - dones)

    loss = loss_fn(pred_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# --- Training ---
rewards_history = []

for ep in range(episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        # Epsilon-greedy
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_t = torch.tensor(state, dtype=torch.float32)
                action  = main_net(state_t).argmax().item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        store(state, action, reward, next_state, done)
        train()

        state        = next_state
        total_reward += reward

    # Decay epsilon
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    # Update target network
    if ep % target_update_freq == 0:
        target_net.load_state_dict(main_net.state_dict())

    rewards_history.append(total_reward)
    avg_reward = np.mean(rewards_history[-50:])

    print(f"Episode {ep:4d}  |  Reward: {total_reward:6.1f}  |  Avg(50): {avg_reward:6.1f}  |  Epsilon: {epsilon:.3f}")

    if avg_reward >= 200:
        print(f"\nSolved at episode {ep}!")
        break

env.close()

# --- Run trained agent visually ---
print("\n--- Running trained agent ---")
env2 = gym.make('CartPole-v1', render_mode='human')

for ep in range(5):
    state, _ = env2.reset()
    done = False
    total_reward = 0
    while not done:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32)
            action  = main_net(state_t).argmax().item()
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
        total_reward += reward
    print(f"Episode {ep+1}  |  Reward: {total_reward}")

env2.close()