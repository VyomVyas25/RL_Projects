import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

env = gym.make('FrozenLake-v1', is_slippery=True)

# --- Neural Network replacing Q-table ---
class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.net(x)

model     = QNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn   = nn.MSELoss()

# Hyperparameters
gamma         = 0.95
epsilon       = 1.0
epsilon_decay = 0.001
episodes      = 10000

def one_hot(state, n=16):
    v = torch.zeros(n)
    v[state] = 1.0
    return v

# --- Training ---
total_rewards = []

for ep in range(episodes):
    state, _ = env.reset()
    done = False
    ep_reward = 0

    while not done:
        state_t = one_hot(state)

        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = torch.argmax(model(state_t)).item()

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_reward += reward

        next_state_t = one_hot(next_state)
        with torch.no_grad():
            target_q = reward + gamma * torch.max(model(next_state_t)) * (1 - int(done))

        pred_q = model(state_t)[action]

        loss = loss_fn(pred_q, target_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        state = next_state

    epsilon = max(0.01, epsilon - epsilon_decay)
    total_rewards.append(ep_reward)

    if ep % 1000 == 0:
        avg_reward = np.mean(total_rewards[-1000:])
        print(f"Episode {ep:5d}/10000  |  Epsilon: {epsilon:.3f}  |  Avg Reward: {avg_reward:.3f}")

env.close()
print("\nTraining done!")

# --- Print Q-values for all 16 states ---
print("\nLearned Q-values (state → [Left, Down, Right, Up]):")
print("-" * 55)
for state in range(16):
    with torch.no_grad():
        q_vals = model(one_hot(state)).numpy()
    best_action = np.argmax(q_vals)
    actions = ['Left', 'Down', 'Right', 'Up']
    print(f"State {state:2d}: {np.round(q_vals, 3)}  →  Best: {actions[best_action]}")

# --- Run trained agent ---
print("\n--- Running trained agent ---")
env2 = gym.make('FrozenLake-v1', is_slippery=True, render_mode='human')
wins = 0

for ep in range(10):
    state, _ = env2.reset()
    done = False
    ep_reward = 0
    print(f"\nEpisode {ep+1}")
    while not done:
        with torch.no_grad():
            q_vals = model(one_hot(state))
            action = torch.argmax(q_vals).item()
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
        ep_reward += reward
    if reward == 1:
        wins += 1
        print(f"WIN!  |  Reward: {ep_reward}")
    else:
        print(f"Fell in hole...  |  Reward: {ep_reward}")

print(f"\nFinal Score: {wins}/10 wins")
env2.close()