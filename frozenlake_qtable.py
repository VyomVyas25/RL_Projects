import gymnasium as gym
import numpy as np

env = gym.make('FrozenLake-v1', is_slippery=True)

# Q-table: 16 states x 4 actions
Q = np.zeros([env.observation_space.n, env.action_space.n])

# Hyperparameters
alpha = 0.8        # learning rate
gamma = 0.95       # discount factor
epsilon = 1.0      # exploration
epsilon_decay = 0.001
episodes = 10000

# Training
for ep in range(episodes):
    state, _ = env.reset()
    done = False

    while not done:
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(Q[state, :])

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        Q[state, action] = Q[state, action] + alpha * (
            reward + gamma * np.max(Q[next_state, :]) - Q[state, action]
        )
        state = next_state

    epsilon = max(0.01, epsilon - epsilon_decay)

env.close()

print("Training done!\n")
print("Q-table (16 states x 4 actions):")
print(np.round(Q, 3))
print("\nAction legend: 0=Left  1=Down  2=Right  3=Up")

# Run trained agent
print("\n--- Running trained agent ---")
env2 = gym.make('FrozenLake-v1', is_slippery=True, render_mode='human')
wins = 0

for ep in range(10):
    state, _ = env2.reset()
    done = False
    print(f"\nEpisode {ep+1}")
    while not done:
        action = np.argmax(Q[state, :])
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
    if reward == 1:
        wins += 1
        print("WIN!")
    else:
        print("Fell in hole...")

print(f"\nWon {wins}/10 episodes")
env2.close()