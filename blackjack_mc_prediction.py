import gymnasium as gym
import numpy as np
from collections import defaultdict

env = gym.make('Blackjack-v1')

# Q-values and returns storage
Q = defaultdict(lambda: np.zeros(env.action_space.n))
returns = defaultdict(list)

# Hyperparameters
epsilon = 1.0
epsilon_decay = 0.00005
episodes = 200000

def epsilon_greedy(state, epsilon):
    if np.random.uniform(0, 1) < epsilon:
        return env.action_space.sample()  # explore
    return int(np.argmax(Q[state]))       # exploit

# Training - Monte Carlo Control
for ep in range(episodes):
    episode = []
    state, _ = env.reset()
    done = False

    # Generate full episode
    while not done:
        action = epsilon_greedy(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        episode.append((state, action, reward))
        done = terminated or truncated
        state = next_state

    epsilon = max(0.01, epsilon - epsilon_decay)

    # First-visit MC update
    G = 0
    visited = []
    for state, action, reward in reversed(episode):
        G = reward + 0.9 * G
        if (state, action) not in visited:
            visited.append((state, action))
            returns[(state, action)].append(G)
            Q[state][action] = np.mean(returns[(state, action)])

env.close()

print("Training done!\n")
print("Learned Policy (what agent does at each state):")
print("-" * 55)
print(f"{'Player':>8} {'Dealer':>8} {'Ace':>6} {'Action':>8}")
print("-" * 55)
for player_sum in range(12, 22):
    for dealer_card in range(1, 11):
        for usable_ace in [False, True]:
            state = (player_sum, dealer_card, usable_ace)
            if state in Q:
                action = int(np.argmax(Q[state]))
                action_str = "STICK" if action == 0 else "HIT"
                print(f"{player_sum:>8} {dealer_card:>8} {str(usable_ace):>6} {action_str:>8}")