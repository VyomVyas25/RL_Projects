import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

env    = gym.make('CartPole-v1')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

plt.ion()

# --- Policy Network ---
# outputs probability distribution over actions
class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)     # 2 actions
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)   # probabilities sum to 1

policy    = PolicyNetwork().to(device)
optimizer = optim.Adam(policy.parameters(), lr=1e-3)

# --- Hyperparameters ---
GAMMA    = 0.991
episodes = 2000

# --- Plotting ---
rewards_history = []
avg100_history  = []
solved_episode  = None

def plot_results(show_result=False):
    plt.figure(1)
    plt.clf()

    rewards_t = torch.tensor(rewards_history, dtype=torch.float)
    avg100_t  = torch.tensor(avg100_history,  dtype=torch.float)

    title = 'Final Result — REINFORCE' if show_result else \
            f'REINFORCE Training... Episode {len(rewards_history)}'
    plt.suptitle(title, fontsize=12)

    ax1 = plt.subplot(1, 2, 1)
    ax1.set_title('Episode Reward')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.plot(rewards_t.numpy(), color='steelblue', alpha=0.3, linewidth=0.8)
    ax1.plot(avg100_t.numpy(), color='lime', linewidth=2, label='Avg100')
    ax1.axhline(y=475, color='red', linestyle='--', linewidth=1.5,
                alpha=0.8, label='Solved (475)')
    ax1.axhline(y=500, color='yellow', linestyle=':', linewidth=1,
                alpha=0.6, label='Max (500)')
    if solved_episode:
        ax1.axvline(x=solved_episode, color='white', linestyle='--',
                    linewidth=1, alpha=0.5, label=f'First solved: {solved_episode}')
    ax1.set_ylim([0, 520])
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.2)

    ax2 = plt.subplot(1, 2, 2)
    ax2.set_title('Avg100 Reward Over Time')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Avg100')
    ax2.plot(avg100_t.numpy(), color='orange', linewidth=1.5)
    ax2.axhline(y=475, color='red', linestyle='--', linewidth=1.5,
                alpha=0.8, label='Solved (475)')
    ax2.axhline(y=500, color='yellow', linestyle=':', linewidth=1,
                alpha=0.6, label='Max (500)')
    if solved_episode:
        ax2.axvline(x=solved_episode, color='white', linestyle='--',
                    linewidth=1, alpha=0.5, label=f'First solved: {solved_episode}')
    ax2.set_ylim([0, 520])
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.pause(0.001)

# --- Training ---
print("Training REINFORCE — press Ctrl+C to stop\n")
print(f"{'Episode':>8}  {'Reward':>8}  {'Avg100':>8}  {'Loss':>10}")
print("-" * 45)

try:
    for ep in range(episodes):
        state, _ = env.reset()
        done = False

        log_probs = []   # log π(aₜ|sₜ) for each step
        rewards   = []   # rₜ for each step

        # --- Generate full episode ---
        while not done:
            state_t = torch.tensor(state, dtype=torch.float32).to(device)

            # get action probabilities from policy network
            probs  = policy(state_t)

            # sample action from distribution
            dist   = torch.distributions.Categorical(probs)
            action = dist.sample()

            # store log probability of chosen action
            log_probs.append(dist.log_prob(action))

            # take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            rewards.append(reward)
            state = next_state

        total_reward = sum(rewards)

        # --- Calculate discounted returns Gₜ ---
        G  = 0
        returns = []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32).to(device)

        # --- Normalize returns (reduces variance) ---
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # --- Calculate REINFORCE loss ---
        # loss = -Σ log π(aₜ|sₜ) * Gₜ
        # negative because we want to maximize return but optimizer minimizes
        log_probs = torch.stack(log_probs)
        loss      = -(log_probs * returns).mean()

        # --- Backprop ---
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- Logging ---
        rewards_history.append(total_reward)
        avg_reward = np.mean(rewards_history[-100:])
        avg100_history.append(avg_reward)

        if solved_episode is None and avg_reward >= 475 and len(rewards_history) >= 100:
            solved_episode = ep
            print(f"\n*** SOLVED at episode {ep}! Avg100: {avg_reward:.1f} ***\n")

        if (ep + 1) % 10 == 0:
            print(f"{ep+1:>8}  {total_reward:>8.1f}  "
                  f"{avg_reward:>8.1f}  {loss.item():>10.4f}")

        plot_results()

except KeyboardInterrupt:
    print(f"\nStopped at episode {ep}")
    if solved_episode:
        print(f"First solved at: episode {solved_episode}")
    print(f"Final avg100: {avg100_history[-1]:.1f}")
    print(f"Max avg100:   {max(avg100_history):.1f}")

env.close()

print('\nDone!')
plot_results(show_result=True)
plt.ioff()
plt.savefig('reinforce_training.png', dpi=130, bbox_inches='tight')
plt.show()

# --- Run trained agent ---
print("\n--- Running trained agent ---")
env2 = gym.make('CartPole-v1', render_mode='human')

for ep in range(5):
    state, _ = env2.reset()
    done = False
    total_reward = 0
    while not done:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).to(device)
            probs   = policy(state_t)
            action  = probs.argmax().item()   # greedy at test time
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
        total_reward += reward
    print(f"Episode {ep+1}  |  Reward: {total_reward}")

env2.close()