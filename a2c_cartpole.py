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

# --- A2C Network (shared backbone) ---
class A2CNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # shared layers
        self.shared = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )

        # actor head → probabilities
        self.actor  = nn.Linear(128, 2)

        # critic head → single value V(s)
        self.critic = nn.Linear(128, 1)

    def forward(self, x):
        shared = self.shared(x)
        probs  = torch.softmax(self.actor(shared), dim=-1)   # π(a|s)
        value  = self.critic(shared)                          # V(s)
        return probs, value

model     = A2CNetwork().to(device)
optimizer = optim.Adam(model.parameters(), lr=5e-4)

# --- Hyperparameters ---
GAMMA      = 0.991
C1         = 0.995    # critic loss weight
C2         = 0.005   # entropy bonus weight
episodes   = 6000

# --- Plotting ---
rewards_history = []
avg100_history  = []
solved_episode  = None

def plot_results(show_result=False):
    plt.figure(1)
    plt.clf()

    rewards_t = torch.tensor(rewards_history, dtype=torch.float)
    avg100_t  = torch.tensor(avg100_history,  dtype=torch.float)

    title = 'Final Result — A2C' if show_result else \
            f'A2C Training... Episode {len(rewards_history)}'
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
print("Training A2C — press Ctrl+C to stop\n")
print(f"{'Episode':>8}  {'Reward':>8}  {'Avg100':>8}  "
      f"{'ActorL':>8}  {'CriticL':>8}")
print("-" * 55)

try:
    for ep in range(episodes):
        state, _ = env.reset()
        done = False

        log_probs = []    # log π(aₜ|sₜ)
        values    = []    # V(sₜ)
        rewards   = []    # rₜ
        entropies = []    # entropy at each step

        # --- Generate full episode ---
        while not done:
            state_t = torch.tensor(state, dtype=torch.float32).to(device)

            probs, value = model(state_t)

            # sample action
            dist   = torch.distributions.Categorical(probs)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            values.append(value.squeeze())
            entropies.append(dist.entropy())

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            rewards.append(reward)
            state = next_state

        total_reward = sum(rewards)

        # --- Calculate discounted returns Gₜ ---
        G       = 0
        returns = []
        for r in reversed(rewards):
            G = r + GAMMA * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32).to(device)

        # --- Normalize returns ---
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # --- Stack tensors ---
        log_probs = torch.stack(log_probs)
        values    = torch.stack(values)
        entropies = torch.stack(entropies)

        # --- Advantage ---
        advantages = returns - values.detach()
        # .detach() — don't backprop through critic when computing actor loss

        # --- Losses ---
        actor_loss  = -(log_probs * advantages).mean()
        critic_loss = (returns - values).pow(2).mean()
        entropy     = entropies.mean()

        total_loss  = actor_loss + C1 * critic_loss - C2 * entropy

        # --- Backprop ---
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        # --- Logging ---
        rewards_history.append(total_reward)
        avg_reward = np.mean(rewards_history[-100:])
        avg100_history.append(avg_reward)

        if solved_episode is None and avg_reward >= 475 \
                and len(rewards_history) >= 100:
            solved_episode = ep
            print(f"\n*** SOLVED at episode {ep}! "
                  f"Avg100: {avg_reward:.1f} ***\n")

        if (ep + 1) % 10 == 0:
            print(f"{ep+1:>8}  {total_reward:>8.1f}  {avg_reward:>8.1f}  "
                  f"{actor_loss.item():>8.4f}  {critic_loss.item():>8.4f}")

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
plt.savefig('a2c_training.png', dpi=130, bbox_inches='tight')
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
            state_t      = torch.tensor(state, dtype=torch.float32).to(device)
            probs, value = model(state_t)
            action       = probs.argmax().item()
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
        total_reward += reward
    print(f"Episode {ep+1}  |  Reward: {total_reward}")

env2.close()