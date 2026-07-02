import argparse
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# ── Argument parser ───────────────────────────────────────
parser = argparse.ArgumentParser(description='Actor-Critic — CartPole-v1')
parser.add_argument('--episodes', type=int, default=2000,
                    help='Max training episodes (default: 2000)')
parser.add_argument('--render', action='store_true',
                    help='Render environment during training')
parser.add_argument('--cpu', action='store_true',
                    help='Force CPU even if CUDA is available')
args = parser.parse_args()

# ── Device ────────────────────────────────────────────────
device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
print(f"Device    : {device}")
print(f"Algorithm : Actor-Critic (Monte Carlo)\n")

# ══════════════════════════════════════════════════════════
# COMPONENT 1 — Actor Network (policy)
# ══════════════════════════════════════════════════════════
class Policy_Network(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.layer1  = nn.Linear(state_size, 64)
        self.layer2  = nn.Linear(64, 64)
        self.layer3  = nn.Linear(64, action_size)
        self.relu    = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.softmax(self.layer3(x))

# ══════════════════════════════════════════════════════════
# COMPONENT 2 — Critic Network (value)
# ══════════════════════════════════════════════════════════
# Same architecture as actor but output is a single scalar V(s).
# No softmax — value can be any real number.
class Value_Network(nn.Module):
    def __init__(self, state_size):
        super().__init__()
        self.layer1 = nn.Linear(state_size, 64)
        self.layer2 = nn.Linear(64, 64)
        self.layer4 = nn.Linear(64,16)
        self.layer3 = nn.Linear(16, 1)
        self.relu   = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer4(x))
        return self.layer3(x).squeeze(-1)

# ══════════════════════════════════════════════════════════
# COMPONENT 3 — Actor-Critic Agent
# ══════════════════════════════════════════════════════════
class ACAgent:
    def __init__(self, state_size, action_size, device):
        self.device = device

        self.policy_net = Policy_Network(state_size, action_size).to(device)
        self.value_net  = Value_Network(state_size).to(device)

        # separate optimisers — critic often benefits from a higher lr
        self.actor_optimizer  = optim.Adam(self.policy_net.parameters(), lr=0.0003)
        self.critic_optimizer = optim.Adam(self.value_net.parameters(),  lr=0.0003)

        self.gamma = 0.99

    def select_action(self, state):
        state_tensor = torch.tensor(state, dtype=torch.float32)\
                           .unsqueeze(0).to(self.device)
        probs    = self.policy_net(state_tensor)
        dist     = torch.distributions.Categorical(probs)
        action   = dist.sample()
        log_prob = dist.log_prob(action)
        value    = self.value_net(state_tensor).squeeze()
        return action.item(), log_prob, value

    def update(self, log_probs, values, returns):
        returns_tensor = torch.tensor(returns, dtype=torch.float32).to(self.device)
        log_probs_tensor = torch.stack(log_probs)
        values_tensor    = torch.stack(values)

        # advantage: how much better was this action than the critic expected?
        # detach values so actor gradient does not flow through the critic
        advantages = returns_tensor - values_tensor.detach()

        actor_loss  = (-log_probs_tensor * advantages).sum()
        critic_loss = nn.MSELoss()(values_tensor, returns_tensor)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return (actor_loss + critic_loss).item()

# ══════════════════════════════════════════════════════════
# COMPONENT 4 — Training Loop
# ══════════════════════════════════════════════════════════
def train_ac(episodes=2000, render=False):
    render_mode = "human" if render else None
    env         = gym.make("CartPole-v1", render_mode=render_mode)

    torch.manual_seed(42)
    agent = ACAgent(state_size=4, action_size=2, device=device)

    episode_rewards = []
    episode_losses  = []
    best_reward     = 0

    print(f"Training Actor-Critic for {episodes} episodes on {device}")
    print(f"{'Episode':>8}  {'Reward':>8}  {'Avg100':>8}  {'Loss':>10}")
    print("-" * 45)

    for episode in range(episodes):
        state, info  = env.reset()
        done         = False
        total_reward = 0
        log_probs    = []
        values       = []
        rewards      = []

        while not done:
            action, log_prob, value = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)
            state        = next_state
            total_reward += reward

        # compute Monte Carlo returns backwards
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + agent.gamma * G
            returns.insert(0, G)

        loss = agent.update(log_probs, values, returns)

        episode_rewards.append(total_reward)
        avg_loss = loss if loss is not None else 0.0
        episode_losses.append(avg_loss)

        avg100 = np.mean(episode_rewards[-100:])

        if total_reward > best_reward:
            best_reward = total_reward

        if (episode + 1) % 10 == 0:
            print(f"{episode+1:>8}  {total_reward:>8.0f}  {avg100:>8.1f}  "
                  f"{avg_loss:>10.4f}")

        if avg100 >= 475:
            print(f"\nSolved at episode {episode+1}! "
                  f"Average reward: {avg100:.1f}")
            break

    env.close()
    return episode_rewards, episode_losses, agent

# ══════════════════════════════════════════════════════════
# COMPONENT 5 — Plotting
# ══════════════════════════════════════════════════════════
def plot_training(episode_rewards, episode_losses, algo_label='Actor-Critic'):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.patch.set_facecolor('#1a1a1a')

    for ax in axes:
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#444')

    episodes = range(1, len(episode_rewards) + 1)

    axes[0].plot(episodes, episode_rewards,
                 color='steelblue', alpha=0.4, linewidth=0.8,
                 label='Raw reward')
    window = min(100, len(episode_rewards))
    avg    = np.convolve(episode_rewards,
                         np.ones(window)/window, mode='valid')
    axes[0].plot(range(window, len(episode_rewards)+1), avg,
                 color='lime', linewidth=2, label=f'Avg{window}')
    axes[0].axhline(y=475, color='red', linestyle='--',
                    linewidth=1.5, alpha=0.8, label='Solved (475)')
    axes[0].axhline(y=max(avg), color='yellow', linestyle=':',
                    linewidth=1, alpha=0.6,
                    label=f'Best avg: {max(avg):.0f}')
    axes[0].set_title('Episode Rewards', fontsize=13)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].set_ylim([0, 520])
    axes[0].legend(facecolor='#2a2a2a', labelcolor='white', fontsize=8)
    axes[0].grid(True, alpha=0.2)

    axes[1].plot(episodes, episode_losses,
                 color='#f39c12', linewidth=1, alpha=0.8)
    axes[1].set_title('Training Loss per Episode', fontsize=13)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Actor + Critic Loss')
    axes[1].grid(True, alpha=0.2)

    axes[2].hist(episode_rewards, bins=30,
                 color='steelblue', edgecolor='white', alpha=0.8)
    axes[2].axvline(x=np.mean(episode_rewards), color='lime',
                    linewidth=2,
                    label=f'Mean: {np.mean(episode_rewards):.0f}')
    axes[2].axvline(x=475, color='red', linestyle='--',
                    linewidth=1.5, label='Solved: 475')
    axes[2].set_title('Reward Distribution', fontsize=13)
    axes[2].set_xlabel('Total Reward')
    axes[2].set_ylabel('Count')
    axes[2].legend(facecolor='#2a2a2a', labelcolor='white')
    axes[2].grid(True, alpha=0.2)

    plt.suptitle(
        f'{algo_label} CartPole — Best avg100: {max(avg):.0f}  '
        f'Mean reward: {np.mean(episode_rewards):.0f}',
        fontsize=13, fontweight='bold', color='white'
    )
    plt.tight_layout()
    fname = 'ac_training.png'
    plt.savefig(fname, dpi=130, bbox_inches='tight', facecolor='#1a1a1a')
    plt.show()
    print(f"Saved {fname}")

# ══════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    episode_rewards, episode_losses, trained_agent = train_ac(
        episodes = args.episodes,
        render   = args.render,
    )

    plot_training(episode_rewards, episode_losses, 'Actor-Critic')
