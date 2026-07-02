import gymnasium as gym
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

env = gym.make("CartPole-v1")

plt.ion()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Replay Memory ---
Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# --- Q-Network ---
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# --- Hyperparameters ---
BATCH_SIZE = 128
GAMMA      = 0.99
EPS_START  = 0.9
EPS_END    = 0.05
EPS_DECAY  = 1000
TAU        = 0.005
LR         = 1e-4

n_actions      = env.action_space.n
state, info    = env.reset()
n_observations = len(state)

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory    = ReplayMemory(10000)

steps_done = 0
solved_episode = None

# --- Epsilon-greedy action selection ---
def select_action(state):
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1, 1)
    else:
        return torch.tensor([[env.action_space.sample()]],
                            device=device, dtype=torch.long)

# --- Live plot ---
episode_durations = []
episode_rewards   = []
avg100_history    = []

def plot_results(show_result=False):
    plt.figure(1)
    plt.clf()

    rewards_t    = torch.tensor(episode_rewards, dtype=torch.float)
    avg100_t     = torch.tensor(avg100_history,  dtype=torch.float)

    if show_result:
        plt.suptitle('Final Result — Training Forever', fontsize=14, fontweight='bold')
    else:
        plt.suptitle(f'Training... Episode {len(episode_rewards)}', fontsize=12)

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
    ax2.set_ylim([0, 520])
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.pause(0.001)

# --- Optimization step ---
def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    batch       = Transition(*zip(*transitions))

    non_final_mask        = torch.tensor(
        tuple(map(lambda s: s is not None, batch.next_state)),
        device=device, dtype=torch.bool)
    non_final_next_states = torch.cat(
        [s for s in batch.next_state if s is not None])

    state_batch  = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    state_action_values = policy_net(state_batch).gather(1, action_batch)

    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = \
            target_net(non_final_next_states).max(1).values

    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values,
                     expected_state_action_values.unsqueeze(1))

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

# --- Training loop — runs forever until Ctrl+C ---
print("Training forever — press Ctrl+C to stop\n")
print(f"{'Episode':>8}  {'Reward':>8}  {'Avg100':>8}  {'Epsilon':>8}")
print("-" * 45)

i_episode = 0
try:
    while True:
        state, info = env.reset()
        state       = torch.tensor(state, dtype=torch.float32,
                                   device=device).unsqueeze(0)
        total_reward = 0

        for t in count():
            action      = select_action(state)
            observation, reward, terminated, truncated, _ = env.step(action.item())
            total_reward += reward
            reward_t    = torch.tensor([reward], device=device)
            done        = terminated or truncated

            next_state = None if terminated else \
                torch.tensor(observation, dtype=torch.float32,
                             device=device).unsqueeze(0)

            memory.push(state, action, next_state, reward_t)
            state = next_state

            optimize_model()

            # Soft update
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = \
                    policy_net_state_dict[key] * TAU + \
                    target_net_state_dict[key] * (1 - TAU)
            target_net.load_state_dict(target_net_state_dict)

            if done:
                episode_durations.append(t + 1)
                episode_rewards.append(total_reward)
                break

        eps    = EPS_END + (EPS_START - EPS_END) * \
            math.exp(-1. * steps_done / EPS_DECAY)
        avg100 = sum(episode_rewards[-100:]) / min(len(episode_rewards), 100)
        avg100_history.append(avg100)

        # Mark first time solved
        if solved_episode is None and avg100 >= 475 and len(episode_rewards) >= 100:
            solved_episode = i_episode + 1
            print(f"\n*** SOLVED at episode {solved_episode}! "
                  f"Avg100: {avg100:.1f} — continuing forever ***\n")

        if (i_episode + 1) % 10 == 0:
            print(f"{i_episode+1:>8}  {total_reward:>8.0f}  "
                  f"{avg100:>8.1f}  {eps:>8.4f}")

        plot_results()
        i_episode += 1

except KeyboardInterrupt:
    print(f"\n\nStopped at episode {i_episode}")
    if solved_episode:
        print(f"First solved at episode: {solved_episode}")
    print(f"Final avg100: {avg100_history[-1]:.1f}")
    print(f"Max avg100:   {max(avg100_history):.1f}")

print('\nTraining complete!')
plot_results(show_result=True)
plt.ioff()
plt.savefig('pytorch_dqn_forever.png', dpi=130, bbox_inches='tight')
plt.show()
env.close()