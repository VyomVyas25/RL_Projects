import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt

# --- Environment ---
env = gym.make('CartPole-v1')

plt.ion()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# --- Neural Network ---
class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

# --- Two networks ---
main_net   = QNetwork().to(device)
target_net = QNetwork().to(device)
target_net.load_state_dict(main_net.state_dict())
target_net.eval()

# --- PyTorch tutorial proven values ---
BATCH_SIZE    = 128
GAMMA         = 0.99
EPS_START     = 0.9
EPS_END       = 0.05
EPS_DECAY     = 1000       # step-based decay
TAU           = 0.005      # soft update rate
LR            = 1e-4

optimizer = optim.AdamW(main_net.parameters(), lr=LR, amsgrad=True)
loss_fn   = nn.SmoothL1Loss()   # Huber loss

# --- Replay Buffer ---
replay_buffer = deque(maxlen=10000)

# --- Counters ---
steps_done    = 0
solved_episode = None

# --- Helper: store experience ---
def store(state, action, reward, next_state, done):
    replay_buffer.append((state, action, reward, next_state, done))

# --- Epsilon using step-based exponential decay ---
def get_epsilon():
    import math
    return EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)

# --- Helper: train on random batch ---
def train():
    global steps_done

    if len(replay_buffer) < BATCH_SIZE:
        return None

    batch = random.sample(replay_buffer, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    states      = torch.tensor(np.array(states),      dtype=torch.float32).to(device)
    actions     = torch.tensor(actions,                dtype=torch.long).to(device)
    rewards     = torch.tensor(rewards,                dtype=torch.float32).to(device)
    next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(device)
    dones       = torch.tensor(dones,                  dtype=torch.float32).to(device)

    pred_q = main_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        target_q = rewards + GAMMA * target_net(next_states).max(1)[0] * (1 - dones)

    loss = loss_fn(pred_q, target_q.unsqueeze(1).squeeze(1))
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(main_net.parameters(), 100)
    optimizer.step()

    # --- Soft target update every step ---
    target_net_state = target_net.state_dict()
    main_net_state   = main_net.state_dict()
    for key in main_net_state:
        target_net_state[key] = TAU * main_net_state[key] + \
                                 (1 - TAU) * target_net_state[key]
    target_net.load_state_dict(target_net_state)

    steps_done += 1
    return loss.item()

# --- Live plot ---
rewards_history = []
avg100_history  = []

def plot_results(show_result=False):
    plt.figure(1)
    plt.clf()

    rewards_t = torch.tensor(rewards_history, dtype=torch.float)
    avg100_t  = torch.tensor(avg100_history,  dtype=torch.float)

    if show_result:
        plt.suptitle('Final Result', fontsize=14, fontweight='bold')
    else:
        plt.suptitle(f'Training... Episode {len(rewards_history)}', fontsize=12)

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
print("Training — press Ctrl+C to stop early\n")
print(f"{'Episode':>8}  {'Reward':>8}  {'Avg100':>8}  {'Epsilon':>8}  {'Steps':>8}")
print("-" * 55)

try:
    ep = 0
    while True:
        state, _ = env.reset()
        done         = False
        total_reward = 0

        while not done:
            state_t = torch.tensor(state, dtype=torch.float32).to(device)
            eps     = get_epsilon()

            if random.random() < eps:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = main_net(state_t).argmax().item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            store(state, action, reward, next_state, done)
            train()

            state        = next_state
            total_reward += reward

        rewards_history.append(total_reward)
        avg_reward = np.mean(rewards_history[-100:])
        avg100_history.append(avg_reward)

        if solved_episode is None and avg_reward >= 475 and len(rewards_history) >= 100:
            solved_episode = ep
            print(f"\n*** SOLVED at episode {ep}! Avg100: {avg_reward:.1f} "
                  f"— continuing training ***\n")

        if (ep + 1) % 10 == 0:
            print(f"{ep+1:>8}  {total_reward:>8.1f}  "
                  f"{avg_reward:>8.1f}  {get_epsilon():>8.4f}  {steps_done:>8}")

        plot_results()
        ep += 1

except KeyboardInterrupt:
    print(f"\n\nStopped at episode {ep}")
    if solved_episode:
        print(f"First solved at: episode {solved_episode}")
    print(f"Final avg100:    {avg100_history[-1]:.1f}")
    print(f"Max avg100:      {max(avg100_history):.1f}")
    print(f"Total steps:     {steps_done}")

env.close()

print('\nDone!')
plot_results(show_result=True)
plt.ioff()
plt.savefig('dqn_training.png', dpi=130, bbox_inches='tight')
plt.show()

# --- Run trained agent visually ---
print("\n--- Running trained agent ---")
env2 = gym.make('CartPole-v1', render_mode='human')

for ep in range(5):
    state, _ = env2.reset()
    done         = False
    total_reward = 0
    while not done:
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32).to(device)
            action  = main_net(state_t).argmax().item()
        state, reward, terminated, truncated, _ = env2.step(action)
        done = terminated or truncated
        total_reward += reward
    print(f"Episode {ep+1}  |  Reward: {total_reward}")

env2.close()