# RL Projects

Reinforcement-learning implementations written from scratch in PyTorch — from tabular
methods up to a full PPO agent solving a custom robot-navigation environment. No
`stable-baselines3` or RL frameworks; every algorithm is implemented from the paper /
first principles.

## Flagship — PPO for differential-drive navigation

**[`rl-nav-ppo/`](rl-nav-ppo/)** — a from-scratch **Proximal Policy Optimization** agent
(clipped surrogate objective + GAE-λ) trained on a **custom differential-drive robot
navigation environment** with LiDAR-style range sensing. Unicycle kinematics, analytic
ray casting against obstacles, shaped navigation reward, continuous 2-D control.

- Reaches **~96 % goal-reaching success** on random 3-obstacle layouts.
- Includes `watch.py` for **real-time visualization** of the trained policy navigating.
- See [`rl-nav-ppo/README.md`](rl-nav-ppo/README.md) for details and results.

![rollouts](rl-nav-ppo/assets/rollouts.png)

## Deep RL algorithm implementations (from scratch)

CartPole and classic control, each a self-contained script:

| File | Method |
|---|---|
| `dqn_cartpole.py`, `DDQN_cartpole.py` | Deep Q-Network + Double DQN (replay buffer, target net) |
| `ppo_cartpole.py` | PPO (clipped objective, GAE) |
| `a2c_cartpole.py`, `a2c_devam.py` | Advantage Actor-Critic |
| `reinforce_cartpole.py` | REINFORCE (Monte-Carlo policy gradient) |
| `dqn_cartpole_minimal.py`, `DQN.py` | minimal DQN references |

Tabular / foundational RL:

| File | Method |
|---|---|
| `frozenlake_qtable.py` | tabular Q-learning (FrozenLake) |
| `frozen_lake_DRL.py` | deep RL on FrozenLake |
| `blackjack_mc_prediction.py` | Monte-Carlo value prediction (Blackjack) |
| `grid_world.py` | a custom `gymnasium` GridWorld environment |

## Foundations

`xor_pt.py`, `xor_wpt.py` (XOR MLP) and `sine_regression.py` — small PyTorch warm-ups
for autograd, training loops, and function approximation.

## Running

```bash
pip install torch gymnasium numpy matplotlib

# flagship: watch the trained navigation policy in real time
cd rl-nav-ppo
python watch.py --policy runs/example_3obstacles/policy.pt --episodes 5

# or any standalone script
python ../ppo_cartpole.py
```
