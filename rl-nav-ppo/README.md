# PPO from scratch for differential-drive navigation

A **from-scratch implementation of Proximal Policy Optimization (PPO)** in PyTorch,
trained on a **custom differential-drive robot navigation environment** with
LiDAR-style range sensing. No `stable-baselines3`, no RL framework — the algorithm
is written from the paper.

This project sits deliberately at the intersection of **robotics** and **ML**: the
environment models a real mobile-robotics problem (unicycle kinematics, ray-cast
range sensing, shaped navigation reward), and the agent that solves it is a
hand-written deep-RL algorithm.

![trajectories](assets/rollouts.png)

## Result

PPO learns to navigate to a goal while avoiding obstacles, from raw range + relative-goal
observations. On a single CPU core it reaches **~96% success in ~120k environment steps**;
on GPU this is a couple of minutes.

![learning curve](runs/example_3obstacles/curve.png)

*(Curve above: mean episode return and success rate vs. environment steps, 3 obstacles.)*

## What is implemented from scratch

**The RL algorithm** (`ppo/`), written from the paper, not a library:
- Clipped surrogate policy objective — Schulman et al., *PPO Algorithms*, 2017 (arXiv:1707.06347), Eq. 7
- Generalized Advantage Estimation (GAE-λ) — Schulman et al., 2016
- Rollout buffer, value-function loss, entropy bonus, advantage normalization
- Minibatch SGD update loop with gradient clipping and a KL early-stop guard
- Diagonal-Gaussian actor with state-independent `log_std`; orthogonal init

**The environment** (`envs/diffdrive_nav.py`), a custom `gymnasium.Env`:
- Differential-drive (unicycle) kinematics
- Analytic LiDAR ray casting against circular obstacles + boundary walls
- Observation: `[cos(heading_err), sin(heading_err), dist_norm, r_1..r_n]`
- Continuous 2-D action: forward speed + turn rate
- Dense shaped reward: progress − step cost (+ goal bonus / − collision)

The only third-party pieces are `torch` (autograd/optim), `gymnasium` (base class),
`numpy`, and `matplotlib`.

## Layout

```
envs/diffdrive_nav.py   custom diff-drive + LiDAR environment
ppo/networks.py         actor-critic MLP, Gaussian policy
ppo/ppo.py              PPO core: GAE, clipped objective, update loop
train.py                rollout collection + training + learning curve
eval.py                 deterministic rollouts -> trajectory PNG / GIF
runs/                   saved policies, curves, logs
assets/                 rendered rollouts + gif
```

## Run it

```bash
pip install -r requirements.txt

# train (auto-detects GPU)
python train.py --name ppo_nav --total-steps 1000000

# evaluate + render
python eval.py --policy runs/ppo_nav/policy.pt --episodes 6 --gif
```

Useful flags: `--n-obstacles`, `--n-rays`, `--total-steps`, `--device cuda`,
`--entropy-coef`, `--lr`. See `train.py --help`.

### Suggested curriculum
Train obstacle-free first, then increase difficulty — faster and more stable:
```bash
python train.py --name stage0 --n-obstacles 0 --total-steps 200000
python train.py --name stage1 --n-obstacles 3 --total-steps 1000000
python train.py --name stage2 --n-obstacles 5 --total-steps 1500000
```

## GPU note (RTX 50-series / Blackwell)

The RTX 5050 is Blackwell (compute capability sm_120). The default
`pip install torch` may raise *"no kernel image is available for execution on the
device."* Install a CUDA build that supports sm_120:

```bash
# CUDA 12.8 build (supports Blackwell)
pip install torch --index-url https://download.pytorch.org/whl/cu128
# if that errors, use the nightly:
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
```
Verify: `python -c "import torch; print(torch.cuda.get_device_name(0))"`.

## Notes / honest limitations
- Single-environment rollouts (no vectorized envs) — simplest correct version;
  vectorizing would speed up wall-clock training.
- Actions are clipped to bounds; log-probs use the pre-clip Gaussian (a common,
  acceptable simplification for bounded continuous control).
- Reward is shaped via potential-like progress; sparse-reward training is a
  natural extension.
