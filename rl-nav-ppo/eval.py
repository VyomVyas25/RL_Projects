"""
Evaluate a trained PPO policy and render trajectories.

Usage:
    python eval.py --policy runs/ppo_nav/policy.pt --episodes 6 --gif
Outputs:
    a grid PNG of trajectories and (optionally) trajectory.gif
"""
from __future__ import annotations
import argparse
import numpy as np
import torch

from envs.diffdrive_nav import DiffDriveNavEnv
from ppo.ppo import PPO


def rollout(agent, env, deterministic=True, max_steps=200):
    obs, _ = env.reset()
    frames = []
    done = False
    steps = 0
    event = "timeout"
    while not done and steps < max_steps:
        obs_t = torch.as_tensor(obs, device=agent.device)
        with torch.no_grad():
            if deterministic:
                action = agent.ac.actor(obs_t).cpu().numpy()
            else:
                action, _, _ = agent.ac.act(obs_t)
                action = action.cpu().numpy()
        obs, r, term, trunc, info = env.step(action)
        frames.append(env.render())
        done = term or trunc
        event = info.get("event", event)
        steps += 1
    return frames, event


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--n-obstacles", type=int, default=3)
    ap.add_argument("--n-rays", type=int, default=9)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = DiffDriveNavEnv(n_obstacles=args.n_obstacles, n_rays=args.n_rays, seed=args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = PPO(obs_dim, act_dim, device=args.device)
    agent.load(args.policy, map_location=args.device)

    cols = min(args.episodes, 3)
    rows = int(np.ceil(args.episodes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)
    successes = 0
    all_last_frames = []
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        frames, event = rollout(agent, env)
        successes += int(event == "goal")
        all_last_frames.append(frames[-1] if frames else env.render())
        axes[ep].imshow(frames[-1] if frames else env.render())
        axes[ep].set_title(f"ep {ep}: {event}", fontsize=10)
        axes[ep].axis("off")
    for ax in axes[args.episodes:]:
        ax.axis("off")
    fig.suptitle(f"PPO navigation rollouts — success {successes}/{args.episodes}")
    fig.tight_layout()
    fig.savefig("assets/rollouts.png", dpi=110)
    plt.close(fig)
    print(f"success {successes}/{args.episodes} -> assets/rollouts.png")

    if args.gif:
        try:
            import imageio
            env.reset(seed=args.seed)
            frames, _ = rollout(agent, env)
            imageio.mimsave("assets/trajectory.gif", frames, fps=15)
            print("saved assets/trajectory.gif")
        except ImportError:
            print("install imageio for gif: pip install imageio")


if __name__ == "__main__":
    main()
