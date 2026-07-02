"""
Train PPO on DiffDriveNavEnv.

Usage:
    python train.py                       # sensible defaults, auto GPU
    python train.py --total-steps 1500000 --device cuda
    python train.py --n-obstacles 0       # easier curriculum stage

Outputs:
    runs/<name>/policy.pt        trained weights
    runs/<name>/curve.png        learning curve (return + success rate)
    runs/<name>/log.csv          per-update metrics
"""
from __future__ import annotations
import os
import csv
import time
import argparse
import numpy as np
import torch

from envs.diffdrive_nav import DiffDriveNavEnv
from ppo.ppo import PPO, RolloutBuffer


def pick_device(arg):
    if arg != "auto":
        return arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_env(args, seed):
    return DiffDriveNavEnv(
        n_obstacles=args.n_obstacles,
        n_rays=args.n_rays,
        max_steps=args.max_steps,
        seed=seed,
    )


def train(args):
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = make_env(args, args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    agent = PPO(
        obs_dim, act_dim, device=device,
        lr=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps, epochs=args.epochs,
        minibatch_size=args.minibatch_size, entropy_coef=args.entropy_coef,
    )
    buf = RolloutBuffer(args.rollout_steps, obs_dim, act_dim, device)

    out_dir = os.path.join("runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.csv")
    log_file = open(log_path, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow(["update", "steps", "ep_return_mean", "success_rate",
                     "policy_loss", "value_loss", "entropy", "approx_kl", "sps"])

    obs, _ = env.reset(seed=args.seed)
    obs_t = torch.as_tensor(obs, device=device)

    ep_return = 0.0
    recent_returns, recent_success = [], []
    hist_steps, hist_return, hist_success = [], [], []

    total_steps = 0
    n_updates = args.total_steps // args.rollout_steps
    start_time = time.time()

    for update in range(1, n_updates + 1):
        buf.reset()
        for _ in range(args.rollout_steps):
            action, logprob, value = agent.ac.act(obs_t)
            a_np = action.cpu().numpy()
            next_obs, reward, term, trunc, info = env.step(a_np)
            done = term or trunc
            buf.add(obs_t, action, logprob, reward, value, done)
            ep_return += reward
            total_steps += 1

            if done:
                recent_returns.append(ep_return)
                recent_success.append(1.0 if info.get("event") == "goal" else 0.0)
                recent_returns = recent_returns[-100:]
                recent_success = recent_success[-100:]
                ep_return = 0.0
                next_obs, _ = env.reset()
            obs_t = torch.as_tensor(next_obs, device=device)

        with torch.no_grad():
            last_value = agent.ac.critic(obs_t).squeeze(-1).item()
        stats = agent.update(buf, last_value)

        ret_mean = float(np.mean(recent_returns)) if recent_returns else float("nan")
        succ = float(np.mean(recent_success)) if recent_success else float("nan")
        sps = int(total_steps / (time.time() - start_time))
        hist_steps.append(total_steps); hist_return.append(ret_mean); hist_success.append(succ)

        logger.writerow([update, total_steps, ret_mean, succ,
                         stats["policy_loss"], stats["value_loss"],
                         stats["entropy"], stats["approx_kl"], sps])
        log_file.flush()

        if update % args.log_every == 0 or update == 1:
            print(f"upd {update:4d} | steps {total_steps:8d} | "
                  f"return {ret_mean:7.2f} | success {succ:5.2f} | "
                  f"kl {stats['approx_kl']:.3f} | {sps} sps")

    agent.save(os.path.join(out_dir, "policy.pt"))
    log_file.close()
    _plot_curve(hist_steps, hist_return, hist_success, os.path.join(out_dir, "curve.png"))
    print(f"\nDone. Saved policy + curve to {out_dir}/")
    return ret_mean, succ


def _plot_curve(steps, returns, success, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(steps, returns, color="#1f77b4", label="mean episode return")
    ax1.set_xlabel("environment steps"); ax1.set_ylabel("return", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(steps, success, color="#2e8b57", alpha=0.7, label="success rate")
    ax2.set_ylabel("success rate", color="#2e8b57"); ax2.set_ylim(-0.02, 1.02)
    ax2.tick_params(axis="y", labelcolor="#2e8b57")
    fig.suptitle("PPO on DiffDriveNavEnv (from scratch)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="ppo_nav")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--rollout-steps", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--minibatch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--n-obstacles", type=int, default=3)
    p.add_argument("--n-rays", type=int, default=9)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--log-every", type=int, default=10)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    train(args)
