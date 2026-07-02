"""
Watch a trained PPO policy navigate in REAL TIME (live matplotlib window).

Unlike eval.py (which renders static PNGs headlessly), this opens an interactive
window and animates the robot step-by-step: robot + heading, LiDAR rays, obstacles,
goal, and the path traced so far.

Usage:
    python watch.py --policy runs/example_3obstacles/policy.pt --episodes 5
    python watch.py --policy runs/example_3obstacles/policy.pt --fps 30 --no-rays

Keys: close the window to quit early.
"""
from __future__ import annotations
import argparse
import math
import numpy as np
import torch

from envs.diffdrive_nav import DiffDriveNavEnv
from ppo.ppo import PPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--n-obstacles", type=int, default=3)
    ap.add_argument("--n-rays", type=int, default=9)
    ap.add_argument("--fps", type=float, default=20.0, help="playback speed")
    ap.add_argument("--stochastic", action="store_true",
                    help="sample actions instead of taking the mean")
    ap.add_argument("--no-rays", action="store_true", help="hide LiDAR rays")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    import matplotlib
    # pick an interactive backend so a real window appears
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "GTK3Agg"):
        try:
            matplotlib.use(backend, force=True)
            break
        except Exception:
            continue
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() == "agg":
        raise SystemExit(
            "No interactive matplotlib backend available (only 'Agg').\n"
            "Install one, e.g.:  pip install PyQt5   (or use a machine with a display).\n"
            "For a headless recording instead, use:  python eval.py --gif")

    env = DiffDriveNavEnv(n_obstacles=args.n_obstacles, n_rays=args.n_rays, seed=args.seed)
    agent = PPO(env.observation_space.shape[0], env.action_space.shape[0], device=args.device)
    agent.load(args.policy, map_location=args.device)

    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    pause = 1.0 / max(args.fps, 1e-3)
    n_success = 0

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        ret, event, step = 0.0, "timeout", 0
        while True:
            obs_t = torch.as_tensor(obs, device=agent.device)
            with torch.no_grad():
                if args.stochastic:
                    action, _, _ = agent.ac.act(obs_t)
                    action = action.cpu().numpy()
                else:
                    action = agent.ac.actor(obs_t).cpu().numpy()

            # ---- draw current scene ----
            ax.clear()
            ax.set_xlim(0, env.size); ax.set_ylim(0, env.size)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for c in env.obstacles:
                ax.add_patch(plt.Circle(c, env.obstacle_radius, color="#555"))
            ax.add_patch(plt.Circle(env.goal, env.goal_thresh, color="#2e8b57", alpha=0.5))
            px, py, th = env.robot
            if not args.no_rays:
                ranges = env._raycast()
                for ra, rng in zip(env._ray_angles, ranges):
                    ang = th + ra
                    ax.plot([px, px + rng * math.cos(ang)],
                            [py, py + rng * math.sin(ang)],
                            color="#ffb000", lw=0.8, alpha=0.6, zorder=1)
            if len(env._traj) > 1:
                tr = np.array(env._traj)
                ax.plot(tr[:, 0], tr[:, 1], color="#1f77b4", lw=2, zorder=2)
            ax.add_patch(plt.Circle((px, py), env.robot_radius, color="#d62728", zorder=3))
            ax.plot([px, px + 0.6 * math.cos(th)], [py, py + 0.6 * math.sin(th)],
                    color="k", lw=2, zorder=4)
            ax.set_title(f"episode {ep}  |  step {step}  |  return {ret:+.1f}  "
                         f"|  success {n_success}/{ep}", fontsize=11)
            if not plt.fignum_exists(fig.number):
                return
            plt.pause(pause)

            # ---- advance ----
            obs, r, term, trunc, info = env.step(action)
            ret += r; step += 1
            event = info.get("event", event)
            if term or trunc:
                break
        n_success += int(event == "goal")
        # flash the episode result briefly
        ax.set_title(f"episode {ep}: {event.upper()}  |  return {ret:+.1f}  "
                     f"|  success {n_success}/{ep + 1}",
                     fontsize=12,
                     color="#2e8b57" if event == "goal" else "#d62728")
        plt.pause(0.8)

    print(f"done — success {n_success}/{args.episodes}")
    plt.ioff()
    if plt.fignum_exists(fig.number):
        plt.show()


if __name__ == "__main__":
    main()
