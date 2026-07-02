"""
DiffDriveNavEnv
===============
A custom Gymnasium environment: a differential-drive robot must reach a goal in a
bounded 2D arena while avoiding circular obstacles, using only LiDAR-style range
readings plus a relative-goal observation.

Why this env exists
-------------------
Most RL demos use stock environments (CartPole, LunarLander). This one is written
from scratch to mirror a real mobile-robotics problem: differential-drive
kinematics, ray-cast range sensing, and a shaped navigation reward. It is the
"robotics" half of the project; PPO (implemented from scratch in ../ppo) is the
"ML" half.

Kinematics (unicycle / diff-drive):
    x_{t+1}     = x_t + v * cos(theta_t) * dt
    y_{t+1}     = y_t + v * sin(theta_t) * dt
    theta_{t+1} = theta_t + omega * dt

Observation (dim = 3 + n_rays):
    [ cos(heading_error), sin(heading_error), dist_to_goal_norm,
      r_1, r_2, ..., r_{n_rays} ]   # normalized LiDAR ranges in [0, 1]

Action (continuous, 2-D, each in [-1, 1]):
    a[0] -> forward speed  v     in [0, v_max]      (forward-only)
    a[1] -> turn rate      omega in [-w_max, w_max]

Reward (dense, shaped):
    + progress     k_prog * (prev_dist - dist)
    - step cost    step_penalty
    + goal bonus   goal_reward      (and terminate)
    - collision    collision_penalty (and terminate; walls count as collision)
"""

from __future__ import annotations
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class DiffDriveNavEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        size: float = 10.0,
        n_obstacles: int = 3,
        obstacle_radius: float = 0.8,
        robot_radius: float = 0.25,
        n_rays: int = 9,
        fov_deg: float = 180.0,
        max_range: float = 5.0,
        v_max: float = 1.0,
        w_max: float = math.pi / 2,
        dt: float = 0.2,
        goal_thresh: float = 0.5,
        max_steps: int = 200,
        k_prog: float = 1.0,
        step_penalty: float = 0.01,
        goal_reward: float = 12.0,
        collision_penalty: float = 12.0,
        seed: int | None = None,
    ):
        super().__init__()
        self.size = size
        self.n_obstacles = n_obstacles
        self.obstacle_radius = obstacle_radius
        self.robot_radius = robot_radius
        self.n_rays = n_rays
        self.fov = math.radians(fov_deg)
        self.max_range = max_range
        self.v_max = v_max
        self.w_max = w_max
        self.dt = dt
        self.goal_thresh = goal_thresh
        self.max_steps = max_steps
        self.k_prog = k_prog
        self.step_penalty = step_penalty
        self.goal_reward = goal_reward
        self.collision_penalty = collision_penalty

        self._rng = np.random.default_rng(seed)

        obs_dim = 3 + n_rays
        high = np.ones(obs_dim, dtype=np.float32)
        # heading error cos/sin in [-1,1], dist & ranges in [0,1]
        low = np.array([-1.0, -1.0, 0.0] + [0.0] * n_rays, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # ray angles relative to robot heading
        if n_rays == 1:
            self._ray_angles = np.array([0.0])
        else:
            self._ray_angles = np.linspace(-self.fov / 2, self.fov / 2, n_rays)

        self.robot = None
        self.goal = None
        self.obstacles = None
        self._steps = 0
        self._prev_dist = None
        self._traj = []

    # ------------------------------------------------------------------ utils
    def _sample_free_point(self, margin: float):
        for _ in range(200):
            p = self._rng.uniform(margin, self.size - margin, size=2)
            if self.obstacles is None or len(self.obstacles) == 0:
                return p
            d = np.linalg.norm(self.obstacles - p, axis=1)
            if np.all(d > self.obstacle_radius + self.robot_radius + 0.3):
                return p
        return p  # fallback

    def _dist_to_goal(self):
        return float(np.linalg.norm(self.robot[:2] - self.goal))

    def _in_collision(self, pos):
        # walls
        if (pos[0] < self.robot_radius or pos[0] > self.size - self.robot_radius or
                pos[1] < self.robot_radius or pos[1] > self.size - self.robot_radius):
            return True
        if self.obstacles is not None and len(self.obstacles) > 0:
            d = np.linalg.norm(self.obstacles - pos, axis=1)
            if np.any(d < self.obstacle_radius + self.robot_radius):
                return True
        return False

    def _raycast(self):
        """Analytic ray casting against circles + the 4 boundary walls."""
        px, py, th = self.robot
        ranges = np.full(self.n_rays, self.max_range, dtype=np.float32)
        for i, ra in enumerate(self._ray_angles):
            ang = th + ra
            dx, dy = math.cos(ang), math.sin(ang)
            best = self.max_range

            # boundary walls (x=0, x=size, y=0, y=size)
            for (axis_val, comp, d_comp, p_comp) in (
                (0.0, dx, dx, px), (self.size, dx, dx, px),
            ):
                pass  # handled below explicitly for clarity

            # x-walls
            for wall_x in (0.0, self.size):
                if abs(dx) > 1e-9:
                    t = (wall_x - px) / dx
                    if 0 < t < best:
                        yhit = py + t * dy
                        if -1e-6 <= yhit <= self.size + 1e-6:
                            best = t
            # y-walls
            for wall_y in (0.0, self.size):
                if abs(dy) > 1e-9:
                    t = (wall_y - py) / dy
                    if 0 < t < best:
                        xhit = px + t * dx
                        if -1e-6 <= xhit <= self.size + 1e-6:
                            best = t

            # circles: |p + t d - c|^2 = R^2 ; d is unit -> t^2 + 2 b t + c0 = 0
            if self.obstacles is not None:
                for c in self.obstacles:
                    ox, oy = px - c[0], py - c[1]
                    b = dx * ox + dy * oy
                    c0 = ox * ox + oy * oy - self.obstacle_radius ** 2
                    disc = b * b - c0
                    if disc >= 0:
                        sq = math.sqrt(disc)
                        t1 = -b - sq
                        if 0 < t1 < best:
                            best = t1
            ranges[i] = best
        return ranges

    def _get_obs(self):
        px, py, th = self.robot
        gx, gy = self.goal
        ang_to_goal = math.atan2(gy - py, gx - px)
        herr = ang_to_goal - th
        # wrap to [-pi, pi]
        herr = (herr + math.pi) % (2 * math.pi) - math.pi
        dist = self._dist_to_goal()
        dist_norm = min(dist / (self.size * math.sqrt(2)), 1.0)
        ranges = self._raycast() / self.max_range
        obs = np.concatenate(
            [[math.cos(herr), math.sin(herr), dist_norm], ranges]
        ).astype(np.float32)
        return obs

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # place obstacles
        if self.n_obstacles > 0:
            obs_pts = []
            for _ in range(self.n_obstacles):
                obs_pts.append(self._rng.uniform(1.5, self.size - 1.5, size=2))
            self.obstacles = np.array(obs_pts)
        else:
            self.obstacles = np.zeros((0, 2))

        start = self._sample_free_point(margin=self.robot_radius + 0.4)
        theta = self._rng.uniform(-math.pi, math.pi)
        self.robot = np.array([start[0], start[1], theta], dtype=np.float64)

        # goal far enough from start
        for _ in range(200):
            g = self._sample_free_point(margin=self.goal_thresh + 0.3)
            if np.linalg.norm(g - start) > 0.4 * self.size:
                break
        self.goal = np.array(g, dtype=np.float64)

        self._steps = 0
        self._prev_dist = self._dist_to_goal()
        self._traj = [self.robot.copy()]
        return self._get_obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).flatten()
        a0 = float(np.clip(action[0], -1.0, 1.0))
        a1 = float(np.clip(action[1], -1.0, 1.0))
        v = self.v_max * (0.5 * a0 + 0.5)      # forward-only in [0, v_max]
        omega = self.w_max * a1

        px, py, th = self.robot
        nx = px + v * math.cos(th) * self.dt
        ny = py + v * math.sin(th) * self.dt
        nth = th + omega * self.dt
        nth = (nth + math.pi) % (2 * math.pi) - math.pi
        new_pos = np.array([nx, ny])

        self._steps += 1
        terminated = False
        truncated = False

        if self._in_collision(new_pos):
            # stay at boundary-ish, end episode
            self.robot = np.array([
                np.clip(nx, self.robot_radius, self.size - self.robot_radius),
                np.clip(ny, self.robot_radius, self.size - self.robot_radius),
                nth,
            ])
            self._traj.append(self.robot.copy())
            reward = -self.collision_penalty
            terminated = True
            return self._get_obs(), reward, terminated, truncated, {"event": "collision"}

        self.robot = np.array([nx, ny, nth])
        self._traj.append(self.robot.copy())

        dist = self._dist_to_goal()
        reward = self.k_prog * (self._prev_dist - dist) - self.step_penalty
        self._prev_dist = dist

        info = {}
        if dist < self.goal_thresh:
            reward += self.goal_reward
            terminated = True
            info["event"] = "goal"
        elif self._steps >= self.max_steps:
            truncated = True
            info["event"] = "timeout"

        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ render
    def render(self):
        """Return an rgb_array of the current scene (used by eval.py)."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.set_xlim(0, self.size); ax.set_ylim(0, self.size)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for c in self.obstacles:
            ax.add_patch(plt.Circle(c, self.obstacle_radius, color="#555"))
        ax.add_patch(plt.Circle(self.goal, self.goal_thresh, color="#2e8b57", alpha=0.5))
        if len(self._traj) > 1:
            tr = np.array(self._traj)
            ax.plot(tr[:, 0], tr[:, 1], color="#1f77b4", lw=2)
        px, py, th = self.robot
        ax.add_patch(plt.Circle((px, py), self.robot_radius, color="#d62728"))
        ax.plot([px, px + 0.6 * math.cos(th)], [py, py + 0.6 * math.sin(th)], color="k", lw=1.5)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        return buf


if __name__ == "__main__":
    # quick sanity check: random policy
    env = DiffDriveNavEnv(seed=0)
    obs, _ = env.reset(seed=0)
    print("obs dim:", obs.shape, "action dim:", env.action_space.shape)
    total = 0.0
    for _ in range(50):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            print("episode end:", info, "return", round(total, 2))
            break
    print("ok")
