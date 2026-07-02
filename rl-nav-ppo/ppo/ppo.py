"""
Proximal Policy Optimization (PPO) -- implemented from scratch.

Reference: Schulman et al., "Proximal Policy Optimization Algorithms", 2017
           (arXiv:1707.06347). Clipped surrogate objective, Eq. (7).
Advantage estimation: Schulman et al., "High-Dimensional Continuous Control
           Using Generalized Advantage Estimation", 2016 (GAE-lambda).

What is hand-written here (i.e. NOT taken from an RL library):
  * the rollout buffer
  * generalized advantage estimation (compute_gae)
  * the clipped surrogate policy loss
  * the value-function loss + entropy bonus
  * the minibatch SGD update loop

Only torch autograd/optim primitives are used.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from .networks import ActorCritic


class RolloutBuffer:
    def __init__(self, size, obs_dim, act_dim, device):
        self.obs = torch.zeros((size, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((size, act_dim), dtype=torch.float32, device=device)
        self.logprobs = torch.zeros(size, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(size, dtype=torch.float32, device=device)
        self.values = torch.zeros(size, dtype=torch.float32, device=device)
        self.dones = torch.zeros(size, dtype=torch.float32, device=device)
        self.size = size
        self.ptr = 0
        self.device = device

    def add(self, obs, action, logprob, reward, value, done):
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.logprobs[i] = logprob
        self.rewards[i] = reward
        self.values[i] = value
        self.dones[i] = float(done)
        self.ptr += 1

    def reset(self):
        self.ptr = 0


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """Generalized Advantage Estimation. Returns (advantages, returns)."""
    T = len(rewards)
    adv = torch.zeros(T, device=rewards.device)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


class PPO:
    def __init__(
        self,
        obs_dim,
        act_dim,
        device="cpu",
        hidden=(64, 64),
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        epochs=10,
        minibatch_size=64,
        value_coef=0.5,
        entropy_coef=0.0,
        max_grad_norm=0.5,
        target_kl=0.03,
    ):
        self.device = torch.device(device)
        self.ac = ActorCritic(obs_dim, act_dim, hidden=hidden).to(self.device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.obs_dim = obs_dim
        self.act_dim = act_dim

    def update(self, buf: RolloutBuffer, last_value: float):
        adv, returns = compute_gae(
            buf.rewards, buf.values, buf.dones,
            torch.as_tensor(last_value, device=self.device),
            self.gamma, self.gae_lambda,
        )
        # normalize advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = buf.obs
        actions = buf.actions
        old_logprobs = buf.logprobs
        N = buf.size
        idx = np.arange(N)

        last_kl = 0.0
        pol_loss_acc = val_loss_acc = ent_acc = 0.0
        n_batches = 0
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, N, self.minibatch_size):
                mb = idx[start:start + self.minibatch_size]
                mb_obs = obs[mb]
                mb_act = actions[mb]
                mb_oldlp = old_logprobs[mb]
                mb_adv = adv[mb]
                mb_ret = returns[mb]

                new_lp, entropy, value = self.ac.evaluate(mb_obs, mb_act)
                ratio = torch.exp(new_lp - mb_oldlp)

                # clipped surrogate objective (PPO, Eq. 7)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = ((value - mb_ret) ** 2).mean()
                entropy_bonus = entropy.mean()

                loss = (policy_loss
                        + self.value_coef * value_loss
                        - self.entropy_coef * entropy_bonus)

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    approx_kl = (mb_oldlp - new_lp).mean().item()
                last_kl = approx_kl
                pol_loss_acc += policy_loss.item()
                val_loss_acc += value_loss.item()
                ent_acc += entropy_bonus.item()
                n_batches += 1

            # early stop if policy moved too far (KL guard)
            if self.target_kl is not None and last_kl > 1.5 * self.target_kl:
                break

        return {
            "policy_loss": pol_loss_acc / max(n_batches, 1),
            "value_loss": val_loss_acc / max(n_batches, 1),
            "entropy": ent_acc / max(n_batches, 1),
            "approx_kl": last_kl,
        }

    def save(self, path):
        torch.save({"model": self.ac.state_dict(),
                    "obs_dim": self.obs_dim, "act_dim": self.act_dim}, path)

    def load(self, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location or self.device)
        self.ac.load_state_dict(ckpt["model"])
