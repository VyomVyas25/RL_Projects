"""
Actor-Critic networks for PPO.

Actor: MLP -> mean of a diagonal Gaussian over the 2-D continuous action.
       log_std is a state-independent learnable parameter (standard PPO trick).
Critic: MLP -> scalar state-value V(s).

Nothing here comes from a library's RL module; these are plain torch.nn blocks.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(sizes, activation=nn.Tanh, out_activation=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else out_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(64, 64),
                 log_std_init: float = -0.5):
        super().__init__()
        self.actor = mlp([obs_dim, *hidden, act_dim])
        self.critic = mlp([obs_dim, *hidden, 1])
        # state-independent log standard deviation
        self.log_std = nn.Parameter(torch.ones(act_dim) * log_std_init)
        self._init_weights()

    def _init_weights(self):
        # orthogonal init is standard for PPO stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def _dist(self, obs):
        mean = self.actor(obs)
        std = torch.exp(self.log_std)
        return Normal(mean, std)

    @torch.no_grad()
    def act(self, obs):
        """Sample an action; return action, log_prob, value (all numpy/scalars)."""
        dist = self._dist(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, value

    def evaluate(self, obs, action):
        """Used during the update: log_prob, entropy, value for given (s,a)."""
        dist = self._dist(obs)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(obs).squeeze(-1)
        return log_prob, entropy, value
