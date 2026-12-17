"""SB3 PPO with the change-of-variables log density for bounded log weights."""
import numpy as np
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


def learning_rate(progress_remaining):
    return 3e-4*(.1 + .9*progress_remaining)


class SquashedPolicy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        self.action_dist = SquashedDiagGaussianDistribution(self.action_space.shape[0])
        super()._build(lr_schedule)


class CrossFitBuffer(RolloutBuffer):
    """Reduce GAE variance without modifying the environment return or critic target.

    Fit the remaining predictable part of each worker's advantage using only
    pre-action observations and advantages from the other three workers.
    """
    def compute_returns_and_advantage(self, last_values, dones):
        super().compute_returns_and_advantage(last_values, dones)
        x = self.observations.astype(np.float64)
        i, j = np.triu_indices(x.shape[-1])
        features = np.concatenate((np.ones_like(x[:, :, :1]), x, x[:, :, i]*x[:, :, j]), axis=2)
        original = self.advantages.copy()
        for held in range(self.n_envs):
            train = np.arange(self.n_envs) != held
            design = features[:, train].reshape(-1, features.shape[-1])
            target = original[:, train].ravel()
            beta = np.linalg.solve(design.T@design + np.eye(design.shape[1]), design.T@target)
            self.advantages[:, held] -= features[:, held]@beta
