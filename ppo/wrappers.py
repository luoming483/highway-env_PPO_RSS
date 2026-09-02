"""Training-only Gymnasium wrappers for PPO lane-change exploration."""

import gymnasium as gym
import numpy as np

from config import (
    BLOCKED_GAP_THRESHOLD,
    BLOCKED_PENALTY,
    BLOCKED_SPEED_RATIO,
    LC_ATTEMPT_BONUS,
)
from scene_utils import check_ego_blocked


class ForceExploreWrapper(gym.Wrapper):
    """Occasionally force a lane-change action while ego is blocked."""

    def __init__(
        self,
        env,
        explore_prob=0.50,
        explore_actions=(0, 2),
        decay_steps=100_000,
        gap_threshold=BLOCKED_GAP_THRESHOLD,
        speed_ratio=BLOCKED_SPEED_RATIO,
    ):
        super().__init__(env)
        self._explore_prob = explore_prob
        self._explore_actions = explore_actions
        self._decay_steps = decay_steps
        self._gap_threshold = gap_threshold
        self._speed_ratio = speed_ratio
        self._step_count = 0

    def _check_blocked(self):
        blocked, _, _ = check_ego_blocked(
            self, self._gap_threshold, self._speed_ratio
        )
        return blocked

    def step(self, action):
        self._step_count += 1
        current_prob = self._explore_prob * max(
            0.0, 1.0 - self._step_count / self._decay_steps
        )

        original_action = action
        if int(action) not in self._explore_actions and np.random.random() < current_prob:
            if self._check_blocked():
                action = int(np.random.choice(self._explore_actions))

        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {} if info is None else info
        if int(original_action) != int(action):
            info["force_explored"] = True
            info["force_original_action"] = int(original_action)
        return obs, reward, terminated, truncated, info


class BlockedPenaltyWrapper(gym.Wrapper):
    """Shape reward for lane-change attempts behind a slower front vehicle."""

    def __init__(
        self,
        env,
        penalty=BLOCKED_PENALTY,
        gap_threshold=BLOCKED_GAP_THRESHOLD,
        speed_ratio=BLOCKED_SPEED_RATIO,
        lc_attempt_bonus=LC_ATTEMPT_BONUS,
    ):
        super().__init__(env)
        self._penalty = penalty
        self._gap_threshold = gap_threshold
        self._speed_ratio = speed_ratio
        self._lc_bonus = lc_attempt_bonus

    def _check_blocked(self):
        blocked, _, _ = check_ego_blocked(
            self, self._gap_threshold, self._speed_ratio
        )
        return blocked

    def step(self, action):
        is_blocked = self._check_blocked()
        bonus = 0.0

        if is_blocked:
            bonus += self._penalty
            if int(action) in (0, 2):
                bonus += self._lc_bonus

        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {} if info is None else info
        if bonus != 0.0:
            reward = float(reward) + bonus
            info["blocked"] = is_blocked
            info["blocked_bonus"] = bonus

        return obs, reward, terminated, truncated, info
