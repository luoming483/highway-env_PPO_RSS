"""Archived Chapter 2 controls. Use core.headway.SHARED for the joint experiment."""
from collections import deque
from dataclasses import dataclass

from core.behavior import Belief, infer


@dataclass(frozen=True)
class Parameters:
    prior: Belief
    sigma: float
    free_speeds: tuple[float, ...] | None = None
    window: int = 10

    def arguments(self):
        """Arguments for archived grid comparisons on already sliced windows."""
        return dict(prior=self.prior, sigma=self.sigma, free_speeds=self.free_speeds)

    def estimate(self, history):
        """Use completed observations from one following window, oldest first."""
        return infer(deque(history, maxlen=self.window), **self.arguments())


# Five seconds, ten half-second observations. Group only after updating the full grid.
# The free speeds are likelihood parameters, not measured speeds or rollout commands.
CALIBRATED = Parameters(
    prior=Belief((.95, .99, 1.01, 1.40, 1.90, 2.10), (.15, .10, .25, .25, .10, .15)),
    sigma=.95,
    free_speeds=(34., 40., 40., 36., 36., 36.),
)

# Sensitivity experiments with externally specified observation conditions only.
# No use of simulated driver labels or the following law to choose a setting.
THREE_SECONDS = Parameters(
    prior=Belief((.95, .99, 1.01, 1.45, 1.85, 2.10), (.10, .15, .25, .25, .10, .15)),
    sigma=CALIBRATED.sigma, free_speeds=CALIBRATED.free_speeds, window=6,
)
NOISE_1 = Parameters(
    prior=Belief((.95, .99, 1.01, 1.50, 1.85, 2.10), CALIBRATED.prior.weights),
    sigma=1.10, free_speeds=CALIBRATED.free_speeds,
)
NOISE_1_5 = Parameters(
    prior=Belief((.95, .98, 1.05, 1.60, 1.70, 2.20), (.10, .10, .25, .20, .20, .15)),
    sigma=1.50, free_speeds=(34., 40., 40., 36., 32., 32.),
)


def estimate(history, *, parameters=CALIBRATED):
    """One vehicle pair sampled every 0.5 s. Shorter histories are provisional."""
    return parameters.estimate(history)
