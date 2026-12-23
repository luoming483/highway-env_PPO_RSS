"""Extract disjoint, stable US-101 following windows. Positions refer to front bumpers."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.behavior import Following

FT = 0.3048
COLUMNS = ["Vehicle_ID", "Frame_ID", "Global_Time", "Local_Y", "v_Length", "v_Class",
           "Lane_ID", "Preceeding"]  # spelling in the pinned archives


@dataclass(frozen=True)
class Window:
    vehicle: int
    leader: int
    frame: int
    history: tuple[tuple[Following, float], ...]
    current: Following
    target_speed: float


def after_boundary(df, previous_end_ms):
    """Time ranges can overlap despite different nominal recording periods."""
    start = df.groupby("Vehicle_ID").Global_Time.transform("min")
    return df.loc[start > previous_end_ms].copy()


def separate_pairs(df):
    """Require unique, synchronized leader observations and a continuous mainline pair."""
    df = df.sort_values(["Vehicle_ID", "Frame_ID"])
    leaders = df[["Vehicle_ID", "Frame_ID", "Global_Time", "Lane_ID", "Local_Y", "v_Length"]]
    pairs = df.loc[(df.v_Class == 2) & df.Lane_ID.between(1, 5) & (df.Preceeding > 0)].merge(
        leaders.rename(columns={"Vehicle_ID": "Preceeding"}),
        on=["Preceeding", "Frame_ID", "Global_Time", "Lane_ID"], validate="many_to_one",
        suffixes=("", "_lead"))
    pairs["gap"] = (pairs.Local_Y_lead - pairs.v_Length_lead - pairs.Local_Y) * FT
    pairs = pairs.loc[(pairs.gap > 0) & (pairs.v_Length_lead > 0)].copy()
    change = (pairs.Vehicle_ID.diff().ne(0) | pairs.Preceeding.diff().ne(0)
              | pairs.Lane_ID.diff().ne(0) | pairs.Frame_ID.diff().ne(1)
              | pairs.Global_Time.diff().ne(100))
    return pairs, change.cumsum()


def extract(df):
    pairs, group = separate_pairs(df)
    # 82 consecutive frames per sample, no reuse. Trim five frames on each
    # side for upstream centered Savitzky-Golay smoothing (11 samples).
    index = pairs.groupby(group).cumcount()
    starts = np.flatnonzero((index % 82 == 0) & (pairs.groupby(group).cumcount(ascending=False) >= 81))
    rows = starts[:, None] + np.r_[np.arange(5, 61, 5), 71, 76]
    pos = pairs.Local_Y.to_numpy()[rows] * FT
    lead = pairs.Local_Y_lead.to_numpy()[rows] * FT
    v = np.diff(pos, axis=1) / 0.5
    lv = np.diff(lead, axis=1) / 0.5
    gap = pairs.gap.to_numpy()[rows[:, 1:]]
    # Trailing half-second speeds at frames 10..60 (history), 76 (target).
    # At decision frame 65, the last smoothed observation uses raw frames
    # through 65. Target speed uses positions 71 and 76, raw frames 66..81.
    good = ((v[:, :11] >= 0).all(1) & (v[:, :11] <= 40).all(1)
            & (lv[:, :11] >= 0).all(1) & (lv[:, :11] <= 40).all(1)
            & (gap[:, :11] <= 120).all(1) & (v[:, -1] >= 0) & (v[:, -1] <= 40))
    for i in np.flatnonzero(good):
        row = pairs.iloc[starts[i] + 60]
        states = [Following(float(s), float(l), float(g))
                  for s, l, g in zip(v[i, :11], lv[i, :11], gap[i, :11])]
        history = tuple((a, (b.speed - a.speed) / 0.5) for a, b in zip(states, states[1:]))
        yield Window(int(row.Vehicle_ID), int(row.Preceeding), int(row.Frame_ID),
                     history, states[-1], float(v[i, -1]))


def crossing_state(previous, vehicle, leader, frame):
    """Estimate the state at f using smoothed positions only through f-5.

    The centred 11-frame filter then uses raw samples no later than f. The new
    leader was in a different lane, so look it up by identity, not pair index.
    """
    states = []
    for car in (vehicle, leader):
        # Require the left edge of the earliest smoothing window too.
        keys = [(car, k) for k in range(frame-15, frame-4)]
        try:
            past = previous.loc[keys, ["Global_Time", "Local_Y", "v_Length"]]
        except KeyError:
            return None
        now = previous.at[(vehicle, frame), "Global_Time"]
        if not np.array_equal(past.Global_Time.to_numpy(), now-100*np.arange(15, 4, -1)):
            return None
        y = past.Local_Y.to_numpy()*FT
        v = (y[-1]-y[-6])/.5
        states.append((y[-1]+.5*v, v, past.v_Length.iloc[-1]*FT))
    (rear, v, _), (front, lv, length) = states
    gap = front-rear-length
    if not (0 <= v <= 40 and 0 <= lv <= 40 and 0 < gap <= 120 and length > 0):
        return None
    return Following(v, lv, gap)


def cutin_lead_accel(indexed, leader, frame):
    """Use smoothed positions f-15, f-10 and f-5, with full left support."""
    try:
        past = indexed.loc[[(leader, f) for f in range(frame-20, frame-4)], ["Global_Time", "Local_Y"]]
        now = indexed.at[(leader, frame), "Global_Time"]
    except KeyError:
        return None
    if not np.array_equal(past.Global_Time.to_numpy(), now-100*np.arange(20, 4, -1)):
        return None
    y = past.Local_Y.to_numpy()*FT
    previous, current = np.diff(y[[5, 10, 15]])/.5
    if not (0 <= current <= 40 and 0 <= previous <= 40):
        return None
    return (current-previous)/.5


def cut_ins(df, *, causal=False):
    """Rear stays in lane. Its new leader crosses from an adjacent lane at frame f.

    The default reproduces the archived offline experiment. With causal=True
    only event selection and the target can use post-crossing measurements.
    """
    pairs, group = separate_pairs(df)
    previous = df.set_index(["Vehicle_ID", "Frame_ID"])
    if not previous.index.is_unique:
        raise ValueError("Duplicate vehicle frame")
    eligible = ((pairs.groupby(group).cumcount() == 0)
                & (pairs.groupby(group).cumcount(ascending=False) >= 21)
                & (pairs.groupby(group).cumcount().shift(1) >= 65)
                & pairs.Vehicle_ID.diff().eq(0) & pairs.Lane_ID.diff().eq(0)
                & pairs.Frame_ID.diff().eq(1) & pairs.Global_Time.diff().eq(100))
    rear_y = pairs.Local_Y.to_numpy() * FT
    lead_y = pairs.Local_Y_lead.to_numpy() * FT
    gap = pairs.gap.to_numpy()
    for i in np.flatnonzero(eligible):
        row = pairs.iloc[i]
        leader, frame = int(row.Preceeding), int(row.Frame_ID)
        prior_lane = previous.Lane_ID.get((leader, frame - 1))
        if prior_lane not in range(1, 6) or abs(prior_lane - row.Lane_ID) != 1:
            continue
        # Before f, Local_Y_lead belongs to a different car. Use the new
        # leader's own trajectory for the speed at the crossing.
        if causal:
            state = crossing_state(previous, int(row.Vehicle_ID), leader, frame)
            if state is None:
                continue
        else:
            lead_start = previous.Local_Y.get((leader, frame - 5))
            if lead_start is None:
                continue
            v = (rear_y[i] - rear_y[i - 5]) / .5
            lv = (lead_y[i] - lead_start * FT) / .5
            if not (0 <= v <= 40 and 0 <= lv <= 40 and gap[i] <= 120):
                continue
            state = Following(v, lv, gap[i])
        indices = np.arange(i - 56, i - 5, 5)
        speeds = (rear_y[indices] - rear_y[indices - 5]) / .5
        front = (lead_y[indices] - lead_y[indices - 5]) / .5
        target = (rear_y[i + 16] - rear_y[i + 11]) / .5
        if (not all(0 <= x <= 40 for x in (*speeds, *front, target))
                or max(gap[indices]) > 120):
            continue
        history = tuple((Following(s, l, g), a) for s, l, g, a in
                        zip(speeds, front, gap[indices], np.diff(speeds) / .5))
        yield Window(int(row.Vehicle_ID), leader, frame, history, state, target)
