"""Check the time-headway grid without using real trajectories as style labels.

Same Bayesian filter, real calibration/development/replay periods and HEE folds.
HEE derivatives: Geiger & Straehle (AAAI 2021), CC BY-SA 4.0.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from adapters import hee, ngsim
from core.behavior import Belief, Following, credible_belief, group_headways, headway_boundaries, infer
from core.cutin import ResponseFit
from tools.chapter2.causal_cutins import ROOT, OUT, KEYS
from tools.chapter2.fetch_us101 import acquire, REVISION
from tools.chapter2.highway_response import MAP_SHA, compare
from tools.chapter2.run_behavior_validation import predict
from tools.chapter2.relative_response import DEST as PREVIOUS

DEST = ROOT/"runs/chapter2_grid"
GRIDS = {
    "original": (.7, 1.3, 2.),
    "narrow": (.9, 1.3, 1.8),
    "wide": (.5, 1.3, 2.2),
    "shorter": (.5, 1.1, 1.8),
    "longer": (.9, 1.5, 2.2),
    "six": (.7, .95, 1.15, 1.45, 1.8, 2.1),
}
# Freeze the original category boundaries before trying alternative support points.
BOUNDARIES = headway_boundaries(Belief().headways)
LABELS = ("short", "middle", "long")
SIGMAS = (.5, .75, 1., 1.5)


def save_windows(name, entries):
    ids, hist, now, targets = [], [], [], []
    for video, w in entries:
        ids.append((video, w.vehicle, w.leader, w.frame))
        hist.append([(s.speed, s.lead_speed, s.gap, a) for s, a in w.history])
        now.append((w.current.speed, w.current.lead_speed, w.current.gap))
        targets.append(w.target_speed)
    np.savez_compressed(DEST/f"{name}.npz", ids=ids, hist=hist, now=now, targets=targets)


def extract():
    DEST.mkdir(parents=True, exist_ok=True)
    end = -1
    for split, file in zip(("train", "dev", "test"), acquire().values(), strict=True):
        raw = pd.read_csv(file, usecols=ngsim.COLUMNS)
        frame = ngsim.after_boundary(raw, end)
        end = int(raw.Global_Time.max())
        save_windows(split, ((0, w) for w in ngsim.extract(frame)))
        if split == "test":
            save_windows("cutin", ((0, w) for w in ngsim.cut_ins(frame, causal=True)))
        del raw, frame
    directory = ROOT/"data/raw/hee"
    if hashlib.sha256((directory/"map.kml").read_bytes()).hexdigest() != MAP_SHA:
        raise ValueError("Unexpected HEE map")
    save_windows("hee", ((vid, w) for vid, tracks in hee.records(directory)
                         for w in hee.extract(hee.paired_rows(tracks), 4.8)))


def load_windows(name):
    with np.load(DEST/f"{name}.npz", allow_pickle=False) as data:
        history = [tuple((Following(v, u, g), a) for v, u, g, a in window.tolist())
                   for window in data["hist"]]
        states = [Following(*row) for row in data["now"].tolist()]
        rows = pd.DataFrame(data["ids"], columns=["video", *KEYS])
        rows["observed"] = data["targets"]
    return rows, states, history


def fit_prior(histories, grid):
    # Same soft counts and initial observation noise as run_behavior_validation.
    start = Belief(tuple(grid), (1./len(grid),)*len(grid))
    weights = np.mean([infer(history, start, 1.5).weights for history in histories], axis=0)
    return Belief(start.headways, tuple(weights))


def categories(values):
    """Midpoint ties belong to the shorter category for all grids."""
    return np.searchsorted(BOUNDARIES, values, side="left")


def collapse(probabilities, grid):
    """Make the six-point stress test comparable on the same three classes."""
    mapping = [group_headways(Belief((h,), (1.,))).weights for h in grid]
    return probabilities @ np.asarray(mapping)


def posterior(histories, prior, sigma, *, free_speeds=None):
    return np.array([infer(h, prior, sigma, free_speeds=free_speeds).weights for h in histories])


def classification(truth, weights, prior):
    truth = np.asarray(truth)
    probs = collapse(weights, prior.headways)
    labels = categories(truth)
    predicted = probs.argmax(1)
    confidence = probs.max(1)
    covered, sizes = [], []
    for label, row in zip(labels, probs, strict=True):
        grouped = Belief(Belief().headways, tuple(row))
        selected = credible_belief(grouped, .85)
        covered.append(grouped.headways[label] in selected.headways)
        sizes.append(len(selected.headways))
    return pd.DataFrame(dict(truth=truth, label=labels, predicted=predicted, confidence=confidence,
                             correct=predicted == labels, covered=covered, size=sizes,
                             brier=((probs-np.eye(3)[labels])**2).sum(1),
                             headway_error=np.abs(weights @ prior.headways-truth),
                             **dict(zip(LABELS, probs.T, strict=True))))


def reliability(frame):
    bins = pd.cut(frame.confidence, [0., .5, .6, .7, .8, .9, .95, 1.+1e-10],
                  labels=["0-.5", ".5-.6", ".6-.7", ".7-.8", ".8-.9", ".9-.95", ">.95"])
    by_bin = frame.groupby(bins, observed=True).agg(count=("truth", "size"),
                                                     accuracy=("correct", "mean"),
                                                     confidence=("confidence", "mean"))
    by_bin.index.name = "bin"
    by_bin["gap"] = by_bin.confidence-by_bin.accuracy
    return by_bin.reset_index()


def scores(frame):
    bins = reliability(frame)
    high = frame.confidence > .95
    return dict(samples=len(frame), accuracy=frame.correct.mean(), mean_confidence=frame.confidence.mean(),
                brier=frame.brier.mean(), calibration_error=np.average(bins.gap.abs(), weights=bins["count"]),
                coverage85=frame.covered.mean(), mean_set_size=frame["size"].mean(),
                headway_mae=frame.headway_error.mean(), high_n=high.sum(),
                high_accuracy=frame.loc[high, "correct"].mean(),
                high_confidence=frame.loc[high, "confidence"].mean())


def sample_data(count, seed, *, linear=False, duration=5, noise=.75):
    from tools.chapter2.synthetic_following import synthetic
    cases = list(synthetic(count, seed, linear=linear))
    truth = np.asarray([h for h, _, _, _ in cases])
    histories = [tuple((state, a+noise*z) for state, a, z in hist[-2*duration:])
                 for _, _, _, hist in cases]
    return truth, histories


def legacy_check(prior):
    truth, histories = sample_data(600, 2620, duration=3)
    est = classification(truth, posterior(histories, prior, .75), prior)
    archived = pd.read_csv(ROOT/"runs/chapter2/data/recovery.csv")
    np.testing.assert_allclose(est[["truth", "confidence", "headway_error"]],
                               archived[["truth", "confidence", "headway_err"]], rtol=0., atol=1e-9)
    np.testing.assert_array_equal(est.covered, archived.covered)


def conditional_speeds(states, priors):
    # Cache only the grid-specific deterministic rollouts. No observation labels.
    support = sorted({t for prior in priors.values() for t in prior.headways})
    return {t: np.array([predict(state, t) for state in states]) for t in support}


def follow(rows, history, speeds, prior, sigma, *, free_speeds=None):
    weights = posterior(history, prior, sigma, free_speeds=free_speeds)
    conditional = np.column_stack([speeds[t] for t in prior.headways])
    result = rows[KEYS+["observed"]].copy()
    result["posterior"] = (weights*conditional).sum(1)
    result["prior"] = conditional @ prior.weights
    result["estimate"] = weights @ prior.headways
    result[list(LABELS)] = collapse(weights, prior.headways)
    return result


def vehicle_error(frame, column="posterior"):
    return (frame[column]-frame.observed).abs().groupby(frame.vehicle).mean()


def select(priors, synthetic_dev, real_dev):
    """Compare settings on development samples before loading test trajectories."""
    truth, histories = synthetic_dev
    rows, states, real_hist = real_dev
    speeds = conditional_speeds(states, priors)
    candidates = []
    for name, prior in priors.items():
        for sigma in SIGMAS:
            metric = scores(classification(truth, posterior(histories, prior, sigma), prior))
            forecast = follow(rows, real_hist, speeds, prior, sigma)
            candidates.append(dict(grid=name, sigma=sigma, **metric,
                                   real_mae=vehicle_error(forecast).mean()))
    table = pd.DataFrame(candidates)
    # Choose grid at fixed original noise. Separately test a change to probability calibration.
    fixed = table[table.sigma == .75]
    winners = {key: fixed.loc[fixed[key].idxmin(), "grid"] for key in ("brier", "real_mae")}
    original = table[table.grid == "original"]
    winners["original_sigma"] = float(original.loc[original.brier.idxmin(), "sigma"])
    return table, winners



def calibrate():
    _, _, hist = load_windows("train")
    priors = {name: fit_prior(hist, grid) for name, grid in GRIDS.items()}
    frozen = json.loads((ROOT/"runs/chapter2/data/behavior.json").read_text(encoding="utf8"))
    if frozen["revision"] != REVISION or frozen["sigma"] != .75:
        raise ValueError("Unexpected original calibration")
    np.testing.assert_allclose(priors["original"].weights, frozen["prior"]["weights"], rtol=0., atol=1.e-10)
    legacy_check(priors["original"])
    table, winners = select(priors, sample_data(1600, 261218), load_windows("dev"))
    table.to_csv(DEST/"development.csv", index=False)
    choices = {name: dict(headways=prior.headways, weights=prior.weights) for name, prior in priors.items()}
    (DEST/"selection.json").write_text(json.dumps(dict(priors=choices, choices=winners,
                                                   fixed_sigma=.75, boundaries=BOUNDARIES, revision=REVISION), indent=2,
                                                  allow_nan=False), encoding="utf8")
    print(table[table.sigma == .75].round(4).to_string(index=False), winners, flush=True)
    return priors, winners


def mean_ci(delta):
    x = np.asarray(delta)
    rng = np.random.default_rng(261218)
    boot = np.concatenate([rng.choice(x, size=(100, len(x))).mean(axis=1) for _ in range(50)])
    low, high = np.quantile(boot, [.025, .975])
    return dict(delta=x.mean(), low=low, high=high)


def simulated(configs):
    summaries, bins, confusion = [], [], []
    for law in ("idm", "linear"):
        truth, histories = sample_data(2000, 261219, linear=law == "linear")
        for name, (prior, sigma) in configs.items():
            p = posterior(histories, prior, sigma)
            scores_by_case = classification(truth, p, prior)
            if name == "original":
                ref = scores_by_case.brier
                ref_correct = scores_by_case.correct.astype(float)
            delta_accuracy = mean_ci(scores_by_case.correct.astype(float)-ref_correct)
            summaries.append(dict(law=law, model=name, **scores(scores_by_case),
                                  accuracy_low=delta_accuracy["low"], accuracy_high=delta_accuracy["high"],
                                  **mean_ci(scores_by_case.brier-ref)))
            bins.append(reliability(scores_by_case).assign(law=law, model=name))
            for i, label in enumerate(LABELS):
                part = scores_by_case[scores_by_case.label == i]
                confusion.append(dict(law=law, model=name, truth=label, cases=len(part),
                                      **{key: (part.predicted == j).sum() for j, key in enumerate(LABELS)}))
        prior = configs["original"][0]
        fixed = classification(truth, np.tile(prior.weights, (len(truth), 1)), prior)
        summaries.append(dict(law=law, model="prior", **scores(fixed), **mean_ci(fixed.brier-ref)))
    pd.concat(bins).to_csv(DEST/"reliability.csv", index=False)
    pd.DataFrame(confusion).to_csv(DEST/"confusion.csv", index=False)
    results = pd.DataFrame(summaries)
    results.to_csv(DEST/"simulation.csv", index=False)
    print(results.round(4).to_string(index=False), flush=True)


def consistency(frame):
    """Adjacent disjoint windows, same rear and leader. No human class labels."""
    ordered = frame.sort_values(["vehicle", "frame"])
    same = (ordered.vehicle.diff().eq(0) & ordered.leader.diff().eq(0)
            & ordered.frame.diff().eq(82))
    pred = ordered[list(LABELS)].idxmax(axis=1)
    high = ordered[list(LABELS)].max(axis=1) > .95
    changed = pred.ne(pred.shift())
    error = (ordered.posterior-ordered.observed).abs()
    return dict(pairs=int(same.sum()), flips=int((changed & same).sum()),
                confident_pairs=int((same & high & high.shift(fill_value=False)).sum()),
                confident_flips=int((changed & same & high & high.shift(fill_value=False)).sum()),
                high_mae=error[high].mean(), other_mae=error[~high].mean(),
                high_fraction=high.mean(), mean_abs_shift=ordered.estimate.diff().abs()[same].mean())


def held_following(configs):
    rows, states, history = load_windows("test")
    speeds = conditional_speeds(states, {k: pair[0] for k, pair in configs.items()})
    archived = pd.read_csv(ROOT/"runs/chapter2/data/holdout.csv")
    summary, frames = [], []
    for name, (prior, sigma) in configs.items():
        frame = follow(rows, history, speeds, prior, sigma)
        if name == "original":
            pd.testing.assert_index_equal(frame.set_index(KEYS).index, archived.set_index(KEYS).index)
            np.testing.assert_allclose(frame[["observed","posterior","prior","estimate",*LABELS]],
                                       archived[["observed","posterior","prior","headway","p_0.7","p_1.3","p_2.0"]],
                                       rtol=0., atol=1.e-8)
            reference = vehicle_error(frame)
        frame["grouped"] = (frame[list(LABELS)].to_numpy() *
                            np.column_stack([speeds[t] for t in Belief().headways])).sum(1)
        error = vehicle_error(frame)
        grouped_ci = mean_ci(vehicle_error(frame, "grouped")-reference)
        summary.append(dict(model=name, windows=len(frame), vehicles=len(error),
                            mae=error.mean(), prior_mae=vehicle_error(frame, "prior").mean(),
                            grouped_mae=vehicle_error(frame, "grouped").mean(),
                            grouped_low=grouped_ci["low"], grouped_high=grouped_ci["high"],
                            **mean_ci(error-reference), **consistency(frame)))
        frames.append(frame.assign(model=name))
    pd.concat(frames).to_csv(DEST/"following_predictions.csv", index=False)
    results = pd.DataFrame(summary)
    results.to_csv(DEST/"following.csv", index=False)
    print(results.round(5).to_string(index=False), flush=True)


def configurations(priors, winners):
    # Split each original class prior equally across its two support points.
    # This distinguishes finer discretization from re-estimating the prior.
    matched = Belief(priors["six"].headways, tuple(np.repeat(priors["original"].weights, 2)/2))
    np.testing.assert_allclose(group_headways(matched).weights, priors["original"].weights)
    return {**{name: (prior, .75) for name, prior in priors.items()},
            "six_matched": (matched, .75),
            "retuned": (priors["original"], winners["original_sigma"])}



def cutin_data(source):
    """Keep the last unmodified response baseline, including each HEE video's own held-out scale."""
    rows, states, history = load_windows(source)
    is_hee = source == "hee"
    if is_hee:
        old = pd.read_csv(PREVIOUS/"hee_predictions.csv").rename(columns={"rear": "vehicle"})
        old = old[old.length == 4.8].copy()
        folds = pd.read_csv(PREVIOUS/"hee_folds.csv")
        folds = folds[folds.length == 4.8]
        for f in folds.itertuples():
            if str(f.video) in str(f.training_videos).split("|"):
                raise ValueError("Video appeared in its own training set")
        old["scale"] = old.video.map(folds.set_index("video").measured)
        old["reference"] = old.measured
    else:
        old = pd.read_csv(PREVIOUS/"us101_predictions.csv")
        old["video"], old["scale"], old["length"], old["lead_accel"] = 0, 1., 0., 0.
        old["reference"] = old.coast
    keys = ["video", *KEYS]
    if len(rows) != len(old):
        raise ValueError("Changed cut-in cohort")
    rows = rows.merge(old[keys+["scale","lead_accel","target","reference","length"]],
                      on=keys, how="left", validate="one_to_one", sort=False)
    if rows.isna().any().any():
        raise ValueError("Unmatched cut-in or missing coefficient")
    np.testing.assert_allclose(rows.target, rows.observed, rtol=0., atol=1e-8)
    rows["cv"] = [s.speed for s in states]
    rows["recent"] = [(s.speed-h[-1][0].speed)/(.54 if is_hee else .6)
                      for s, h in zip(states, history, strict=True)]
    return rows, states, history


def cutin_checks(configs):
    fit = ResponseFit(**json.loads((OUT/"us101/causal_fit.json").read_text(encoding="utf8"))["fit"])
    comparisons = []
    for source in ("cutin", "hee"):
        rows, states, history = cutin_data(source)
        for name, (prior, sigma) in configs.items():
            post = [infer(h, prior, sigma) for h in history]
            for method, beliefs in ((name, post), (name+"_grouped", map(group_headways, post))):
                rows[method] = [fit.speed(s, b, recent, lead, shortfall_only=True, interaction_scale=k)
                                for s, b, recent, lead, k in zip(states, beliefs, rows.recent,
                                                                rows.lead_accel, rows.scale, strict=True)]
            if name == "original":
                np.testing.assert_allclose(rows.original, rows.reference, rtol=0., atol=1e-8)
            for column in (name, name+"_grouped"):
                if source == "hee":
                    for subset, group in (("all", rows), ("speed", rows[rows.cv.between(25.5, 29.5)])):
                        record = compare(group, subset, column, "original")
                        comparisons.append(dict(source=source, **record))
                else:
                    errors = vehicle_error(rows, column)
                    baseline = vehicle_error(rows, "original")
                    comparisons.append(dict(source="us101", subset="all", events=len(rows), vehicles=len(errors),
                                            model=column, reference="original", mae=errors.mean(),
                                            reference_mae=baseline.mean(), **mean_ci(errors-baseline)))
        rows.to_csv(DEST/f"{source}_predictions.csv", index=False)
    report = pd.DataFrame(comparisons)
    report.to_csv(DEST/"cutin_summary.csv", index=False)
    print(report[report.model.isin(["original", "six", "six_grouped", "retuned"])]
          [["source","subset","events","model","mae","delta","low","high"]].round(5).to_string(index=False))


def main():
    extract()
    priors, winners = calibrate()
    configs = configurations(priors, winners)
    simulated(configs)
    held_following(configs)
    cutin_checks(configs)


if __name__ == "__main__":
    main()
