"""Experimental mainline cut-in extraction for Bosch Highway Eagle Eye (HEE).

The KML contains lane boundaries, not lane IDs. Work in a local westbound
coordinate, restrict to the three through lanes, and flag assumptions in output.
Raw data: https://github.com/boschresearch/hee_dataset (CC BY-SA 4.0).
"""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from adapters.ngsim import Window
from core.behavior import Following

SHA256 = '109ef577ccc31056971286e6d200a8276ea30fcd7406acc78fba563c99ad4515'
FPS = 25
HORIZON = 40
STEP = FPS / 2


def records(directory: Path):
    path = directory/'objectposition.csv'
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
            raise ValueError("Unexpected HEE trajectory archive")
    marks = {}
    for place in ET.parse(directory/'map.kml').iterfind('.//{*}Placemark'):
        name = place.findtext('{*}name', '')
        if name in ('Dashed Line 1/2', 'Dashed Line 2/3'):
            coords = place.find('.//{*}coordinates').text
            pts = np.array([list(map(float, x.split(',')[:2])) for x in coords.split()])
            marks[name] = pts[np.argsort(pts[:, 0])]
    # Do not split a video when reading the large TSV in chunks.
    tail = pd.DataFrame()
    last = -1
    for chunk in pd.read_csv(path, sep='\t', chunksize=400000,
                             usecols=['videoid', 'objectid', 'frameid', 'longitude', 'latitude', 'speed']):
        batch = pd.concat([tail, chunk], ignore_index=True)
        tail = batch[batch.videoid == batch.videoid.iloc[-1]]
        for video, frame in batch[batch.videoid != batch.videoid.iloc[-1]].groupby('videoid'):
            if video <= last:
                raise ValueError("Input videos not contiguous")
            last = video
            yield video, project(frame, marks)
    if tail.videoid.iloc[0] <= last:
        raise ValueError("Input videos not contiguous")
    yield tail.videoid.iloc[0], project(tail, marks)


def project(df, marks):
    # WGS84 local metres per degree near 51.06 N. Include the bend of line 1/2.
    north, east = 111250., 70102.
    a, b = marks['Dashed Line 1/2'], marks['Dashed Line 2/3']
    lon = df.longitude.to_numpy()
    arc = np.r_[0., np.cumsum(np.hypot(np.diff(a[:, 0])*east, np.diff(a[:, 1])*north))]
    s = arc[-1]-np.interp(lon, a[:, 0], arc)
    d = north*(df.latitude.to_numpy()-np.interp(lon, a[:, 0], a[:, 1]))
    e = north*(df.latitude.to_numpy()-np.interp(lon, b[:, 0], b[:, 1]))
    lane = np.where(d >= 0., 1, np.where(e >= 0., 2, 3))
    valid = (d <= 3.75) & (e >= -3.75) & (lon >= max(a[0, 0], b[0, 0])) & (lon <= min(a[-1, 0], b[-1, 0]))
    out = df[['objectid', 'frameid', 'speed']].copy()
    out['s'], out['d'], out['lane'] = s, d, np.where(valid, lane, 0)
    return out


def cutin_lead_accel(indexed, leader, frame):
    """Estimate acceleration of the incoming car from two trailing speed windows.

    indexed is projected per-video data keyed by (objectid, frameid). The
    incoming car still occupied the adjacent lane at the earlier observation.
    """
    step = 13
    try:
        past = indexed.loc[[(leader, f) for f in range(frame-2*step, frame+1)], ["s", "lane"]]
    except KeyError:
        return None
    if len(past) != 2*step+1 or past.lane.eq(0).any():
        return None
    s = past.s.to_numpy()
    current = 2*s[-1]-s[-13]-s[-14]
    previous = 2*s[-14]-s[-26]-s[-27]
    if not (0 <= current <= 40 and 0 <= previous <= 40):
        return None
    return (current-previous)/(step/FPS)


def paired_rows(df):
    """Measure speeds from trailing 0.5 s displacement, interpolating the half frame."""
    df = df.sort_values(['objectid', 'frameid']).copy()
    if df.duplicated(['objectid', 'frameid']).any():
        raise ValueError("Ambiguous vehicle observations")
    same = (df.objectid == df.objectid.shift(13)) & (df.frameid.diff(13) == 13)
    df['v'] = (2*df.s-df.s.shift(12)-df.s.shift(13)).where(same)
    df['prior_lane'] = df.lane.shift(1)
    df['prior_d'] = df.d.shift(13)
    df['stable_before'] = same & (df.lane.shift().rolling(13).min() == df.prior_lane) & (
        df.lane.shift().rolling(13).max() == df.prior_lane)
    # The nearest car ahead in the same lane is the leader.
    df = df[df.lane > 0].sort_values(['frameid','lane','s'])
    groups = df.groupby(['frameid', 'lane'], sort=False)
    ahead = groups[['objectid','s','v','prior_lane','stable_before','prior_d','d']].shift(-1)
    df['leader'] = ahead.objectid
    df['delta'] = ahead.s-df.s
    df['lv'] = ahead.v
    df['entry'] = (ahead.prior_lane-df.lane).abs().eq(1) & ahead.stable_before.eq(True)
    df['lead_d'] = ahead.d
    df['lead_pre_d'] = ahead.prior_d
    return df.sort_values(['objectid', 'frameid']).reset_index(drop=True)


def extract(df, length=4.8):
    """One event per stable leader change. Time is indexed relative to the change."""
    v, lv, gap = df.v.to_numpy(), df.lv.to_numpy(), df.delta.to_numpy()-length
    same = df[['objectid','lane','leader']].eq(df[['objectid','lane','leader']].shift()).all(axis=1)
    groups = (~(same & df.frameid.diff().eq(1))).cumsum()
    duration = df.groupby(groups).cumcount()
    remain = df.groupby(groups).cumcount(ascending=False)
    ok = (df.entry & duration.eq(0) & remain.ge(HORIZON)
          & duration.shift().ge(137) & df.frameid.diff().eq(1)
          & df.objectid.diff().eq(0) & df.lane.diff().eq(0)
          & (df.lead_d.shift(-HORIZON)-df.lead_pre_d).abs().ge(1.0))
    for i in np.flatnonzero(ok):
        # End the history one frame before the crossing. No future frame in input.
        t = i-1-np.arange(10, -1, -1)*STEP
        idx = np.arange(i-126, i)
        speeds, leads, gaps = (np.interp(t, idx, values[idx]) for values in (v, lv, gap))
        values = np.r_[speeds, leads, v[i], lv[i], v[i+HORIZON]]
        if not (np.all((values >= 0) & (values <= 40)) and np.all((gaps > 0) & (gaps <= 120))
                and 0 < gap[i] <= 120):
            continue
        history = tuple((Following(a, b, g), acc) for a,b,g,acc in
                        zip(speeds, leads, gaps, np.diff(speeds)/.5))
        yield Window(int(df.objectid.iat[i]), int(df.leader.iat[i]), int(df.frameid.iat[i]),
                     history, Following(v[i], lv[i], gap[i]), v[i+HORIZON])
