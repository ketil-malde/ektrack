from __future__ import annotations
from typing import Any, Dict, List, Optional  # Union, Iterable, Callable, Tuple, Dict, Any
from dataclasses import dataclass
from scipy.optimize import linear_sum_assignment
from math import exp, sqrt
import numpy as np

from detections import Location, Detection, avgloc, cluster_is_clean
from detections import link_det, mkdet

debug = False

# ############### Tracking across time ########################

_next_track_id = 0


def _alloc_track_id() -> int:
    global _next_track_id
    tid = _next_track_id
    _next_track_id += 1
    return tid


@dataclass
class Track:
    # also track adjustments?
    detections: List[List[Detection]]

    # for predictions:
    velocity: Optional[Location]
    track_id: int
    parent_track_id: Optional[int]
    merged_flags: List[bool]
    # certainty: float

    def __init__(
        self,
        det: List[Detection],
        is_merged: bool = False,
        parent_track_id: Optional[int] = None,
    ):
        self.detections = [det]
        self.velocity = None
        self.track_id = _alloc_track_id()
        self.parent_track_id = parent_track_id
        self.merged_flags = [is_merged]
        # self.certainty = 0

    def last(self) -> List[Detection]:
        return self.detections[-1]

    def last_clean(self) -> Optional[List[Detection]]:
        for dets, merged in zip(reversed(self.detections), reversed(self.merged_flags)):
            if not merged:
                return dets
        return None

    def was_recently_merged(self, window: int = 3) -> bool:
        return any(self.merged_flags[-window:])

    def consecutive_merged(self) -> int:
        count = 0
        for flag in reversed(self.merged_flags):
            if flag:
                count += 1
            else:
                break
        return count

    def append(self, dets: List[Detection], is_merged: bool = False, vel_alpha: float = 0.6) -> None:
        if not is_merged:
            # Update velocity from last clean detection (exponentially smoothed)
            ref = self.last_clean() or self.last()
            new_v = _velocity(ref, dets)
            if new_v is not None:
                if self.velocity is None:
                    self.velocity = new_v
                else:
                    self.velocity = self.velocity.scale(1.0 - vel_alpha) + new_v.scale(vel_alpha)
        # If is_merged=True, freeze velocity so overlapping centroids don't corrupt trajectory
        self.detections.append(dets)
        self.merged_flags.append(is_merged)

    def summarize(self) -> Dict[str, Any]:
        '''Generate a finished track summary'''
        sigs = [d.sig_6db for dc in self.detections for d in dc if np.isfinite(d.sig_6db)]
        widths = [d.width_6db for dc in self.detections for d in dc if np.isfinite(d.width_6db)]
        n_merged = sum(self.merged_flags)
        n_total = len(self.detections)
        return {
            'track_id': self.track_id,
            'parent_track_id': self.parent_track_id,
            'n_pings': n_total,
            'n_clean': n_total - n_merged,
            'n_merged': n_merged,
            'med_sig_6db': float(np.median(sigs)) if sigs else float('nan'),
            'med_width_6db': float(np.median(widths)) if widths else float('nan'),
        }

def _pairs(d1, d2):
    '''Link detections by frequency'''
    pairs = {}
    d1f = {d.freq: d for d in d1}
    d2f = {d.freq: d for d in d2}
    for fk in set(list(d1f.keys()) + list(d2f.keys())):
        if fk in d1f.keys() and fk in d2f.keys():
            pairs[fk] = (d1f[fk], d2f[fk])
    return pairs

def average(lst): return sum(lst) / len(lst)

def _velocity(d1, d2) -> Optional[Location]:
    ps = _pairs(d1, d2)
    if ps:
        locdiffs = [p2.location() - p1.location() for (p1, p2) in ps.values()]
        tdiffs = [(p2.time - p1.time) / 1e9 for (p1, p2) in ps.values()]
        dt = average(tdiffs)
        if dt <= 0:
            return None
        return avgloc(locdiffs).scale(1.0 / dt)  # whops: todo: divide individually
    else:
        loc1 = avgloc([d.location() for d in d1])
        loc2 = avgloc([d.location() for d in d2])
        t1 = average([d.time for d in d1]) / 1e9
        t2 = average([d.time for d in d2]) / 1e9
        dt = t2 - t1
        if dt <= 0:
            return None
        return (loc2 - loc1).scale(1.0 / dt)

# calculate a gaussian pdf, scaled to 2\pi (or something)
def sigmoid(x2, sd): return exp(-x2 / (sd * sd)) / sd


# Parameters
fspectrum_sd = 1
matched_f_z_sd = 0.1
matched_f_xy_sd = 0.5
avgloc_z_sd = 0.1
avgloc_xy_sd = 0.2

def fspec_sim_squared(d1: List[Detection], d2: List[Detection]) -> float:
    '''Square dotproduct between detection score by frequency'''
    ssq = sum([x.score * y.score for (x, y) in _pairs(d1, d2).values()])
    if debug: print('ssq for spectrum:', ssq)
    val = sigmoid(10 / (0.0001 + sqrt(ssq)), fspectrum_sd)
    return val


def location_difference(
    trdet: List[Detection],
    det: List[Detection],
    velocity: Optional[Location] = None,
    xy_scale: float = 1.0,
) -> Optional[float]:
    '''Calculate similarity score between a track and a new detection'''
    ps = _pairs(trdet, det)
    if not ps: return None

    def tdelta(d1, d2): return (d2.time - d1.time) / 1e9  # seconds

    plocs = [b.location() - a.location() - (velocity.scale(tdelta(a, b)) if velocity else Location(0, 0, 0)) for (a, b) in ps.values()]
    zsquares = average([loc.z * loc.z for loc in plocs])
    zscore = sigmoid(zsquares, matched_f_z_sd)
    xysquares = average([loc.x * loc.x + loc.y * loc.y for loc in plocs])
    xyscore = sigmoid(xysquares, matched_f_xy_sd * xy_scale)
    if debug: print(f'location diff: ps={len(ps)}, zsq={zsquares:.1f} xysq={xysquares:.1f} zscore={zscore:.4f} xyscore={xyscore:.4f}')
    return zscore * xyscore


def avg_loc_diff(
    trdet: List[Detection],
    det: List[Detection],
    velocity: Optional[Location] = None,
    xy_scale: float = 1.0,
) -> float:
    '''Calculate similarity of avg location, return z and xy separately'''
    tloc = avgloc([x.location() for x in trdet])
    dloc = avgloc([y.location() for y in det])
    tdelta = average([d.time for d in det]) / 1e9 - average([d.time for d in trdet]) / 1e9
    diff = tloc - dloc + (velocity.scale(tdelta) if velocity else Location(0, 0, 0))
    return sigmoid(diff.z * diff.z, avgloc_z_sd) * sigmoid(diff.x * diff.x + diff.y * diff.y, avgloc_xy_sd * xy_scale)


def track_similarity(tr: Track, det: List[Detection], merged_xy_scale: float = 1.0) -> float:
    if debug:
        print('* Comparing:')
        for e in tr.last(): print(e)
        print('-- vs --')
        for e in det: print(e)
    d0 = tr.last()
    ret = (1 + 2 * fspec_sim_squared(d0, det))       # up to 100% bonus for freq score match
    if debug: print(f'frequency match bonus = {ret:.4f}')
    tdelta = (det[0].time - d0[0].time) / 1e9  # seconds
    ret = ret / (tdelta * tdelta)  # should probably modify the sharpness of location instead?
    locscore = location_difference(d0, det, tr.velocity, xy_scale=merged_xy_scale)
    if locscore is not None:
        if debug: print(f'locscore = {locscore:.8f}')
        ret = ret * locscore
    else:
        ald = avg_loc_diff(d0, det, tr.velocity, xy_scale=merged_xy_scale)
        if debug: print(f'avg_loc_score = {ald:.8f}')
        ret = ret * ald
    if debug: print(f'=> Final track similarity score: {ret:.8f}')
    return ret


def _find_split_parent(
    det: List[Detection],
    active_tracks: List[Track],
    z_gate: float = 0.30,
    xy_gate: float = 0.40,
) -> Optional[int]:
    """If a newly spawned clean detection sits near a recently merged track, return that track's ID."""
    dloc = avgloc([d.location() for d in det])
    best_id: Optional[int] = None
    best_dist = float('inf')
    for tr in active_tracks:
        if not tr.was_recently_merged(window=3):
            continue
        tloc = avgloc([d.location() for d in tr.last()])
        dz = abs(dloc.z - tloc.z)
        dxy = sqrt((dloc.x - tloc.x) ** 2 + (dloc.y - tloc.y) ** 2)
        if dz <= z_gate and dxy <= xy_gate:
            dist = dz + dxy
            if dist < best_dist:
                best_dist = dist
                best_id = tr.track_id
    return best_id


def _cluster_med_sig(cluster: List[Detection]) -> float:
    sigs = [d.sig_6db for d in cluster if np.isfinite(d.sig_6db)]
    return float(np.median(sigs)) if sigs else float('inf')


def _within_merged_jump_gate(
    tr: Track,
    det: List[Detection],
    max_dz: float = 0.35,
    max_dxy: float = 0.50,
) -> bool:
    """Prevent large lateral/range jumps during Stage 2 merged association."""
    d0 = tr.last()
    tloc = avgloc([d.location() for d in d0])
    dloc = avgloc([d.location() for d in det])
    tdelta = (det[0].time - d0[0].time) / 1e9
    pred = tloc + tr.velocity.scale(tdelta) if (tr.velocity is not None and tdelta > 0) else tloc
    dz = abs(dloc.z - pred.z)
    dxy = sqrt((dloc.x - pred.x) ** 2 + (dloc.y - pred.y) ** 2)
    return dz <= max_dz and dxy <= max_dxy


def track1(
    tracks: List[Track],
    detections: List[List[Detection]],
    threshold: float = 1.0,
    max_sig_6db: float = 1.0,
    max_merged_sig_6db: float = 3.5,
    max_consecutive_merged: int = 4,
    merged_min_score: float = 25.0,
    allow_merged_init: bool = True,
) -> List[Track]:
    """
    Two-stage multi-target association:
      Stage 1: 1-to-1 Hungarian matching between active tracks and clean single-target clusters
               (sig_6db <= max_sig_6db). Updates track position and smoothed velocity.
      Stage 2: Many-to-one matching between unmatched active tracks and moderate-sig merged clusters
               (max_sig_6db < sig_6db <= max_merged_sig_6db), capped at max_consecutive_merged pings
               and guarded against large lateral jumps. Freezes velocity across crossings.
      Initiation: Unmatched clean clusters spawn new tracks (linked to parent_track_id if splitting
               from a recently merged track). Unmatched strong multi-frequency merged clusters may
               initiate a merged track so passive unresolved targets are still tracked as one object.
    """
    clean_dets: List[List[Detection]] = []
    merged_dets: List[List[Detection]] = []
    for c in detections:
        if cluster_is_clean(c, max_sig_6db=max_sig_6db):
            clean_dets.append(c)
        elif (
            _cluster_med_sig(c) <= max_merged_sig_6db
            and (len(c) >= 2 or max(d.score for d in c) >= merged_min_score)
        ):
            merged_dets.append(c)

    # ---- Stage 1: Active tracks <-> Clean single-target clusters (1-to-1) ----
    updatedtracks: List[Track] = []
    unmatched_tracks: List[Track] = []
    unmatched_clean: List[List[Detection]] = []

    if tracks and clean_dets:
        ntracks, ndets = len(tracks), len(clean_dets)
        mx = np.empty((ntracks, ndets))
        for t in range(ntracks):
            for d in range(ndets):
                mx[t, d] = track_similarity(tracks[t], clean_dets[d])
        tind, dind = linear_sum_assignment(mx, maximize=True)
        matched_t = set()
        matched_d = set()
        for ti, di in zip(tind, dind):
            if mx[ti, di] > threshold:
                tracks[ti].append(clean_dets[di], is_merged=False)
                updatedtracks.append(tracks[ti])
                matched_t.add(ti)
                matched_d.add(di)
        unmatched_tracks = [tracks[i] for i in range(ntracks) if i not in matched_t]
        unmatched_clean = [clean_dets[i] for i in range(ndets) if i not in matched_d]
    else:
        unmatched_tracks = list(tracks)
        unmatched_clean = list(clean_dets)

    # ---- Stage 2: Unmatched active tracks <-> Merged clusters (many-to-one, velocity frozen) ----
    used_merged: set[int] = set()
    still_unmatched_tracks: List[Track] = []
    if unmatched_tracks and merged_dets:
        for tr in unmatched_tracks:
            if tr.consecutive_merged() >= max_consecutive_merged:
                still_unmatched_tracks.append(tr)
                continue
            best_j = -1
            best_score = threshold * 0.75
            for j, mdet in enumerate(merged_dets):
                if not _within_merged_jump_gate(tr, mdet):
                    continue
                sc = track_similarity(tr, mdet, merged_xy_scale=1.25)
                if sc > best_score:
                    best_score = sc
                    best_j = j
            if best_j >= 0:
                tr.append(merged_dets[best_j], is_merged=True)
                updatedtracks.append(tr)
                used_merged.add(best_j)
            else:
                still_unmatched_tracks.append(tr)
    else:
        still_unmatched_tracks = unmatched_tracks

    # ---- Track Initiation & Split Linking ----
    existing = updatedtracks + still_unmatched_tracks
    new_tracks: List[Track] = []
    for cdet in unmatched_clean:
        parent_id = _find_split_parent(cdet, existing)
        new_tracks.append(Track(cdet, is_merged=False, parent_track_id=parent_id))

    if allow_merged_init:
        for j, mdet in enumerate(merged_dets):
            if j not in used_merged and len(mdet) >= 2 and max(d.score for d in mdet) >= merged_min_score:
                new_tracks.append(Track(mdet, is_merged=True))

    return existing + new_tracks


# ### Testing #########################################################################
import csv
from itertools import groupby

def _genmdet(dets):  # iterator(Detection) -> list(list(Detection))
    '''Group across frequencies from one ping.'''
    # input is an iterator of detections from one ping
    acc = None
    for f, ds in groupby(dets, key=lambda x: x.freq):
        d1 = [[d] for d in ds]  # wrap in lists
        if not acc:
            acc = d1
        else:
            acc = link_det(acc, d1)
    return acc

def _readcsvfile():
    # detfile = 'DetectedSingleTargets(in).csv'
    # detfile = 'minitest.csv'
    detfile = 'detections_short.csv'
    with open(detfile, 'r') as f:
        r = csv.reader(f, delimiter='\t')
        next(r, None)  # skip header

        # Match detections between transducers
        ps = []
        for k, ds in groupby(map(mkdet, r), key=lambda x: x.pingno):
            print('Ping:', k)
            p0 = _genmdet(ds)  # NB: destructive on ds
            for d in p0:
                for x in d:
                    print(x)
                print()
            ps.append(p0)
    return ps


if __name__ == '__main__':
    ps = _readcsvfile()
    # build tracks from ps
    tracks: list[Track] = []
    for p in ps:
        tracks = track1(tracks, p)

    def sortidx(t): return t.detections[0][0].range  # workaround for mypy
    sorted_tracks: List[Track] = sorted(tracks, key=sortidx)

    print('--------------------------------------------------')
    for t in sorted_tracks:
        print('Track:')
        for d in t.detections:
            for e in d:
                print(e)
            print()
        print()
