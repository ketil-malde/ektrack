"""
Online geometry self-calibration for multi-frequency split-beam transducers.

Models each channel's 3D position relative to a reference channel as a
horizontal/vertical mounting offset (dx, dy, dz) plus small beam-axis tilts
(dtheta, dphi):

    x_ref - x_ch ~= dx + dtheta * z_ref
    y_ref - y_ch ~= dy + dphi   * z_ref
    z_ref - z_ch ~= dz

Uses Huber-weighted Recursive Least Squares (RLS) with a Gaussian prior.
If an LSSS HorizontalTransducerOffsets XML file is supplied, its horizontal
offsets initialize the prior mean with a tight offset prior while still
refining tilts and dz online from the data. Otherwise, calibration starts
from zero with a broad offset prior and learns offsets and tilts automatically.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from detections import Detection, Location


def load_xml_offsets(xml_path: str) -> Dict[int, Tuple[float, float]]:
    """
    Parse LSSS HorizontalTransducerOffsets XML into {freq_khz: (along_m, athwart_m)}.
    Uses regex extraction on <parameters> blocks to tolerate minor XML typos
    (such as a missing opening <transducer> tag).
    """
    with open(xml_path, "r", encoding="utf-8") as f:
        text = f.read()
    offsets: Dict[int, Tuple[float, float]] = {}
    for blk in re.findall(r"<parameters>(.*?)</parameters>", text, flags=re.S):
        params = dict(re.findall(r'name="([^"]+)">([^<]+)<', blk))
        if "Frequency" in params:
            freq_khz = int(round(float(params["Frequency"])))
            along = float(params.get("AlongCorrection", 0.0))
            athwart = float(params.get("AthwartCorrection", 0.0))
            offsets[freq_khz] = (along, athwart)
    return offsets


@dataclass
class AxisRLS:
    """Online Huber-weighted RLS for diff = offset + tilt * z with Gaussian prior."""
    prior_offset: float = 0.0
    offset_prior_std: float = 1.0
    tilt_prior_std: float = math.radians(3.5)
    obs_sigma: float = 0.08
    huber_delta: float = 0.12
    H: np.ndarray = field(init=False)
    b: np.ndarray = field(init=False)
    n_obs: int = 0

    def __post_init__(self) -> None:
        s2 = self.obs_sigma ** 2
        h00 = s2 / (self.offset_prior_std ** 2)
        h11 = s2 / (self.tilt_prior_std ** 2)
        self.H = np.diag([h00, h11])
        self.b = np.array([h00 * self.prior_offset, 0.0], dtype=np.float64)

    def params(self) -> Tuple[float, float]:
        p = np.linalg.solve(self.H, self.b)
        return float(p[0]), float(p[1])

    def predict(self, z: float) -> float:
        off, tilt = self.params()
        return off + tilt * z

    def pred_std(self, z: float) -> float:
        cov = np.linalg.inv(self.H) * (self.obs_sigma ** 2)
        v = np.array([1.0, z], dtype=np.float64)
        return float(math.sqrt(max(float(v @ cov @ v), 0.0)))

    def update(self, z: float, diff: float) -> None:
        off, tilt = self.params()
        resid = abs(diff - (off + tilt * z))
        delta = self.huber_delta if self.n_obs >= 15 else 0.50
        w = 1.0 if resid <= delta else delta / max(resid, 1e-12)
        a = np.array([1.0, z], dtype=np.float64)
        self.H += w * np.outer(a, a)
        self.b += w * a * diff
        self.n_obs += 1


@dataclass
class ChannelCalibrator:
    """Online 3D offset + tilt calibrator for one channel relative to a reference."""
    x_rls: AxisRLS
    y_rls: AxisRLS
    dz_sum: float = 0.0
    dz_n: int = 0

    @property
    def dz(self) -> float:
        return self.dz_sum / self.dz_n if self.dz_n > 0 else 0.0

    def transform_location(self, loc: Location) -> Location:
        return Location(
            loc.x + self.x_rls.predict(loc.z),
            loc.y + self.y_rls.predict(loc.z),
            loc.z + self.dz,
        )

    def gate_xy(self, z: float) -> float:
        sig = math.hypot(self.x_rls.pred_std(z), self.y_rls.pred_std(z))
        return min(1.0, max(0.25, 3.0 * sig + 0.15))

    def update(self, ref_loc: Location, raw_loc: Location) -> None:
        self.x_rls.update(ref_loc.z, ref_loc.x - raw_loc.x)
        self.y_rls.update(ref_loc.z, ref_loc.y - raw_loc.y)
        dz_i = ref_loc.z - raw_loc.z
        if abs(dz_i) <= 0.15:
            self.dz_sum += dz_i
            self.dz_n += 1


class GeometryCalibrator:
    """
    Multi-channel online geometry calibrator.
    Aligns all channels into the reference channel's 3D coordinate frame.
    """

    def __init__(
        self,
        channel_freqs_hz: Dict[str, int],
        xml_path: Optional[str] = None,
        ref_group: Optional[str] = None,
        xml_prior_std_m: float = 0.05,
        blind_prior_std_m: float = 1.0,
    ) -> None:
        self.channel_freqs_hz = dict(channel_freqs_hz)
        self.ref_group = ref_group or self._choose_ref_group(channel_freqs_hz)
        ref_khz = self.channel_freqs_hz[self.ref_group] // 1000

        xml_offsets = load_xml_offsets(xml_path) if xml_path else {}
        self.used_xml = bool(xml_offsets)

        self.cals: Dict[str, ChannelCalibrator] = {}
        for g, fhz in self.channel_freqs_hz.items():
            if g == self.ref_group:
                continue
            fkhz = fhz // 1000
            if xml_offsets and ref_khz in xml_offsets and fkhz in xml_offsets:
                dx0 = xml_offsets[fkhz][0] - xml_offsets[ref_khz][0]
                dy0 = xml_offsets[fkhz][1] - xml_offsets[ref_khz][1]
                std0 = xml_prior_std_m
            else:
                dx0, dy0 = 0.0, 0.0
                std0 = blind_prior_std_m
            self.cals[g] = ChannelCalibrator(
                x_rls=AxisRLS(prior_offset=dx0, offset_prior_std=std0),
                y_rls=AxisRLS(prior_offset=dy0, offset_prior_std=std0),
            )

    @staticmethod
    def _choose_ref_group(channel_freqs_hz: Dict[str, int]) -> str:
        """Prefer 120 kHz (high recall across fish and plankton), else median frequency."""
        for g, fhz in channel_freqs_hz.items():
            if fhz // 1000 == 120:
                return g
        ordered = sorted(channel_freqs_hz.items(), key=lambda kv: kv[1])
        return ordered[len(ordered) // 2][0]

    def apply(self, dets: Dict[str, List[Detection]]) -> None:
        """Populate each detection's calibrated 3D location in-place."""
        for g, dlist in dets.items():
            cal = self.cals.get(g)
            for d in dlist:
                raw = d.raw_location()
                d.loc = cal.transform_location(raw) if cal is not None else raw

    def update(
        self,
        dets: Dict[str, List[Detection]],
        min_score: float = 25.0,
        max_sig_6db: float = 1.0,
        z_tol: float = 0.12,
    ) -> None:
        """Update online calibrators from clean single-target matches to the reference channel."""
        def is_cal_cand(d: Detection) -> bool:
            return d.score >= min_score and np.isfinite(d.sig_6db) and d.sig_6db <= max_sig_6db

        ref_dets = [d for d in dets.get(self.ref_group, []) if is_cal_cand(d)]
        if not ref_dets:
            return
        ref_locs = [d.raw_location() for d in ref_dets]
        xa = np.array([l.x for l in ref_locs])
        ya = np.array([l.y for l in ref_locs])
        za = np.array([l.z for l in ref_locs])

        for g, cal in self.cals.items():
            cand = [d for d in dets.get(g, []) if is_cal_cand(d)]
            if not cand:
                continue
            raw_locs = [d.raw_location() for d in cand]
            cal_locs = [cal.transform_location(l) for l in raw_locs]
            xc = np.array([l.x for l in cal_locs])
            yc = np.array([l.y for l in cal_locs])
            zc = np.array([l.z for l in cal_locs])

            dz_mat = np.abs(za[:, None] - zc[None, :])
            dxy_mat = np.hypot(xa[:, None] - xc[None, :], ya[:, None] - yc[None, :])
            gates = np.array([cal.gate_xy(float(zi)) for zi in za])
            valid = (dz_mat <= z_tol) & (dxy_mat <= gates[:, None])
            cost = np.where(valid, dz_mat + 0.25 * dxy_mat, 1e6 + dz_mat + dxy_mat)
            ri, cj = linear_sum_assignment(cost)
            for i, j in zip(ri, cj):
                if valid[i, j]:
                    cal.update(ref_locs[i], raw_locs[j])

    def summary(self) -> str:
        ref_khz = self.channel_freqs_hz[self.ref_group] // 1000
        mode = "XML-initialized + online refinement" if self.used_xml else "blind online self-calibration"
        lines = [f"Geometry calibration ({mode}, ref={self.ref_group} [{ref_khz}kHz]):"]
        for g, cal in self.cals.items():
            fkhz = self.channel_freqs_hz[g] // 1000
            dx, dth = cal.x_rls.params()
            dy, dph = cal.y_rls.params()
            lines.append(
                f"  {g:12s} ({fkhz:3d}kHz, n={cal.x_rls.n_obs:4d}): "
                f"offset=({dx:+.3f}, {dy:+.3f})m  tilt=({math.degrees(dth):+5.2f}°, {math.degrees(dph):+5.2f}°)  "
                f"dz={cal.dz*100:+4.1f}cm"
            )
        return "\n".join(lines)
