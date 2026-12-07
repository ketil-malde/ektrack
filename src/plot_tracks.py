"""
CLI diagnostic plotting tool for ektrack.

Runs single-target detection (dB prominence + -6 dB phase consistency),
online inter-transducer geometry calibration, 3D cross-frequency clustering,
and two-stage clean/merged tracking on a NetCDF slice, then saves:
  1) <prefix>_overview.png : echogram with top tracks, (x, y) trajectories, and kinematics
  2) <prefix>_profiles.png : 3D position, prominence (dB), and sig_6db (deg) along individual tracks
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import netCDF4
import numpy as np
from scipy.signal import find_peaks

from detections import Detection, avgloc, cluster_det
from geometry import GeometryCalibrator
from netcdf2dets import peak_phase_features
from track import Track, track1


def load_slice_and_detect(
    nc_path: str,
    p_start: int,
    p_end: int,
    min_range: float,
    max_range: float,
    min_prom_db: float,
) -> Tuple[Dict[str, dict], Dict[str, List[List[Detection]]]]:
    """
    Load only the requested ping and range slice from a gridded NetCDF file
    and compute dB prominence peaks + -6 dB phase features per channel.
    """
    ds = netCDF4.Dataset(nc_path)
    freqs = ds.variables["frequency"][:]
    gnames = sorted(
        [g for g in ds.groups.keys() if g != "Environment"],
        key=lambda g: int(g.split("_")[1]),
    )

    ch_info: Dict[str, dict] = {}
    dets_by_ch: Dict[str, List[List[Detection]]] = {}

    for gname in gnames:
        g = ds.groups[gname]
        fidx = int(gname.split("_")[1])
        freq_hz = int(round(float(freqs[fidx])))
        cid = str(g.getncattr("channel_id")) if "channel_id" in g.ncattrs() else gname

        rng_all = np.asarray(g.variables["range"][:], dtype=np.float64)
        rmask = (rng_all >= min_range) & (rng_all <= max_range)
        r_idx = np.where(rmask)[0]
        if len(r_idx) == 0:
            continue
        r0, r1 = int(r_idx[0]), int(r_idx[-1]) + 1
        ranges = rng_all[r0:r1]
        dr = float(np.median(np.diff(ranges))) if len(ranges) > 1 else 0.01

        n_total = len(g.dimensions["ping_time"])
        p0 = min(p_start, n_total)
        p1 = min(p_end, n_total)

        if "pulse_compressed_re" in g.variables:
            re = np.asarray(g.variables["pulse_compressed_re"][p0:p1, :, r0:r1], dtype=np.float32)
            im = np.asarray(g.variables["pulse_compressed_im"][p0:p1, :, r0:r1], dtype=np.float32)
            mag = np.abs(re + 1j * im).mean(axis=1)
            db = 20.0 * np.log10(np.maximum(mag, 1e-12))
        elif "sv" in g.variables:
            sv = np.asarray(g.variables["sv"][p0:p1, r0:r1], dtype=np.float32)
            db = 10.0 * np.log10(np.maximum(sv, 1e-12))
        else:
            continue

        theta = np.asarray(g.variables["angle_alongship"][p0:p1, r0:r1], dtype=np.float32)
        phi = np.asarray(g.variables["angle_athwartship"][p0:p1, r0:r1], dtype=np.float32)
        ptime = np.asarray(g.variables["ping_time"][p0:p1])

        ch_info[gname] = {
            "group": gname,
            "channel_id": cid,
            "freq_hz": freq_hz,
            "ranges": ranges,
            "dr": dr,
            "db": db,
            "ping_time": ptime,
        }

        ping_lists: List[List[Detection]] = []
        for lp in range(p1 - p0):
            peaks, props = find_peaks(db[lp], prominence=min_prom_db)
            proms = props["prominences"]
            dlist: List[Detection] = []
            t_ns = int(ptime[lp])
            for idx, sc in zip(peaks, proms):
                sig_6db, width_6db = peak_phase_features(db[lp], theta[lp], phi[lp], dr, int(idx))
                dlist.append(Detection(
                    p0 + lp,
                    t_ns,
                    freq_hz,
                    float(ranges[idx]),
                    float(theta[lp, idx]),
                    float(phi[lp, idx]),
                    float(sc),
                    channel=cid,
                    sig_6db=sig_6db,
                    width_6db=width_6db,
                ))
            ping_lists.append(dlist)
        dets_by_ch[gname] = ping_lists

    ds.close()
    return ch_info, dets_by_ch


def run_tracking(
    ch_info: Dict[str, dict],
    dets_by_ch: Dict[str, List[List[Detection]]],
    offsets_xml: Optional[str] = None,
    calibrate: bool = True,
    max_sig_6db: float = 1.0,
    max_age: float = 3.1,
) -> Tuple[List[Track], Optional[GeometryCalibrator]]:
    ch_freqs = {g: info["freq_hz"] for g, info in ch_info.items()}
    calibrator: Optional[GeometryCalibrator] = None
    if calibrate and len(ch_freqs) > 1:
        calibrator = GeometryCalibrator(ch_freqs, xml_path=offsets_xml)

    first_info = next(iter(ch_info.values()))
    n_pings = len(first_info["ping_time"])
    tracks: List[Track] = []
    old_tracks: List[Track] = []

    for lp in range(n_pings):
        ping_dets = {g: dets_by_ch[g][lp] for g in ch_info}
        if calibrator is not None:
            calibrator.apply(ping_dets)
            calibrator.update(ping_dets, min_score=25.0, max_sig_6db=max_sig_6db)

        dtime = float(first_info["ping_time"][lp]) / 1e9
        active: List[Track] = []
        for t in tracks:
            if dtime - t.last()[0].time / 1e9 > max_age:
                old_tracks.append(t)
            else:
                active.append(t)
        tracks = active

        acc = cluster_det(ping_dets)
        tracks = track1(tracks, acc, max_sig_6db=max_sig_6db)

    return tracks + old_tracks, calibrator


def extract_track_series(t: Track):
    pings, times, xs, ys, zs, proms, sigs, merged = [], [], [], [], [], [], [], []
    for dc, m in zip(t.detections, t.merged_flags):
        loc = avgloc([d.location() for d in dc])
        pings.append(dc[0].pingno)
        times.append(dc[0].time / 1e9)
        xs.append(loc.x)
        ys.append(loc.y)
        zs.append(loc.z)
        proms.append(float(np.max([d.score for d in dc])))
        sv = [d.sig_6db for d in dc if np.isfinite(d.sig_6db)]
        sigs.append(float(np.median(sv)) if sv else np.nan)
        merged.append(bool(m))
    return (
        np.array(pings),
        np.array(times) - times[0],
        np.array(xs),
        np.array(ys),
        np.array(zs),
        np.array(proms),
        np.array(sigs),
        np.array(merged),
    )


def track_kinematics(t: Track) -> dict:
    pings, ts, xs, ys, zs, proms, sigs, merged = extract_track_series(t)
    dt = np.diff(ts)
    dx, dy, dz = np.diff(xs), np.diff(ys), np.diff(zs)
    valid = dt > 0
    step_speed = (
        np.sqrt(dx[valid] ** 2 + dy[valid] ** 2 + dz[valid] ** 2) / dt[valid]
        if valid.any()
        else np.array([0.0])
    )
    return {
        "n": len(pings),
        "med_z": float(np.median(zs)),
        "std_pos": float(np.sqrt(np.var(xs) + np.var(ys) + np.var(zs))),
        "net_disp": float(np.sqrt((xs[-1] - xs[0]) ** 2 + (ys[-1] - ys[0]) ** 2 + (zs[-1] - zs[0]) ** 2)),
        "med_speed": float(np.median(step_speed)),
        "med_prom": float(np.median(proms)),
        "iqr_prom": float(np.percentile(proms, 75) - np.percentile(proms, 25)),
        "med_sig": float(np.nanmedian(sigs)),
        "iqr_sig": float(np.nanpercentile(sigs, 75) - np.nanpercentile(sigs, 25)),
        "frac_clean": float(np.mean(~merged)),
    }


def make_plots(
    ch_info: Dict[str, dict],
    all_tracks: List[Track],
    p_start: int,
    bg_freq_khz: int,
    min_len: int,
    min_prom: float,
    max_sig_6db: float,
    outdir: str,
    prefix: str,
    show: bool,
    sort_by: str = "length",
) -> None:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Pick background echogram channel
    bg_cands = [c for c in ch_info.values() if c["freq_hz"] // 1000 == bg_freq_khz]
    bg_ch = bg_cands[0] if bg_cands else next(iter(ch_info.values()))

    cand_tracks = [t for t in all_tracks if len(t.detections) >= min_len]
    cand_kins = [(t, track_kinematics(t)) for t in cand_tracks]
    if sort_by == "strength":
        cand_kins.sort(key=lambda tk: tk[1]["med_prom"], reverse=True)
    else:
        cand_kins.sort(key=lambda tk: tk[1]["n"], reverse=True)
    kins = cand_kins[:20]

    print(f"Tracks: {len(all_tracks)} total, {len(cand_tracks)} with >= {min_len} pings (sorted by {sort_by})")
    if kins:
        print(f"{'ID':>4s} | {'N':>4s} | {'Clean%':>6s} | {'MedZ':>6s} | {'StdPos':>6s} | {'NetDisp':>7s} | {'MedSpd':>7s} | {'Prom(IQR)':>11s} | {'Sig6(IQR)':>11s}")
        print("-" * 83)
        for t, k in kins:
            print(
                f"{t.track_id:4d} | {k['n']:4d} | {100*k['frac_clean']:5.1f}% | {k['med_z']:5.2f}m | "
                f"{k['std_pos']:5.2f}m | {k['net_disp']:6.2f}m | {k['med_speed']:5.2f}m/s | "
                f"{k['med_prom']:4.1f}({k['iqr_prom']:4.1f}) | {k['med_sig']:4.2f}({k['iqr_sig']:4.2f})"
            )

    os.makedirs(outdir, exist_ok=True)
    cmap_t = plt.get_cmap("tab20")

    # ---- Figure 1: Echogram + XY trajectories + kinematics scatter ----
    fig = plt.figure(figsize=(14, 9.5), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.30, wspace=0.25)

    ax_echo = fig.add_subplot(gs[0, :])
    db = bg_ch["db"]
    vmin, vmax = np.percentile(db, 20), np.percentile(db, 99.7)
    ax_echo.imshow(
        db.T,
        aspect="auto",
        origin="lower",
        extent=[p_start, p_start + db.shape[0], bg_ch["ranges"][0], bg_ch["ranges"][-1]],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    for idx, (t, k) in enumerate(kins[:15]):
        pings, _, _, _, zs, _, _, merged = extract_track_series(t)
        col = cmap_t(idx % 20)
        lbl = f"T{t.track_id} (n={k['n']}, {k['med_prom']:.0f}dB, z={k['med_z']:.1f}m)"
        ax_echo.plot(pings, zs, "-", color=col, lw=1.8, alpha=0.92, label=lbl)
        if merged.any():
            ax_echo.scatter(pings[merged], zs[merged], marker="x", color="red", s=22, linewidths=1.2, zorder=5)
    rank_label = "Strongest" if sort_by == "strength" else "Longest"
    ax_echo.set_title(f"{prefix} ({bg_ch['freq_hz']//1000} kHz): Top {min(15, len(kins))} {rank_label} Tracks (n >= {min_len}, red × = merged)")
    ax_echo.set_xlabel("Ping number")
    ax_echo.set_ylabel("Range (m)")
    if kins:
        ax_echo.legend(loc="best", ncol=3, fontsize=7.5, framealpha=0.82)

    ax_xy = fig.add_subplot(gs[1, 0])
    for idx, (t, k) in enumerate(kins[:8]):
        _, _, xs, ys, _, _, _, _ = extract_track_series(t)
        col = cmap_t(idx % 20)
        ax_xy.plot(xs, ys, "-", color=col, lw=1.5, alpha=0.85, label=f"T{t.track_id} (z={k['med_z']:.1f}m, v={k['med_speed']:.2f}m/s)")
        ax_xy.scatter(xs[0], ys[0], color=col, marker="o", s=35, edgecolor="k", zorder=5)
        ax_xy.scatter(xs[-1], ys[-1], color=col, marker="^", s=45, edgecolor="k", zorder=5)
    ax_xy.set_title("Top-Down (x, y) Trajectories (○=start, △=end)")
    ax_xy.set_xlabel("Alongship x (m)")
    ax_xy.set_ylabel("Athwartship y (m)")
    ax_xy.grid(True, alpha=0.3)
    ax_xy.axis("equal")
    if kins:
        ax_xy.legend(fontsize=7.5, loc="best", framealpha=0.85)

    ax_kin = fig.add_subplot(gs[1, 1])
    t10 = [t for t in all_tracks if len(t.detections) >= max(5, min(10, min_len))]
    k10 = [track_kinematics(t) for t in t10]
    if k10:
        sc = ax_kin.scatter(
            [k["std_pos"] for k in k10],
            [k["med_speed"] for k in k10],
            c=[k["med_z"] for k in k10],
            s=[min(180, 1.5 * k["n"]) for k in k10],
            cmap="plasma",
            alpha=0.8,
            edgecolor="k",
            linewidth=0.5,
        )
        cbar = fig.colorbar(sc, ax=ax_kin)
        cbar.set_label("Median range z (m)")
        for t, k in kins[:6]:
            ax_kin.annotate(f"T{t.track_id}", (k["std_pos"], k["med_speed"]), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    ax_kin.set_title("Track Kinematics (size = track length)")
    ax_kin.set_xlabel("3D Position Std Dev (m)  [low = stationary]")
    ax_kin.set_ylabel("Median Step Speed (m/s)")
    ax_kin.grid(True, alpha=0.3)

    p1 = os.path.join(outdir, f"{prefix}_overview.png")
    fig.savefig(p1, bbox_inches="tight")
    print(f"Saved {p1}")

    # ---- Figure 2: Individual Track Profiles (up to 4 tracks) ----
    if kins:
        if sort_by == "strength":
            chosen = [(f"Strongest #{i+1}", t, k) for i, (t, k) in enumerate(kins[:4])]
        else:
            chosen = []
            low_motion = min(kins, key=lambda tk: tk[1]["std_pos"])
            chosen.append(("Lowest Motion", low_motion[0], low_motion[1]))
            others = [tk for tk in kins if tk[0].track_id != low_motion[0].track_id]
            others.sort(key=lambda tk: tk[1]["net_disp"], reverse=True)
            for idx, (t, k) in enumerate(others[:3]):
                chosen.append((f"Moving #{idx+1}", t, k))

        fig2, axes = plt.subplots(3, len(chosen), figsize=(4.2 * len(chosen), 8.5), dpi=130, sharex="col")
        if len(chosen) == 1:
            axes = axes[:, None]

        for col_i, (tag, t, k) in enumerate(chosen):
            pings, _, xs, ys, zs, proms, sigs, merged = extract_track_series(t)
            clean = ~merged

            ax0 = axes[0, col_i]
            ax0.plot(pings, zs - np.median(zs), "k-", lw=1.2, label="z - med(z)")
            ax0.plot(pings, xs - np.median(xs), color="tab:blue", lw=1.1, label="x - med(x)")
            ax0.plot(pings, ys - np.median(ys), color="tab:orange", lw=1.1, label="y - med(y)")
            if merged.any():
                ax0.scatter(pings[merged], zs[merged] - np.median(zs), color="red", marker="x", s=28, zorder=5, label="merged")
            ax0.set_title(f"{tag}\nT{t.track_id} (n={k['n']}, z={k['med_z']:.1f}m, v={k['med_speed']:.2f}m/s)", fontsize=9.5)
            if col_i == 0:
                ax0.set_ylabel("Centered 3D pos (m)")
                ax0.legend(fontsize=7, loc="best")
            ax0.grid(True, alpha=0.3)

            ax1 = axes[1, col_i]
            ax1.plot(pings, proms, "-", color="tab:green", lw=1.2, alpha=0.8)
            ax1.scatter(pings[clean], proms[clean], color="tab:green", s=12)
            if merged.any():
                ax1.scatter(pings[merged], proms[merged], color="red", marker="x", s=28)
            ax1.axhline(min_prom, color="gray", ls="--", lw=0.8)
            if col_i == 0:
                ax1.set_ylabel("Cluster Max Prominence (dB)")
            ax1.set_ylim(max(0, min_prom - 5), max(65, float(np.nanmax(proms)) + 5))
            ax1.grid(True, alpha=0.3)

            ax2 = axes[2, col_i]
            ax2.plot(pings, sigs, "-", color="tab:purple", lw=1.1, alpha=0.8)
            ax2.scatter(pings[clean], sigs[clean], color="tab:purple", s=12)
            if merged.any():
                ax2.scatter(pings[merged], sigs[merged], color="red", marker="x", s=28)
            ax2.axhline(max_sig_6db, color="red", ls="--", lw=1.0)
            ax2.set_ylim(0, min(8.0, max(2.5, float(np.nanpercentile(sigs, 95)) + 0.5)))
            if col_i == 0:
                ax2.set_ylabel("Cluster Median sig_6db (°)")
            ax2.set_xlabel("Ping number")
            ax2.grid(True, alpha=0.3)

        fig2.suptitle(f"{prefix}: Position, Prominence, and sig_6db Stability Along Individual Tracks", fontsize=12, y=1.01)
        fig2.tight_layout()
        p2 = os.path.join(outdir, f"{prefix}_profiles.png")
        fig2.savefig(p2, bbox_inches="tight")
        print(f"Saved {p2}")

    if show:
        plt.show()
    plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diagnostic plots for ektrack single-target tracking")
    parser.add_argument("ncfile", help="Input gridded NetCDF file")
    parser.add_argument("--outdir", default=".", help="Directory to save output PNGs (default: .)")
    parser.add_argument("--prefix", default=None, help="Output filename prefix (default: NetCDF basename)")
    parser.add_argument("--pings", default="0:150", help="Ping range as START:END (default: 0:150)")
    parser.add_argument("--minrng", type=float, default=3.0, help="Minimum range in meters (default: 3.0)")
    parser.add_argument("--maxrng", type=float, default=25.0, help="Maximum range in meters (default: 25.0)")
    parser.add_argument("--minprom", type=float, default=20.0, help="Minimum prominence in dB (default: 20.0)")
    parser.add_argument("--max-sig-6db", type=float, default=1.0, help="Max -6 dB angle std (deg) for clean targets (default: 1.0)")
    parser.add_argument("--offsets", default=None, help="Optional LSSS HorizontalTransducerOffsets XML file")
    parser.add_argument("--no-calibrate", action="store_true", help="Disable online geometry calibration")
    parser.add_argument("--freq", type=int, default=120, help="Background echogram frequency in kHz (default: 120)")
    parser.add_argument("--min-len", type=int, default=15, help="Minimum track length (pings) to plot (default: 15)")
    parser.add_argument("--sort", choices=["length", "strength"], default="strength", help="Rank displayed tracks by 'strength' (median prominence) or 'length' (default: strength)")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    p_start, p_end = (int(x) for x in args.pings.split(":"))
    prefix = args.prefix or os.path.splitext(os.path.basename(args.ncfile))[0]

    ch_info, dets_by_ch = load_slice_and_detect(
        args.ncfile, p_start, p_end, args.minrng, args.maxrng, args.minprom
    )
    if not ch_info:
        print("No valid acoustic channels found in specified range.", file=sys.stderr)
        sys.exit(1)

    all_tracks, calibrator = run_tracking(
        ch_info,
        dets_by_ch,
        offsets_xml=args.offsets,
        calibrate=not args.no_calibrate,
        max_sig_6db=args.max_sig_6db,
    )
    if calibrator is not None:
        print(calibrator.summary())

    make_plots(
        ch_info,
        all_tracks,
        p_start=p_start,
        bg_freq_khz=args.freq,
        min_len=args.min_len,
        min_prom=args.minprom,
        max_sig_6db=args.max_sig_6db,
        outdir=args.outdir,
        prefix=prefix,
        show=args.show,
        sort_by=args.sort,
    )


if __name__ == "__main__":
    main()
