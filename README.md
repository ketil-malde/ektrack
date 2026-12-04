# ektrack

Multi-frequency single-target detection and 3D tracking for broadband (FM) and narrowband (CW) Simrad EK80 gridded NetCDF echosounder data.

## Pipeline Overview

1. **Detection (`src/netcdf2dets.py`, `src/prominence.py`)**:
   - Reads gridded NetCDF files (mapping `frequency_<i>` groups by index so out-of-order groups are handled safely).
   - Computes backscatter in **dB** (`20 * log10(mean(|y_sector|))` for pulse-compressed FM data; `10 * log10(sv)` for CW data) and extracts peaks using topological prominence (`minprom` in dB).
   - Computes split-beam phase consistency **`sig_6db`** (combined alongship/athwartship angle standard deviation in degrees over the contiguous `-6 dB` peak interval) and **`width_6db`** (`-6 dB` echo width in cm) for each candidate detection.

2. **Online Inter-Transducer Geometry Calibration (`src/geometry.py`)**:
   - Aligns all frequency channels into a common 3D frame (default reference: `120 kHz` if present, else median frequency) by estimating per-channel horizontal/vertical offsets $(\Delta x, \Delta y, \Delta z)$ and small beam-axis tilts $(\delta\theta, \delta\phi)$ via Huber-weighted online Recursive Least Squares (RLS):
     $$x_{\text{ref}} - x_{\text{ch}} \approx \Delta x + \delta\theta \cdot z, \qquad y_{\text{ref}} - y_{\text{ch}} \approx \Delta y + \delta\phi \cdot z$$
   - Only clean single targets (`sig_6db <= max_sig_6db`, `score >= 25 dB`) update the calibrator.
   - If an LSSS `HorizontalTransducerOffsets_*.xml` file is supplied via `--offsets`, its horizontal offsets initialize the prior mean with a tight prior (`0.05 m`) while tilts and `dz` are refined online; otherwise calibration starts from zero and self-calibrates automatically.

3. **3D Cross-Frequency Clustering (`src/detections.py`)**:
   - Groups detections from the same target across frequencies using Hungarian assignment (`linear_sum_assignment`) in calibrated 3D $(x, y, z)$ space.

4. **Two-Stage Phase-Aware Tracking (`src/track.py`)**:
   - **Stage 1 (Clean targets):** 1-to-1 Hungarian matching between active tracks and clean single-target clusters (`median(sig_6db) <= max_sig_6db`), using velocity prediction and updating exponentially smoothed velocity.
   - **Stage 2 (Merged / crossing targets):** Many-to-one matching for remaining unmatched tracks against moderate-jitter merged clusters (`max_sig_6db < sig_6db <= 3.5°`), capped at `max_consecutive_merged = 4` pings and guarded against large lateral jumps (`dz <= 0.35 m`, `dxy <= 0.50 m`). Velocity is frozen during merged pings so crossings do not corrupt trajectories.
   - **Initiation & split linking:** Unmatched clean clusters initiate new tracks and record `parent_track_id` if spawning near a recently merged track. Strong multi-frequency merged echoes may initiate a merged track so passive unresolved scatterers are still followed as one object.

## Usage

### Run Tracker (CSV output to stdout, calibration summary to stderr)

```bash
python3 src/main.py <input.nc> \
  --pings 0:500 \
  --minrng 3.0 --maxrng 25.0 \
  --minprom 20.0 --max-sig-6db 1.0 \
  --offsets path/to/HorizontalTransducerOffsets.xml
```

- Omit `--offsets` to self-calibrate transducer geometry blindly from the data.
- Pass `--no-calibrate` to disable geometry correction.

Output columns (`#track parent ping range freq score sig_6db merged x y z`):
- `track` / `parent`: Track ID and optional parent track ID if split from a recently merged track.
- `score`: Peak prominence in dB.
- `sig_6db`: Combined split-beam angle std (deg) over the `-6 dB` peak interval.
- `merged`: `0` for clean single-target update, `1` for Stage 2 merged/bridged update.
- `x`, `y`, `z`: Calibrated 3D coordinates (meters) in the reference transducer frame.

### Generate Diagnostic Plots

```bash
python3 src/plot_tracks.py <input.nc> \
  --pings 0:150 \
  --minrng 3.0 --maxrng 25.0 \
  --minprom 20.0 --max-sig-6db 1.0 \
  --outdir plots/
```

Saves `<prefix>_overview.png` (echogram with top tracks, top-down `(x, y)` trajectories, and track kinematics) and `<prefix>_profiles.png` (3D position, prominence, and `sig_6db` stability along representative tracks). Add `--show` to view interactively or `--offsets <xml>` to initialize from an LSSS XML file.

## Module Structure

- `src/main.py` — CLI entry point for tracking and CSV export.
- `src/plot_tracks.py` — CLI tool for diagnostic echogram, trajectory, and stability plots.
- `src/netcdf2dets.py` — NetCDF loader, dB prominence calculation, and `-6 dB` phase feature extraction.
- `src/prominence.py` — 1D topological prominence (SciPy `find_peaks`, with legacy implementation retained for reference).
- `src/geometry.py` — Online Huber-RLS inter-transducer offset/tilt calibration and LSSS XML parser.
- `src/detections.py` — `Location`, `Detection`, 3D cross-frequency clustering, and phase-cleanliness helper.
- `src/track.py` — `Track` state/velocity/summary and two-stage clean/merged tracker (`track1`).
- `korona/raw2tracks.py` — KoronaScript tracking baseline.
