from netCDF4 import Dataset
import xarray as xr
import numpy as np
from sys import argv
from typing import Dict, List, Optional, Tuple

from prominence import prominence
from detections import Detection


def readnetcdf(ncfile: str) -> Dict[str, xr.Dataset]:
    """
    Read pulse compressed ping data from a NetCDF file, and generate a set of detections.
    Returns an xarray with (pulse-compressed for bb) backscatter and angles.
    """
    nc_data = Dataset(ncfile)
    freqs = nc_data.variables['frequency'][:]
    res = {}
    for g in nc_data.groups.keys():
        if g == 'Environment': continue
        # Each g corresponds to one frequency (groups may be out of order)
        freq = freqs[int(g.split('_')[1])]
        d = xr.open_dataset(ncfile, engine='netcdf4', group=g)
        wbtlabel = d.attrs['channel_id']
        if 'pulse_compressed_re' in d:
            # FM data - calc mean magnitude across sectors (quadrants)
            backscatter = abs(d['pulse_compressed_re'] + d['pulse_compressed_im'] * 1j).mean(dim='sector')
            atype = 'FM'
        elif 'sv' in d:
            # CW data (no pulse comression, keep sv (should be TS, no?))
            backscatter = d['sv']
            atype = 'CV'
        else:
            raise RuntimeError(f'Neither FM nor CW data in {ncfile}/{wbtlabel}?')

        theta = d['angle_alongship']
        phi = d['angle_athwartship']

        res[g] = xr.Dataset({'backscatter': backscatter, 'theta': theta, 'phi': phi}).assign_attrs(wbtlabel=wbtlabel, pulsetype=atype, frequency=freq)

    return res

def calc_prom_arrays(channels: Dict[str, xr.Dataset]) -> None:
    """Calculate the dB backscatter and prominence arrays"""
    for g in channels.keys():
        print('Processing:', g)
        scale = 20.0 if channels[g].attrs.get('pulsetype') == 'FM' else 10.0
        db = scale * np.log10(np.maximum(channels[g]['backscatter'], 1e-12))
        channels[g]['db'] = db
        channels[g]['prominence'] = xr.DataArray(
            np.apply_along_axis(prominence, axis=1, arr=db),
            dims=["ping_time", "range"],
            coords=[channels[g]['ping_time'], channels[g]['range']])


def peak_phase_features(
    db_1d: np.ndarray,
    theta_1d: np.ndarray,
    phi_1d: np.ndarray,
    dr: float,
    peak_idx: int,
    drop_db: float = 6.0,
    max_half_m: float = 0.20,
) -> Tuple[float, float]:
    """
    Compute (sig_6db_deg, width_6db_cm) over the contiguous -6 dB interval around peak_idx.
    Ensures at least 3 samples when possible so coarse-sampled channels (e.g. 38 kHz) are handled.
    """
    n_rng = len(db_1d)
    max_hw = max(2, int(round(max_half_m / max(dr, 1e-6))))
    thr = float(db_1d[peak_idx]) - drop_db

    left = peak_idx
    l_lim = max(0, peak_idx - max_hw)
    while left > l_lim and db_1d[left - 1] >= thr:
        left -= 1

    right = peak_idx
    r_lim = min(n_rng - 1, peak_idx + max_hw)
    while right < r_lim and db_1d[right + 1] >= thr:
        right += 1

    width_cm = float((right - left + 1) * dr * 100.0)
    l_s = min(left, max(0, peak_idx - 1))
    r_s = max(right, min(n_rng - 1, peak_idx + 1))
    th = theta_1d[l_s : r_s + 1]
    ph = phi_1d[l_s : r_s + 1]
    valid = np.isfinite(th) & np.isfinite(ph)
    if int(valid.sum()) >= 2:
        sig_6db = float(np.hypot(np.std(th[valid]), np.std(ph[valid])))
    else:
        sig_6db = float("nan")
    return sig_6db, width_cm


def get_detections(
    pch: Dict[str, xr.Dataset],
    p: int,
    minprom: float = 0.0,
    maxrng: float = 999999.0,
    minrng: float = 0.0,
    max_sig_6db: Optional[float] = None,
) -> Dict[str, List[Detection]]:
    """Calculate detections using prominence threshold (minprom in dB) and attach -6 dB phase features"""
    res = {}
    for g, mych in pch.items():
        res[g] = []
        prom = np.asarray(mych['prominence'][p])
        rng = np.asarray(mych['range'])
        dr = float(np.median(np.diff(rng))) if len(rng) > 1 else 0.01
        time = mych['ping_time'][p].item()
        theta = np.asarray(mych['theta'][p])
        phi = np.asarray(mych['phi'][p])
        if 'db' in mych:
            db = np.asarray(mych['db'][p])
        else:
            scale = 20.0 if mych.attrs.get('pulsetype') == 'FM' else 10.0
            db = scale * np.log10(np.maximum(np.asarray(mych['backscatter'][p]), 1e-12))

        idx = np.where((prom > minprom) & (rng > minrng) & (rng < maxrng))[0]
        freq = int(mych.frequency)
        wbt = str(mych.wbtlabel)
        for i in idx:
            sig_6db, width_6db = peak_phase_features(db, theta, phi, dr, int(i))
            if max_sig_6db is not None and (not np.isfinite(sig_6db) or sig_6db > max_sig_6db):
                continue
            res[g].append(Detection(
                p, time, freq, float(rng[i]), float(theta[i]), float(phi[i]), float(prom[i]),
                channel=wbt, sig_6db=sig_6db, width_6db=width_6db,
            ))
    return res

def load(infile: str) -> Dict[str, xr.Dataset]:
    '''Read the NetCDF file and calculate prominence'''
    ch = readnetcdf(infile)
    calc_prom_arrays(ch)
    return ch


# ../data/D20230803-T230004.nc <- salmon plus seabed?
# Generate the NetCDF by running raw2pc.py from CRIMAC-FM-testdatapaper on D20230803-T230004.raw
# ..except that generates four outputs: pc_{1..4}, none of them matching this file.
if __name__ == '__main__':
    # read args[1]
    ch = readnetcdf(argv[1])
    calc_prom_arrays(ch)

    # compute the detections
    prange = 10  # len(ch[next(iter(ch))]['ping_time'])
    dsd = [get_detections(ch, i, minprom=20.0, minrng=6.0, maxrng=8.0) for i in range(prange)]

    # Print results
    # for dss in dsd:
    dss = dsd[7]
    for g, s in dss.items():
        print(f'{g}: "{ch[g].wbtlabel}" {int(ch[g].frequency)}kHz, type={ch[g].pulsetype} len={len(dss[g])}')
        for x in s: print(x)
