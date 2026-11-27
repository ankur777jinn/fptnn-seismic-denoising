"""Prepare the open datasets required by the course (2 SEG synthetic models, 2D/3D land/marine
field data) as normalised 3-D cubes (t or z, a, b), saved to data/raw/open/<name>.npy.

  overthrust : SEG/EAGE 3-D Overthrust velocity model (Zenodo 4252588, CC BY 4.0)
               -> post-stack synthetic by convolutional modelling (Gardner density, Ricker)
  salt       : SEG/EAGE 3-D Salt velocity model (SEG C3 NA velocity SEG-Y) -> same modelling
  mobil2d    : Mobil AVO Viking Graben line 12, 2-D marine pre-stack shot gathers
               -> (t, channel, shot)
  stratton3d : Stratton 3-D (South Texas), processed land volume -> (t, inline, xline)
  poland2d   : 2-D land vibroseis line 001 (Poland), pre-stack -> (t, channel, shot)   [if present]
  marine3d   : a 3-D marine post-stack volume (SEG-Y)                                   [if present]

Every cube is cropped to ~1 M samples so that all baselines run in minutes, and the crop
window is stored next to the cube (<name>.json) for reproducibility.
Usage:  python prep_open.py [names...]
"""
import json
import os
import sys

import numpy as np

ROOT = os.environ.get("OPEN_ROOT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", "open")


# ------------------------------------------------------------------ helpers
def ricker(f0, dt, n=None):
    """Ricker wavelet, peak frequency f0 (cycles per sample if dt=1)."""
    n = n or int(2.0 / (f0 * dt)) | 1
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def conv_model(v, f0=0.06):
    """Normal-incidence convolutional synthetic along axis 0 (depth samples):
    rho = 310 v^0.25 (Gardner), Z = v rho, r_k = (Z_k+1 - Z_k)/(Z_k+1 + Z_k), d = r * Ricker."""
    v = np.asarray(v, dtype=np.float64)
    z = v * 310.0 * np.maximum(v, 1.0) ** 0.25
    r = np.zeros_like(z)
    r[1:] = (z[1:] - z[:-1]) / (z[1:] + z[:-1])
    w = ricker(f0, 1.0)
    out = np.apply_along_axis(lambda tr: np.convolve(tr, w, mode="same"), 0, r)
    return out


def infer_grid(tr, dt_ms=None):
    """Trace headers without geometry: find the (n_inline, n_xline) grid whose neighbouring
    traces are most alike (smoothness of one depth slice, relative to a random shuffle)."""
    n, nt = tr.shape
    v = np.asarray(tr[:, nt // 3], dtype=np.float64)
    shuffled = np.abs(np.diff(np.random.default_rng(0).permutation(v))).mean() + 1e-12
    best = None
    for a in range(2, int(np.sqrt(n)) * 4 + 1):
        if n % a or n // a < 2:
            continue
        g = v.reshape(a, n // a)
        score = (np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()) / (2 * shuffled)
        if best is None or score < best[0]:
            best = (score, a, n // a)
    return best


def segy_cube(path, il_byte=189, xl_byte=193):
    """Read a post-stack SEG-Y into (t, inline, xline) using the trace headers (robust to
    irregular geometry: missing traces are zero)."""
    import segyio
    with segyio.open(path, ignore_geometry=True) as f:
        il = f.attributes(il_byte)[:]
        xl = f.attributes(xl_byte)[:]
        if len(np.unique(il)) < 2 or len(np.unique(xl)) < 2:   # fall back to CDP x/y bytes
            il, xl = f.attributes(181)[:], f.attributes(185)[:]
        tr = f.trace.raw[:]
        dt = segyio.tools.dt(f) / 1000.0
    if len(np.unique(il)) < 2 and len(np.unique(xl)) < 2:      # headers carry no geometry
        score, na, nx = infer_grid(tr)
        if score > 0.5:
            raise ValueError(f"{path}: no usable grid in trace order (score {score:.2f})")
        cube = np.ascontiguousarray(tr.reshape(na, nx, tr.shape[1]).transpose(2, 0, 1), dtype=np.float32)
        return cube, {"dt_ms": dt, "n_inline": na, "n_xline": nx, "grid": "inferred from trace order",
                      "grid_score": round(float(score), 3)}
    ui, ux = np.unique(il), np.unique(xl)
    cube = np.zeros((tr.shape[1], len(ui), len(ux)), dtype=np.float32)
    cube[:, np.searchsorted(ui, il), np.searchsorted(ux, xl)] = tr.T
    return cube, {"dt_ms": dt, "n_inline": len(ui), "n_xline": len(ux)}


def segy_prestack(path, nch=None):
    """Read pre-stack SEG-Y shot gathers into (t, channel, shot), keeping only shots with the
    most common number of channels."""
    import segyio
    with segyio.open(path, ignore_geometry=True) as f:
        ffid = f.attributes(segyio.TraceField.FieldRecord)[:]
        tr = f.trace.raw[:]
        dt = segyio.tools.dt(f) / 1000.0
    shots, start, counts = np.unique(ffid, return_index=True, return_counts=True)
    order = np.argsort(start)
    shots, start, counts = shots[order], start[order], counts[order]
    nch = nch or int(np.bincount(counts).argmax())
    keep = [(s, c) for s, c in zip(start, counts) if c == nch]
    cube = np.stack([tr[s:s + nch] for s, _ in keep], axis=0)      # (shot, ch, t)
    return np.transpose(cube, (2, 1, 0)).astype(np.float32), {"dt_ms": dt, "channels": nch,
                                                              "n_shots_full": len(keep)}


def largest_3d_h5(path):
    import h5py
    best = None
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            nonlocal best
            if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                if best is None or obj.size > best[1]:
                    best = (name, obj.size)
        f.visititems(visit)
        if best is None:
            raise ValueError(f"no 3-D dataset in {path}")
        return np.asarray(f[best[0]][...]), best[0]


def crop(c, shape, start=None):
    """Centre crop (or crop at `start`) to `shape` (clipped to the cube size)."""
    shape = [min(s, n) for s, n in zip(shape, c.shape)]
    start = start or [(n - s) // 2 for s, n in zip(shape, c.shape)]
    sl = tuple(slice(a, a + s) for a, s in zip(start, shape))
    return c[sl], {"crop_start": [int(a) for a in start], "crop_shape": [int(s) for s in shape]}


def save(name, cube, meta):
    cube = np.asarray(cube, dtype=np.float64)
    cube = cube / (np.abs(cube).max() + 1e-12)
    np.save(os.path.join(ROOT, f"{name}.npy"), cube.astype(np.float32))
    meta["shape"] = list(cube.shape)
    with open(os.path.join(ROOT, f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{name}: {cube.shape}  {meta}", flush=True)


# ------------------------------------------------------------------ datasets
def prep_overthrust():
    v, key = largest_3d_h5(os.path.join(ROOT, "overthrust_3D_true_model.h5"))
    ax = v.shape.index(187) if 187 in v.shape else int(np.argmin(v.shape))   # 187 depth samples
    v = np.moveaxis(v, ax, 0)
    if v.max() < 20:                               # km/s -> m/s
        v = v * 1000.0
    c, m = crop(conv_model(v), (187, 96, 64))
    save("overthrust", c, {"source": "Zenodo 4252588 overthrust_3D_true_model.h5", "h5_key": key,
                           "depth_axis_in_file": ax, "model": "conv. Gardner + Ricker f0=0.06/sample", **m})


def prep_salt():
    v, info = segy_cube(os.path.join(ROOT, "SEG_C3NA_Velocity.sgy"))
    c, m = crop(conv_model(v), (200, 96, 64))
    save("salt", c, {"source": "SEG C3 NA velocity (SEG/EAGE salt), open.source.geoscience",
                     "model": "conv. Gardner + Ricker f0=0.06/sample", **info, **m})


def prep_mobil2d():
    c, info = segy_prestack(os.path.join(ROOT, "mobil_avo_line12.segy"))
    c, m = crop(c, (384, 120, 24), start=[100, 0, 100])
    save("mobil2d", c, {"source": "Mobil AVO Viking Graben line 12, open.source.geoscience", **info, **m})


def prep_stratton3d():
    c, info = segy_cube(os.path.join(ROOT, "Stratton3D_32bit.sgy"))
    c, m = crop(c, (256, 64, 64))
    save("stratton3d", c, {"source": "Stratton 3D processed, open.source.geoscience", **info, **m})


def prep_poland2d():
    c, info = segy_prestack(os.path.join(ROOT, "Line_001.sgy"))
    c, m = crop(c, (512, 96, 24), start=[0, 0, 50])
    save("poland2d", c, {"source": "2D Vibroseis Line 001 (Poland), SEG wiki", **info, **m})


def prep_marine3d():
    """Netherlands F3 (North Sea) post-stack volume from the facies benchmark (Zenodo 3755060,
    MIT): data.zip -> data/train/train_seismic.npy, (inline, xline, time) = 401 x 701 x 255."""
    import glob
    hits = glob.glob(os.path.join(ROOT, "**", "train_seismic.npy"), recursive=True)
    if not hits:
        raise FileNotFoundError("train_seismic.npy (unzip f3_data.zip in data/raw/open)")
    v = np.load(hits[0], mmap_mode="r")
    ax = v.shape.index(255) if 255 in v.shape else int(np.argmin(v.shape))
    c = np.moveaxis(np.asarray(v, dtype=np.float32), ax, 0)
    c, m = crop(c, (255, 64, 64))
    save("marine3d", c, {"source": "Netherlands F3, facies benchmark (Zenodo 3755060, MIT) train_seismic.npy",
                         "time_axis_in_file": ax, "file_shape": list(v.shape), **m})


PREP = {"overthrust": prep_overthrust, "salt": prep_salt, "mobil2d": prep_mobil2d,
        "stratton3d": prep_stratton3d, "poland2d": prep_poland2d, "marine3d": prep_marine3d}

if __name__ == "__main__":
    names = sys.argv[1:] or list(PREP)
    for n in names:
        try:
            PREP[n]()
        except FileNotFoundError as e:
            print(f"{n}: skipped (input file missing: {e})", flush=True)
