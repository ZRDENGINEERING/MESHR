"""
mesh/flow.py
============
`flow` command: base grid rotation from the RAS terrain.

Flow runs down the slope, across the contours. The base grid is square, so a
grid rotated 90 degrees is the same grid: flow down the valley (floodplain) and
flow off the side slopes toward the channel call for the same grid. Each terrain
cell contributes its slope direction weighted by its steepness (the same weight
contour lines would give: they bunch up where it's steep), averaged modulo 90
degrees (angle x4, sum of unit vectors, result /4), so the floodplain and the
side slopes agree instead of cancelling.

  1  terrain   the geometry's terrain .tif files (highest priority first) read
               at `terrain_cell` over the 2D area (a coarse, averaged read: this
               is the smoothing of noisy ground), cells outside the perimeter
               dropped
  2  blocks    the area is split into `block_size` squares; each block's
               direction is the average of its cells
  3  smooth    each block is averaged with its 8 neighbours, `smooth_passes`
               times; blocks with no slope take their neighbours' direction
  4  merge     neighbouring blocks whose directions are within `merge_tol`
               degrees of the zone they would join become one zone with one
               rotation, so the mesh has seams only where the valley turns
  5  limit     while there are more than `max_zones` zones, the smallest is folded
               into the neighbouring zone whose direction is closest
  6  override  polygons in "_<proj_num>"."mesh_flow_zones" (if the table exists)
               replace whatever they cover: the polygon's `angle` if set,
               otherwise the average of the cells inside it

`angle` is the grid rotation: azimuth of one grid axis, degrees clockwise from
grid north, 0-90 (the other axis is +90). `coherence` (0-1) is how well the
slopes agree: near 1 = one clear grid direction, near 0 = none.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box


# ---------------------------------------------------------------- read
def terrain_samples(tifs, area, cell):
    """Terrain read at `cell` over the area's bounds (highest priority first; a
    lower-priority file only fills cells still empty) -> samples
    (x, y, weight, cos 4a, sin 4a) for cells inside the area, a = slope direction,
    plus the CRS of the terrain."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    minx, miny, maxx, maxy = area.bounds
    nx, ny = int(np.ceil((maxx - minx) / cell)), int(np.ceil((maxy - miny) / cell))
    tr = from_origin(minx, maxy, cell, cell)
    z = np.full((ny, nx), np.nan)
    crs = None
    for t in tifs:
        with rasterio.open(t) as r, WarpedVRT(r, transform=tr, width=nx, height=ny,
                                             resampling=Resampling.average) as v:
            crs = crs or r.crs
            a = v.read(1, masked=True).astype(float).filled(np.nan)
        z = np.where(np.isnan(z), a, z)
    gy, gx = np.gradient(z, cell)            # rows run south: d/dy (north) = -d/drow
    gy = -gy
    w = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx)                 # slope direction, math angle from +x
    inside = ~geometry_mask([area], out_shape=(ny, nx), transform=tr)
    ok = inside & np.isfinite(w) & (w > 0)
    rows, cols = np.nonzero(ok)
    x = minx + (cols + 0.5) * cell
    y = maxy - (rows + 0.5) * cell
    a4 = 4 * ang[ok]
    return (x, y, w[ok], np.cos(a4), np.sin(a4)), crs


# ---------------------------------------------------------------- directions
def to_azimuth(C, S):
    """Sums of cos/sin(4 x direction) -> grid rotation: azimuth of a grid axis,
    0-90 deg clockwise from north. Direction (math, from +x) = atan2(S, C) / 4; the
    grid axes run along and across it, so azimuth = 90 - direction, modulo 90."""
    d = 0.25 * np.degrees(np.arctan2(S, C))
    return np.mod(90.0 - d, 90.0)


def blocks(aoi, size):
    """Block grid over the AOI bounds -> (x0, y0, nx, ny)."""
    minx, miny, maxx, maxy = aoi.bounds
    nx = max(1, int(np.ceil((maxx - minx) / size)))
    ny = max(1, int(np.ceil((maxy - miny) / size)))
    return minx, miny, nx, ny


def block_sums(seg, grid, size):
    """Weighted sums per block of samples (x, y, weight, cos 4a, sin 4a)."""
    x, y, L, c, s = seg
    x0, y0, nx, ny = grid
    W = np.zeros((ny, nx)); C = np.zeros((ny, nx)); S = np.zeros((ny, nx))
    if len(x):
        i = np.clip(((y - y0) // size).astype(int), 0, ny - 1)
        j = np.clip(((x - x0) // size).astype(int), 0, nx - 1)
        np.add.at(W, (i, j), L)
        np.add.at(C, (i, j), L * c)
        np.add.at(S, (i, j), L * s)
    return W, C, S


def smooth(W, C, S, passes):
    """Average each block with its 8 neighbours (sums, so weight follows contour length)."""
    for _ in range(passes):
        Wp, Cp, Sp = (np.pad(a, 1) for a in (W, C, S))
        ny, nx = W.shape
        W2 = sum(Wp[1 + di:1 + di + ny, 1 + dj:1 + dj + nx] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        C2 = sum(Cp[1 + di:1 + di + ny, 1 + dj:1 + dj + nx] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        S2 = sum(Sp[1 + di:1 + di + ny, 1 + dj:1 + dj + nx] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        W, C, S = W2, C2, S2
    return W, C, S


def fill_empty(W, C, S):
    """Blocks with no contour after smoothing take their neighbours' direction
    (repeated until filled); if there is no contour at all, nothing changes."""
    if W.sum() == 0:
        return W, C, S
    while (W == 0).any():
        Wn, Cn, Sn = smooth(W, C, S, 1)
        empty = W == 0
        W = np.where(empty, Wn, W); C = np.where(empty, Cn, C); S = np.where(empty, Sn, S)
    return W, C, S


def axial_diff(a, b):
    """Difference between two grid rotations (0-90 deg), 0-45."""
    d = abs(a - b) % 90.0
    return min(d, 90.0 - d)


def merge_blocks(W, C, S, tol):
    """Region-grow 4-connected blocks into zones whose blocks stay within tol of the
    zone's running average. -> label array (-1 = no direction), list of (C, S, W) per zone."""
    ny, nx = W.shape
    lab = -np.ones((ny, nx), int)
    zones = []
    ang = to_azimuth(C, S)
    order = np.argsort(-W, axis=None)                    # seed from the best-supported blocks
    for flat in order:
        i, j = divmod(int(flat), nx)
        if lab[i, j] >= 0 or W[i, j] <= 0:
            continue
        z = len(zones)
        zc, zs, zw = C[i, j], S[i, j], W[i, j]
        lab[i, j] = z
        stack = [(i, j)]
        while stack:
            a, b = stack.pop()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = a + di, b + dj
                if 0 <= p < ny and 0 <= q < nx and lab[p, q] < 0 and W[p, q] > 0:
                    if axial_diff(ang[p, q], float(to_azimuth(zc, zs))) <= tol:
                        lab[p, q] = z
                        zc += C[p, q]; zs += S[p, q]; zw += W[p, q]
                        stack.append((p, q))
        zones.append((zc, zs, zw))
    return lab, zones


def limit_zones(lab, zones, max_zones):
    """Fold the smallest zone (by block count) into the touching zone with the
    closest direction until at most max_zones remain. -> (lab, zones) renumbered."""
    zones = {z: list(v) for z, v in enumerate(zones)}
    ny, nx = lab.shape
    while len(zones) > max(1, max_zones):
        sizes = {z: int((lab == z).sum()) for z in zones}
        z = min(zones, key=lambda k: (sizes[k], zones[k][2]))
        m = lab == z
        nb = set()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.zeros_like(m)
            sh[max(di, 0):ny + min(di, 0), max(dj, 0):nx + min(dj, 0)] = m[max(-di, 0):ny + min(-di, 0),
                                                                             max(-dj, 0):nx + min(-dj, 0)]
            nb |= set(np.unique(lab[sh & ~m]).tolist())
        nb.discard(-1); nb.discard(z)
        if not nb:                                     # isolated: join the closest direction anywhere
            nb = set(zones) - {z}
        a = float(to_azimuth(zones[z][0], zones[z][1]))
        t = min(nb, key=lambda k: (axial_diff(a, float(to_azimuth(zones[k][0], zones[k][1]))), -sizes[k]))
        lab[m] = t
        zones[t] = [zones[t][i] + zones[z][i] for i in range(3)]
        del zones[z]
    keys = sorted(zones)
    new = -np.ones_like(lab)
    for i, k in enumerate(keys):
        new[lab == k] = i
    return new, [tuple(zones[k]) for k in keys]


# ---------------------------------------------------------------- command core
def flow_zones(seg, aoi, size, passes, tol, overrides=(), max_zones=None):
    """seg: samples (x, y, weight, cos 4a, sin 4a) inside aoi
    -> list of dict(geom, angle, coherence, blocks, source).
    overrides: [(polygon, angle or None)] replace whatever they cover."""
    grid = blocks(aoi, size)
    x0, y0, nx, ny = grid
    W, C, S = fill_empty(*smooth(*block_sums(seg, grid, size), passes))
    lab, zones = merge_blocks(W, C, S, tol)
    if max_zones:
        lab, zones = limit_zones(lab, zones, max_zones)

    ov = []
    for poly, a in overrides:
        if a is None:
            x, y, L, c, s = seg
            m = shapely.contains_xy(poly, x, y) if len(x) else np.zeros(0, bool)
            w = L[m].sum()
            if w > 0:
                Cz, Sz = (L[m] * c[m]).sum(), (L[m] * s[m]).sum()
                ov.append((poly, float(to_azimuth(Cz, Sz)), float(np.hypot(Cz, Sz) / w)))
            else:
                ov.append((poly, None, None))
        else:
            ov.append((poly, float(a) % 90.0, None))
    ov_union = shapely.union_all([o[0] for o in ov]) if ov else None

    out = []
    for z, (zc, zs, zw) in enumerate(zones):
        cells = [box(x0 + j * size, y0 + i * size, x0 + (j + 1) * size, y0 + (i + 1) * size)
                 for i, j in zip(*np.nonzero(lab == z))]
        g = shapely.union_all(cells).intersection(aoi)
        if ov_union is not None:
            g = g.difference(ov_union)
        if g.is_empty or g.area == 0:
            continue
        out.append(dict(geom=g, angle=float(to_azimuth(zc, zs)), coherence=float(np.hypot(zc, zs) / zw),
                        blocks=len(cells), source="terrain"))
    for poly, a, ch in ov:
        g = poly.intersection(aoi)
        if not g.is_empty:
            out.append(dict(geom=g, angle=a, coherence=ch, blocks=None, source="drawn"))
    return out
