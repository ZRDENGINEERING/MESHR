"""
mesh/patch.py
=============
Computation points after a breakline edit: only the points along the changed stretch are
replaced, all others stay exactly where they are, so few cells and tables change.

Along the changed stretch:
  1  the old line's own points go (its rows lie half a cell either side of it)
  2  the new line gets a pair of points every cell, as in build.line_rows
  3  other points closer than min_spacing x cell to a new one go; next to another
     breakline or in the kept part of this one the new point goes instead
  4  holes left by the old points are filled at the spacing around them, off the breaklines
  5  a cell left with more than 8 sides becomes two, side by side along its longer way
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

from mesh.build import line_rows

SAME = 0.01         # a line that moved less than this did not change
ROW = 0.75          # points within this many cells of a line belong to its rows
HOLE = 0.9          # a spot this many cells from every point is a hole; in a square grid it is 0.71 at most


def _stretches(line, other):
    """Parts of line that are not on other."""
    d = line.difference(other.buffer(SAME))
    if d.is_empty:
        return []
    d = shapely.line_merge(d) if d.geom_type == "MultiLineString" else d
    return [g for g in getattr(d, "geoms", [d]) if g.length > 10 * SAME]


def _near(lines, xy, dist):
    if not lines:
        return np.zeros(len(xy), bool)
    lines = shapely.MultiLineString(lines)
    shapely.prepare(lines)
    return shapely.dwithin(lines, shapely.points(xy), dist)


def _pairs(old, new):
    """(old line, new line) for each edited breakline; None = there is none. Lines that
    kept their shape and cell size are left out, whatever their name."""
    same = lambda b: (np.round(b["xy"], 2).tobytes(), b["near"])
    a, b = ({same(x) for x in old}, {same(x) for x in new})

    def named(lines, other):
        out = {}
        for x in lines:
            if same(x) not in other:
                k = sum(1 for n, _ in out if n == x["name"])
                out[x["name"], k] = x
        return out

    was, now = named(old, b), named(new, a)
    return [(was.get(k), now.get(k)) for k in [*now, *(k for k in was if k not in now)]]


def _untouched(pieces, pts, ref, dist):
    """The pieces around which no point has moved from ref: their edit is not in the points."""
    if not pieces:
        return []
    zones = shapely.union_all(shapely.buffer(pieces, dist))
    out = []
    for z in getattr(zones, "geoms", [zones]):
        shapely.prepare(z)
        here, there = (x[shapely.contains_xy(z, *x.T)] for x in (pts, ref))
        if len(here) == len(there) and np.allclose(here[np.lexsort(here.round(2).T)], there[np.lexsort(there.round(2).T)],
                                                   rtol=0, atol=SAME):
            out += [p for p in pieces if z.intersects(p)]
    return out


def move_points(points, old, new, default, poly, ref=None, min_spacing=0.6):
    """points: computation points; old, new: breaklines as in RasGeom.breaklines; default:
    cell size of a breakline without its own; poly: perimeter; ref: points that fit `old`,
    where given only stretches whose points are still the same as in ref are changed.
    -> (points, [(name, points removed, points added along the line, points added in holes)])"""
    from scipy.spatial import cKDTree
    line = lambda b: LineString(b["xy"])
    pts, report = np.asarray(points, float), []
    ref = pts if ref is None else np.asarray(ref, float)
    for a, b in _pairs(old, new):
        la, lb = a and line(a), b and line(b)
        cs, size = float((b or a)["near"] or default), float((a or b)["near"] or default)
        whole = not (a and b) or cs != size
        gone = ([la] if whole else _stretches(la, lb)) if a else []
        came = ([lb] if whole else _stretches(lb, la)) if b else []
        todo = _untouched(gone + came, pts, ref, ROW * max(cs, size))
        gone, came = [x for x in gone if any(x is t for t in todo)], [x for x in came if any(x is t for t in todo)]
        if not gone and not came:
            continue
        others = [line(x) for x in new if x is not b]
        stay = lb.difference(shapely.union_all(came).buffer(SAME)) if b else shapely.LineString()
        stay = [g for g in getattr(stay, "geoms", [stay]) if g.length > cs]
        fixed = _near(others, pts, ROW * cs)
        drop = _near(gone, pts, ROW * size) & ~fixed
        fixed |= _near(stay, pts, ROW * cs) & ~drop
        add = line_rows(came, cs) if came else np.zeros((0, 2))
        add = add[shapely.contains_xy(poly.buffer(-cs / 4), *add.T)] if len(add) else add
        least = min_spacing * cs
        if len(add) and (fixed & ~drop).any():
            add = add[cKDTree(pts[fixed & ~drop]).query(add)[0] >= least]
        if len(add):                                    # sharp bends bring the rows together
            keep = []
            for i in range(len(add)):
                if all(np.hypot(*(add[i] - add[j])) >= least for j in keep):
                    keep.append(i)
            add = add[keep].round(2)
            drop |= ~fixed & (cKDTree(add).query(pts)[0] < least)
        if drop.any() or len(add):
            left = np.vstack([pts[~drop], add])
            rows = [(line(x), float(x["near"] or default)) for x in new]
            fill = _fill(left, pts, pts[drop], rows, poly)
            pts = np.vstack([left, fill])
            report.append(((b or a)["name"], int(drop.sum()), len(add), len(fill)))
    return pts, report


def _fill(pts, before, gone, rows, poly):
    """New points for the holes where the points `gone` were: at the center of each spot
    too far from every point for the spacing the points around it had `before`.
    rows: [(breakline, cell size)], whose own rows must stay the nearest points."""
    from scipy.spatial import Voronoi, cKDTree
    none = np.zeros((0, 2))
    if not len(gone):
        return none
    tree = cKDTree(before)
    d = tree.query(before, k=5)[0]
    space = d[:, 1:].mean(1)                            # mean distance to the four nearest points
    size = lambda xy: np.median(space[tree.query(xy, k=8)[1]], axis=1)
    reach = 1.5 * size(gone)
    zone = shapely.union_all(shapely.buffer(shapely.points(gone), reach))
    around = zone.buffer(4 * reach.max())
    shapely.prepare(zone)
    lines = [(l, c) for l, c in rows if l.intersects(around)]
    here = pts[shapely.contains_xy(around, *pts.T)]
    added = none
    for _ in range(50):
        all_ = np.vstack([here, added])
        if len(all_) < 4:
            break
        base = all_.mean(0)
        at = Voronoi(all_ - base).vertices + base
        at = at[shapely.contains_xy(zone, *at.T)]
        if not len(at):
            break
        h = size(at)
        r = cKDTree(all_).query(at)[0]
        spot = shapely.points(at)
        ok = (r > HOLE * h) & shapely.contains(poly, spot) & (shapely.distance(poly.exterior, spot) > h / 2)
        for l, c in lines:
            ok &= shapely.distance(l, spot) >= ROW * c
        new = []
        for i in np.argsort(-r / h):                    # widest first, not two in the same hole
            if ok[i] and all(np.hypot(*(at[i] - q)) > HOLE * h[i] for q in new):
                new.append(at[i])
        if not new:
            break
        added = np.vstack([added, np.round(new, 2)])
    return added


def update(mesh, points, perimeter, ratio, keep=None, rounds=8):
    """The stored mesh patched for `points`, splitting cells with too many sides.
    -> (mesh, rebuilt cells, points, cells split)."""
    from core.ras_mesh import MeshError, patch
    split = 0
    for _ in range(rounds):
        try:
            m, redone = patch(mesh, points, perimeter, ratio, keep=keep)
            return m, redone, points, split
        except MeshError as e:
            if not e.crowded:
                raise
            last = e
            split += len(e.crowded)
            points = _split(points, e.crowded)
    raise last


def _split(points, crowded):
    """Two points instead of one in each crowded cell; crowded: {point number: outline}."""
    new = []
    for ring in crowded.values():
        box = shapely.get_coordinates(shapely.Polygon(ring).minimum_rotated_rectangle)[:4]
        way = max(box[1] - box[0], box[2] - box[1], key=lambda v: np.hypot(*v))
        mid = np.array(shapely.Polygon(ring).centroid.coords[0])
        new += [mid - way / 4, mid + way / 4]
    return np.vstack([np.delete(points, list(crowded), 0), np.round(new, 2)])


def fit_sides(points, perimeter, ratio, rounds=8):
    """Points for a mesh RAS builds: cells with too many sides are split, because RAS drops
    the whole mesh over one of them. -> (points, cells split, crowded cells left)."""
    from core.ras_mesh import crowded, whole
    split = 0
    for _ in range(rounds):
        many = crowded(whole(points, perimeter, ratio))
        if not many:
            break
        split += len(many)
        points = _split(points, many)
    else:
        many = crowded(whole(points, perimeter, ratio))
    return points, split, len(many)
