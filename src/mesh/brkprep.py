"""
mesh/brkprep.py
===============
`brkprep` command (breakline prep): road and stream centerlines -> clean breaklines.

Per source (settings in mesh/workflow.py BRKPREP):
  1  crop     lines from the source table clipped to the project AOI
              (ProjectCfg.lines_in_aoi: any SRID, Z/M dropped, project CRS)
  2  dedupe   coordinates snapped to `snap_grid`; exact and overlapping duplicates
              collapse into one line (union of the source's linework)
  3  merge    pieces joined end to end wherever only two pieces meet

Then all sources together:
  4  extend   a dangling end (touches nothing, not on the AOI edge) is extended
              straight along its last segment up to `extend_dist`; if that reaches
              another line (either source) the extension is kept
  5  break    every line is split at every crossing or touch with any line
              (roads at streams too), then pieces are merged again where only
              two pieces of the same source meet, so lines end only at junctions
              or free ends

Where a road and a stream overlap (same linework) the piece is kept as stream.
Lines with different cell_size / priority are kept apart (never merged into one
line); where they share linework, the higher-priority one keeps it.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely import STRtree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import nearest_points, unary_union


# ---------------------------------------------------------------- per source
def dedupe(lines, grid):
    """Snap to grid and union: exact / overlapping duplicates collapse, all
    crossings noded. -> list of LineStrings."""
    if not lines:
        return []
    u = shapely.union_all(MultiLineString(lines), grid_size=grid)     # every vertex and node on the grid
    return [p for p in getattr(u, "geoms", [u]) if p.geom_type == "LineString" and p.length > 0]


def _key(xy, grid):
    return (round(xy[0] / grid), round(xy[1] / grid))


def merge(lines, grid, tag=None):
    """Join pieces end to end through nodes where exactly two pieces meet.
    tag: optional list (same length); pieces only join when their tags match, but
    node degree counts every piece. -> (lines, tags)"""
    if not lines:
        return [], []
    tag = list(tag) if tag is not None else [None] * len(lines)
    ends = {}
    for i, l in enumerate(lines):
        c = l.coords
        for k in (_key(c[0], grid), _key(c[-1], grid)):
            ends.setdefault(k, []).append(i)
    used = [False] * len(lines)

    def walk(coords, t):
        while True:
            k = _key(coords[-1], grid)
            js = ends[k]
            if len(js) != 2:
                return coords
            cand = [j for j in js if not used[j]]
            if len(cand) != 1 or tag[cand[0]] != t:
                return coords
            j = cand[0]
            used[j] = True
            c = list(lines[j].coords)
            if _key(c[0], grid) != k:
                c.reverse()
            coords = coords + c[1:]

    out, out_tag = [], []
    for i in range(len(lines)):
        if used[i]:
            continue
        used[i] = True
        c = walk(list(lines[i].coords), tag[i])
        c = walk(c[::-1], tag[i])[::-1]
        out.append(LineString(c))
        out_tag.append(tag[i])
    return out, out_tag


# ---------------------------------------------------------------- all sources
def extend(lines, dist, boundary, grid):
    """Extend dangling ends along their last segment up to `dist` to the first
    line they reach. Ends on `boundary` (the AOI edge) are left alone.
    -> (lines, number of ends extended)"""
    if not lines or dist <= 0:
        return lines, 0
    tree = STRtree(lines)
    ends = {}
    for i, l in enumerate(lines):
        for k in (_key(l.coords[0], grid), _key(l.coords[-1], grid)):
            ends[k] = ends.get(k, 0) + 1
    out, n = list(lines), 0
    for i, l in enumerate(lines):
        c = list(l.coords)
        for at_end in (False, True):
            p, q = (c[-1], c[-2]) if at_end else (c[0], c[1])
            if ends[_key(p, grid)] != 1:
                continue                                    # shared end: not a dangle
            pt = Point(p)
            if boundary is not None and boundary.distance(pt) <= grid * 10:
                continue                                    # cut by the AOI crop
            near = [j for j in tree.query(pt, predicate="dwithin", distance=grid * 10) if j != i]
            if near:
                continue                                    # already touches another line
            v = np.subtract(p, q)
            L = float(np.hypot(*v))
            if L == 0:
                continue
            tip = (p[0] + v[0] / L * dist, p[1] + v[1] / L * dist)
            ray = LineString([p, tip])
            best = None
            for j in tree.query(ray, predicate="intersects"):
                if j == i:
                    continue
                x = ray.intersection(lines[j])
                for g in getattr(x, "geoms", [x]):
                    if g.is_empty:
                        continue
                    d = pt.distance(g)
                    if d > grid and (best is None or d < best[0]):
                        best = (d, g)
            if best is None:
                continue
            hit = nearest_points(pt, best[1])[1]
            if at_end:
                c.append((hit.x, hit.y))
            else:
                c.insert(0, (hit.x, hit.y))
            n += 1
        out[i] = LineString(c)
    return out, n


def break_all(by_source, grid, order):
    """Node every line against every other (all sources), keep each piece with
    the first source in `order` that holds it, then re-merge pieces of the same
    source through two-piece nodes. -> {source: [LineString]}"""
    allx = [l for s in order for l in by_source.get(s, [])]
    if not allx:
        return {s: [] for s in order}
    u = shapely.union_all(MultiLineString(allx), grid_size=grid)
    pieces = [p for p in getattr(u, "geoms", [u]) if p.geom_type == "LineString" and p.length > 0]
    src_union = {s: unary_union(by_source[s]) for s in order if by_source.get(s)}
    tags = []
    for p in pieces:
        mid = p.interpolate(0.5, normalized=True)
        d = {s: g.distance(mid) for s, g in src_union.items()}
        tags.append(min(order, key=lambda s: (d.get(s, np.inf) > grid * 10, order.index(s))))
    merged, mtags = merge(pieces, grid, tags)
    out = {s: [] for s in order}
    for l, t in zip(merged, mtags):
        out[t].append(l.simplify(0))        # drop in-line vertices left where pieces joined
    return out


def clean(by_source, boundary, grid, extend_dist, order):
    """Steps 2-5 for {source: [LineString]} (already cropped). -> ({source: lines}, stats)"""
    st = {}
    work = {}
    for s in order:
        d = dedupe(by_source.get(s, []), grid)
        m, _ = merge(d, grid)
        work[s] = m
        st[s] = dict(cropped=len(by_source.get(s, [])), merged=len(m))
    names, flat = [], []
    for s in order:
        names += [s] * len(work[s])
        flat += work[s]
    flat, n_ext = extend(flat, extend_dist, boundary, grid)
    work = {s: [l for l, n in zip(flat, names) if n == s] for s in order}
    out = break_all(work, grid, order)
    for s in order:
        st[s]["final"] = len(out[s])
    st["extended"] = n_ext
    return out, st
