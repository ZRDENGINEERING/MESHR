"""
mesh/check.py
=============
Checks on the cells RAS will build from the points, where the interior check
(`build.qa`) doesn't look. Interior cells over 8 faces (from qa) are flagged
`over8` in the same column. Checks only: nothing is moved. Each flagged cell
gets its reasons in the `issue` column of the cells table.

  perimeter  cells within one cell of the perimeter, clipped to it (as RAS
             clips them). Faces = shared edges with neighbouring cells (under
             Min Face Length Ratio x cell size not counted, RAS collapses
             them) + one face per stretch of perimeter the cell touches.
               over8        more than 8 faces
               small        clipped to under `small` x a full cell's area (its own
                            cell size)
               split        the perimeter cuts the cell in two or more pieces
               near         point outside the perimeter or within Min Face
                            Length Ratio x cell size of it
  breaklines each breakline is sampled every quarter of its cell size; at each
             sample, the distance to the nearest cell face. Length where that
             is over `off` x the breakline's cell size = the line runs through
             cells instead of along faces.
               breakline    cells holding such samples
               structure    the same, along a bridge or other SA/2D connection
  refine     cells within one cell (the larger of the two sizes) of a refine
             polygon or flow zone edge, inside the area.
               jump         a neighbour more than `jump` x this cell's size
                            (square root of area: 2 = cells doubling, as the
                            transition rows step)
               (their over-8 and short-face counts are part of the interior
               counts; reported here separately)
"""
from __future__ import annotations

import numpy as np
import shapely


def _poly_parts(c):
    return [q for q in getattr(c, "geoms", [c]) if q is not None and q.geom_type == "Polygon" and not q.is_empty]


def _shared(a, b):
    """Length of the edge two cell boundaries share (0 if GEOS can't tell)."""
    try:
        return shapely.intersection(a, b).length
    except shapely.errors.GEOSException:
        try:
            return shapely.intersection(a, b.buffer(0.01)).length
        except shapely.errors.GEOSException:
            return 0.0


def check(pts, cells, cs, poly, merge_ratio=0.05, line_sets=(), refine=(),
          small=0.25, off=0.1, jump=2.5):
    """pts: points; cells: [(point index, clipped cell)] from build.cells.
    cs: cell size per point (or one value); the perimeter band is one base cell (max).
    line_sets: [(name, [LineString], cell size or None)]; refine: [(Polygon, cell size, angle)].
    -> (report dict, issues: list of str per point ('' = none))."""
    from scipy.spatial import Delaunay, cKDTree
    n = len(pts)
    sz = np.broadcast_to(np.asarray(cs, float), (n,))
    cs = float(np.nanmax(sz))
    issues = [[] for _ in range(n)]
    cell = np.empty(n, dtype=object)
    for k, c in cells:
        cell[k] = c
    area = np.array([c.area if c is not None else 0.0 for c in cell])

    # neighbours (Delaunay edges = Voronoi faces)
    tri = Delaunay(pts)
    T = tri.simplices
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)

    # ------------------------------------------------ perimeter band
    d_per = shapely.distance(poly.exterior, shapely.points(pts))
    band = d_per <= cs
    rep = dict(per_cells=int(band.sum()))
    inside = shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
    near = band & (~inside | (d_per < merge_ratio * sz))
    for i in np.nonzero(near)[0]:
        issues[i].append("near")
    split = np.array([band[i] and cell[i] is not None and len(_poly_parts(cell[i])) > 1 for i in range(n)])
    for i in np.nonzero(split)[0]:
        issues[i].append("split")
    sm = band & (area > 0) & (area < small * sz * sz)
    for i in np.nonzero(sm)[0]:
        issues[i].append("small")

    # faces of band cells: shared edges with neighbours
    eb = E[band[E[:, 0]] | band[E[:, 1]]]
    eb = eb[[cell[a] is not None and cell[b] is not None for a, b in eb]]
    bnd = np.empty(n, dtype=object)
    idx = np.unique(eb)
    bnd[idx] = shapely.boundary(np.array(list(cell[idx]), dtype=object))
    L = np.zeros(len(eb))
    if len(eb):
        A, B = np.array(list(bnd[eb[:, 0]]), dtype=object), np.array(list(bnd[eb[:, 1]]), dtype=object)
        try:
            L = shapely.length(shapely.intersection(A, B, grid_size=0.01))
        except shapely.errors.GEOSException:
            L = np.array([_shared(a, b) for a, b in zip(A, B)])
    faces = np.zeros(n, int)
    keep = L >= merge_ratio * np.minimum(sz[eb[:, 0]], sz[eb[:, 1]]) if len(eb) else np.zeros(0, bool)
    np.add.at(faces, eb[keep, 0], 1)
    np.add.at(faces, eb[keep, 1], 1)
    # one face per stretch of perimeter
    ring = poly.exterior.buffer(0.01)
    bi = np.nonzero(band & np.array([c is not None for c in cell]))[0]
    if len(bi):
        on = shapely.intersection(np.array(list(shapely.boundary(np.array(list(cell[bi]), dtype=object))),
                                           dtype=object), ring)
        for i, g in zip(bi, on):
            if g is None or g.is_empty:
                continue
            ls = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "LineString" and not q.is_empty]
            if not ls:
                continue
            m = ls[0] if len(ls) == 1 else shapely.line_merge(shapely.unary_union(ls))
            faces[i] += sum(1 for q in getattr(m, "geoms", [m]) if q.geom_type == "LineString" and q.length >= 1.0)
    o8 = band & (faces > 8)
    for i in np.nonzero(o8)[0]:
        issues[i].append("over8")
    rep.update(per_over8=int(o8.sum()), per_small=int(sm.sum()), per_split=int(split.sum()),
               per_near=int(near.sum()))

    # ------------------------------------------------ breaklines on faces
    tree = cKDTree(pts)
    rep["brk"] = []
    for name, lines, lcs in line_sets:
        c = float(lcs or cs)
        S = []
        for l in lines:
            x = l.intersection(poly)
            for p in getattr(x, "geoms", [x]):
                if p.geom_type != "LineString" or p.length <= 0:
                    continue
                k = max(1, int(np.ceil(p.length / (c / 4))))
                S.append(shapely.get_coordinates(shapely.line_interpolate_point(p, np.linspace(0, p.length, k + 1))))
        if not S:
            continue
        S = np.vstack(S)
        step = c / 4
        d, j = tree.query(S, k=6)
        p1 = pts[j[:, 0]]
        dd = np.full(len(S), np.inf)
        for q in range(1, j.shape[1]):
            pk = pts[j[:, q]]
            sep = np.hypot(*(pk - p1).T)
            dd = np.minimum(dd, (d[:, q] ** 2 - d[:, 0] ** 2) / (2 * np.maximum(sep, 1e-9)))
        bad = dd > off * c
        why = "structure" if name == "structure" else "breakline"
        for i in np.unique(j[bad, 0]):
            if why not in issues[i]:
                issues[i].append(why)
        rep["brk"].append((name, float(len(S) * step), float(bad.sum() * step), off * c))

    # ------------------------------------------------ refine / flow zone edges
    edges = []
    for rp, rcs, _ in refine:
        e = rp.boundary.intersection(poly)
        if not e.is_empty:
            edges.append((e, max(float(rcs), cs)))
    redge = np.zeros(n, bool)
    for e, w in edges:
        redge |= shapely.distance(e, shapely.points(pts)) <= w
    redge &= ~band
    rep["ref_cells"] = int(redge.sum())
    jmp = np.zeros(n, bool)
    if redge.any():
        er = E[redge[E[:, 0]] | redge[E[:, 1]]]
        a0, a1 = area[er[:, 0]], area[er[:, 1]]
        ok = (a0 > 0) & (a1 > 0)
        j2 = jump * jump                               # size ratio -> area ratio
        big = ok & ((a0 > j2 * a1) | (a1 > j2 * a0))
        small_side = np.where(a0[big] < a1[big], er[big, 0], er[big, 1])
        jmp[small_side] = True
        for i in np.nonzero(jmp)[0]:
            issues[i].append("jump")
    rep["ref_jump"] = int(jmp.sum())
    rep["ref_mask"] = redge
    return rep, [",".join(x) for x in issues]
