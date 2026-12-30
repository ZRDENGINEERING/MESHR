"""
mesh/build.py
=============
`mesh` command core: computation points for one 2D area.

  1  base grid      square cells of `cell_size`, rotated to `angle` (azimuth of a
                    grid axis, degrees clockwise from north), cell centres inside
                    the perimeter
  2  breakline rows for each breakline, a pair of points every `cell_size` along
                    it, half a cell either side, so a cell face lies on the line;
                    the geometry's SA/2D connections come first (kind = structure):
                    RAS stops if a cell lies on both sides of one, so no other point is
                    kept near its line (structure_zone) and its own points never move
  2b transition    a breakline finer than the base cell size gets rows either side
                    at double its size, then double again, until the next step would
                    reach the base size (50 ft streams, 200 ft base: one row of
                    100 ft cells each side), so cell size never more than doubles
                    from one cell to the next
  3  perimeter row  points half a cell inside the perimeter, every `cell_size`,
                    so edge cells are whole cells, not cut-off corners
  4  refine         polygons with their own cell size (and angle) get their own
                    grid; the base grid covers the rest
  5  thin           sets are added in priority order (breakline rows by priority,
                    perimeter row, transition rows, refine grids, base grid); a point
                    closer than `min_spacing` x its own cell size to one already kept
                    is dropped

Each point keeps the cell size of the set it came from; steps 6-7 and the checks
measure faces and cells against it (a face against the smaller of its two cells).

  6  over 8 faces   RAS allows at most 8 faces per cell: a larger offending cell gets
                    an extra point at its centroid, a smaller one loses its point,
                    repeated until none are left

  7  short faces    (zero_short) every face under zero_short x cell size is made
                    zero length: one of the four points around it is moved onto the
                    circle through the other three, so the cells meet in one corner;
                    then step 6 again; with rounds > 1 zeroing and repair alternate
                    until a repair round changes nothing (MESH over8_rounds, 1 = once)

RAS collapses faces shorter than its "Min Face Length Ratio" (0.05) x cell size
when it builds the mesh, so the over-8 repair and `qa` don't count them as faces.

Each breakline uses its own `cell_size` (from its table) when set.

RAS builds the cells from these points (Voronoi), so faces fall halfway
between neighbouring points.
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon


def grid_points(poly, cs, az):
    """Cell centres of a square grid rotated to azimuth az, inside poly."""
    a = np.radians(az)
    u = np.array([np.sin(a), np.cos(a)])          # grid axis along the azimuth
    v = np.array([np.cos(a), -np.sin(a)])         # the other axis
    c = np.array(poly.centroid.coords[0])
    xy = np.asarray(poly.exterior.coords) - c
    pu, pv = xy @ u, xy @ v
    i = np.arange(np.floor(pu.min() / cs), np.ceil(pu.max() / cs) + 1)
    j = np.arange(np.floor(pv.min() / cs), np.ceil(pv.max() / cs) + 1)
    I, J = np.meshgrid(i + 0.5, j + 0.5)
    pts = c + I.ravel()[:, None] * cs * u + J.ravel()[:, None] * cs * v
    return pts[shapely.contains_xy(poly, pts[:, 0], pts[:, 1])]


def line_rows(lines, cs, full=False):
    """Point pairs half a cell either side of each line, one pair per cell along it.
    full: pairs never further apart than cs (else the nearest whole number of cells)."""
    out = []
    for l in lines:
        L = l.length
        if L <= 0:
            continue
        n = max(1, int(np.ceil(L / cs - 1e-6) if full else round(L / cs)))
        s = (np.arange(n) + 0.5) * (L / n)
        p = shapely.get_coordinates(shapely.line_interpolate_point(l, s))
        d = min(cs / 4, L / (2 * n))
        a = shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s - d, 0, L)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d, 0, L)))
        t = b - a
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        out.append(p + nrm * cs / 2)
        out.append(p - nrm * cs / 2)
    return np.vstack(out) if out else np.zeros((0, 2))


def structure_zone(lines, cs):
    """Where no other point may be, so that every part of a structure line lies between its
    own pairs of points: half a cell either side, and round each end the distance from the
    end to its last pair."""
    ends = [shapely.Point(l.coords[k]).buffer(0.71 * cs) for l in lines for k in (0, -1)]
    return shapely.union_all([l.buffer(0.5 * cs) for l in lines] + ends)


def offset_rows(lines, spacing, offset):
    """Points `offset` either side of each line, one pair every `spacing` along it."""
    out = []
    for l in lines:
        L = l.length
        if L <= 0:
            continue
        n = max(1, int(round(L / spacing)))
        s = (np.arange(n) + 0.5) * (L / n)
        p = shapely.get_coordinates(shapely.line_interpolate_point(l, s))
        d = min(spacing / 4, L / (2 * n))
        a = shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s - d, 0, L)))
        b = shapely.get_coordinates(shapely.line_interpolate_point(l, np.clip(s + d, 0, L)))
        t = b - a
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-12)[:, None]
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        out.append(p + nrm * offset)
        out.append(p - nrm * offset)
    return np.vstack(out) if out else np.zeros((0, 2))


def transition_rows(lines, c, cs):
    """Rows either side of lines meshed at c < cs: cell size doubles each row
    (2c, 4c, ...) while it stays under cs. -> [(points, cell size)]."""
    out, edge, s = [], c, c                 # the breakline's own cells reach c either side
    while 2 * s < cs:
        s *= 2
        out.append((offset_rows(lines, s, edge + s / 2), s))
        edge += s
    return out


def perimeter_row(poly, cs):
    """Points every cell half a cell inside the perimeter."""
    inner = poly.buffer(-cs / 2, join_style="mitre")
    rings = [g.exterior for g in getattr(inner, "geoms", [inner]) if not g.is_empty]
    return line_rows_on(rings, cs)


def line_rows_on(lines, cs):
    """Points along lines (no offset), one per cell."""
    out = []
    for l in lines:
        n = max(1, int(round(l.length / cs)))
        s = (np.arange(n) + 0.5) * (l.length / n)
        out.append(shapely.get_coordinates(shapely.line_interpolate_point(l, s)))
    return np.vstack(out) if out else np.zeros((0, 2))


def thin(sets, min_d=None):
    """sets: [(label, Nx2, min_d, cell size)] in priority order -> (points, labels, sizes).
    Greedy: a point is dropped if a kept point (earlier set, or earlier in its own set)
    is within its set's min_d."""
    from scipy.spatial import cKDTree
    kept, labs, sizes = np.zeros((0, 2)), [], []
    for item in sets:
        lab, P = item[0], item[1]
        min_d = item[2] if len(item) > 2 else min_d
        size = item[3] if len(item) > 3 else np.nan
        if not len(P):
            continue
        if len(kept):
            d, _ = cKDTree(kept).query(P, distance_upper_bound=min_d)
            P = P[~np.isfinite(d) | (d >= min_d)]
        # within the set: grid hash, keep first-come
        cell = {}
        keep = np.zeros(len(P), bool)
        for k, (x, y) in enumerate(P):
            gx, gy = int(np.floor(x / min_d)), int(np.floor(y / min_d))
            ok = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for q in cell.get((gx + dx, gy + dy), ()):
                        if (q[0] - x) ** 2 + (q[1] - y) ** 2 < min_d * min_d:
                            ok = False
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                keep[k] = True
                cell.setdefault((gx, gy), []).append((x, y))
        P = P[keep]
        kept = np.vstack([kept, P])
        labs += [lab] * len(P)
        sizes += [size] * len(P)
    return kept, np.array(labs), np.array(sizes, float)


def build(poly, line_sets, cs, az, min_spacing, refine=(), zero_short=0.05, merge_ratio=0.05, rounds=1):
    """-> (points, labels, cell size per point).
    line_sets: [(label, [LineString], cell size or None)] in priority order; lines are
    clipped to the area; None = cs.
    refine: [(Polygon, cell size, angle or None)] in priority order: their own grid
    inside them (angle None = az); the base grid covers the rest.
    Order of precedence: line sets, perimeter row, refine grids (refine polygons, then
    flow zones), base grid."""
    sets, trans, zones = [], [], []
    for lab, lines, lcs in line_sets:
        c = float(lcs or cs)
        inside = poly.buffer(-0.25 * c)
        ln = [g for l in lines for g in getattr(l.intersection(poly), "geoms", [l.intersection(poly)])
              if g.geom_type == "LineString" and g.length > 0]
        struct = lab == "structure"
        P = line_rows(ln, c, full=struct)
        if len(P):
            P = P[shapely.contains_xy(inside, P[:, 0], P[:, 1])]
        # structure pairs stay whole at bends, where the inner points come close together
        sets.append((lab, P, (0.25 if struct else min_spacing) * c, c))
        if struct and ln:
            zones.append(structure_zone(ln, c))
        for T, s in transition_rows(ln, c, cs):
            ins = poly.buffer(-0.5 * s)
            if len(T):
                T = T[shapely.contains_xy(ins, T[:, 0], T[:, 1])]
            trans.append(("transition", T, min_spacing * s, s))
    sets.append(("perimeter", perimeter_row(poly, cs), min_spacing * cs, cs))
    sets += sorted(trans, key=lambda t: t[3])           # finer rows first
    taken = None
    for rpoly, rcs, raz in refine:
        r = rpoly.intersection(poly.buffer(-0.5 * float(rcs)))
        if taken is not None:
            r = r.difference(taken)
        for part in getattr(r, "geoms", [r]):
            if part.geom_type == "Polygon" and not part.is_empty:
                sets.append(("refine", grid_points(part, float(rcs), az if raz is None else float(raz)),
                             min_spacing * float(rcs), float(rcs)))
        taken = rpoly if taken is None else taken.union(rpoly)
    base = poly.buffer(-0.5 * cs)
    if taken is not None:
        base = base.difference(taken)
    for part in getattr(base, "geoms", [base]):
        if part.geom_type == "Polygon" and not part.is_empty:
            sets.append(("base", grid_points(part, cs, az), min_spacing * cs, cs))
    zone = shapely.union_all(zones) if zones else None
    if zone is not None:
        shapely.prepare(zone)
        sets = [s if s[0] == "structure" or not len(s[1]) else
                (s[0], s[1][~shapely.contains_xy(zone, s[1][:, 0], s[1][:, 1])], *s[2:]) for s in sets]
    pts, lab, size = thin(sets)
    pts, lab, size, n_add, n_drop = fix_over8(pts, lab, size, poly, merge_ratio, zone=zone)
    build.fixed = (n_add, n_drop)
    build.zeroed = (0, 0)
    build.rounds = 0
    if zero_short:
        # zeroing can push cells back over 8 faces, and the repair can leave new short
        # faces: alternate until a repair round changes nothing (at most `rounds`)
        n_zero_all = 0
        build.rounds = 0
        for _ in range(rounds):
            build.rounds += 1
            pts, n_zero, n_left = zero_short_faces(pts, lab, size, zero_short)
            n_zero_all += n_zero
            pts, lab, size, a2, d2 = fix_over8(pts, lab, size, poly, merge_ratio, zone=zone)
            n_add, n_drop = n_add + a2, n_drop + d2
            if not a2 and not d2:
                break
        build.fixed = (n_add, n_drop)
        build.zeroed = (n_zero_all, n_left)
    return pts, np.asarray(lab).astype(str), size


def _circumcenters(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    d = 2 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    d = np.where(np.abs(d) < 1e-12, np.nan, d)
    A2, B2, C2 = (a ** 2).sum(1), (b ** 2).sum(1), (c ** 2).sum(1)
    ux = (A2 * (b[:, 1] - c[:, 1]) + B2 * (c[:, 1] - a[:, 1]) + C2 * (a[:, 1] - b[:, 1])) / d
    uy = (A2 * (c[:, 0] - b[:, 0]) + B2 * (a[:, 0] - c[:, 0]) + C2 * (b[:, 0] - a[:, 0])) / d
    return np.column_stack([ux, uy])


def zero_short_faces(pts, lab, cs, short=0.05, max_move=0.25, passes=10):
    """cs: cell size, one value or one per point (a face is measured against the
    smaller of its two cells). Make every face shorter than short x cs zero length. A short face between cells A
    and B means the four points A, B, C, D around it lie almost on one circle; one of
    them is moved onto the circle through the other three, so the four cells meet in
    one corner. The point moved is the one needing the smallest move (at most
    max_move x cs); perimeter and structure points never move; repair and transition points move
    first, then grid points, breakline points last (moving them pulls faces off the line). Repeated until no short
    face is left or nothing changes. -> (points, faces zeroed, short faces left)."""
    from scipy.spatial import Delaunay
    pts = pts.copy()
    lab = np.asarray(lab)
    sz = np.broadcast_to(np.asarray(cs, float), (len(pts),)).copy()
    fixed = np.isin(lab, ("perimeter", "structure"))
    # which point moves first: repair / transition points, then grid points, breakline points last
    rank = np.where(np.isin(lab, ("fix", "transition")), 0, np.where(np.isin(lab, ("base", "refine")), 1, 2))
    done, left = 0, 0
    for _ in range(passes):
        tri = Delaunay(pts)
        T, N = tri.simplices, tri.neighbors
        cc = _circumcenters(pts, T)
        moved = np.zeros(len(pts), bool)
        n_pass, left = 0, 0
        for t in range(len(T)):
            for e in range(3):
                u = N[t, e]
                if u < t:                      # each interior edge once (-1: hull edge)
                    continue
                A, B, C = T[t, (e + 1) % 3], T[t, (e + 2) % 3], T[t, e]
                L = np.hypot(*(cc[t] - cc[u]))
                if not (1e-6 < L < short * min(sz[A], sz[B])):
                    continue
                left += 1
                D = [v for v in T[u] if v != A and v != B][0]
                quad = (A, B, C, D)
                if moved[list(quad)].any():
                    continue
                best = None
                for Pk in quad:
                    if fixed[Pk]:
                        continue
                    o = [q for q in quad if q != Pk]
                    c = _circumcenters(pts, np.array([o]))[0]
                    if not np.isfinite(c).all():
                        continue
                    r = np.hypot(*(pts[o[0]] - c))
                    v = pts[Pk] - c
                    dv = np.hypot(*v)
                    if dv == 0:
                        continue
                    move = abs(dv - r)
                    if move > max_move * sz[Pk]:
                        continue
                    key = (rank[Pk], move)
                    if best is None or key < best[0]:
                        best = (key, Pk, c + v / dv * r)
                if best is not None:
                    pts[best[1]] = best[2]
                    moved[list(quad)] = True
                    n_pass += 1
        done += n_pass
        if not n_pass or not left:
            break
    return pts, done, left


def fix_over8(pts, lab, cs, poly, merge_ratio=0.05, max_faces=8, passes=6, zone=None):
    """cs: cell size per point (or one value); zone: where no point may be added. -> (points, labels, sizes, added, removed)."""
    sz = np.broadcast_to(np.asarray(cs, float), (len(pts),)).copy()
    return _fix_over8(pts, lab, sz, poly, merge_ratio, max_faces, passes, zone)


def _fix_over8(pts, lab, sz, poly, merge_ratio, max_faces, passes, zone=None):
    """RAS allows at most 8 faces per cell. Cells with more (faces under merge_ratio x cs
    not counted: RAS merges them) are repaired: a large cell (area over cs^2) gets a new
    point at its centroid, splitting it; a smaller one loses its point (perimeter and
    structure points are kept), so its neighbours take it over. Repeated until none are left.
    -> (points, labels, points added, points removed)."""
    from scipy.spatial import Voronoi
    lab = np.asarray(lab, dtype=object)
    added = removed = 0
    for _ in range(passes):
        vor = Voronoi(pts)
        rp, rv = vor.ridge_points, np.array(vor.ridge_vertices)
        fin = (rv >= 0).all(1)
        L = np.zeros(len(rv))
        V = vor.vertices
        L[fin] = np.hypot(*(V[rv[fin, 0]] - V[rv[fin, 1]]).T)
        real = fin & (L >= merge_ratio * np.minimum(sz[rp[:, 0]], sz[rp[:, 1]]))
        faces = np.bincount(rp[real].ravel(), minlength=len(pts))
        bad = np.nonzero(faces > max_faces)[0]
        if not len(bad):
            break
        add, drop = [], set()
        for i in bad:
            reg = vor.regions[vor.point_region[i]]
            if not reg or -1 in reg:
                continue
            P = V[reg]
            x, y = P[:, 0], P[:, 1]
            x1, y1 = np.roll(x, -1), np.roll(y, -1)
            cr = x * y1 - x1 * y
            A = cr.sum() / 2
            if abs(A) > sz[i] * sz[i]:
                c = np.array([((x + x1) * cr).sum(), ((y + y1) * cr).sum()]) / (6 * A)
                if poly.contains(shapely.points(c)) and (zone is None or not zone.contains(shapely.points(c))):
                    add.append((c, sz[i]))
            elif lab[i] not in ("perimeter", "structure"):
                drop.add(i)
        if not add and not drop:
            break
        keep = np.ones(len(pts), bool)
        keep[list(drop)] = False
        pts, lab, sz = pts[keep], lab[keep], sz[keep]
        if add:
            pts = np.vstack([pts, np.array([a[0] for a in add])])
            lab = np.concatenate([lab, np.array(["fix"] * len(add), dtype=object)])
            sz = np.concatenate([sz, [a[1] for a in add]])
        added += len(add)
        removed += len(drop)
    return pts, lab, sz, added, removed


def qa(pts, cs, merge_ratio=0.05, poly=None, target=0.05, mask=None, base=None):
    """The cells RAS will build from the points (Voronoi). Interior cells only (with
    poly: cells within one cell of the perimeter are left out, RAS clips those).
    Faces of zero length (four cells meeting in one corner) are not faces.
    -> over8: cells with more than 8 faces RAS keeps (faces under merge_ratio x cs
    collapse); short: faces under target x cs; short_collapsed: of those, under
    merge_ratio x cs (RAS collapses them); short_kept: the rest (RAS keeps them).
    cs: cell size, one value or one per point (a face against the smaller of its two
    cells); base: the area's cell size for the perimeter band (default max of cs).
    mask: only these points' cells (and faces between two of them)."""
    from scipy.spatial import Voronoi
    vor = Voronoi(pts)
    rp, rv = vor.ridge_points, np.array(vor.ridge_vertices)
    fin = (rv >= 0).all(1)
    L = np.full(len(rv), np.nan)
    V = vor.vertices
    L[fin] = np.hypot(*(V[rv[fin, 0]] - V[rv[fin, 1]]).T)
    sz = np.broadcast_to(np.asarray(cs, float), (len(pts),))
    fs = np.minimum(sz[rp[:, 0]], sz[rp[:, 1]])     # each face against its smaller cell
    base = float(np.nanmax(sz)) if base is None else base
    face = fin & (L >= 0.01)                        # zero length: not a face
    kept = face & (L >= merge_ratio * fs)
    faces = np.bincount(rp[kept].ravel(), minlength=len(pts))
    bad = np.zeros(len(pts), bool)
    bad[rp[~fin].ravel()] = True                    # cells reaching infinity (outer edge)
    interior = ~bad
    if poly is not None:
        d = shapely.distance(poly.exterior, shapely.points(pts))
        interior &= d > base
    if mask is not None:
        interior &= mask
    inner = interior[rp[:, 0]] & interior[rp[:, 1]]
    short = face & inner & (L < target * fs)
    collapsed = short & (L < merge_ratio * fs)
    return dict(points=len(pts), over8=int(((faces > 8) & interior).sum()), over8_mask=(faces > 8) & interior,
                short=int(short.sum()), short_collapsed=int(collapsed.sum()),
                short_kept=int((short & ~collapsed).sum()),
                min_kept=float(np.nanmin(L[kept & inner])) if (kept & inner).any() else float("nan"))


def cells(pts, poly):
    """The cells RAS builds from the points: Voronoi polygons clipped to the area.
    -> list of (point index, Polygon), in point order."""
    v = shapely.voronoi_polygons(shapely.MultiPoint(pts), extend_to=poly.buffer(poly.length))
    polys = np.array(list(v.geoms), dtype=object)
    tree = shapely.STRtree(polys)
    pi, ci = tree.query(shapely.points(pts), predicate="within")      # each point lies in exactly one cell
    owner = np.empty(len(pts), dtype=object)
    owner[pi] = polys[ci]
    # points exactly on one circle (zeroed short faces) give cells with stacked corners,
    # which GEOS treats as invalid: make them valid before clipping, cell by cell if needed
    owner = shapely.make_valid(owner)
    area = shapely.make_valid(poly)
    try:
        clipped = shapely.intersection(owner, area)
    except shapely.errors.GEOSException:
        clipped = np.empty(len(owner), dtype=object)
        for k, c in enumerate(owner):
            if c is None:
                continue
            try:
                clipped[k] = shapely.intersection(c, area)
            except shapely.errors.GEOSException:
                clipped[k] = shapely.intersection(c.buffer(0), area, grid_size=0.01)
    return [(k, c) for k, c in enumerate(clipped) if c is not None and not c.is_empty]
