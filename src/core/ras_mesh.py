"""
core/ras_mesh.py
================
Builds the cells and faces of a 2D flow area and writes them into the geometry HDF, so
RAS does not have to build them again.

  whole()   every cell from the computation points
  patch()   only the cells an edit changes; all other cells, faces and corners of the
            stored mesh are kept exactly as they are

Method: Voronoi diagram of the points, clipped to the perimeter. The rules are our own:
  - one face per stretch of perimeter that belongs to one cell
  - a face shorter than `ratio` x the distance between its two points becomes one corner
The HDF layout was learned from geometry files RAS saved:
  - a cell's corners run counterclockwise; its face j joins corners j and j + 1
  - a face has its first cell on the left going from corner A to corner B; the normal
    points to the second cell; the length is the straight distance A to B
  - every perimeter face has a boundary cell, numbered after the real cells in face order,
    centered halfway along the face
  - around a corner, cell j lies between faces j - 1 and j, counterclockwise
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

OUT = -1                # "cell" outside the perimeter
MAX_SIDES = 8
MATCH = 1e-3            # points closer than this are the same point


@dataclass
class Mesh:
    points: np.ndarray          # computation points = centers of the real cells
    corners: np.ndarray
    ends: np.ndarray            # corner A, corner B of each face
    cells: np.ndarray           # cell left, cell right of each face; right is OUT on the perimeter
    bends: dict = field(default_factory=dict)   # face -> points between A and B


class MeshError(Exception):
    crowded = {}            # computation point number -> outline, for cells with too many sides

    def __init__(self, what, at=()):
        self.at = [tuple(np.round(p, 1).tolist()) for p in at]
        super().__init__(what + (f" at {self.at[:5]}" if self.at else ""))


# ---------------------------------------------------------------- Voronoi
def whole(points, perimeter, ratio=0.05):
    """Mesh of all points inside the perimeter ring."""
    mesh, n_vert = _raw(np.asarray(points, float), _area(perimeter))
    return _compact(_merge_short(mesh, n_vert, ratio))


def _area(perimeter):
    poly = shapely.geometry.polygon.orient(shapely.Polygon(perimeter))
    if not poly.is_valid:
        raise MeshError("the perimeter crosses itself")
    return poly


def _raw(points, poly):
    """(mesh with its short faces still in, number of corners that are not on the perimeter)."""
    from scipy.spatial import Voronoi
    base = points.mean(0)
    v = Voronoi(points - base)
    pair, rv = v.ridge_points, np.array(v.ridge_vertices)
    n_vert = len(v.vertices)
    seg = v.vertices[rv] + base
    open_ = np.flatnonzero((rv < 0).any(1))
    if len(open_):                                      # ridges that run off to infinity
        k = np.where(rv[open_, 0] < 0, rv[open_, 1], rv[open_, 0])
        p, q = points[pair[open_, 0]], points[pair[open_, 1]]
        d = (q - p) / np.hypot(*(q - p).T)[:, None]
        away = np.column_stack([-d[:, 1], d[:, 0]])
        away *= np.where((((p + q) / 2 - base) * away).sum(1) < 0, -1, 1)[:, None]
        start = v.vertices[k] + base
        seg[open_, 0], seg[open_, 1] = start, start + away * 4 * poly.length
        rv[open_, 0], rv[open_, 1] = k, -1

    lines = shapely.linestrings(seg)
    shapely.prepare(poly)
    inside = shapely.contains_properly(poly, lines) & (rv >= 0).all(1)
    edge = np.flatnonzero(~inside & shapely.intersects(poly, lines))
    ends, cells = [rv[inside]], [pair[inside]]
    extra, split = [], []                               # corners on the perimeter
    for i, part in zip(edge.tolist(), shapely.intersection(lines[edge], poly)):
        parts = [g for g in getattr(part, "geoms", [part]) if g.length > MATCH]
        if not parts:
            continue
        if len(parts) > 1:
            split.append(points[pair[i, 0]])
            continue
        c, e = np.array(parts[0].coords)[[0, -1]], []
        a, b = seg[i]
        if ((c[1] - c[0]) * (b - a)).sum() < 0:
            c = c[::-1]
        for at, end, k in zip(c, (a, b), rv[i]):
            if k >= 0 and np.hypot(*(at - end)) < MATCH:
                e.append(k)
            else:
                e.append(n_vert + len(extra))
                extra.append(at)
        ends.append([e])
        cells.append([pair[i]])
    if split:
        raise MeshError("the perimeter cuts cells in two", split)
    corners = np.vstack([v.vertices + base, *([extra] if extra else [])])
    ends, cells = np.vstack(ends).astype(int), np.vstack(cells).astype(int)
    a, b = corners[ends[:, 0]], corners[ends[:, 1]]     # first cell on the left of A -> B
    p = points[cells[:, 0]]
    right = (b[:, 0] - a[:, 0]) * (p[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, 0] - a[:, 0]) < 0
    cells[right] = cells[right][:, ::-1]
    mesh = Mesh(points, corners, ends, cells)
    _add_perimeter(mesh, poly, np.arange(n_vert, len(corners)))
    return mesh, n_vert


def _add_perimeter(m, poly, on):
    """Faces along the perimeter, between the corners `on` it."""
    ring = poly.exterior
    if len(on) < 2:
        raise MeshError("fewer than two faces reach the perimeter")
    at = shapely.line_locate_point(ring, shapely.points(m.corners[on]))
    order = np.argsort(at)
    on, at = on[order], at[order]
    touch = {k: set() for k in on.tolist()}
    for e, c in zip(m.ends.tolist(), m.cells.tolist()):
        for k in e:
            if k in touch:
                touch[k].update(c)
    xy = np.array(ring.coords)[:-1]
    turn = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    ends, cells, bends, n = [], [], {}, len(m.ends)
    for i, a in enumerate(on.tolist()):
        j = (i + 1) % len(on)
        b, s, e = int(on[j]), at[i], at[j]
        if j:
            mid, pick = xy[(turn > s + MATCH) & (turn < e - MATCH)], (s + e) / 2
        else:
            mid = np.vstack([xy[turn > s + MATCH], xy[turn < e - MATCH]])
            pick = (s + (e + ring.length - s) / 2) % ring.length
        both = sorted(touch[a] & touch[b]) or sorted(touch[a] | touch[b])
        q = np.array(ring.interpolate(pick).coords[0])
        cells.append((both[int(np.hypot(*(m.points[both] - q).T).argmin())], OUT))
        if len(mid):
            bends[n + i] = mid
        ends.append((a, b))
    m.ends, m.cells = np.vstack([m.ends, ends]), np.vstack([m.cells, cells])
    m.bends = bends


def _merge_short(m, n_vert, ratio):
    """Faces much shorter than the distance between their points become one corner."""
    a, b = m.corners[m.ends[:, 0]], m.corners[m.ends[:, 1]]
    inner = m.cells[:, 1] != OUT
    size = np.full(len(a), np.inf)
    size[inner] = np.hypot(*(m.points[m.cells[inner, 0]] - m.points[m.cells[inner, 1]]).T)
    near = np.full(len(m.corners), np.inf)              # spacing of the points at each corner
    for k in (0, 1):
        np.minimum.at(near, m.ends[inner, k], size[inner])
    size[~inner] = near[m.ends[~inner]].min(1)
    short = np.flatnonzero(np.hypot(*(a - b).T) < ratio * size)
    short = [f for f in short.tolist() if f not in m.bends]
    to = np.arange(len(m.corners))

    def root(k):
        while to[k] != k:
            k = to[k]
        return k

    groups = {}
    for f in short:
        r, s = sorted((root(m.ends[f, 0]), root(m.ends[f, 1])))
        if r != s:                                      # a corner on the perimeter stays put
            to[r] = s
    for f in short:
        for k in m.ends[f].tolist():
            groups.setdefault(root(k), set()).add(k)
    for r, g in groups.items():
        if r < n_vert:
            m.corners[r] = m.corners[list(g)].mean(0)
    m.ends = np.array([[root(x) for x in e] for e in m.ends.tolist()])
    return _drop(m, m.ends[:, 0] == m.ends[:, 1])


def _drop(m, gone):
    new = np.cumsum(~gone) - 1
    m.bends = {int(new[f]): w for f, w in m.bends.items() if not gone[f]}
    m.ends, m.cells = m.ends[~gone], m.cells[~gone]
    return m


def _compact(m):
    """Leave out corners no face uses."""
    used, idx = np.unique(m.ends, return_inverse=True)
    m.corners, m.ends = m.corners[used], idx.reshape(m.ends.shape)
    return m


# ---------------------------------------------------------------- patch
def patch(old, points, perimeter, ratio=0.05, redo=None, keep=None, rounds=12):
    """The stored mesh `old` with only the cells around changed points built again.
    redo: polygon in which every cell is built again even if its points did not move.
    keep: lines (structures) whose cells must stay as they are, because RAS needs faces that
    follow them; redo leaves them alone and an edit that reaches them is an error.
    Returns (mesh, new indexes of the rebuilt cells). Kept cells may get a new index."""
    points = np.asarray(points, float)
    n = len(points)
    to_new = _same_points(old.points, points)
    was = np.full(n, -1)
    was[to_new[to_new >= 0]] = np.flatnonzero(to_new >= 0)
    if redo is not None and redo.is_empty:
        redo = None
    spots = [old.points[to_new < 0], points[was < 0]]
    if redo is not None:
        shapely.prepare(redo)
        spots.append(points[shapely.intersects_xy(redo, *points.T)])
    spots = np.vstack(spots)
    if not len(spots):
        return old, np.empty(0, int)
    held = set() if keep is None or keep.is_empty else _on(old, keep)
    lost = sorted(i for i in held if to_new[i] < 0)
    if lost:
        raise MeshError("the edit removes points at a structure", old.points[lost])
    held = {int(to_new[i]) for i in held}

    poly = _area(perimeter)
    for size in (1, 2, None):                           # the whole area only if a window is too small
        near = (_window(old.points, spots, poly, ratio, size), _window(points, spots, poly, ratio, size))
        if None not in near:
            done = _patch(old, points, near, to_new, was, redo, held, rounds, last=size is None)
            if done:
                return done


def _window(points, spots, poly, ratio, size):
    """(mesh of the points around the spots, with the cell numbers of the whole; the cells
    that can be used), or None if the window is too small or takes in most of the area. A
    cell is as in the whole mesh if no point at all is closer to its corners than its own
    and if it does not touch the edge of the window. size None: all points."""
    from scipy.spatial import cKDTree
    if size is None:
        mesh, n_vert = _raw(points, poly)
        return _compact(_merge_short(mesh, n_vert, ratio)), None
    tree = cKDTree(points)
    reach = size * tree.query(spots, k=min(12, len(points)))[0][:, -1].max()
    away = cKDTree(spots).query(points)[0]
    if (away < 7 * reach).sum() > len(points) / 2:
        return None
    view = shapely.union_all(shapely.buffer(shapely.points(spots), 7 * reach, quad_segs=4)).intersection(poly)
    parts, shift = [], 0
    for part in getattr(view, "geoms", [view]):
        if part.geom_type != "Polygon":
            continue
        shapely.prepare(part)
        box = part.bounds
        some = np.flatnonzero((points >= box[:2]).all(1) & (points <= box[2:]).all(1))
        some = some[shapely.contains_xy(part, *points[some].T)]
        if not (away[some] < 4.5 * reach).any():
            continue
        if len(some) < 4 or part.interiors:
            return None
        try:
            m, n_vert = _raw(points[some], shapely.geometry.polygon.orient(part))
        except MeshError:
            return None
        sure = away[some] < 4.5 * reach
        for k in (0, 1):
            c = m.cells[:, k]
            f = np.flatnonzero((c != OUT) & sure[c])
            at = m.corners[m.ends[f]].reshape(-1, 2)
            own = np.hypot(*(at - np.repeat(m.points[c[f]], 2, axis=0)).T)
            if (tree.query(at)[0] < own - MATCH).any():
                return None
        f = np.flatnonzero((m.cells[:, 1] == OUT) & sure[m.cells[:, 0]])
        rim = [np.vstack([m.corners[m.ends[x, 0]], *m.bends.get(x, ()), m.corners[m.ends[x, 1]]]) for x in f.tolist()]
        if rim:
            at = np.vstack(rim + [(x[1:] + x[:-1]) / 2 for x in rim])
            if (shapely.distance(poly.exterior, shapely.points(at)) > MATCH).any():
                return None
        m = _compact(_merge_short(m, n_vert, ratio))
        parts.append((m.corners, m.ends + shift, np.where(m.cells == OUT, OUT, some[m.cells]), len(m.corners), m.bends))
        shift += len(m.corners)
    if not parts:
        return None
    corners, ends, cells = (np.vstack([p[k] for p in parts]) for k in range(3))
    bends, first = {}, 0
    for p in parts:
        bends.update({f + first: w for f, w in p[4].items()})
        first += len(p[1])
    return Mesh(points, corners, ends, cells, bends), set(np.flatnonzero(away < 3 * reach).tolist())


def _patch(old, points, near, to_new, was, redo, held, rounds, last):
    """patch() with the meshes `near` the edit before and after it. None if the change goes
    past them."""
    n = len(points)
    (before, _), (after, known) = near
    sides = np.bincount(after.cells[after.cells != OUT], minlength=n)
    over = np.flatnonzero(sides > MAX_SIDES)
    gone = -2 - np.arange(len(old.points))              # removed points keep a number of their own
    name = np.where(to_new >= 0, to_new, gone)
    r_before, r_after = _rings(before, name), _rings(after, np.arange(n))
    sig_b, sig_a = _signatures(before, r_before, name), _signatures(after, r_after, np.arange(n))
    redone = {i for i in (range(n) if known is None else known) if was[i] < 0 or sig_b.get(i) != sig_a.get(i)}
    if redo is not None:
        redone |= set(np.flatnonzero(shapely.intersects_xy(redo, *points.T)).tolist()) - held

    r_old = _rings(old, name)
    exact = {}
    at_cell = {}
    for k, r in enumerate(r_old):
        exact.setdefault(r, k)
        for c in r:
            at_cell.setdefault(c, []).append(k)
    old_cells = np.where(old.cells == OUT, OUT, name[old.cells])
    old_faces = {}
    for f, (c, d) in enumerate(old_cells.tolist()):
        old_faces.setdefault((min(c, d), max(c, d)), []).append(f)
    inside = (lambda p: False) if redo is None else (lambda p: bool(shapely.intersects_xy(redo, *p)))

    for _ in range(rounds):
        if known is not None and not redone <= known:
            return None
        if redone & held:
            raise MeshError("the edit changes cells at a structure", points[sorted(redone & held)])
        mesh, grow = _splice(old, old_cells, old_faces, r_old, exact, at_cell, after, r_after, redone, inside)
        if not grow:
            bad = check(mesh, sorted(redone))
            if not bad:
                mesh.points = points
                return mesh, np.array(sorted(redone))
            if bad & set(over.tolist()):
                many = sorted(bad & set(over.tolist()))
                e, shape = MeshError(f"cells with more than {MAX_SIDES} sides", points[many]), outlines(after, many)
                e.crowded = {c: _shape(after, *shape[c]) for c in many if c in shape}
                raise e
            grow = _neighbors(after, bad) - redone
        if not grow - redone:
            break
        redone |= grow
    if not last:
        return None
    raise MeshError("the new cells do not fit the rest of the mesh", points[sorted(redone)[:5]])


def _splice(old, old_cells, old_faces, r_old, exact, at_cell, new, r_new, redone, inside):
    """Old faces that touch a kept cell, plus new faces between rebuilt cells. Returns the
    mesh and the kept cells that have to be rebuilt too because a corner does not fit."""
    mine = np.zeros(len(new.points) + 1, bool)          # last entry: outside
    mine[list(redone)] = True
    known = old_cells >= 0
    kept = known & ~mine[np.where(known, old_cells, -1)]
    stay = np.flatnonzero(kept.any(1))
    n_old, extra, place, grow = len(old.corners), [], {}, set()

    def corner(k, pair):
        ring = r_new[k]
        keep = [c for c in ring if c >= 0 and not mine[c]]
        if keep:                                        # on the edge of the patch: must be an old corner
            need = {*pair, *keep}
            found = [q for q in at_cell.get(keep[0], ()) if need <= set(r_old[q])]
            if not found:
                grow.update(keep)
                return -1
            d = [np.hypot(*(old.corners[q] - new.corners[k])) for q in found]
            return found[int(np.argmin(d))]
        if k not in place:
            q = exact.get(ring)
            if q is not None and not inside(old.corners[q]) and not inside(new.corners[k]):
                place[k] = q                            # same cells meet here as before
            else:
                place[k] = n_old + len(extra)
                extra.append(new.corners[k])
        return place[k]

    ends, cells = [old.ends[stay]], [old_cells[stay]]
    bends = {i: old.bends[f] for i, f in enumerate(stay.tolist()) if f in old.bends}
    n = len(stay)
    c = new.cells
    for f in np.flatnonzero(mine[c[:, 0]] & (mine[c[:, 1]] | (c[:, 1] == OUT))).tolist():
        pair = tuple(c[f].tolist())
        a, b = (corner(k, pair) for k in new.ends[f].tolist())
        if a == b:
            continue
        for g in old_faces.get((min(pair), max(pair)), ()) if pair[1] != OUT else ():
            if {a, b} == set(old.ends[g].tolist()) and g in old.bends:
                bends[n] = old.bends[g] if old.ends[g, 0] == a else old.bends[g][::-1]
        if f in new.bends:
            bends[n] = new.bends[f]
        ends.append([(a, b)])
        cells.append([pair])
        n += 1
    corners = np.vstack([old.corners, extra]) if extra else old.corners
    return _compact(Mesh(new.points, corners, np.vstack(ends), np.vstack(cells), bends)), grow


def _same_points(old, new):
    """Index in new of each old point, -1 if it is gone."""
    from scipy.spatial import cKDTree
    d, k = cKDTree(new).query(old, distance_upper_bound=MATCH)
    return np.where(np.isfinite(d), k, -1)


def _rings(m, name):
    """For each corner, the sorted names of the cells that meet there."""
    who = np.where(m.cells == OUT, OUT, name[m.cells])
    k = np.concatenate([np.repeat(m.ends[:, i], 2) for i in (0, 1)])
    pairs = np.unique(np.column_stack([k, np.concatenate([who.ravel()] * 2)]), axis=0)
    cut = np.flatnonzero(np.diff(pairs[:, 0])) + 1
    return [tuple(x) for x in _split(pairs[:, 1].tolist(), cut.tolist())]


def _split(values, cut):
    return [values[i:j] for i, j in zip([0, *cut], [*cut, len(values)])]


def _signatures(m, rings, name):
    """Cell name -> the rings of all its corners."""
    out = {}
    who = np.where(m.cells == OUT, OUT, name[m.cells])
    for e, c in zip(m.ends.tolist(), who.tolist()):
        for x in c:
            if x != OUT:
                out.setdefault(x, set()).update((rings[e[0]], rings[e[1]]))
    return out


def _on(m, lines):
    """Cells that touch the lines."""
    from scipy.spatial import cKDTree
    face = shapely.STRtree(shapely.linestrings(m.corners[m.ends])).query(lines, predicate="intersects")
    near = cKDTree(m.points).query(shapely.get_coordinates(lines))[1]      # a line may lie inside one cell
    some = {*m.cells[face].ravel().tolist(), *m.cells[list(m.bends)].ravel().tolist(), *near.tolist()} - {OUT}
    shape = outlines(m, some)
    some = sorted(shape)
    areas = [shapely.Polygon(_shape(m, *shape[c])) for c in some]
    return {some[k] for k in shapely.STRtree(areas).query(lines, predicate="intersects").tolist()}


def _neighbors(m, some):
    hit = np.isin(m.cells, list(some)).any(1)
    return set(np.unique(m.cells[hit]).tolist()) - {OUT}


# ---------------------------------------------------------------- checks
def crowded(m):
    """{cell: outline} of the cells with more sides than RAS allows."""
    n = np.bincount(m.cells[m.cells != OUT], minlength=len(m.points))
    many = np.flatnonzero(n > MAX_SIDES).tolist()
    return {c: _shape(m, *x) for c, x in outlines(m, many).items()} if many else {}


def fits(m, perimeter):
    """True if the mesh's outer edge is this perimeter."""
    ring = shapely.Polygon(perimeter)
    edge = np.flatnonzero(m.cells[:, 1] == OUT)
    if not len(edge) or (shapely.distance(ring.exterior, shapely.points(m.corners[np.unique(m.ends[edge])])) > 0.1).any():
        return False
    base, twice = m.corners[0], 0.0
    for f in edge.tolist():                             # shoelace; the cell is on the left of A -> B
        w = np.vstack([m.corners[m.ends[f, 0]], m.bends.get(f, np.zeros((0, 2))), m.corners[m.ends[f, 1]]]) - base
        twice += (w[:-1, 0] * w[1:, 1] - w[1:, 0] * w[:-1, 1]).sum()
    return abs(twice / 2 - ring.area) < 1e-6 * ring.area


def outlines(m, some=None):
    """{cell: (corner numbers, [(face, +1 or -1)])}, counterclockwise. Cells whose faces do
    not close into one loop are left out."""
    want = None if some is None else set(some)
    nxt = {}
    faces = range(len(m.ends)) if want is None else np.flatnonzero(np.isin(m.cells, list(want)).any(1)).tolist()
    ends, cells = (m.ends, m.cells) if want is None else (m.ends[faces], m.cells[faces])
    for f, (a, b), (c, d) in zip(faces, ends.tolist(), cells.tolist()):
        if want is None or c in want:
            nxt.setdefault(c, {}).setdefault(a, []).append((b, f, 1))
        if d != OUT and (want is None or d in want):
            nxt.setdefault(d, {}).setdefault(b, []).append((a, f, -1))
    out = {}
    for c, step in nxt.items():
        if any(len(x) > 1 for x in step.values()):
            continue
        at = first = min(step)
        ring, faces = [], []
        while at in step and len(ring) <= len(step):
            ring.append(at)
            at, f, o = step[at][0]
            faces.append((f, o))
            if at == first:
                break
        if at == first and len(ring) == len(step):
            out[c] = ring, faces
    return out


def _areas(m):
    """Area of every cell (shoelace, face by face)."""
    base = m.corners.mean(0)
    a, b = m.corners[m.ends[:, 0]] - base, m.corners[m.ends[:, 1]] - base
    twice = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    for f, w in m.bends.items():
        w = np.vstack([a[f], w - base, b[f]])
        twice[f] = (w[:-1, 0] * w[1:, 1] - w[1:, 0] * w[:-1, 1]).sum()
    inner = m.cells[:, 1] != OUT
    n = len(m.points)
    return (np.bincount(m.cells[:, 0], twice, n) - np.bincount(m.cells[inner, 1], twice[inner], n)) / 2


def _shape(m, ring, faces):
    xy = []
    for k, (f, o) in zip(ring, faces):
        xy.append(m.corners[k][None])
        if f in m.bends:
            xy.append(m.bends[f][::o])
    return np.vstack(xy)


def check(m, some=None):
    """Cells (of some, else all) that are not a proper cell: open or crossing outline,
    fewer than 3 corners or more than 8, or their point outside."""
    some = range(len(m.points)) if some is None else some
    lines = outlines(m, some)
    bad = {c for c in some if c not in lines}
    ok = [c for c in some if c in lines]
    short = {c for c in ok if not 3 <= len(lines[c][0]) <= MAX_SIDES}
    ok = [c for c in ok if c not in short]
    shapes = [shapely.Polygon(_shape(m, *lines[c])) for c in ok]
    fine = shapely.is_valid(shapes) & shapely.is_ccw(shapely.get_exterior_ring(shapes))
    fine &= shapely.intersects(shapes, shapely.points(m.points[ok])) if ok else fine
    return bad | short | {c for c, f in zip(ok, fine.tolist()) if not f}


# ---------------------------------------------------------------- to and from the HDF
TABLES = ("Cells Center Manning's n", "Cells Minimum Elevation", "Cells Surface Area", "Cells Volume Elevation Info",
          "Cells Volume Elevation Values", "FacePoints Elevation", "Faces Area Elevation Info",
          "Faces Area Elevation Values", "Faces Low Elevation Centroid", "Faces Minimum Elevation",
          "Faces Profile Info", "Faces Profile Values")
MESH_FIELDS = ("Cell Average Size", "Cell Maximum Index", "Cell Maximum Size", "Cell Minimum Size", "Data Date",
               "Extents", "Min Face Length Ratio", "Version")
ORIENT = (b"Orientation: '1' means face points toward this facepoint, "
          b"'-1' means face points away from this facepoint")
LAYOUT = {                                              # dataset: type, columns, row
    "Cells Center Coordinate": ("f8", [b"X", b"Y"], b"Cell"),
    "Cells Face and Orientation Info": ("i4", [b"Starting Index", b"Count"], b"Cell"),
    "Cells Face and Orientation Values": ("i4", [b"Face Index", b"Orientation"], b"row"),
    "Cells FacePoint Indexes": ("i4", [b"Face Point Indexes"], b"Cell"),
    "FacePoints Cell Index Values": ("i4", [b"Cell Index"], b"row"),
    "FacePoints Cell Info": ("i4", [b"Starting Index", b"Count"], b"Face Point"),
    "FacePoints Coordinate": ("f8", [b"X", b"Y"], b"Face Point"),
    "FacePoints Face and Orientation Info": ("i4", [b"Start Index", b"Count"], b"Face Point"),
    "FacePoints Face and Orientation Values": ("i4", [b"Face Index", ORIENT], b"row"),
    "FacePoints Is Perimeter": ("i4", [b"Is On Perimeter"], b"Face Point"),
    "Faces Cell Indexes": ("i4", [b"Cell 0", b"Cell 1"], b"Face"),
    "Faces FacePoint Indexes": ("i4", [b"Face Point A", b"Face Point B"], b"Face"),
    "Faces NormalUnitVector and Length": ("f4", [b"X Component", b"Y Component", b"Face Length"], b"Face"),
    "Faces Perimeter Info": ("i4", [b"Start Index", b"Count"], b"Face"),
    "Faces Perimeter Values": ("f8", [b"X", b"Y"], b"row"),
}


def read(group, n):
    """Mesh stored in an area's HDF group; n is its number of real cells."""
    g = lambda k: group[k][()]
    cells = g("Faces Cell Indexes").astype(int)
    info, vals = g("Faces Perimeter Info"), g("Faces Perimeter Values")
    bends = {int(f): vals[info[f, 0]:info[f].sum()] for f in np.flatnonzero(info[:, 1] > 0)}
    return Mesh(g("Cells Center Coordinate")[:n], g("FacePoints Coordinate"),
                g("Faces FacePoint Indexes").astype(int), np.where(cells >= n, OUT, cells), bends)


def arrays(m):
    """{dataset name: array}, and {area attribute: value}."""
    lines = outlines(m)
    n, nf = len(m.points), len(m.ends)
    lost = [i for i in range(n) if i not in lines]
    if lost:
        raise MeshError(f"{len(lost)} cells are not closed", m.points[lost])
    edge = np.flatnonzero(m.cells[:, 1] == OUT)
    cells = m.cells.copy()
    cells[edge, 1] = n + np.arange(len(edge))
    a, b = m.corners[m.ends[:, 0]], m.corners[m.ends[:, 1]]
    d = b - a
    length = np.hypot(*d.T)

    path = {f: np.vstack([a[f], w, b[f]]) for f, w in m.bends.items()}
    centers = (a[edge] + b[edge]) / 2
    for i, f in enumerate(edge.tolist()):
        if f in path:
            centers[i] = shapely.LineString(path[f]).interpolate(0.5, normalized=True).coords[0]
    ring = np.full((n + len(edge), max(MAX_SIDES, max(len(r) for r, _ in lines.values()))), -1, np.int32)
    faces, count = [], []
    for i in range(n):
        r, fs = lines[i]
        ring[i, :len(r)] = r
        faces += fs
        count.append(len(fs))
    ring[n:, :2] = m.ends[edge]
    faces += [(f, -1) for f in edge.tolist()]
    count += [1] * len(edge)

    # corners: faces counterclockwise by the direction they leave in, cells between them
    out_a, out_b = d.copy(), -d
    for f, w in path.items():
        out_a[f], out_b[f] = w[1] - w[0], w[-2] - w[-1]
    who = m.ends.T.ravel()
    face = np.tile(np.arange(nf), 2)
    away = np.repeat([-1, 1], nf)                       # 1 = the face ends at this corner
    way = np.vstack([out_a, out_b])
    order = np.lexsort((np.arctan2(way[:, 1], way[:, 0]), who))
    starts = np.flatnonzero(np.diff(who[order], prepend=-1))
    at, ws = _split(list(zip(face[order].tolist(), away[order].tolist())), starts[1:].tolist()), []
    fv, cv, fc_n, cc_n = [], [], [], []
    for fs in at:
        # going counterclockwise, the cell after a face lies left of the way out along it
        after = [int(cells[f, 0] if o < 0 else cells[f, 1]) for f, o in fs]
        prior = [int(cells[f, 1] if o < 0 else cells[f, 0]) for f, o in fs]
        gap = [i for i in range(len(fs)) if prior[i] >= n]
        s = gap[0] if gap else after.index(min(after)) + 1
        fs, after, prior = (x[s % len(fs):] + x[:s % len(fs)] for x in (fs, after, prior))
        ring_c = [prior[0], *after] if gap else [prior[0], *after[:-1]]
        ws.append(bool(gap))
        fv += fs
        cv += ring_c
        fc_n.append(len(fs))
        cc_n.append(len(ring_c))

    def info(c):
        c = np.asarray(c)
        return np.column_stack([np.concatenate([[0], np.cumsum(c)[:-1]]), c])

    bend_n = np.zeros(nf, int)
    for f, w in m.bends.items():
        bend_n[f] = len(w)
    start = np.concatenate([[0], np.cumsum(bend_n)[:-1]])
    bent = np.vstack([m.bends[f] for f in sorted(m.bends)]) if m.bends else np.zeros((0, 2))
    data = {
        "Cells Center Coordinate": np.vstack([m.points, centers]),
        "Cells Face and Orientation Info": info(count), "Cells Face and Orientation Values": np.array(faces),
        "Cells FacePoint Indexes": ring,
        "FacePoints Cell Index Values": np.array(cv), "FacePoints Cell Info": info(cc_n),
        "FacePoints Coordinate": m.corners,
        "FacePoints Face and Orientation Info": info(fc_n), "FacePoints Face and Orientation Values": np.array(fv),
        "FacePoints Is Perimeter": np.where(ws, -1, 0),
        "Faces Cell Indexes": cells, "Faces FacePoint Indexes": m.ends,
        "Faces NormalUnitVector and Length": np.column_stack([d[:, 1] / length, -d[:, 0] / length, length]),
        "Faces Perimeter Info": np.column_stack([start, bend_n]), "Faces Perimeter Values": bent}
    size = _areas(m)
    attrs = {"Cell Average Size": np.float32(size.mean()), "Cell Maximum Index": np.int32(size.argmax()),
             "Cell Maximum Size": np.float32(size.max()), "Cell Minimum Size": np.float32(size.min())}
    return {k: v.astype(LAYOUT[k][0]) for k, v in data.items()}, attrs


def put(group, m, stamp):
    """Write the mesh into an area's HDF group. Its property tables belong to the old mesh,
    so they are removed. stamp: the time of the computation points it was built from."""
    data, attrs = arrays(m)
    for k in list(group.attrs):
        if k not in MESH_FIELDS:
            del group.attrs[k]
    for k in TABLES:
        if k in group:
            del group[k]
    for k, v in data.items():
        keep = dict(group[k].attrs) if k in group else {
            "Can Plot": np.bytes_(b"False"), "Column": np.array(LAYOUT[k][1]), "Row": np.bytes_(LAYOUT[k][2])}
        if k in group:
            del group[k]
        d = group.create_dataset(k, data=v, compression="gzip", compression_opts=1,
                                 chunks=(max(1, min(len(v), 8192)),) + v.shape[1:], maxshape=(None,) + v.shape[1:],
                                 fillvalue=np.nan if v.dtype.kind == "f" else np.iinfo("i4").min)
        for x, y in keep.items():
            d.attrs[x] = y
    for k, v in attrs.items():
        group.attrs[k] = v
    group.attrs["Data Date"] = np.bytes_(stamp)
