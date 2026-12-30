"""
mesh/workflow.py
================
Settings and commands for meshr. Run through main_mesh.py (paths only) from VS Code F5; launch.json passes one
command:

  brkprep   breakline prep: road and stream centerlines, cropped to the project area and cleaned (duplicates, merge,
            short extensions, broken at every crossing) -> mesh_brk_<source>. With PostGIS it runs brkcut first.
  brkcut    PostGIS only: cut the large road / stream layers to the project AOI -> brk_<table>
            (the project's own breakline tables; existing ones are kept unless overwrite)
  flow      base grid rotation from the RAS terrain over the 2D area: blocks -> smoothed -> merged into zones
            (drawn polygons in mesh_flow_zones override) -> mesh_flow
  mesh      computation points for the 2D area: base grid + rows along the geometry's own SA/2D connections
            (bridges, culverts, ...) and the breaklines (mesh_brk_* from breakline prep) + perimeter row,
            thinned -> mesh_points and mesh_cells; with MESH["write_ras"] also written into RAS_GEOM
  rascheck  reads the RAS geometry and writes its own points, breaklines and refinement regions back to it
            (.g## + .g##.hdf) -- a test that RAS accepts what meshr writes. Run it on a COPY of the model.

Project data (lines in, points and cells out) is one GeoPackage when main_mesh.py sets MESH_GPKG (mesh/store_gpkg.py),
else PostGIS through zrdbase when it sets ZRDBASE_SRC (mesh/store_pg.py). With MESH_GPKG, STREAMS and ROADS can name
other files to read the lines from. Distances are in the units of the model's CRS.
"""
from __future__ import annotations

import functools
import os
import time
import warnings

import numpy as np

# --- brkcut (PostGIS only): large line layers cut to the project AOI -> "_<proj_num>"."brk_<table>" -------
BRKCUT = dict(
    sources=(
        # cell_size / priority: a number, a SQL expression on the source's columns, or None
        # (cell_size None = MESH cell_size; priority None = source order). Edit the brk_ tables after if needed.
        dict(db="zrdhnh", schema="NHDPLUS_H_1114", table="NHDFlowline", geom="geom", where='"GNIS_ID" IS NOT NULL',
             cell_size=50, priority=1),
        dict(db="zrdgis", schema="TX", table="TxDOT_Roadways", geom="geom", where=None,
             cell_size=None, priority=2),
    ),
    overwrite=True,               # True: brk_ tables recut from the sources every run (hand edits replaced); False: kept
)

# --- brkprep: breakline prep sources -------------------------------------------------------------
# With a GeoPackage only `order` (the layer names), snap_grid and extend_dist are used. With PostGIS:
# Each source is either a PostGIS table (db, schema, table, geom; schema None =
# the project schema "_<proj_num>") or a file (file = path relative to the
# project's 03 GIS folder; CRS from the file, e.g. its .prj), plus an optional SQL
# filter (where, e.g. "ftype IN (460, 558)"). Output: "mesh_brk_<source table or file name, without a brk_ prefix>" in the project schema.
BRKPREP = dict(
    sources=dict(
        streams=dict(db="zrdproj", schema=None, table="brk_nhdflowline", geom="geom", where=None),
        roads=dict(db="zrdproj", schema=None, table="brk_txdot_roadways", geom="geom", where=None),
    ),
    file_dir=None,                # e.g. r"99 WKNG\03 VECTOR\MESH": also write <out>.shp there (under 03 GIS); None = PostGIS only
    order=("streams", "roads"),   # where two sources share linework, the first one keeps it
    snap_grid=0.01,               # coordinates snapped to this; ends closer than this are one node
    extend_dist=25,               # a free end is extended up to this far to reach another line
)

# --- mesh ----------------------------------------------------------------------------------
MESH = dict(
    cell_size=200,                # base cell size
    angle=0,                      # base grid rotation: azimuth of a grid axis, degrees clockwise from north
    use_flow=True,                # True: base grid rotated per zone from `flow` ("_<proj_num>"."mesh_flow");
                                  # angle above only where no zone covers
    structure_size=None,          # cell size along bridges and other SA/2D connections that have no spacing saved
                                  # in RAS; None = cell_size. A spacing saved in RAS always wins
    min_spacing=0.6,              # x cell_size: a point closer than this to a kept point is dropped
    over8_rounds=1,               # zeroing + over-8 repair rounds after the first repair; 1 = once (a last
                                  # cell or two can be left, the run lists them), more = loop until settled (slow)
    zero_short=0.05,              # x cell_size: faces shorter than this are made zero length (RAS Min Face Length Ratio 0.05); 0 = off
    refine_table="mesh_refine",   # polygons with their own grid: geom, cell_size, optional angle / priority;
                                  # skipped if the table doesn't exist
    out="mesh_points",            # points table in the project schema
    cells_out="mesh_cells",       # the cells RAS will build (Voronoi, clipped to the perimeter); None = skip
    check_small=0.25,             # x full cell area: perimeter cells clipped smaller than this are flagged
    check_off=0.1,                # x breakline cell size: breakline further than this from a face is flagged
    check_jump=2.5,               # neighbour cell more than this x the size (sqrt of area) at a refine / flow zone edge is flagged
    write_ras=True,               # also write points + breaklines into RAS_GEOM (in place: point it at a copy)
)

# --- flow: base grid rotation from the RAS terrain --------------------------------------
FLOW = dict(
    terrain_cell=50,              # terrain read at this cell size (averaged); finer = slower, noisier
    block_size=5000,              # direction measured per block
    smooth_passes=1,              # each pass averages a block with its 8 neighbours
    merge_tol=15,                 # neighbouring blocks within this many degrees join one zone
    max_zones=4,                  # smallest zones folded into their closest-direction neighbour down to this
    zones_table="mesh_flow_zones",  # drawn override polygons (geom, optional angle); skipped if missing
    out="mesh_flow",
)

# --- RAS geometry (rascheck now; mesh output later) ---------------------------------------
# The .g## path itself is RAS_GEOM in main_mesh.py (paths live there; updates never touch it).
WRITE = dict(
    area=None,                    # 2D flow area name; None = the only one in the geometry
    check_drop=0,                 # rascheck only: drop this many points nearest the middle of the area,
                                  # so a real RAS rebuild shows a patch of large cells there; 0 = unchanged
)

OUT_DB = "zrdproj"                # PostGIS only: output tables go in "_<proj_num>" here
DEBUG = True                      # step timings and per-source counts


def _timer(debug):
    t = [time.perf_counter()]

    def timed(label):
        if debug:
            now = time.perf_counter()
            print(f"  {label:56s}{now - t[0]:7.1f} s", flush=True)
            t[0] = now
    return timed


# ---------------------------------------------------------------- commands
def cmd_brkcut(store):
    store.cut(_timer(DEBUG))


def cmd_brkprep(store):
    from mesh import brkprep as ML
    cmd_brkcut(store)               # PostGIS: makes any missing brk_ table first (existing ones are kept)
    s = BRKPREP
    timed = _timer(DEBUG)
    groups = {}                     # (source, cell_size, priority) -> [LineString]
    for name in s["order"]:
        for l, c, p in store.raw_lines(name):
            groups.setdefault((name, c, p), []).append(l)
    gorder = sorted(groups, key=lambda k: (k[2] if k[2] is not None else 10 ** 6, s["order"].index(k[0]),
                                           k[1] if k[1] is not None else 10 ** 9))
    timed("crop to the project area")
    gout, gst = ML.clean(groups, store.boundary(), s["snap_grid"], s["extend_dist"], gorder)
    timed("dedupe, merge, extend, break")
    out = {n: [] for n in s["order"]}
    st = {n: dict(cropped=0, merged=0, final=0) for n in s["order"]}
    st["extended"] = gst["extended"]
    for k in gorder:
        out[k[0]] += [(l, k[1], k[2]) for l in gout[k]]
        for f in ("cropped", "merged", "final"):
            st[k[0]][f] += gst[k][f]
    for name in s["order"]:
        store.write_lines(store.prepared(name), out[name], s["snap_grid"])
    timed("write lines")
    shp_dir = store.write_shapefiles(out, s["snap_grid"])
    if shp_dir:
        timed("write shapefiles")
    for name in s["order"]:
        c = st[name]
        line = f'  {name:8s}{store.label(name)} -> {store.name(store.prepared(name))}: {c["final"]} lines'
        if DEBUG:
            line += f'  (cropped {c["cropped"]}, after dedupe/merge {c["merged"]})'
        print(line)
    if shp_dir:
        print(f"  shapefiles: {shp_dir}")
    if DEBUG:
        print(f'  free ends extended: {st["extended"]}')


def _breaklines(sources, poly):
    """The prepared lines as RAS breaklines, clipped to the perimeter."""
    brks = []
    for name, lines in sources:
        for l, lcs in lines:
            c = l.intersection(poly)
            for p in getattr(c, "geoms", [c]):
                if p.geom_type == "LineString" and p.length > 0:    # numbered: unique name per breakline
                    brks.append(dict(name=f"{name[:20]}_{len(brks) + 1}", near=lcs, far=None, repeats=0,
                                     protect=False, xy=np.round(np.asarray(p.coords)[:, :2], 2)))
    return brks


def cmd_mesh(store):
    from shapely.geometry import LineString, Polygon
    from mesh import build as MB
    m = MESH
    timed = _timer(DEBUG)
    g = ras_geom()
    poly = Polygon(g.perimeter)
    groups = {}                     # (priority, source index, cell_size, source) -> [LineString]
    for i, name in enumerate(BRKPREP["order"]):
        for l, c, p in store.prepared_lines(name):
            groups.setdefault((10 ** 6 if p is None else p, i, c or 0.0, name), []).append(l)
    if m["write_ras"] and not any(l.intersects(poly) for ls in groups.values() for l in ls):
        n_brk = sum(g._in_area(b["xy"]) for b in g.breaklines)      # writing would remove these and add none
        if n_brk:
            raise SystemExit(f"Stopped, nothing written: there are no prepared breaklines in the 2D area, and {g.g.name} has "
                             f"{n_brk} there that would be removed. Run brkprep first, or set MESH[\"write_ras\"] = False "
                             f"to build the points without writing them into the geometry.")
    line_sets = [(k[3], groups[k], k[2] or None) for k in sorted(groups)]
    structs = {}                    # cell size -> [LineString]; before all breaklines, so they win
    for s in g.structures:
        structs.setdefault(float(s["near"] or m["structure_size"] or m["cell_size"]), []).append(LineString(s["xy"]))
    line_sets = [("structure", structs[c], c) for c in sorted(structs)] + line_sets
    sources = [(name, [(l, k[2] or None) for k in groups if k[3] == name for l in groups[k]])
               for name in BRKPREP["order"]]
    refine = store.refine(m["refine_table"])
    n_flow = 0
    if m.get("use_flow"):
        zones = store.flow(FLOW["out"])
        n_all = len(zones)
        zones = [(z, a) for z, a in zones if z.intersects(poly)]     # only zones over this 2D area
        n_flow = len(zones)
        if n_all and not n_flow:
            print(f'  {store.name(FLOW["out"])} doesn\'t cover {g.g.name} (made for another geometry?): '
                  f'run flow for this geometry first; base grid at angle {m["angle"]} for now')
        refine += [(z, m["cell_size"], a) for z, a in zones]     # after the refine polygons: those win
    timed("geometry + breaklines" + (f" + {len(refine) - n_flow} refine polygon(s)" if len(refine) > n_flow else "")
          + (f" + {n_flow} flow zone(s)" if n_flow else ""))
    pts, lab, size = MB.build(poly, line_sets, m["cell_size"], m["angle"], m["min_spacing"], refine, m["zero_short"],
                        g.min_face_ratio, m["over8_rounds"])
    timed("build points")
    fa, fd = getattr(MB.build, "fixed", (0, 0))
    if fa or fd:
        print(f"  cells over 8 faces repaired: {fa} point(s) added, {fd} removed")
    if DEBUG:
        print(f"  zeroing / over-8 repair rounds: {getattr(MB.build, 'rounds', 0)} (max {m['over8_rounds']})")
    za, _ = getattr(MB.build, "zeroed", (0, 0))
    if m["zero_short"]:
        print(f"  faces under {m['zero_short']:g} x their cell size made zero length: {za:,}")
    from mesh import check as MC
    tgt = max(m["zero_short"] or 0, g.min_face_ratio)
    q = MB.qa(pts, size, g.min_face_ratio, poly, tgt, base=m["cell_size"])
    cl = MB.cells(pts, poly)
    ck, issues = MC.check(pts, cl, size, poly, g.min_face_ratio, line_sets, refine,
                          m["check_small"], m["check_off"], m["check_jump"])
    for i in np.nonzero(q["over8_mask"])[0]:                 # interior cells over 8 faces
        issues[i] = (issues[i] + ",over8") if issues[i] else "over8"
    qr = MB.qa(pts, size, g.min_face_ratio, poly, tgt, mask=ck["ref_mask"], base=m["cell_size"]) if ck["ref_cells"] else None
    timed("check cells")
    store.write_points(m["out"], pts, lab, size)
    if m.get("cells_out"):
        store.write_cells(m["cells_out"], cl, lab, m["cell_size"], issues, size)
    timed("write points and cells")
    counts = ", ".join(f"{k} {int((lab == k).sum()):,}" for k in dict.fromkeys(lab))
    print(f'  {g.g.name} area {g.area}: {len(pts):,} points ({counts}) -> {store.name(m["out"])}')
    t_ft, r_ft = max(m["zero_short"] or 0, g.min_face_ratio) * m["cell_size"], g.min_face_ratio * m["cell_size"]
    print(f'  faces under {g.min_face_ratio:g} x their cell size left (RAS collapses them, Min Face Length Ratio): '
          f'{q["short_collapsed"]:,}')
    if t_ft > r_ft:
        print(f'  faces {g.min_face_ratio:g}-{tgt:g} x their cell size left (RAS keeps them): {q["short_kept"]:,}')
    print(f'  cells: {q["over8"]} with more than 8 faces')
    over = [i for i, s in enumerate(issues) if "over8" in s.split(",")]
    if over:
        print("  WARNING: RAS may not complete a mesh with a cell over 8 sides. If it doesn't, delete these points in RAS Mapper:")
        for i in over[:20]:
            print(f"    {lab[i]} point at {pts[i][0]:.1f}, {pts[i][1]:.1f}")
        if len(over) > 20:
            print(f"    and {len(over) - 20} more (over8 in the {m['cells_out']} issue column)")
    print(f'  perimeter cells {ck["per_cells"]:,}: over 8 faces {ck["per_over8"]}, '
          f'under {m["check_small"]:g} of a full cell {ck["per_small"]}, split {ck["per_split"]}, '
          f'point on/outside perimeter {ck["per_near"]}')
    if g.structures:
        n_ras = sum(s["near"] is not None for s in g.structures)
        n_def = len(g.structures) - n_ras
        off = [b for b in ck["brk"] if b[0] == "structure"]
        print(f'  structures {len(g.structures)}: spacing from RAS {n_ras}'
              + (f', {m["structure_size"] or m["cell_size"]:g} used for {n_def}' if n_def else "")
              + f'; {sum(b[2] for b in off):,.0f} of {sum(b[1] for b in off):,.0f} length off a face '
                f'by more than {m["check_off"]:g} x their cell size')
    for name, tot, bad, tol in ([b for b in ck["brk"] if b[0] != "structure"] if DEBUG else ()):
        print(f'  breaklines {name}: {bad:,.0f} of {tot:,.0f} length off a face by more than {tol:g}')
    if qr:
        print(f'  refine/zone edge cells {ck["ref_cells"]:,}: over 8 faces {qr["over8"]}, '
              f'short faces left {qr["short_collapsed"]}, '
              f'neighbour over {m["check_jump"]:g}x the size {ck["ref_jump"]}')
    if m.get("cells_out"):
        print(f'  flagged cells: {store.name(m["cells_out"])} issue column')
    if m["write_ras"]:
        brks = _breaklines(sources, poly)
        g.write(g.g, np.round(pts, 2), brks, [r for r in g.regions if g._in_area(r["xy"])])
        timed("write RAS geometry")
        state = ("RAS's stored cells still match" if g.mesh_current else
                 "RAS's stored cells are now out of date: open in RAS and regenerate the mesh")
        print(f"  written into {g.g.name}: {len(pts):,} points, {len(brks):,} breaklines; {state}")


@functools.lru_cache(maxsize=1)
def ras_geom():
    """The RAS geometry named by RAS_GEOM in main_mesh.py (read once per run)."""
    from pathlib import Path
    import __main__
    from core import ras_geom as MR
    g_path = getattr(__main__, "RAS_GEOM", None)
    if not g_path:
        raise SystemExit('Add RAS_GEOM = r"...\\<project>.g##" to main_mesh.py')
    if not Path(g_path).is_file():
        raise SystemExit(f"RAS_GEOM file not found: {g_path} (geometry files are named after the RAS project, "
                         f"e.g. <project>.g03, not the geometry title)")
    return MR.RasGeom(g_path, WRITE["area"])


def cmd_flow(store):
    from shapely.geometry import Polygon
    from mesh import flow as MF
    f = FLOW
    timed = _timer(DEBUG)
    g = ras_geom()
    area = Polygon(g.perimeter)
    tifs = g.terrain_tifs()
    timed(f"geometry + terrain lookup ({len(tifs)} tif)")
    seg, crs = MF.terrain_samples(tifs, area, f["terrain_cell"])
    crs = store.terrain_crs(crs)
    timed(f"read terrain at {f['terrain_cell']} ({len(seg[0]):,} cells)")
    overrides = store.overrides(f["zones_table"], crs)
    zones = MF.flow_zones(seg, area, f["block_size"], f["smooth_passes"], f["merge_tol"], overrides,
                          f["max_zones"])
    timed("blocks, smooth, merge")
    store.write_zones(f["out"], zones, crs)
    timed("write zones")
    n_draw = sum(z["source"] == "drawn" for z in zones)
    print(f'  {g.g.name} area {g.area} -> {store.name(f["out"])}: {len(zones)} zones'
          + (f" ({n_draw} drawn)" if n_draw else "") + f" (CRS {getattr(crs, 'name', crs)})")
    if DEBUG:
        tot = sum(z["geom"].area for z in zones) or 1
        for z in sorted(zones, key=lambda q: -q["geom"].area)[:8]:
            a = "-" if z["angle"] is None else f'{z["angle"]:.1f}'
            c = "-" if z["coherence"] is None else f'{z["coherence"]:.2f}'
            print(f'    {z["source"]:8s} angle {a:>5s}  coherence {c:>4s}  {100 * z["geom"].area / tot:5.1f}% of area')


def cmd_rascheck(store):
    from pathlib import Path
    timed = _timer(DEBUG)
    import numpy as np
    g = ras_geom()
    g_path = g.g
    brk = [b for b in g.breaklines if g._in_area(b["xy"])]
    reg = [r for r in g.regions if g._in_area(r["xy"])]
    timed("read geometry")
    pts = g.points
    n_drop = int(WRITE.get("check_drop") or 0)
    if n_drop:
        from shapely.geometry import Polygon
        c = Polygon(g.perimeter).representative_point()
        d = np.hypot(pts[:, 0] - c.x, pts[:, 1] - c.y)
        keep = np.ones(len(pts), bool)
        keep[np.argsort(d)[:n_drop]] = False
        hole = (c.x, c.y, float(np.sort(d)[n_drop - 1]))
        pts = pts[keep]
    before = Path(g_path).read_bytes()
    g.write(g_path, pts, brk, reg)
    timed("write geometry")
    after = Path(g_path).read_bytes()
    same = [a == b for a, b in zip(before.split(b"\r\n"), after.split(b"\r\n"))]
    n_diff = same.count(False) + abs(len(before.split(b"\r\n")) - len(after.split(b"\r\n")))
    print(f"  {Path(g_path).name}: area {g.area}, {len(pts):,} points, {len(brk)} breaklines, "
          f"{len(reg)} refinement regions written back")
    if n_drop:
        print(f"  {n_drop:,} points dropped within {hole[2]:,.0f} of x {hole[0]:,.0f}, y {hole[1]:,.0f}: after "
              f"regenerating, RAS should show {len(pts):,} cells (was {len(g.points):,}) and large cells there")
    else:
        print(f"  text lines changed: {n_diff} (expected 1: Storage Area 2D PointsPerimeterTime)")
        print("  Open it in RAS 7, regenerate the mesh, and check the cell count matches.")


COMMANDS = dict(brkcut=cmd_brkcut, brkprep=cmd_brkprep, mesh=cmd_mesh, flow=cmd_flow, rascheck=cmd_rascheck)


def run(command, zrdbase_src=None):
    """Project data: one GeoPackage when main_mesh.py sets MESH_GPKG, else PostGIS through zrdbase (ZRDBASE_SRC)."""
    import __main__
    if command not in COMMANDS:
        raise SystemExit(f"Unknown command '{command}' — use {' | '.join(COMMANDS)}")
    t0 = time.perf_counter()
    warnings.filterwarnings("ignore", message=r"Measured \(M\) geometry types")     # M values are dropped anyway
    if "osgeo4w" in os.environ.get("GDAL_DRIVER_PATH", "").lower():
        # OSGeo4W's plugins are for its own GDAL; pyogrio and rasterio bring theirs and print "Can't load requested DLL"
        os.environ["GDAL_DRIVER_PATH"] = "disable"          # this run only
    import h5py  # noqa: F401  load h5py's own HDF5 before GDAL (geopandas, rasterio) loads another one
    timed = _timer(DEBUG)
    gpkg = getattr(__main__, "MESH_GPKG", None)
    if command == "rascheck":                               # only the RAS geometry
        store = None
    elif gpkg:
        from mesh.store_gpkg import GpkgStore
        files = {n: getattr(__main__, n.upper(), None) for n in BRKPREP["order"]}     # STREAMS, ROADS
        store = GpkgStore(gpkg, ras_geom(), BRKPREP, files)
        timed("geometry + project data")
    elif zrdbase_src:
        from mesh.store_pg import PgStore
        store = PgStore(zrdbase_src, OUT_DB, BRKCUT, BRKPREP)
        timed("project config")
    else:
        raise SystemExit("Set MESH_GPKG (a GeoPackage) or ZRDBASE_SRC (PostGIS) in main_mesh.py.")
    if DEBUG:
        for l in store.about() if store else ():
            print(f"  {l}")
        if gpkg or command in ("flow", "rascheck", "mesh"):
            print(f"  RAS_GEOM    {getattr(__main__, 'RAS_GEOM', None)}")
    COMMANDS[command](store)
    print(f"\nDone in {time.perf_counter() - t0:.1f} s.")
