"""
mesh/store_gpkg.py
==================
Project data in one GeoPackage, no database: used when MESH_GPKG is set in main_mesh.py.

Layers you supply (names are the ones in BRKPREP["order"], MESH and FLOW):
  streams, roads     line layers, clipped to the 2D area. Optional columns: cell_size (cell size along the line) and
                     priority (lower wins where lines compete). Either layer may be missing. STREAMS and ROADS in
                     main_mesh.py read them from any other vector file instead (shp, gdb, geojson, ...).
  mesh_refine        optional polygons with their own grid: cell_size, optional angle / priority
  mesh_flow_zones    optional polygons that override the flow zones: optional angle
Layers written: mesh_brk_<name>, mesh_flow, mesh_points, mesh_cells (replaced on every run).

Inputs can be in any CRS. The mesh CRS is the one stored in the geometry HDF, else the .rasmap's projection file.
"""
from __future__ import annotations

from pathlib import Path

import h5py  # noqa: F401       before geopandas: h5py's own HDF5 has to load before GDAL's
import geopandas as gpd
import numpy as np
import pyogrio
import pyproj
import shapely


def _parts(g, kind):
    return [p for p in shapely.get_parts(g, return_index=False).ravel() if p is not None and p.geom_type == kind and not p.is_empty]


class GpkgStore:
    def __init__(self, path, geom, brkprep, files=None):
        """geom: the RasGeom the mesh is for (its CRS and its 2D area's perimeter).
        files: {source name: path, or (path, layer)} for line sources read from their own file."""
        self.path, self.brkprep = Path(path), brkprep
        self.files = {n: self._source(f) for n, f in (files or {}).items() if f}
        if self.path.suffix.lower() != ".gpkg":
            raise SystemExit(f"MESH_GPKG must be a .gpkg file: {self.path}")
        if not self.path.parent.is_dir():
            raise SystemExit(f"MESH_GPKG folder not found: {self.path.parent}")
        wkt = geom.projection()
        if not wkt:
            raise SystemExit(f"No projection in {Path(geom.hdf).name} or in a .rasmap next to it: set it in RAS Mapper and save.")
        self.crs = pyproj.CRS(wkt)
        self.area = shapely.Polygon(geom.perimeter)

    @staticmethod
    def _source(f):
        """A path or (path, layer) -> (path, layer); the layer may be left out when the file has only one."""
        path, layer = (f, None) if isinstance(f, (str, Path)) else f
        path = Path(path)
        if not path.exists():
            raise SystemExit(f"Line file not found: {path}")
        have = list(pyogrio.list_layers(path)[:, 0])
        if layer is None and len(have) == 1:
            layer = have[0]
        if layer not in have:
            raise SystemExit(f"{path}: {f'no layer {layer}' if layer else 'set the layer, as (path, layer)'}. It has {', '.join(have)}.")
        return path, layer

    def about(self):
        return [f"GeoPackage  {self.path}{'' if self.path.is_file() else '  (new)'}", f"CRS         {self.crs.name}",
                *(f"{n:<11} {self.label(n)}" for n in self.files)]

    def name(self, table):
        return f"{self.path.name}:{table}"

    @staticmethod
    def terrain_crs(crs):
        if not crs:
            raise SystemExit("The terrain has no CRS.")
        return pyproj.CRS(crs.to_wkt())

    # ---- read
    def _read(self, layer, crs=None, path=None):
        """Layer of path (default the GeoPackage) in crs (default the mesh CRS), 2D, without empty geometries; None if
        there is no such layer."""
        path = path or self.path
        if not path.exists() or layer not in pyogrio.list_layers(path)[:, 0]:
            return None
        g = gpd.read_file(path, layer=layer)
        if g.crs is None:
            raise SystemExit(f"{path.name}:{layer} has no CRS.")
        g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs(crs or self.crs)
        g[g.geometry.name] = shapely.force_2d(g.geometry.values)
        return g

    @staticmethod
    def _col(g, name, kind):
        """Column as a list of kind or None; all None if the layer doesn't have it."""
        if name not in g.columns:
            return [None] * len(g)
        return [None if v is None or v != v else kind(v) for v in g[name]]

    def _lines(self, layer, path=None):
        g = self._read(layer, path=path)
        if g is None:
            return None
        clipped = shapely.intersection(g.geometry.values, self.area)
        out = []
        for l, c, p in zip(clipped, self._col(g, "cell_size", float), self._col(g, "priority", int)):
            out += [(q, c, p) for q in _parts(l, "LineString") if q.length > 0]
        return out

    def _polygons(self, layer, crs=None):
        """[(Polygon, row number)] and the layer; None if there is no such layer."""
        g = self._read(layer, crs)
        return None if g is None else ([(q, i) for i, a in enumerate(g.geometry.values) for q in _parts(a, "Polygon")], g)

    # ---- source lines
    def cut(self, timed):
        """Nothing to cut; only checks that there is a line source."""
        if self.files:
            return
        have = pyogrio.list_layers(self.path)[:, 0] if self.path.is_file() else []
        if not any(n in have for n in self.brkprep["order"]):
            raise SystemExit(f"No line layers in {self.path}: add {' and / or '.join(self.brkprep['order'])}, "
                             f"or set {' / '.join(n.upper() for n in self.brkprep['order'])} in main_mesh.py.")

    def boundary(self):
        return self.area.boundary

    def label(self, name):
        if name not in self.files:
            return self.name(name)
        path, layer = self.files[name]
        return f"{path}" if layer == path.stem else f"{path}:{layer}"

    def prepared(self, name):
        return f"mesh_brk_{name}"

    def raw_lines(self, name):
        path, layer = self.files.get(name, (self.path, name))
        l = self._lines(layer, path)
        if l is None:
            print(f"  no layer {self.name(name)}, skipped")
        return l or []

    def prepared_lines(self, name):
        l = self._lines(self.prepared(name))
        if l is None:
            print(f"  no layer {self.name(self.prepared(name))}: run brkprep first if it should have breaklines")
        return l or []

    # ---- polygons
    def refine(self, table):
        """[(Polygon, cell_size, angle or None)], by priority (lower first)."""
        r = self._polygons(table)
        if r is None:
            return []
        rows, g = r
        size, angle, pri = (self._col(g, n, k) for n, k in (("cell_size", float), ("angle", float), ("priority", int)))
        out = [(10 ** 6 if pri[i] is None else pri[i], q, size[i], angle[i]) for q, i in rows if size[i] and size[i] > 0]
        return [(q, c, a) for _, q, c, a in sorted(out, key=lambda t: (t[0], t[2]))]

    def flow(self, table):
        """[(Polygon, angle)] of the flow zones."""
        r = self._polygons(table)
        if r is None:
            return []
        rows, g = r
        angle = self._col(g, "angle", float)
        return [(q, angle[i]) for q, i in rows if angle[i] is not None]

    def overrides(self, table, crs):
        """[(polygon, angle or None)] drawn over the flow zones."""
        g = self._read(table, crs)
        return [] if g is None else list(zip(g.geometry.values, self._col(g, "angle", float)))

    # ---- output
    def _write(self, layer, cols, geoms, crs=None):
        gpd.GeoDataFrame(cols, geometry=geoms, crs=crs or self.crs).to_file(self.path, layer=layer, driver="GPKG", engine="pyogrio")

    def write_lines(self, table, lines, grid):
        rows = [(shapely.set_precision(l, grid), c, p) for l, c, p in lines]
        rows = [r for r in rows if r[0].geom_type == "LineString" and r[0].length > 0]
        self._write(table, {"length": [int(round(l.length)) for l, _, _ in rows],
                            "cell_size": np.array([c for _, c, _ in rows], float),
                            "priority": np.array([p for _, _, p in rows], float)}, [l for l, _, _ in rows])

    def write_points(self, table, pts, lab, size):
        self._write(table, {"id": np.arange(1, len(pts) + 1), "kind": [str(k) for k in lab], "cell_size": np.round(np.asarray(size, float))},
                    shapely.points(np.round(pts, 2)))

    def write_cells(self, table, cells, lab, cs, issues, size):
        rows, geoms = [], []
        for k, c in cells:
            parts = _parts(shapely.set_precision(c, 0.01), "Polygon")
            if parts:
                g = shapely.MultiPolygon(parts)
                geoms.append(g)
                rows.append((k + 1, str(lab[k]), float(np.round(size[k])), int(round(g.area)), len(parts[0].exterior.coords) - 1, issues[k] or None))
        names = ("id", "kind", "cell_size", "area", "vertices", "issue")
        self._write(table, {n: [r[i] for r in rows] for i, n in enumerate(names)}, geoms)

    def write_zones(self, table, zones, crs):
        rows, geoms = [], []
        for z in zones:
            parts = _parts(shapely.set_precision(z["geom"], 0.01), "Polygon")
            if parts:
                geoms.append(shapely.MultiPolygon(parts))
                rows.append((np.nan if z["angle"] is None else round(z["angle"], 1),
                             np.nan if z["coherence"] is None else round(z["coherence"], 2), z["source"]))
        self._write(table, {n: [r[i] for r in rows] for i, n in enumerate(("angle", "coherence", "source"))}, geoms, crs)

    def write_shapefiles(self, out, grid):
        return None
