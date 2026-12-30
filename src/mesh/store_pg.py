"""
mesh/store_pg.py
================
Project data in PostGIS: the project (number, CRS, AOI, database connection) comes from zrdbase's ProjectCfg, every
table is "_<proj_num>"."<table>" in the project database. Source lines are cut from large layers (mesh/brkcut.py).

Used when ZRDBASE_SRC is set in main_mesh.py. mesh/store_gpkg.py does the same with one GeoPackage and no database.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


class PgStore:
    def __init__(self, zrdbase_src, out_db, brkcut, brkprep):
        if str(zrdbase_src) not in sys.path:
            sys.path.insert(0, str(zrdbase_src))
        from zrdcfg import ProjectCfg
        self.cfg = ProjectCfg()
        self.cfg.out_db = out_db
        self.brkcut, self.brkprep = brkcut, brkprep
        self.crs = int(self.cfg.proj_crs)

    def about(self):
        src = "open QGIS project" if "qgis.core" in sys.modules else f"{self.cfg.env_file}"
        return [f"project     {self.cfg.proj_name}  (from {src})", f"GIS folder  {self.cfg.path_gis}",
                f'PostGIS     {self.cfg.out_db} "{self.cfg.schema}"']

    def name(self, table):
        return f'"{self.cfg.schema}"."{table}"'

    @staticmethod
    def terrain_crs(crs):
        srid = crs.to_epsg() if crs else None
        if not srid:
            raise SystemExit(f"Terrain CRS has no EPSG code: {crs}")
        return srid

    # ---- source lines
    def cut(self, timed):
        """Large layers -> the project's own brk_ tables."""
        from mesh import brkcut as BC
        with self.cfg.connect(self.cfg.out_db) as con:
            for src in self.brkcut["sources"]:
                out = "brk_" + src["table"].lower()
                n = BC.cut_table(self.cfg, src, con, out, self.crs, self.brkcut["overwrite"])
                timed(f'cut "{src["schema"]}"."{src["table"]}"')
                if n is None:
                    print(f'  {self.name(out)} exists, kept (set BRKCUT["overwrite"] = True to replace)')
                else:
                    print(f'  "{src["schema"]}"."{src["table"]}" -> {self.name(out)}: {n} lines')

    def boundary(self):
        return self.cfg.aoi(self.crs).boundary

    def label(self, name):
        src = self.brkprep["sources"][name]
        return src["file"] if src.get("file") else f'"{src["schema"] or self.cfg.schema}"."{src["table"]}"'

    def prepared(self, name):
        """Table of the prepared breaklines of one source."""
        return _out(self.brkprep["sources"][name])

    def raw_lines(self, name):
        return attr_lines(self.cfg, self.brkprep["sources"][name], self.crs)

    def prepared_lines(self, name):
        return attr_lines(self.cfg, dict(db=self.cfg.out_db, schema=None, table=self.prepared(name), geom="geom", where=None), self.crs)

    # ---- polygons
    def refine(self, table):
        return read_refine(self.cfg, table, self.crs)

    def flow(self, table):
        return read_flow(self.cfg, table, self.crs)

    def overrides(self, table, crs):
        return read_overrides(self.cfg, table, crs)

    # ---- output
    def write_lines(self, table, lines, grid):
        with self.cfg.connect(self.cfg.out_db) as con:
            write_lines(con, self.cfg.schema, table, lines, self.crs, grid)

    def write_points(self, table, pts, lab, size):
        with self.cfg.connect(self.cfg.out_db) as con:
            write_points(con, self.cfg.schema, table, pts, lab, self.crs, size)

    def write_cells(self, table, cells, lab, cs, issues, size):
        with self.cfg.connect(self.cfg.out_db) as con:
            write_cells(con, self.cfg.schema, table, cells, lab, self.crs, cs, issues, size)

    def write_zones(self, table, zones, crs):
        with self.cfg.connect(self.cfg.out_db) as con:
            write_zones(con, self.cfg.schema, table, zones, crs)

    def write_shapefiles(self, out, grid):
        """Prepared lines also as shapefiles under the project's GIS folder -> the folder, or None if not asked for."""
        if not self.brkprep.get("file_dir"):
            return None
        import geopandas as gpd
        import shapely
        shp_dir = Path(self.cfg.path_gis) / self.brkprep["file_dir"]
        shp_dir.mkdir(parents=True, exist_ok=True)
        for name, lines in out.items():
            geoms = [shapely.set_precision(l, grid) for l, _, _ in lines]
            geoms = [g for g in geoms if not g.is_empty and g.length > 0]
            gpd.GeoDataFrame({"length": [int(round(g.length)) for g in geoms]}, geometry=geoms,
                             crs=self.crs).to_file(shp_dir / f"{self.prepared(name)}.shp")
        return shp_dir


def _out(src):
    name = (Path(src["file"]).stem if src.get("file") else src["table"]).lower()
    return src.get("out") or "mesh_brk_" + (name[4:] if name.startswith("brk_") else name)


def attr_lines(cfg, src, srid):
    """Lines of one source clipped to the AOI, 2D, in srid, with their cell_size and
    priority columns if the table has them -> [(LineString, cell_size, priority)]."""
    if src.get("file"):
        return [(l, None, None) for l in source_lines(cfg, src, srid)]
    from shapely import wkb
    schema = src["schema"] or cfg.schema
    with cfg.connect(src["db"]) as con, con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{schema}"."{src["table"]}"',))
        if cur.fetchone()[0] is None:
            raise ValueError(f'No table "{schema}"."{src["table"]}" in {src["db"]}')
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name=%s",
                    (schema, src["table"]))
        have = {r[0] for r in cur.fetchall()}
        cur.execute("SELECT Find_SRID(%s, %s, %s)", (schema, src["table"], src["geom"]))
        tsrid = int(cur.fetchone()[0])
        cs = "t.cell_size" if "cell_size" in have else "NULL"
        pr = "t.priority" if "priority" in have else "NULL"
        where = f' AND ({src["where"]})' if src.get("where") else ""
        cur.execute(f'''
            SELECT {cs}, {pr}, ST_AsBinary(ST_Transform(ST_Intersection(ST_Force2D(t."{src["geom"]}"), b.a), %s))
            FROM "{schema}"."{src["table"]}" t,
                 (SELECT ST_Transform(ST_GeomFromText(%s, %s), %s) AS a) b
            WHERE ST_Intersects(t."{src["geom"]}", b.a){where}''', (srid, cfg.aoi(srid).wkt, srid, tsrid))
        rows = cur.fetchall()
    out = []
    for c, p, g in rows:
        if g is None:
            continue
        g = wkb.loads(bytes(g))
        for q in getattr(g, "geoms", [g]):
            parts = getattr(q, "geoms", [q]) if q.geom_type == "MultiLineString" else [q]
            for part in parts:
                if part.geom_type == "LineString" and part.length > 0:
                    out.append((part, None if c is None else float(c), None if p is None else int(p)))
    return out


def source_lines(cfg, src, srid):
    """Lines of one source clipped to the AOI, 2D, in srid -> [LineString]."""
    if not src.get("file"):
        return cfg.lines_in_aoi(src["db"], src["schema"] or cfg.schema, src["table"], src["geom"],
                                srid=srid, where=src["where"])
    import geopandas as gpd
    from shapely import force_2d, intersection
    from shapely.ops import transform
    from pyproj import Transformer
    path = Path(cfg.path_gis) / src["file"]
    if not path.is_file():
        raise SystemExit(f"Source file not found: {path}")
    crs = gpd.read_file(path, rows=0).crs
    if crs is None:
        raise SystemExit(f"{path.name} has no CRS (missing .prj?)")
    epsg = crs.to_epsg()
    aoi_f = cfg.aoi(epsg) if epsg else transform(Transformer.from_crs(srid, crs, always_xy=True).transform, cfg.aoi(srid))
    kw = dict(bbox=aoi_f.bounds)
    if src.get("where"):
        kw["where"] = src["where"]
    gdf = gpd.read_file(path, **kw)
    gdf = gdf[gdf.geometry.notna()]
    clipped = gpd.GeoSeries(intersection(force_2d(gdf.geometry.values), aoi_f), crs=crs)
    clipped = clipped[~clipped.is_empty].to_crs(srid)
    out = []
    for g in clipped:
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "LineString" and p.length > 0:
                out.append(p)
            elif p.geom_type == "MultiLineString":
                out += [q for q in p.geoms if q.length > 0]
    return out


def read_refine(cfg, table, srid):
    """Refine polygons [(Polygon, cell_size, angle or None)], by priority (lower first)."""
    from shapely import wkb
    with cfg.connect(cfg.out_db) as con, con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{cfg.schema}"."{table}"',))
        if cur.fetchone()[0] is None:
            return []
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name=%s",
                    (cfg.schema, table))
        have = {r[0] for r in cur.fetchall()}
        ang = "angle" if "angle" in have else "NULL"
        pri = "priority" if "priority" in have else "NULL"
        cur.execute(f'SELECT ST_AsBinary(ST_Force2D(ST_Transform(geom, %s))), cell_size, {ang}, {pri} '
                    f'FROM "{cfg.schema}"."{table}" WHERE geom IS NOT NULL AND cell_size > 0', (srid,))
        rows = cur.fetchall()
    out = []
    for g, c, a, p in rows:
        g = wkb.loads(bytes(g))
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon":
                out.append((10 ** 6 if p is None else p, part, float(c), None if a is None else float(a)))
    return [(g, c, a) for _, g, c, a in sorted(out, key=lambda t: (t[0], t[2]))]


def read_flow(cfg, table, srid):
    """Flow zones [(Polygon, angle)] from the `flow` output; [] if the table is missing."""
    from shapely import wkb
    with cfg.connect(cfg.out_db) as con, con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{cfg.schema}"."{table}"',))
        if cur.fetchone()[0] is None:
            return []
        cur.execute(f'SELECT ST_AsBinary(ST_Transform(geom, %s)), angle FROM "{cfg.schema}"."{table}" '
                    f'WHERE geom IS NOT NULL AND angle IS NOT NULL', (srid,))
        rows = cur.fetchall()
    out = []
    for g, a in rows:
        g = wkb.loads(bytes(g))
        out += [(p, float(a)) for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"]
    return out


def read_overrides(cfg, table, srid):
    """Drawn override polygons [(polygon, angle or None)] from the project schema."""
    from shapely import wkb
    with cfg.connect(cfg.out_db) as con, con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{cfg.schema}"."{table}"',))
        if cur.fetchone()[0] is None:
            return []
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name=%s",
                    (cfg.schema, table))
        cols = {r[0] for r in cur.fetchall()}
        ang = "angle" if "angle" in cols else "NULL"
        cur.execute(f'SELECT ST_AsBinary(ST_Force2D(ST_Transform(geom, %s))), {ang} FROM "{cfg.schema}"."{table}" '
                    f'WHERE geom IS NOT NULL', (srid,))
        return [(wkb.loads(bytes(g)), None if a is None else float(a)) for g, a in cur.fetchall()]


def write_lines(con, schema, table, lines, srid, grid):
    """Replace "schema"."table" with [(LineString, cell_size, priority)]:
    id, length (integer), cell_size, priority, geom (snapped to grid)."""
    import shapely
    from psycopg2.extras import execute_values
    with con.cursor() as cur:
        cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
        cur.execute(f'CREATE TABLE "{schema}"."{table}" (id serial PRIMARY KEY, length integer, cell_size real, '
                    f'priority integer, geom geometry(LineString, {int(srid)}))')
        rows = []
        for l, c, p in lines:
            l = shapely.set_precision(l, grid)
            if l.is_empty or l.length == 0 or l.geom_type != "LineString":
                continue
            rows.append((int(round(l.length)), c, p, l.wkb_hex))
        if rows:
            execute_values(cur, f'INSERT INTO "{schema}"."{table}" (length, cell_size, priority, geom) VALUES %s',
                           rows, template=f"(%s, %s, %s, ST_GeomFromWKB(decode(%s, 'hex'), {int(srid)}))")
        cur.execute(f'CREATE INDEX ON "{schema}"."{table}" USING gist (geom)')
    con.commit()


def write_points(con, schema, table, pts, lab, srid, size=None):
    """Points: id, kind, cell_size (integer: the size of the set the point came from), geom."""
    size = np.full(len(pts), np.nan) if size is None else size
    with con.cursor() as cur:
        cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
        cur.execute(f'CREATE TABLE "{schema}"."{table}" (id serial PRIMARY KEY, kind text, cell_size integer, '
                    f'geom geometry(Point, {int(srid)}))')
        from psycopg2.extras import execute_values
        execute_values(cur, f'INSERT INTO "{schema}"."{table}" (kind, cell_size, geom) VALUES %s',
                       [(str(k), None if not np.isfinite(c) else int(round(c)), round(float(x), 2), round(float(y), 2))
                        for (x, y), k, c in zip(pts, lab, size)],
                       template=f"(%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), {int(srid)}))", page_size=20000)
        cur.execute(f'CREATE INDEX ON "{schema}"."{table}" USING gist (geom)')
    con.commit()


def write_cells(con, schema, table, cells, lab, srid, cs, issues=None, size=None):
    """Cells: id (= point id), kind, cell_size (integer: the point's set), area (integer), vertices (= faces,
    except where the perimeter cuts a cell), issue (mesh/check.py reasons, NULL = none), geom."""
    import shapely
    from psycopg2.extras import execute_values
    with con.cursor() as cur:
        cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
        cur.execute(f'CREATE TABLE "{schema}"."{table}" (id integer PRIMARY KEY, kind text, cell_size integer, area integer, '
                    f'vertices integer, issue text, geom geometry(MultiPolygon, {int(srid)}))')
        rows = []
        for k, c in cells:
            c = shapely.set_precision(c, 0.01)
            parts = [q for q in getattr(c, "geoms", [c]) if q.geom_type == "Polygon"]
            if not parts:
                continue
            g = shapely.MultiPolygon(parts)
            c_k = None if size is None or not np.isfinite(size[k]) else int(round(size[k]))
            rows.append((k + 1, str(lab[k]), c_k, int(round(g.area)), len(parts[0].exterior.coords) - 1,
                         (issues[k] or None) if issues else None, g.wkb_hex))
        execute_values(cur, f'INSERT INTO "{schema}"."{table}" (id, kind, cell_size, area, vertices, issue, geom) '
                       'VALUES %s', rows, template=f"(%s, %s, %s, %s, %s, %s, ST_GeomFromWKB(decode(%s, 'hex'), {int(srid)}))",
                       page_size=10000)
        cur.execute(f'CREATE INDEX ON "{schema}"."{table}" USING gist (geom)')
    con.commit()


def write_zones(con, schema, table, zones, srid):
    """Replace "schema"."table": id, angle (0.1), coherence (0.01), source, geom (MultiPolygon, 0.01)."""
    import shapely
    from shapely.geometry import MultiPolygon
    with con.cursor() as cur:
        cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
        cur.execute(f'CREATE TABLE "{schema}"."{table}" (id serial PRIMARY KEY, angle numeric(4,1), '
                    f'coherence numeric(3,2), source text, geom geometry(MultiPolygon, {int(srid)}))')
        for z in zones:
            g = shapely.set_precision(z["geom"], 0.01)
            g = MultiPolygon([p for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon"])
            if g.is_empty:
                continue
            cur.execute(f'INSERT INTO "{schema}"."{table}" (angle, coherence, source, geom) '
                        f'VALUES (%s, %s, %s, ST_GeomFromWKB(decode(%s, \'hex\'), %s))',
                        (None if z["angle"] is None else round(z["angle"], 1),
                         None if z["coherence"] is None else round(z["coherence"], 2),
                         z["source"], g.wkb_hex, int(srid)))
        cur.execute(f'CREATE INDEX ON "{schema}"."{table}" USING gist (geom)')
    con.commit()
