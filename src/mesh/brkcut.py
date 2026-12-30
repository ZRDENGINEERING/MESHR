"""
mesh/brkcut.py
==============
`brkcut` command: cut the large line layers to the project AOI and save them as
the project's own breakline tables, "_<proj_num>"."brk_<table>" in zrdproj, for
breakline prep (`brkprep`) to refine.

Per source: lines crossing the AOI are clipped to it (the AOI is taken to the
source table's SRID so its spatial index does the work), Z/M dropped, put in the
project CRS, and written with all of the source's columns (types kept). A brk_
table that already exists is skipped unless overwrite is on, so hand edits are
not lost.

Two columns are added for meshing, filled from the source settings: `cell_size`
(real; NULL = the mesh default) and `priority` (integer; lower wins where lines
compete; NULL = source order). Each setting is a number, a SQL expression on the
source's own columns (e.g. "CASE WHEN ftype = 460 THEN 100 END"), or None.
They can be edited by hand afterwards.
"""
from __future__ import annotations


def cut_table(cfg, src, out_con, out_table, srid, overwrite):
    """-> number of rows written, or None if skipped (table exists)."""
    schema, table, geom = src["schema"], src["table"], src["geom"]
    with out_con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{cfg.schema}"."{out_table}"',))
        if cur.fetchone()[0] is not None and not overwrite:
            return None
    aoi = cfg.aoi(srid)
    with cfg.connect(src["db"]) as con, con.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (f'"{schema}"."{table}"',))
        if cur.fetchone()[0] is None:
            raise SystemExit(f'No table "{schema}"."{table}" in {src["db"]}')
        cur.execute("SELECT Find_SRID(%s, %s, %s)", (schema, table, geom))
        tsrid = int(cur.fetchone()[0])
        # attribute columns and their exact types
        cur.execute("""
            SELECT a.attname, format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            WHERE a.attrelid = %s::regclass AND a.attnum > 0 AND NOT a.attisdropped AND a.attname <> %s
            ORDER BY a.attnum""", (f'"{schema}"."{table}"', geom))
        cols = [c for c in cur.fetchall() if c[0] not in ("cell_size", "priority", "brk_id")]
        sel = ", ".join(f't."{c}"' for c, _ in cols)
        where = f' AND ({src["where"]})' if src.get("where") else ""
        cs_expr = "NULL" if src.get("cell_size") is None else str(src["cell_size"])
        pr_expr = "NULL" if src.get("priority") is None else str(src["priority"])
        import psycopg2
        try:
            cur.execute(f'''
            SELECT {sel + ", " if sel else ""}({cs_expr})::real, ({pr_expr})::integer,
                   ST_AsBinary(ST_Multi(ST_CollectionExtract(
                       ST_Transform(ST_Intersection(ST_Force2D(t."{geom}"), b.a), %s), 2)))
            FROM "{schema}"."{table}" t,
                 (SELECT ST_Transform(ST_GeomFromText(%s, %s), %s) AS a) b
            WHERE ST_Intersects(t."{geom}", b.a){where}''', (srid, aoi.wkt, srid, tsrid))
        except psycopg2.errors.UndefinedColumn as e:
            raise SystemExit(f'where on "{schema}"."{table}": {str(e).splitlines()[0]}\n  columns: '
                             + ", ".join(f'"{c}"' if c != c.lower() else c for c, _ in cols))
        rows = [r for r in cur.fetchall() if r[-1] is not None]
    with out_con.cursor() as cur:
        cur.execute(f'DROP TABLE IF EXISTS "{cfg.schema}"."{out_table}"')
        defs = ", ".join(f'"{c}" {t}' for c, t in cols)
        cur.execute(f'CREATE TABLE "{cfg.schema}"."{out_table}" (brk_id serial PRIMARY KEY, '
                    f'{defs + ", " if defs else ""}cell_size real, priority integer, '
                    f'geom geometry(MultiLineString, {int(srid)}))')
        names = ", ".join([f'"{c}"' for c, _ in cols] + ["cell_size", "priority"])
        ph = ", ".join(["%s"] * (len(cols) + 2))
        sql = (f'INSERT INTO "{cfg.schema}"."{out_table}" ({names + ", " if names else ""}geom) '
               f'VALUES ({ph + ", " if ph else ""}ST_GeomFromWKB(%s, %s))')
        cur.executemany(sql, [tuple(r[:-1]) + (bytes(r[-1]), int(srid)) for r in rows])
        cur.execute(f'CREATE INDEX ON "{cfg.schema}"."{out_table}" USING gist (geom)')
    out_con.commit()
    return len(rows)
