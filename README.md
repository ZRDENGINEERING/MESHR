# MESHR

Mesh tools for HEC-RAS 2D models.

Builds computation points for a clean mesh with as few cells as possible: few tiny
faces or cells over 8 sides, the grid lined up with the terrain's slope, cell faces on
streams and roads. Points and breaklines are written straight into the RAS geometry, and
RAS builds the mesh from them.

MESHR doesn't include any HEC-RAS files. It is not made, reviewed or endorsed
by the US Army Corps of Engineers or the Hydrologic Engineering Center.

**Back up your model first.** These tools write into geometry files in place.
Close HEC-RAS before running `mesh` or `rascheck`, so the geometry files aren't in use.

## Requirements

- Python 3.10 or later with numpy, scipy, shapely 2, h5py, geopandas, pyogrio, pyproj,
  rasterio: `pip install -r requirements.txt`
- psycopg2 for the PostGIS option only: `pip install psycopg2-binary`
- HEC-RAS to build the mesh from the points (tested with 7.0.2 on Windows)

## Set up

1. In `src/`, copy `main_mesh.example.py` to `main_mesh.py` and set the paths in it.
   Git ignores your copy.
2. Open the folder in VS Code and run a configuration with F5, or run
   `python main_mesh.py <command>` in `src/`.

| Config | Command | What it does |
|---|---|---|
| 00 MESH breakline prep | `brkprep` | cleans stream and road lines into breaklines |
| 01 MESH flow | `flow` | finds the grid rotation from the terrain |
| 02 MESH mesh | `mesh` | builds and checks the points, writes them into the geometry |
| 90 MESH rascheck | `rascheck` | tests that RAS accepts what MESHR writes |

Settings are at the top of `src/mesh/workflow.py`.

**Units:** every size and distance is in the units of the model's CRS, and nothing is
converted. The defaults were chosen for models in feet: `cell_size` 200 is 200 ft there but
200 m in a metric model. For a metric model, change `cell_size`, `extend_dist`,
`terrain_cell`, `block_size` and any `cell_size` on your lines and refine polygons.

## Layout

| Folder | Holds |
|---|---|
| `src/core` | `ras_geom.py`: reading and writing the RAS geometry, text and HDF; `ras_mesh.py`: builds cells and faces, whole or only near changed points (used by PTABR's `run`, not by a command here). `src/mesh/patch.py`: moves the points along a changed breakline |
| `src/mesh` | `workflow.py` settings and commands; `brkprep.py`, `flow.py`, `build.py`, `check.py` the steps; `store_gpkg.py` and `store_pg.py` where project data is read and written |

# Mesh

## Project data

Set `MESH_GPKG` in `main_mesh.py` to a GeoPackage. It holds the lines you supply and
everything MESHR writes:

| Layer | |
|---|---|
| `streams`, `roads` | your line layers; at least one. Optional columns `cell_size` (cell size along the line) and `priority` (lower wins where lines compete) |
| `mesh_refine` | optional polygons with their own grid: `cell_size`, optional `angle`, `priority` |
| `mesh_flow_zones` | optional polygons that override the flow zones: optional `angle` |
| `mesh_brk_streams`, `mesh_brk_roads` | written by `brkprep` |
| `mesh_flow` | written by `flow` |
| `mesh_points`, `mesh_cells` | written by `mesh` |

The lines can also stay in their own files (shapefile, file geodatabase, GeoJSON or
anything else GDAL reads). Set `STREAMS` and/or `ROADS` in `main_mesh.py`; they replace
the layer of that name, and everything else still goes in the GeoPackage:

```python
STREAMS = r"C:\path\to\streams.shp"
ROADS   = (r"C:\path\to\lines.gdb", "roads_2024")    # name the layer when the file has several
```

Inputs can be in any CRS. The mesh CRS is read from the geometry HDF, or from the
projection file named in the `.rasmap` next to it when the HDF has none. Run
`brkprep`, `flow` and `mesh` in that order.

## `brkprep` (breakline prep)

Road and stream centerlines → clean breaklines, `mesh_brk_<source>`.

Steps (`src/mesh/brkprep.py`):

1. **Crop:** lines are clipped to the 2D area's perimeter (PostGIS: to the project
   AOI), Z/M dropped, and put in the mesh CRS.
2. **Dedupe:** coordinates snapped to `snap_grid` (0.01); exact and overlapping
   duplicates collapse into one line.
3. **Merge:** pieces joined end to end wherever only two pieces meet.
4. **Extend:** a free end (touching nothing, not on the edge of the area) is extended
   straight along its last segment up to `extend_dist` (25); the extension is
   kept only if it reaches another line, of either source.
5. **Break:** every line is split at every crossing or touch with any line,
   roads at streams included, then re-merged where only two pieces of the same
   source meet. Lines end only at junctions or free ends; in-line vertices left
   by joins are dropped.

Lines with different `cell_size` or `priority` are cleaned as separate groups and
never merged into one line. Where lines share linework, the higher-priority one
keeps it, then the first source in `order`. Output columns: `length` (integer),
`cell_size`, `priority`. Layers are replaced on each run.

## `flow`

Base grid rotation for the 2D area in `RAS_GEOM`, from the model's own terrain
(`src/mesh/flow.py`), settings in `FLOW` and `MESH` (`cell_size` 200).

1. **Terrain:** the terrain layer named in the geometry HDF (`Terrain Layername`)
   is found in the `.rasmap` next to the geometry (the HDF's own terrain path is
   often stale), and its `.tif` files and priorities are read from the terrain
   `.hdf`. The `.tif`s are read at `terrain_cell` (50, averaged) over the 2D
   area's perimeter, highest priority first, in memory. No contours needed.
2. **Blocks:** the area is split into `block_size` squares (5,000). Each block's
   direction is the average slope direction of its cells, weighted by
   steepness. The base grid is square, so directions are averaged modulo 90
   degrees: flow down the valley and off the side slopes toward the channel
   call for the same grid and reinforce each other.
3. **Smooth:** each block is averaged with its 8 neighbours `smooth_passes`
   times (1); blocks with no slope take their neighbours' direction.
4. **Merge:** neighbouring blocks within `merge_tol` degrees (15) of the zone
   they would join become one zone with one rotation, so the mesh only has
   seams where the valley turns.
5. **Limit:** while there are more than `max_zones` zones (4), the smallest is
   folded into the touching zone whose direction is closest; each zone's angle
   is the average over its whole area.
6. **Override:** polygons in `mesh_flow_zones` (optional column
   `angle`) replace what they cover: their `angle` if set, otherwise
   the average of the cells inside them. Skipped if the table doesn't exist.

Output `mesh_flow`, in the terrain's CRS: one MultiPolygon per
zone with `angle` (grid rotation: azimuth of one grid axis, 0-90 degrees
clockwise from grid north, 0.1), `coherence` (0-1: near 1 = one clear
direction) and `source`. An angle near 90 is the same grid as one near 0.

## `mesh`

Computation points for the 2D area in `RAS_GEOM` (`src/mesh/build.py`,
settings `MESH`):

1. **Base grid:** square cells of `cell_size` (200), rotated to `angle`
   (azimuth of a grid axis, 0 = north-south / east-west).
2. **Breakline rows:** for every line in the breakline prep outputs
   (`mesh_brk_*`, streams first, then roads), a pair of points every cell
   along it, half a cell either side, so a cell face lies on the line.
   **Bridges and other structures:** every SA/2D connection in the geometry with this
   2D area on both sides (bridges, culverts, weirs, gates) gets the same pairs of points,
   before any breakline, so it wins where they compete. Its cell size is the spacing saved
   with it in RAS; if that is blank, `structure_size`, or `cell_size` when that is None
   (default). The connections themselves are not changed or written as breaklines.
3. **Perimeter row:** points half a cell inside the perimeter, every cell, so
   edge cells are whole cells.
4. **Flow zones:** with `use_flow` (default True) each zone from `flow`
   (`mesh_flow`) gets the base grid at the default cell size,
   rotated to the zone's `angle`. `angle` is used only where no zone covers.
   Skipped if the table doesn't exist.
5. **Refine polygons:** `mesh_refine` (optional; columns
   `geom`, `cell_size`, optional `angle` and `priority`, drawn or made by code)
   each get their own grid; the base grid covers the rest.
6. **Thin:** structure rows, then breakline rows (by `priority`, each at its own `cell_size`), then
   the perimeter row, refine polygons, flow zones and base grid; a point closer than
   `min_spacing` (0.6) x its own cell size to one already kept is dropped.

More than 8 faces: RAS can't use a cell with more than 8 faces, so after
thinning each such cell is repaired (faces RAS collapses not counted): a cell
larger than one cell area gets an extra point at its centroid (`kind` = fix),
a smaller one loses its point (perimeter points kept). This is repeated a few times
and can leave a cell or two; the run prints how many points were added and removed.
RAS may not complete a mesh with such a cell, so the run lists their points: if RAS
reports an error, delete them in RAS Mapper and regenerate.

Transition rows: a breakline finer than the base cell size (streams at 50 ft)
gets rows of points either side at double its size, then double again, while
that stays under the base size (50 ft streams, 200 ft base: one 100 ft row each
side), so cells never jump more than double from one to the next (`kind` =
transition). Each point keeps the cell size of the set it came from
(`mesh_points.cell_size`); zeroing, the over-8 repair, the short-face count and
the checks measure against it, a face against the smaller of its two cells.
Zeroing moves repair and transition points first, then grid points, breakline
points last.

Short faces: four points almost on one circle leave a very short face between
two cells. `zero_short` (0.05, RAS's own Min Face Length Ratio) makes faces under
that fraction of the cell size zero length: one of the four points is moved onto
the circle through the other three, so the four cells meet in one corner. RAS's
ratio is read from the geometry HDF (0.05 if not set).

The run reports, for cells more than one cell from the perimeter:

    faces under 0.05 x their cell size made zero length: N
    faces under 0.05 x their cell size left (RAS collapses them, Min Face Length Ratio): N
    cells: 0 with more than 8 faces

With zero_short above RAS's ratio, a line for the faces in between (which RAS
keeps) is added. `mesh_cells` shows the plain Voronoi.

Edge checks (`src/mesh/check.py`; checks only, nothing is moved). Each flagged cell
gets its reasons in the `issue` column of `mesh_cells`:

- perimeter cells (within one cell of the perimeter, clipped as RAS clips them):
  `over8` more than 8 faces (shared edges RAS keeps + one face per stretch of
  perimeter), `small` clipped under `check_small` (0.25) x a full cell,
  `split` cut in pieces by the perimeter, `near` point outside the
  perimeter or within RAS's Min Face Length Ratio x its cell size of it
- breaklines: length further than `check_off` (0.1) x the line's cell size from
  a cell face, i.e. running through cells instead of along faces; cells holding
  it get `breakline`, or `structure` along a bridge or other SA/2D connection
- refine polygon / flow zone edges: over-8 and short-face counts for the cells
  along them, and `jump` where a neighbour is over `check_jump` (2.5) x the size (square root of area)

    
Output `mesh_points` (`kind`: structure / streams / roads / perimeter /
transition / refine / base / fix), `mesh_cells` (the cells RAS builds from those points: Voronoi
clipped to the perimeter; `id` = point id, `kind`, `area`, `vertices`) and a short check of the cells RAS will build (cells with more than 8 faces, faces under a tenth of a cell). With `write_ras = True` (default) the
points and the breaklines are also written into `RAS_GEOM` (in place: point it
at a Save Geometry As copy), then regenerate in RAS. Don't run Enforce: it
replaces the points along the breaklines with RAS's own, and don't use
"Generate Computation Points", which replaces them all.

**Existing breaklines are replaced:** writing removes every breakline in the geometry that
touches the 2D area, hand-drawn ones included, and puts in the prepared lines. To keep one,
add it to your `streams` or `roads` lines. If there are no prepared lines in the area but the
geometry has breaklines there, `mesh` stops before changing anything: run `brkprep` first, or
set `write_ras = False` to build the points without writing them into the geometry.

## `rascheck`

A test that RAS accepts what MESHR writes. Set `RAS_GEOM` in `main_mesh.py`
to a `.g##` file **in a copy of the geometry** (RAS: Save Geometry As), and
`WRITE["area"]` in `src/mesh/workflow.py` if it has more than one 2D area. The command reads that
area's computation points, breaklines and refinement regions and writes them
straight back into the `.g##` and `.g##.hdf` (`src/core/ras_geom.py`). Then open it
in RAS 7 and regenerate the mesh: the cell count should match the original.

`WRITE["check_drop"]` (default 0) instead removes that many points nearest the
middle of the area before writing. After regenerating, RAS should show the
lower cell count and a patch of large cells at the printed location, which
proves it rebuilt from the points MESHR wrote.

How RAS 7.02 stores the pieces, and what MESHR writes:

| Piece | `.g##` text | `.g##.hdf` |
|---|---|---|
| Perimeter | `Storage Area Surface Line=` | `2D Flow Areas/Polygon Points` (read only) |
| Computation points | `Storage Area 2D Points=` | `2D Flow Areas/Cell Points`, `Cell Info`, `Attributes` cell count |
| Breaklines | `BreakLine Name / CellSize Min / CellSize Max / Near Repeats / Protection Radius / Polyline` | `2D Flow Area Break Lines/` |
| Refinement regions | not stored | `2D Flow Area Refinement Regions/` |
| Built cells and faces | — | `2D Flow Areas/<area>/`, never deleted. RAS ties the cells to the points by time: the area's `Data Date` equals the text's `PointsPerimeterTime` when they match. Same points: both stamped. New points: `Data Date` left older, so RAS sees the cells as out of date and rebuilds them on regenerate |

Breaklines and refinement regions touching the area's perimeter are replaced;
any outside it are kept. Text format: CRLF, coordinates right-justified in
16-character fields, four per line, as many significant digits as fit.
`Storage Area 2D PointsPerimeterTime` is set to the write time.


## PostGIS option

Project data can be in PostGIS instead of a GeoPackage. Leave out `MESH_GPKG` and set
`ZRDBASE_SRC` to the folder of a project module, `zrdcfg.py` (not included). Its
`ProjectCfg` class supplies the database connection, schema, CRS and area of interest
(AOI). Tables have the same names as the layers above, in the project's schema.

With PostGIS, `brkprep` first runs `brkcut`, which cuts large line layers to the AOI and
saves them as the project's own `brk_` tables (`src/mesh/brkcut.py`, settings
`BRKCUT`).

Lines crossing the AOI are clipped to it (the AOI goes to the source's SRID so
its spatial index does the work), Z/M dropped, put in the project CRS
(MultiLineString), and written with all of the source's columns and types plus
`brk_id`, and two columns for meshing, filled by rule from the source settings:

- `cell_size` (real): cell size along that line; NULL = `MESH["cell_size"]`
- `priority` (integer): lower wins where lines compete; NULL = source order

Each rule is a number, a SQL expression on the source's own columns (e.g.
`"CASE WHEN ftype = 460 THEN 100 END"`), or `None`. Defaults: streams priority 1
and cell_size 50, roads priority 2 and no cell_size. `overwrite` is True, so `brk_`
tables are recut on every run; set it to False to keep hand edits. Optional `where` filter per source.

# Disclaimer

MESHR is provided as is, without warranty. It writes HEC-RAS geometry files
outside the normal HEC-RAS workflow. You are responsible for checking the mesh
and results, and for any engineering use of them. HEC-RAS is developed by the
US Army Corps of Engineers, Hydrologic Engineering Center, and has its own
[terms of use](https://www.hec.usace.army.mil/software/terms_and_conditions.aspx).

# License

MIT, see [LICENSE](LICENSE).
