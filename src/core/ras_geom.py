"""
core/ras_geom.py
================
Read and write the mesh pieces of a HEC-RAS 7 geometry: the .g## text file and
its .g##.hdf, for one 2D flow area.

  piece                 .g## text                         .g##.hdf
  perimeter             Storage Area Surface Line=        2D Flow Areas/Polygon Points   (read from HDF only)
  computation points    Storage Area 2D Points=           2D Flow Areas/Cell Points (+ Cell Info, Attributes Cell Count)
  breaklines            BreakLine Name/CellSize/...       2D Flow Area Break Lines/
  refinement regions    (not stored in text)              2D Flow Area Refinement Regions/
  built cells / faces   -                                 2D Flow Areas/<area>/          (never deleted; "Data Date"
                                                                                        stamped only when the stored
                                                                                        cells match the points, else
                                                                                        left older so RAS rebuilds)

Breaklines and refinement regions are not tied to an area in the files; the ones
replaced are those touching the area's perimeter, others are kept.

Text format matched to a RAS 7.02 file: CRLF, coordinates in 16-character fields,
four per line, as many significant digits as fit.
"""
from __future__ import annotations

import datetime as dt
import math
import shutil
from pathlib import Path

import numpy as np

CRLF = "\r\n"
BRK_KEYS = ("BreakLine Name=", "BreakLine CellSize Min=", "BreakLine CellSize Max=",
            "BreakLine Near Repeats=", "BreakLine Protection Radius=", "BreakLine Polyline=")
G_BRK = "Geometry/2D Flow Area Break Lines"
G_REG = "Geometry/2D Flow Area Refinement Regions"
G_AREA = "Geometry/2D Flow Areas"
G_STR = "Geometry/Structures"


# ---------------------------------------------------------------- number formats
def f16(v):
    """A coordinate as RAS writes it: right-justified in 16 characters, as many
    significant digits as fit."""
    for p in range(15, 0, -1):
        s = f"{v:.{p}g}"
        if len(s) <= 16:
            return s.rjust(16)
    raise ValueError(v)


def coord_lines(xy):
    flat = np.asarray(xy, float).ravel()
    return ["".join(f16(v) for v in flat[k:k + 4]) for k in range(0, len(flat), 4)]


def parse_coords(lines, n):
    vals = []
    for l in lines:
        vals += [float(l[j:j + 16]) for j in range(0, len(l), 16) if l[j:j + 16].strip()]
    return np.array(vals[:2 * n], float).reshape(-1, 2)


def num(v):
    """CellSize / repeats as RAS writes them: blank when unset, integers without .0."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def ras_time(now=None):
    now = now or dt.datetime.now()
    return now.strftime("%d%b%Y %H:%M:%S")          # 12Nov2026 15:52:26


# ---------------------------------------------------------------- read
class RasGeom:
    """One RAS 7 geometry (.g## + .g##.hdf), one 2D flow area."""

    def __init__(self, g_path, area=None):
        self.g = Path(g_path)
        self.hdf = Path(str(self.g) + ".hdf")
        raw = self.g.read_bytes().decode("latin-1")
        self.lines = raw.split(CRLF)
        areas = [l.split("=", 1)[1].split(",")[0].strip() for l in self.lines if l.startswith("Storage Area=")]
        if area is None:
            if len(areas) != 1:
                raise ValueError(f"{self.g.name} has {len(areas)} storage / 2D areas {areas}; set the area name")
            area = areas[0]
        if area not in areas:
            raise ValueError(f"No area '{area}' in {self.g.name} (found {areas})")
        self.area = area
        self._read()

    def _area_block(self, L=None):
        """(start, end) line indexes of this area's Storage Area section in L (default:
        the file as read)."""
        L = self.lines if L is None else L
        s = next(k for k, l in enumerate(L)
                 if l.startswith("Storage Area=") and l.split("=", 1)[1].split(",")[0].strip() == self.area)
        e = next((k for k in range(s + 1, len(L))
                  if L[k].startswith(("Storage Area=", "BreakLine Name=", "Connection=", "BC Line Name=",
                                      "LCMann", "River Reach=", "Lateral Weir"))), len(L))
        return s, e

    def _read(self):
        import h5py
        L = self.lines
        s, e = self._area_block()
        k = next(i for i in range(s, e) if L[i].startswith("Storage Area 2D Points="))
        n = int(L[k].split("=")[1])
        self.points = parse_coords(L[k + 1:k + 1 + (2 * n + 3) // 4], n)
        # breaklines (text)
        self.breaklines = []
        i = 0
        while i < len(L):
            if L[i].startswith("BreakLine Name="):
                vals = [L[i + j].split("=", 1)[1] for j in range(5)]
                n = int(L[i + 5].split("=")[1])
                nl = (2 * n + 3) // 4
                xy = parse_coords(L[i + 6:i + 6 + nl], n)
                cs = [float(v) if v.strip() else None for v in vals[1:3]]
                self.breaklines.append(dict(name=vals[0], near=cs[0], far=cs[1],
                                            repeats=int(vals[3] or 0), protect=vals[4].strip() == "-1", xy=xy))
                i += 6 + nl
            else:
                i += 1
        # refinement regions (HDF only)
        self.regions = []
        with h5py.File(self.hdf, "r") as h:
            # perimeter from the HDF (the text writes it two values per line)
            att = h[f"{G_AREA}/Attributes"][:]
            names = [a.decode().strip() if isinstance(a, bytes) else str(a).strip() for a in att["Name"]]
            p0, pn = h[f"{G_AREA}/Polygon Info"][names.index(self.area)][:2]
            self.perimeter = h[f"{G_AREA}/Polygon Points"][p0:p0 + pn]
            # RAS collapses faces shorter than this x cell size when it builds the mesh
            grp = h[G_AREA].get(self.area)
            r = grp.attrs.get("Min Face Length Ratio") if grp is not None else None
            self.min_face_ratio = float(r) if r is not None else 0.05
            if G_REG in h and "Attributes" in h[G_REG]:
                att = h[G_REG]["Attributes"][:]
                info = h[G_REG]["Polygon Info"][:]
                pts = h[G_REG]["Polygon Points"][:]
                for a, (p0, pn, _, _) in zip(att, info):
                    r = {nm: a[nm] for nm in att.dtype.names}
                    r["Name"] = r["Name"].decode() if isinstance(r["Name"], bytes) else r["Name"]
                    r["xy"] = pts[p0:p0 + pn]
                    self.regions.append(r)
            self.structures = self._read_structures(h)
            self._reg_dtype = h[G_REG]["Attributes"].dtype if G_REG in h and "Attributes" in h[G_REG] else None
            self._brk_dtype = h[G_BRK]["Attributes"].dtype if G_BRK in h and "Attributes" in h[G_BRK] else None

    def _read_structures(self, h):
        """SA/2D connections (bridges, culverts, weirs, gates) with this area on both sides
        -> [dict(name, near, xy)]; near: the cell spacing saved in RAS, None = blank. Read only."""
        if G_STR not in h or "Attributes" not in h[G_STR] or "Centerline Info" not in h[G_STR]:
            return []
        s = h[G_STR]
        text = lambda v: v.decode("latin-1").strip() if isinstance(v, bytes) else str(v).strip()
        att, pts = s["Attributes"][:], s["Centerline Points"][:]
        out = []
        for a, (p0, pn) in zip(att, s["Centerline Info"][:, :2]):
            if text(a["US SA/2D"]) != self.area or text(a["DS SA/2D"]) != self.area or pn < 2:
                continue
            near = float(a["Cell Spacing Near"]) if "Cell Spacing Near" in att.dtype.names else 0.0
            out.append(dict(name=text(a["Connection"]), near=near if near > 0 else None, xy=pts[p0:p0 + pn]))
        return out

    # ------------------------------------------------------------ projection
    def projection(self):
        """The geometry's projection as WKT: from its HDF, else (RAS often leaves it out there) from the projection file
        named in the .rasmap next to it, the project's own .rasmap first. "" if there is none."""
        import h5py
        import xml.etree.ElementTree as ET
        with h5py.File(self.hdf, "r") as h:
            wkt = h.attrs.get("Projection", b"")
        wkt = wkt.decode() if isinstance(wkt, bytes) else str(wkt)
        if wkt.strip():
            return wkt
        for rm in sorted(self.g.parent.glob("*.rasmap"), key=lambda p: (p.stem.lower() != self.g.stem.lower(), p.name)):
            e = ET.parse(rm).getroot().find("RASProjectionFilename")
            if e is not None and e.get("Filename"):
                prj = (rm.parent / e.get("Filename").replace("\\", "/")).resolve()
                if not prj.is_file():
                    raise SystemExit(f"Projection file named in {rm.name} not found: {prj}")
                return prj.read_text(encoding="utf-8-sig")
        return ""

    # ------------------------------------------------------------ terrain
    def terrain_tifs(self):
        """The geometry's terrain -> [.tif paths], highest priority first.
        Layer name from the geometry HDF ("Terrain Layername"); that layer's .hdf
        from the .rasmap next to the geometry (the HDF's own terrain path is often
        stale); the .tif list and priorities from the terrain .hdf."""
        import h5py
        import xml.etree.ElementTree as ET
        with h5py.File(self.hdf, "r") as h:
            name = h["Geometry"].attrs.get("Terrain Layername", b"")
        name = name.decode() if isinstance(name, bytes) else str(name)
        if not name:
            raise ValueError(f"{self.hdf.name}: no terrain associated with the geometry")
        hdf = None
        for rm in sorted(self.g.parent.glob("*.rasmap")):
            for lay in ET.parse(rm).getroot().iter("Layer"):
                if lay.get("Type") == "TerrainLayer" and lay.get("Name") == name:
                    hdf = (rm.parent / lay.get("Filename").replace("\\", "/")).resolve()
                    break
            if hdf:
                break
        if hdf is None:
            raise ValueError(f"Terrain layer '{name}' not found in a .rasmap next to {self.g.name}")
        if not hdf.is_file():
            raise ValueError(f"Terrain file not found: {hdf}")
        tifs = []
        with h5py.File(hdf, "r") as h:
            for k, grp in h["Terrain"].items():
                if isinstance(grp, h5py.Group) and "File" in grp.attrs:
                    f = grp.attrs["File"]
                    f = f.decode() if isinstance(f, bytes) else str(f)
                    tifs.append((int(grp.attrs.get("Priority", 0)), hdf.parent / f.replace("\\", "/")))
        if not tifs:
            raise ValueError(f"{hdf.name} lists no terrain .tif files")
        return [p for _, p in sorted(tifs, key=lambda t: t[0])]

    # ------------------------------------------------------------ helpers
    def _in_area(self, xy):
        from shapely.geometry import LineString, Polygon
        poly = Polygon(self.perimeter)
        g = LineString(xy) if len(xy) > 1 else None
        return g is not None and g.intersects(poly)

    # ------------------------------------------------------------ write
    def write(self, out_g, points, breaklines, regions, now=None, mesh=None):
        """Write the geometry to out_g (+ .hdf) with this area's points, breaklines and
        refinement regions replaced. Breaklines / regions outside the area are kept.
        breaklines: [dict(name, near, far, repeats, protect, xy)]
        regions:    [dict(Name, Spacing dx, Spacing dy, ..., xy)]  (HDF attribute fields)
        mesh:       ras_mesh.Mesh built from these points; without it RAS builds the cells"""
        import h5py
        out_g = Path(out_g)
        out_h = Path(str(out_g) + ".hdf")
        stamp = ras_time(now)
        pts = np.asarray(points, float)
        current = self._mesh_matches(pts)
        if mesh is None and not current and self._mesh_time() == stamp.upper():
            stamp = ras_time((now or dt.datetime.now()) + dt.timedelta(seconds=1))   # equal times mean current cells
        L = list(self.lines)

        # --- text: points
        s, e = self._area_block(L)
        k = next(i for i in range(s, e) if L[i].startswith("Storage Area 2D Points="))
        n_old = int(L[k].split("=")[1])
        L[k:k + 1 + (2 * n_old + 3) // 4] = [f"Storage Area 2D Points= {len(pts)} "] + coord_lines(pts)
        s, e = self._area_block(L)
        for i in range(s, e):
            if L[i].startswith("Storage Area 2D PointsPerimeterTime="):
                L[i] = f"Storage Area 2D PointsPerimeterTime={stamp}"

        # --- text: breaklines (replace those in this area, keep the rest, same place)
        keep = [b for b in self.breaklines if not self._in_area(b["xy"])]
        allb = keep + list(breaklines)
        first = next((i for i, l in enumerate(L) if l.startswith("BreakLine Name=")), None)
        if first is not None:
            last = first
            while last < len(L) and L[last].startswith("BreakLine Name="):
                n = int(L[last + 5].split("=")[1])
                last += 6 + (2 * n + 3) // 4
        else:                                   # none yet: after this area's section
            first = last = self._area_block(L)[1]
        rec = []
        for b in allb:
            rec += [f"BreakLine Name={b['name']}", f"BreakLine CellSize Min={num(b['near'])}",
                    f"BreakLine CellSize Max={num(b['far'])}", f"BreakLine Near Repeats={int(b['repeats'] or 0)}",
                    f"BreakLine Protection Radius={-1 if b['protect'] else 0}",
                    f"BreakLine Polyline= {len(b['xy'])} "] + coord_lines(b["xy"])
        L[first:last] = rec

        # --- write both files
        if out_h.resolve() != self.hdf.resolve():
            shutil.copyfile(self.hdf, out_h)
        regs_keep = [r for r in self.regions if not self._in_area(np.asarray(r["xy"]))]
        # RAS ties its stored cells to the points by time: the area's "Data Date" equals the
        # text's PointsPerimeterTime when the cells were built from these points. Nothing is
        # deleted: unchanged points -> both stamped (cells still current); changed points ->
        # Data Date left as RAS set it, older than the points, so RAS treats the cells as out
        # of date and rebuilds them, as it does after editing points itself.
        # HDF opened before the text is written: if either file is locked, neither is changed
        try:
            h = h5py.File(out_h, "r+")
        except OSError as err:
            raise SystemExit(f"Can't open {out_h.name} for writing, nothing written to the geometry. "
                             f"Close HEC-RAS and anything else using it, then run again. ({err})")
        with h:
            out_g.write_bytes(CRLF.join(L).encode("latin-1"))
            self._h_points(h, pts)
            self._h_breaklines(h, allb)
            self._h_regions(h, regs_keep + list(regions))
            grp = h[G_AREA]
            if mesh is not None:
                from core import ras_mesh
                ras_mesh.put(grp[self.area], mesh, stamp)
                current = True
            elif self.area in grp and current:
                grp[self.area].attrs["Data Date"] = np.bytes_(stamp.upper())
            if mesh is not None or not current:
                # boundary condition lines list their faces by number; RAS keeps a list it finds,
                # even for another mesh, so it is removed and RAS makes a new one
                h.pop("Geometry/Boundary Condition Lines/External Faces", None)
        self.mesh_current = current
        # read back what was written: counts must match
        chk = RasGeom(out_g, self.area)
        if len(chk.points) != len(pts) or len(chk.breaklines) != len(allb):
            raise RuntimeError(f"{out_g.name} written but reads back {len(chk.points):,} points / "
                               f"{len(chk.breaklines)} breaklines (expected {len(pts):,} / {len(allb)})")
        return out_g, out_h

    def _mesh_time(self):
        """The area's "Data Date" in capitals, "" if it has no cells."""
        import h5py
        with h5py.File(self.hdf, "r") as h:
            grp = h[G_AREA].get(self.area)
            t = grp.attrs.get("Data Date", b"") if grp is not None else b""
        return (t.decode() if isinstance(t, bytes) else str(t)).strip().upper()

    def _mesh_matches(self, pts):
        """True if the cells RAS stored for this area were built from exactly these points
        (RAS keeps the computation points as the first cell centres)."""
        import h5py
        with h5py.File(self.hdf, "r") as h:
            path = f"{G_AREA}/{self.area}/Cells Center Coordinate"
            if path not in h:
                return False
            cc = h[path][:]
        if cc.shape[0] < len(pts) or not np.allclose(cc[:len(pts)], pts, rtol=0, atol=1e-3):
            return False
        # the rest must be RAS's boundary cells, whose centres sit on the perimeter
        import shapely
        from shapely.geometry import Polygon
        rest = cc[len(pts):]
        if not len(rest):
            return True
        d = shapely.distance(Polygon(self.perimeter).exterior, shapely.points(rest))
        return bool((d < 1.0).all())

    # ------------------------------------------------------------ HDF parts
    @staticmethod
    def _replace(h, path, data, attrs=None):
        attrs = dict(h[path].attrs) if path in h and attrs is None else (attrs or {})
        if path in h:
            del h[path]
        data = np.asarray(data)
        kw = dict(compression="gzip")
        if data.size:
            kw["chunks"] = (min(len(data), 65536),) + data.shape[1:]
            kw["maxshape"] = (None,) + data.shape[1:]
        d = h.create_dataset(path, data=data, **kw)
        for k, v in attrs.items():
            d.attrs[k] = v
        return d

    def _h_points(self, h, pts):
        info = h[f"{G_AREA}/Cell Info"][:]
        att = h[f"{G_AREA}/Attributes"][:]
        names = [a.decode().strip() if isinstance(a, bytes) else str(a).strip() for a in att["Name"]]
        ai = names.index(self.area)
        old = h[f"{G_AREA}/Cell Points"][:]
        parts = [old[s:s + n] for s, n in info]
        parts[ai] = pts
        new_info = np.zeros_like(info)
        start = 0
        for j, p in enumerate(parts):
            new_info[j] = (start, len(p))
            start += len(p)
        self._replace(h, f"{G_AREA}/Cell Points", np.vstack(parts) if parts else pts)
        self._replace(h, f"{G_AREA}/Cell Info", new_info)
        att["Cell Count"][ai] = len(pts)
        self._replace(h, f"{G_AREA}/Attributes", att)

    def _polyline_tables(self, xys):
        info, parts, pts, start = [], [], [], 0
        for j, xy in enumerate(xys):
            info.append((start, len(xy), j, 1))
            parts.append((0, len(xy)))
            pts.append(np.asarray(xy, float))
            start += len(xy)
        return (np.array(info, np.int32).reshape(-1, 4), np.array(parts, np.int32).reshape(-1, 2),
                np.vstack(pts) if pts else np.zeros((0, 2)))

    def _h_breaklines(self, h, brks):
        dtype = self._brk_dtype or np.dtype([("Name", "S32"), ("Cell Spacing Near", "<f4"), ("Cell Spacing Far", "<f4"),
                                             ("Near Repeats", "<i4"), ("Protection Radius", "u1")])
        att = np.zeros(len(brks), dtype)
        for j, b in enumerate(brks):
            att[j] = (b["name"].encode(), np.nan if b["near"] is None else b["near"],
                      np.nan if b["far"] is None else b["far"], int(b["repeats"] or 0), 1 if b["protect"] else 0)
        info, parts, pts = self._polyline_tables([b["xy"] for b in brks])
        a = {k: dict(h[f"{G_BRK}/{k}"].attrs) for k in ("Polyline Info", "Polyline Parts", "Polyline Points")
             if f"{G_BRK}/{k}" in h}
        h.require_group(G_BRK)
        self._replace(h, f"{G_BRK}/Attributes", att)
        self._replace(h, f"{G_BRK}/Polyline Info", info, a.get("Polyline Info"))
        self._replace(h, f"{G_BRK}/Polyline Parts", parts, a.get("Polyline Parts"))
        self._replace(h, f"{G_BRK}/Polyline Points", pts, a.get("Polyline Points"))

    def _h_regions(self, h, regs):
        dtype = self._reg_dtype
        if dtype is None:
            if not regs:
                return
            raise ValueError("No refinement-region table in the source HDF to copy the layout from")
        att = np.zeros(len(regs), dtype)
        for j, r in enumerate(regs):
            for nm in dtype.names:
                v = r.get(nm, np.nan if dtype[nm].kind == "f" else 0)
                att[nm][j] = v.encode() if isinstance(v, str) else v
        info, parts, pts = self._polyline_tables([r["xy"] for r in regs])
        a = {k: dict(h[f"{G_REG}/{k}"].attrs) for k in ("Polygon Info", "Polygon Parts", "Polygon Points")
             if f"{G_REG}/{k}" in h}
        self._replace(h, f"{G_REG}/Attributes", att)
        self._replace(h, f"{G_REG}/Polygon Info", info, a.get("Polygon Info"))
        self._replace(h, f"{G_REG}/Polygon Parts", parts, a.get("Polygon Parts"))
        self._replace(h, f"{G_REG}/Polygon Points", pts, a.get("Polygon Points"))
