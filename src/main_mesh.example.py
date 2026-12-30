"""
main_mesh.example.py  --  copy to main_mesh.py and set your paths there (git ignores main_mesh.py).

Run from VS Code with F5; launch.json passes the command (brkprep, flow, mesh, rascheck).
Settings and commands live in mesh/workflow.py.
"""
import sys

RAS_GEOM  = r"C:\path\to\copy_of_model\Model.g01"          # geometry text file; mesh writes into it, so use a copy
MESH_GPKG = r"C:\path\to\mesh.gpkg"                        # your line layers (streams, roads) and all output layers

# optional, with MESH_GPKG: read the lines from other files (shp, gdb, geojson, ...) instead of its streams / roads layers;
# r"C:\path\to\streams.shp", or (r"C:\path\to\lines.gdb", "layer name") when the file has several layers
STREAMS = None
ROADS   = None

# PostGIS instead of the GeoPackage: remove MESH_GPKG and set the folder of your project module (zrdcfg.py)
ZRDBASE_SRC = None


if __name__ == "__main__":
    from mesh import workflow
    workflow.run(sys.argv[1] if len(sys.argv) > 1 else "mesh", ZRDBASE_SRC)
