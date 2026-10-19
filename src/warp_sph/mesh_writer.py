# -*- coding: utf-8 -*-
"""
Surface-mesh trajectory output, VTK PolyData (.vtp) with a ParaView collection (.pvd), for
OVITO next to the AMBER NetCDF particle trajectory.

What is written.  The simulation mesh is every triangle surface the solver holds: the
mesh bodies of `MeshBodies[]` (rigid or kinematic walls and projectiles) and the shell
bodies of `ShellBodies[]`, concatenated into one triangle surface per frame, with the
vertices of each body following those of the body before it.  Only the geometry is written,
the vertex positions and the triangle connectivity, and no point or cell data.

Synchronisation.  `MeshTrajectoryWriter.write` is called from `WarpSPHSolver.step` on the
line after the NetCDF writer's `write`, under the same condition (`step_count %
_nc_every == 0`) and with the same state, so frame k of `mesh.pvd` is the mesh at the
instant of frame k of the NetCDF file.  There is no schedule of its own, and nothing is
interpolated: the vertex positions are those of the solver at the start of the step the
frame precedes.  The `timestep` attribute of the PVD entry is the solver's step count, the
quantity the NetCDF frame is selected by; the simulation time of the frame is the `time`
variable of the NetCDF file at the same frame index.

Files.  One `mesh_<frame>.vtp` per frame (six digits, from 000000) and the index
`mesh.pvd` in the directory chosen for them.  The topology does not change from frame to
frame unless shell elements erode, so the connectivity and offset arrays are encoded once and
the same text is written into every file, and again only when the triangle list changes; only
the points are encoded on every frame.  The format is the one VTK's own
writer produces for `SetDataModeToBinary` with compression off: inline base64 `binary`
arrays, each a UInt32 byte count followed by the raw little-endian data, encoded as one base64
stream.  VTK's own writer encodes the count and the data as two streams; the two layouts have
the same length only when the data size is a multiple of three bytes, and OVITO rejected the
two-stream layout for the offsets array ("Data array size mismatch: Expected 10244 bytes of
base64 encoded data, but XML element contains 10245 bytes", 2026-10-07).  Compression is not used although VTK offers it:
OVITO's VTP parser rejects compressed arrays ("Current implementation does not support
compressed data arrays", seen with OVITO on 2026-10-07).  The file is written with NumPy so
that the solver does not need VTK installed.  Points are Float32, connectivity and offsets
Int64 (the type of VTK 9).

Interrupted runs.  Each `.vtp` is written to a temporary file and moved into place with
`os.replace`, and `mesh.pvd` is rewritten the same way after every frame, so that at any
instant the directory holds complete files and a PVD that lists only complete frames.
"""
import base64
import os
import struct
from pathlib import Path
from typing import Callable, List, Sequence, Tuple, Union

import numpy as np

def _encode(raw: bytes) -> str:
    """One uncompressed VTK `binary` data array: the UInt32 byte count followed by the data,
    base64-encoded as one stream."""
    return base64.b64encode(struct.pack("<I", len(raw)) + raw).decode("ascii")


def _array(name: str, vtk_type: str, ncomp: int, data: np.ndarray, encoded: str = None) -> str:
    comp = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
    if encoded is None:
        encoded = _encode(np.ascontiguousarray(data).tobytes())
    return (f'<DataArray type="{vtk_type}" Name="{name}"{comp} format="binary">'
            f"{encoded}</DataArray>")


# A mesh source is a (point getter, triangles) pair: the getter returns the current vertex
# positions of one body as an (n, 3) array, and the triangles are an (m, 3) index array into
# those vertices, or a function that returns that array when the body can lose triangles
# (shell elements eroded during the run).
MeshSource = Tuple[Callable[[], np.ndarray], Union[np.ndarray, Callable[[], np.ndarray]]]


class MeshTrajectoryWriter:
    def __init__(self, directory: Union[str, Path], sources: Sequence[MeshSource]):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sources: List[MeshSource] = list(sources)
        self.frames: List[Tuple[int, str]] = []

        # vertex offset of each source; the vertex count of a body does not change
        self._base, offset = [], 0
        for getter, _ in self.sources:
            self._base.append(offset)
            offset += int(np.asarray(getter()).shape[0])
        self.num_points = offset
        self._tri = None
        self._update_topology()

    def _update_topology(self):
        """Encode the connectivity and the offsets, only when the triangle list differs from
        the one encoded last.  Without erosion that is the first frame only."""
        tris = []
        for (_, faces), base in zip(self.sources, self._base):
            f = faces() if callable(faces) else faces
            tris.append(np.asarray(f, dtype=np.int64).reshape(-1, 3) + base)
        tri = np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64)
        if self._tri is not None and np.array_equal(tri, self._tri):
            return
        self._tri = tri
        self.num_triangles = int(tri.shape[0])
        self._connectivity = _array("connectivity", "Int64", 1, tri.reshape(-1))
        self._offsets = _array("offsets", "Int64", 1,
                               3 * np.arange(1, self.num_triangles + 1, dtype=np.int64))

    def _points(self) -> np.ndarray:
        return np.concatenate([np.asarray(g(), dtype=np.float32).reshape(-1, 3)
                               for g, _ in self.sources])

    def write(self, step: int):
        """Write the current mesh as the next frame, entered in mesh.pvd at `step`."""
        self._update_topology()
        name = f"mesh_{len(self.frames):06d}.vtp"
        xml = (
            '<?xml version="1.0"?>\n'
            '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" '
            'header_type="UInt32">\n'
            "<PolyData>\n"
            f'<Piece NumberOfPoints="{self.num_points}" NumberOfVerts="0" NumberOfLines="0" '
            f'NumberOfStrips="0" NumberOfPolys="{self.num_triangles}">\n'
            f'<Points>{_array("Points", "Float32", 3, self._points())}</Points>\n'
            f"<Polys>{self._connectivity}{self._offsets}</Polys>\n"
            "</Piece>\n</PolyData>\n</VTKFile>\n"
        )
        self._atomic(self.directory / name, xml)
        self.frames.append((int(step), name))
        self._write_pvd()

    def _write_pvd(self):
        rows = "".join(f'<DataSet timestep="{s}" group="" part="0" file="{n}"/>\n'
                       for s, n in self.frames)
        self._atomic(self.directory / "mesh.pvd",
                     '<?xml version="1.0"?>\n'
                     '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
                     f"<Collection>\n{rows}</Collection>\n</VTKFile>\n")

    @staticmethod
    def _atomic(path: Path, text: str):
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="ascii") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)

    def close(self):
        """The PVD is complete after every frame; nothing is left to flush."""
        pass


def mesh_sources_of(solver) -> List[MeshSource]:
    """The triangle surfaces a solver holds: mesh-contact bodies, then shell bodies."""
    out: List[MeshSource] = []
    mgr = getattr(solver, "mesh_contact_mgr", None)
    if mgr is not None and mgr.has_bodies:
        for b in mgr.bodies:
            out.append((lambda b=b: b.mesh.points.numpy(), np.asarray(b.indices_np)))
    shells = getattr(solver, "shell_mgr", None)
    if shells is not None and shells.has_bodies:
        for b in shells.bodies:
            out.append((lambda b=b: b.pos_wp.numpy(), lambda b=b: b.active_faces_np))
    return out
