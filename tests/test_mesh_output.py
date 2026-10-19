# -*- coding: utf-8 -*-
"""
Verification of the surface-mesh trajectory writer (src/warp_sph/mesh_writer.py), without the
VTK package: the files are parsed back with the standard library and NumPy.
The arrays are uncompressed, because OVITO's VTP parser does not accept compressed ones.

  1. Two bodies are concatenated into one triangle surface, the second body's indices offset
     by the vertex count of the first, with offsets 3, 6, ... and no other cell type.
  2. The points of each frame are the positions at the time of the call, not those of the first
     frame, and the encoded topology is identical in every frame.
  3. mesh.pvd lists one entry per frame, with the step passed to `write`, in order.
  4. No temporary file is left behind.
"""
from __future__ import annotations

import base64
import os
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.mesh_writer import MeshTrajectoryWriter


def _decode(text: str, dtype) -> np.ndarray:
    """Inverse of the writer: one base64 stream, a UInt32 byte count and then the data."""
    raw = base64.b64decode(text)
    n = struct.unpack("<I", raw[:4])[0]
    assert len(raw) == 4 + n
    return np.frombuffer(raw[4:], dtype=dtype)


def _read(path):
    root = ET.parse(path).getroot()
    piece = root.find("PolyData/Piece")
    arrays = {a.get("Name"): a for a in root.iter("DataArray")}
    pts = _decode(arrays["Points"].text, "<f4").reshape(-1, 3)
    con = _decode(arrays["connectivity"].text, "<i8")
    off = _decode(arrays["offsets"].text, "<i8")
    return piece, pts, con, off, arrays["connectivity"].text, arrays["offsets"].text


class TestMeshOutput(unittest.TestCase):
    def test_frames_topology_and_pvd(self):
        a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        fa = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        b = np.array([[5, 5, 5], [6, 5, 5], [5, 6, 5]], dtype=np.float32)
        fb = np.array([0, 1, 2], dtype=np.int32)          # a flat index list, as mesh bodies hold
        state = {"shift": 0.0}
        sources = [(lambda: a + state["shift"], fa), (lambda: b, fb)]
        with tempfile.TemporaryDirectory() as d:
            w = MeshTrajectoryWriter(os.path.join(d, "out"), sources)
            for step, shift in ((0, 0.0), (100, 0.5), (200, 2.0)):
                state["shift"] = shift
                w.write(step)
            w.close()
            names = sorted(os.listdir(os.path.join(d, "out")))
            self.assertEqual(names, ["mesh.pvd", "mesh_000000.vtp", "mesh_000001.vtp", "mesh_000002.vtp"])

            pvd = ET.parse(os.path.join(d, "out", "mesh.pvd")).getroot()
            rows = [(int(e.get("timestep")), e.get("file")) for e in pvd.iter("DataSet")]
            self.assertEqual(rows, [(0, "mesh_000000.vtp"), (100, "mesh_000001.vtp"), (200, "mesh_000002.vtp")])

            frames = [_read(os.path.join(d, "out", n)) for n in names[1:]]
            piece, pts0, con, off, ctext, otext = frames[0]
            self.assertEqual(int(piece.get("NumberOfPoints")), 7)
            self.assertEqual(int(piece.get("NumberOfPolys")), 3)
            root = ET.parse(os.path.join(d, "out", names[1])).getroot()
            self.assertIsNone(root.get("compressor"), "OVITO rejects compressed arrays")
            self.assertEqual(piece.get("NumberOfVerts"), "0")
            self.assertEqual(piece.get("NumberOfLines"), "0")
            self.assertEqual(piece.get("NumberOfStrips"), "0")
            np.testing.assert_array_equal(con, [0, 1, 2, 0, 2, 3, 4, 5, 6])   # second body offset by 4
            np.testing.assert_array_equal(off, [3, 6, 9])
            for k, (_, pts, con_k, _, ct, ot) in enumerate(frames):
                self.assertEqual((ct, ot), (ctext, otext), "topology bytes differ between frames")
                np.testing.assert_allclose(pts[:4], a + (0.0, 0.5, 2.0)[k])
                np.testing.assert_allclose(pts[4:], b)


if __name__ == "__main__":
    unittest.main()
