# -*- coding: utf-8 -*-
"""
Verification of shell element erosion (ShellBodies[].erosion.plasticStrain):

  1. An element whose plastic strain has reached the threshold is switched off; the others are
     not, and a body without the key erodes nothing.
  2. The contact mesh is rebuilt from the remaining triangles, and the FSI coupling uses that
     mesh with its face order, so a particle is repelled by a remaining triangle and passes
     the hole of an eroded one.
  3. The one-sided projection is dropped once the surface is open.
  4. The strain energy an eroded element held is counted in the body's diagnostics and leaves
     the strain energy of the structure.
  5. The mesh trajectory writer re-encodes its topology when the triangle list changes.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.fem import ShellBody
from warp_sph.materials import MaterialRecord, PLASTICITY_LINEAR
from warp_sph.mesh_writer import MeshTrajectoryWriter


def _body(device, erosion=None):
    mat = MaterialRecord(
        name="aluminum_6061_t6", mat_id=0, density0=2700.0, G=26.3e9, K=68.6e9,
        plasticity_type=PLASTICITY_LINEAR,
        plasticity_params=np.array([275.0e6, 500.0e6] + [0.0] * 10, dtype=np.float32))
    spec = {"name": "sphere", "material": "aluminum_6061_t6",
            "mesh": {"primitive": "icosphere", "radius": 0.1, "subdivisions": 2},
            "thickness": 0.002, "n_qp": 3,
            "contact": {"stiffnessFactor": 1.0, "dampingRatio": 0.5, "fluidSide": "inside"}}
    if erosion is not None:
        spec["erosion"] = erosion
    return ShellBody(spec=spec, materials=[mat], dx0=0.005, device=device)


class TestShellErosion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.device = "cuda:0" if wp.is_cuda_available() else "cpu"

    def _set(self, body, strains, energies):
        body.elem_pstrain_wp.assign(np.asarray(strains, dtype=np.float32))
        body.elem_energy_wp.assign(np.asarray(energies, dtype=np.float32))

    def test_threshold_selects_elements_and_mesh_follows(self):
        body = _body(self.device, {"plasticStrain": 0.2})
        n = body.num_elements
        strains = np.zeros(n)
        strains[[3, 10, 11]] = [0.2, 0.5, 0.19]          # 3 and 10 reach 0.2, 11 does not
        energies = np.full(n, 1.0)
        energies[[3, 10]] = [2.0, 5.0]
        self._set(body, strains, energies)
        self.assertTrue(body.fsi.one_sided)

        body._erode()

        active = body.active_wp.numpy()
        self.assertEqual(int((active < 0.5).sum()), 2)
        self.assertEqual(active[3], 0.0)
        self.assertEqual(active[10], 0.0)
        self.assertEqual(active[11], 1.0)
        self.assertEqual(body.num_eroded, 2)
        self.assertAlmostEqual(body.eroded_energy, 7.0, places=4)
        # the eroded elements' energy is gone from the structure, the rest is untouched
        self.assertAlmostEqual(float(body.elem_energy_wp.numpy().sum()), n - 2.0, places=3)
        self.assertEqual(body.get_diagnostics()["eroded_elements"], 2)
        # the contact mesh and the FSI triangle list are the remaining triangles, in one order
        self.assertEqual(len(body.active_faces_np), n - 2)
        self.assertEqual(body.mesh.indices.shape[0], 3 * (n - 2))
        np.testing.assert_array_equal(body.fsi.elem_nodes_wp.numpy().reshape(-1, 3), body.active_faces_np)
        self.assertFalse(body.fsi.one_sided)

        # a second call with nothing new changes nothing
        body._erode()
        self.assertEqual(body.num_eroded, 2)

    def test_no_key_no_erosion(self):
        body = _body(self.device)
        self.assertEqual(body.erosion_strain, 0.0)
        self._set(body, np.full(body.num_elements, 9.0), np.ones(body.num_elements))
        body.evaluate_internal_forces(1.0e-6)
        self.assertEqual(body.num_eroded, 0)
        self.assertEqual(len(body.active_faces_np), body.num_elements)

    def test_fsi_sees_hole(self):
        """A particle just inside the shell is repelled by a remaining triangle and feels
        nothing at the place of an eroded one."""
        body = _body(self.device, {"plasticStrain": 0.2})
        pts = body.pos_wp.numpy()
        tri = body.elem_nodes_np
        e = 7
        c = pts[tri[e]].mean(axis=0)
        inward = -c / np.linalg.norm(c)
        x = (c + inward * 0.5 * 0.005).astype(np.float32)[None, :]       # 2.5 mm inside the face

        def push():
            xs = wp.from_numpy(x, dtype=wp.vec3, device=self.device)
            a = wp.zeros(1, dtype=wp.vec3, device=self.device)
            body.fsi.evaluate(particle_x=xs, particle_v=wp.zeros(1, dtype=wp.vec3, device=self.device),
                              particle_m=wp.from_numpy(np.array([1.0e-3], dtype=np.float32), dtype=float,
                                                       device=self.device),
                              particle_a=a, shell_node_force=body.node_f_wp, dx0=0.005, rho0=1000.0,
                              c0=100.0, dt=1.0e-6)
            return a.numpy()[0]

        body.node_f_wp.zero_()
        before = np.linalg.norm(push())
        self.assertGreater(before, 0.0, "an intact face must repel the particle")
        strains = np.zeros(body.num_elements)
        strains[e] = 1.0
        self._set(body, strains, np.zeros(body.num_elements))
        body._erode()
        body.node_f_wp.zero_()
        after = np.linalg.norm(push())
        # the neighbours of the eroded face may still reach the particle, but the face itself
        # is gone, so the push is smaller than before
        self.assertLess(after, 0.9 * before)
        self.assertEqual(body.num_eroded, 1)

    def test_mesh_writer_reencodes_changed_topology(self):
        a = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = {"f": np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)}
        with tempfile.TemporaryDirectory() as d:
            w = MeshTrajectoryWriter(os.path.join(d, "o"), [(lambda: a, lambda: faces["f"])])
            w.write(0)
            faces["f"] = faces["f"][:1]                       # one element eroded
            w.write(100)
            counts = []
            for k in (0, 1):
                root = ET.parse(os.path.join(d, "o", f"mesh_{k:06d}.vtp")).getroot()
                counts.append(int(root.find("PolyData/Piece").get("NumberOfPolys")))
            self.assertEqual(counts, [2, 1])


if __name__ == "__main__":
    unittest.main()
