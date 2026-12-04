# -*- coding: utf-8 -*-
"""
Verification test: the default penalty stiffness of a mesh wall in axisymmetry.

The default stiffness is k = rho0 c0^2 A_i / r0 with r0 = dx0/2. In 3D, A_i = dx0^2 and the mass is
m = rho0 dx0^3, so a particle that penetrates the face by delta gets the acceleration
a = c0^2 delta / (r0 dx0). In axisymmetry the code works per radian: the mass is rho0 dx0^2 y_i,
and the area per radian is dx0 y_i, so the acceleration must be the same as in 3D at every
radius y_i. Until 2026-12-04 the area per radian was dx0, which made the wall 1/y_i (y_i in
metres) times stiffer for its mass, and the axisymmetric Taylor bar failed at first contact.

The test places particles at several radii, each penetrating a static wall normal to the axis
(x) by the same delta, at rest and without contact damping, and compares the acceleration with
the 3D value. A deck's contact_stiffness is used as given, also in axisymmetry: with it, the
acceleration is k delta / m and falls as 1/y_i.
"""
import os
import sys
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from warp_sph.mesh_contact import MeshContactManager  # noqa: E402

DEV = "cuda:0"
RHO0, C0, DX0 = 2700.0, 6244.1, 3.258e-4
R0 = 0.5 * DX0
DELTA = 0.1 * R0


class _Scene:
    def __init__(self, bodies):
        self.mesh_bodies = bodies
        self.raw_config = {"MeshBodies": bodies}


def _wall(**extra):
    w = {"name": "wall", "type": "static", "friction": 0.0, "contact_damping_ratio": 0.0,
         "geometry": {"primitive": "box", "min": [-0.005, -0.001, -0.05], "max": [0.0, 0.03, 0.05]}}
    w.update(extra)
    return w


def _accel(wall, y, dim_mode):
    """Axial acceleration of particles at radii y, each R0 - DELTA from the face x = 0."""
    mgr = MeshContactManager(_Scene([wall]), device=DEV)
    n = len(y)
    pos = np.zeros((n, 3), dtype=np.float32)
    pos[:, 0] = R0 - DELTA
    pos[:, 1] = y
    if dim_mode == 2:
        mass = RHO0 * DX0 ** 2 * np.asarray(y)
    else:
        mass = np.full(n, RHO0 * DX0 ** 3)
    x = wp.from_numpy(pos, dtype=wp.vec3, device=DEV)
    v = wp.zeros(n, dtype=wp.vec3, device=DEV)
    m = wp.from_numpy(mass.astype(np.float32), dtype=wp.float32, device=DEV)
    a = wp.zeros(n, dtype=wp.vec3, device=DEV)
    mgr.evaluate_contact(x=x, v=v, m=m, a=a, dt=1e-9, dx0=DX0, h=3.0 * DX0, rho0=RHO0, c0=C0,
                         dim_mode=dim_mode, gravity=np.zeros(3, dtype=np.float32))
    return a.numpy()[:, 0].astype(np.float64)


class TestMeshContactAxi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()

    def test_default_stiffness_matches_3d_at_every_radius(self):
        y = np.array([0.5, 1.5, 6.0, 12.0, 30.0]) * DX0
        a_ref = C0 ** 2 * DELTA / (R0 * DX0)
        a3 = _accel(_wall(), y, 0)
        np.testing.assert_allclose(a3, a_ref, rtol=1e-4)
        a_axi = _accel(_wall(), y, 2)
        np.testing.assert_allclose(a_axi, a_ref, rtol=1e-4)

    def test_given_stiffness_is_used_as_given(self):
        y = np.array([0.5, 6.0, 30.0]) * DX0
        k = 4.0e8
        a_axi = _accel(_wall(contact_stiffness=k), y, 2)
        np.testing.assert_allclose(a_axi, k * DELTA / (RHO0 * DX0 ** 2 * y), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
