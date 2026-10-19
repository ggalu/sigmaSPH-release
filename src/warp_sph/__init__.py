# -*- coding: utf-8 -*-
"""
warp_sph - Unified Fluid + Solid SPH Solver in NVIDIA Warp
"""
# Warp initialises on first use (WarpSPHSolver calls wp.init()), not on import, so that a
# runner can redirect Warp's messages after importing the package (see console.py).
from .scene_loader import SceneData, load_json_scene
from .solver import WarpSPHSolver

SigmaSPHSolver = WarpSPHSolver

__all__ = ["SigmaSPHSolver", "WarpSPHSolver", "SceneData", "load_json_scene"]

