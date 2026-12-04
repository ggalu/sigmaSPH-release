# -*- coding: utf-8 -*-
"""
3D Compressible Eulerian Blast Solver Package.
Provides high-resolution shock-capturing (HLLC + MUSCL), JWL high-explosive detonation,
Ideal Gas air physics, and structured binary VTK snapshot generation on CUDA GPUs via NVIDIA Warp.
"""
from .blast_grid import BlastGrid3D
from .fsi_coupler import SPHBlastCoupler
from .solver import EulerianBlastSolver, JWL_PRESETS
from .vtk_writer import StructuredVtkWriter

__all__ = [
    "BlastGrid3D",
    "EulerianBlastSolver",
    "JWL_PRESETS",
    "SPHBlastCoupler",
    "StructuredVtkWriter",
]
