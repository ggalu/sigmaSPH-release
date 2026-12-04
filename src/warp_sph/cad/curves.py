# -*- coding: utf-8 -*-
"""
Parametric 2D curves for CAD ingestion in sigmaSPH.

Provides analytical representations for line segments and circular arcs in the
meridional plane (axial x, radial r >= 0).
"""

import math
from typing import Tuple, List, Union
import numpy as np


class LineSegment:
    """A straight 2D line segment between p1 and p2."""

    def __init__(self, p1: Tuple[float, float], p2: Tuple[float, float], layer: str = ""):
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.layer = str(layer)

    @property
    def start(self) -> Tuple[float, float]:
        return self.p1

    @property
    def end(self) -> Tuple[float, float]:
        return self.p2

    @property
    def length(self) -> float:
        dx = self.p2[0] - self.p1[0]
        dy = self.p2[1] - self.p1[1]
        return math.hypot(dx, dy)

    def evaluate(self, t: float) -> Tuple[float, float]:
        """Evaluate point at parameter t in [0, 1]."""
        x = (1.0 - t) * self.p1[0] + t * self.p2[0]
        y = (1.0 - t) * self.p1[1] + t * self.p2[1]
        return (x, y)

    def sample(self, num_points: int) -> np.ndarray:
        """Sample n points along the segment, returning shape (num_points, 2)."""
        t = np.linspace(0.0, 1.0, num_points)
        x = (1.0 - t) * self.p1[0] + t * self.p2[0]
        y = (1.0 - t) * self.p1[1] + t * self.p2[1]
        return np.column_stack((x, y))

    def __repr__(self) -> str:
        return f"LineSegment(({self.p1[0]:.4f}, {self.p1[1]:.4f}) -> ({self.p2[0]:.4f}, {self.p2[1]:.4f}), layer='{self.layer}')"


class CircularArc:
    """
    A 2D circular arc defined by center, radius, start angle, and end angle (counter-clockwise, in degrees).
    """

    def __init__(self, center: Tuple[float, float], radius: float,
                 start_angle: float, end_angle: float, layer: str = ""):
        self.center = (float(center[0]), float(center[1]))
        self.radius = float(radius)
        self.start_angle = float(start_angle)
        self.end_angle = float(end_angle)
        self.layer = str(layer)

        # Normalize sweep angle CCW
        sweep = self.end_angle - self.start_angle
        while sweep < 0.0:
            sweep += 360.0
        self.sweep_angle = sweep

    @property
    def start(self) -> Tuple[float, float]:
        th = math.radians(self.start_angle)
        return (self.center[0] + self.radius * math.cos(th),
                self.center[1] + self.radius * math.sin(th))

    @property
    def end(self) -> Tuple[float, float]:
        th = math.radians(self.end_angle)
        return (self.center[0] + self.radius * math.cos(th),
                self.center[1] + self.radius * math.sin(th))

    @property
    def length(self) -> float:
        return self.radius * math.radians(self.sweep_angle)

    def evaluate(self, t: float) -> Tuple[float, float]:
        """Evaluate point at parameter t in [0, 1] sweeping CCW from start_angle to end_angle."""
        th = math.radians(self.start_angle + t * self.sweep_angle)
        return (self.center[0] + self.radius * math.cos(th),
                self.center[1] + self.radius * math.sin(th))

    def sample(self, num_points: int) -> np.ndarray:
        """Sample n points along the arc, returning shape (num_points, 2)."""
        t = np.linspace(0.0, 1.0, num_points)
        th = np.radians(self.start_angle + t * self.sweep_angle)
        x = self.center[0] + self.radius * np.cos(th)
        y = self.center[1] + self.radius * np.sin(th)
        return np.column_stack((x, y))

    def x_at_r(self, r: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Evaluate axial coordinate x as a function of radial coordinate r for a spherical arc.
        Assumes the arc center lies on the symmetry axis (y_c = 0).
        Supports both scalar float and NumPy arrays.
        """
        mid_th = math.radians(self.start_angle + 0.5 * self.sweep_angle)
        sign = -1.0 if math.cos(mid_th) < 0 else 1.0

        if isinstance(r, (int, float)):
            r_clamped = min(abs(float(r)), self.radius)
            dx = math.sqrt(max(0.0, self.radius**2 - r_clamped**2))
            return self.center[0] + sign * dx
        else:
            r_arr = np.asarray(r, dtype=np.float64)
            r_clamped = np.minimum(np.abs(r_arr), self.radius)
            dx = np.sqrt(np.maximum(0.0, self.radius**2 - r_clamped**2))
            return self.center[0] + sign * dx

    def __repr__(self) -> str:
        return (f"CircularArc(center=({self.center[0]:.4f}, {self.center[1]:.4f}), "
                f"R={self.radius:.4f}, angles=[{self.start_angle:.2f}°, {self.end_angle:.2f}°], "
                f"layer='{self.layer}')")
