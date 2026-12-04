# -*- coding: utf-8 -*-
"""
AutoCAD DXF file reader for sigmaSPH CAD ingestion.

Supports ezdxf if available, with a built-in pure-Python ASCII DXF parser fallback
handling LINE, ARC, and CIRCLE entities.
"""

from pathlib import Path
from typing import Dict, List, Union
import numpy as np

from .curves import LineSegment, CircularArc

try:
    import ezdxf
    HAS_EZDXF = True
except ImportError:
    HAS_EZDXF = False


def read_dxf_ezdxf(dxf_path: Union[str, Path]) -> Dict[str, List[Union[LineSegment, CircularArc]]]:
    """Parse DXF using the ezdxf library."""
    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    layers: Dict[str, List[Union[LineSegment, CircularArc]]] = {}

    for entity in msp:
        layer = entity.dxf.layer.upper()
        if layer not in layers:
            layers[layer] = []

        dxftype = entity.dxftype()
        if dxftype == "LINE":
            p1 = (entity.dxf.start.x, entity.dxf.start.y)
            p2 = (entity.dxf.end.x, entity.dxf.end.y)
            layers[layer].append(LineSegment(p1, p2, layer=layer))
        elif dxftype == "ARC":
            center = (entity.dxf.center.x, entity.dxf.center.y)
            radius = entity.dxf.radius
            start_angle = entity.dxf.start_angle
            end_angle = entity.dxf.end_angle
            layers[layer].append(CircularArc(center, radius, start_angle, end_angle, layer=layer))

    return layers


def read_dxf_pure_python(dxf_path: Union[str, Path]) -> Dict[str, List[Union[LineSegment, CircularArc]]]:
    """
    Parse ASCII DXF using a pure-Python group-code parser.
    Zero external dependencies.
    """
    with open(dxf_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f]

    layers: Dict[str, List[Union[LineSegment, CircularArc]]] = {}

    idx = 0
    n = len(lines)

    in_entities = False
    current_entity = None
    data: Dict[int, str] = {}

    def flush_entity():
        if not current_entity:
            return
        layer = data.get(8, "0").upper()
        if layer not in layers:
            layers[layer] = []

        if current_entity == "LINE":
            x1 = float(data.get(10, 0.0))
            y1 = float(data.get(20, 0.0))
            x2 = float(data.get(11, 0.0))
            y2 = float(data.get(21, 0.0))
            layers[layer].append(LineSegment((x1, y1), (x2, y2), layer=layer))
        elif current_entity == "ARC":
            xc = float(data.get(10, 0.0))
            yc = float(data.get(20, 0.0))
            r = float(data.get(40, 0.0))
            th1 = float(data.get(50, 0.0))
            th2 = float(data.get(51, 0.0))
            layers[layer].append(CircularArc((xc, yc), r, th1, th2, layer=layer))

    while idx < n - 1:
        code_str = lines[idx]
        val_str = lines[idx + 1]
        idx += 2

        try:
            code = int(code_str)
        except ValueError:
            continue

        if code == 0:
            val_upper = val_str.upper()
            if val_upper == "SECTION":
                pass
            elif val_upper == "ENDSEC":
                flush_entity()
                current_entity = None
                in_entities = False
            elif val_upper in ("LINE", "ARC"):
                flush_entity()
                current_entity = val_upper
                data = {}
            elif val_upper == "EOF":
                flush_entity()
                break
            else:
                flush_entity()
                current_entity = None
        elif code == 2:
            if val_str.upper() == "ENTITIES":
                in_entities = True
        else:
            if in_entities and current_entity:
                data[code] = val_str

    flush_entity()
    return layers


def read_dxf_layers(dxf_path: Union[str, Path], force_pure_python: bool = False) -> Dict[str, List[Union[LineSegment, CircularArc]]]:
    """
    Read DXF file, automatically selecting ezdxf if available, or pure-Python fallback.
    Returns dictionary mapping uppercase layer names to lists of curve entities.
    """
    p = Path(dxf_path)
    if not p.is_file():
        raise FileNotFoundError(f"DXF file not found: {dxf_path}")

    if HAS_EZDXF and not force_pure_python:
        return read_dxf_ezdxf(p)
    else:
        return read_dxf_pure_python(p)
