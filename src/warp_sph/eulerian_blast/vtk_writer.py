# -*- coding: utf-8 -*-
"""
Structured grid VTK XML ImageData (.vti) writer for the 3D Eulerian blast solver.
Writes standard binary base64-encoded .vti files and updates the companion ParaView
Collection file (.pvd) without third-party dependencies.
"""
import base64
from pathlib import Path
import struct
from typing import Dict, Optional, Tuple, Union
import numpy as np


def _encode_binary_stream(raw: bytes) -> str:
    """
    Encodes binary array data as inline base64 string conforming to VTK XML specification:
    4-byte unsigned integer (byte count) followed immediately by raw little-endian bytes.
    """
    prefix = struct.pack("<I", len(raw))
    return base64.b64encode(prefix + raw).decode("ascii")


def _format_data_array(name: str, data: np.ndarray, ncomp: int = 1) -> str:
    """Formats one <DataArray> element with base64 binary encoding."""
    raw = np.ascontiguousarray(data, dtype="<f4").tobytes()
    encoded = _encode_binary_stream(raw)
    comp_attr = f' NumberOfComponents="{ncomp}"' if ncomp > 1 else ""
    return (
        f'<DataArray type="Float32" Name="{name}"{comp_attr} format="binary">\n'
        f"{encoded}\n"
        f"</DataArray>\n"
    )


class StructuredVtkWriter:
    """
    Manages structured VTK XML ImageData (.vti) snapshots and time-series PVD collections.
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "blast_vtk",
        file_stem: str = "blast",
    ):
        self.output_dir = Path(output_dir)
        self.file_stem = file_stem
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pvd_path = self.output_dir / f"{self.file_stem}.pvd"
        self.records = []  # list of (time, rel_filename)

    def write_frame(
        self,
        frame_idx: int,
        sim_time: float,
        nx: int,
        ny: int,
        nz: int,
        origin: Tuple[float, float, float],
        spacing: Tuple[float, float, float],
        scalars: Dict[str, np.ndarray],
        vectors: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    ) -> Path:
        """
        Writes one structured grid VTK XML snapshot: <file_stem>_<frame_idx:06d>.vti
        and updates the companion <file_stem>.pvd index for ParaView.
        """
        filename = f"{self.file_stem}_{frame_idx:06d}.vti"
        filepath = self.output_dir / filename
        x0, y0, z0 = origin
        dx, dy, dz = spacing

        n_cells = nx * ny * nz
        extent_str = f"0 {nx} 0 {ny} 0 {nz}"

        # Collect cell data elements
        cell_data_xml = []

        # 1. Scalar arrays
        for name, arr in scalars.items():
            if arr is None:
                continue
            flat_scalar = np.asarray(arr, dtype=np.float32).ravel(order="F")
            assert len(flat_scalar) == n_cells, f"Scalar {name} size {len(flat_scalar)} != {n_cells}"
            cell_data_xml.append(_format_data_array(name, flat_scalar, ncomp=1))

        # 2. Vector arrays (interleaved XYZ components)
        if vectors:
            for vname, (vx, vy, vz) in vectors.items():
                vx_f = np.asarray(vx, dtype=np.float32).ravel(order="F")
                vy_f = np.asarray(vy, dtype=np.float32).ravel(order="F")
                vz_f = np.asarray(vz, dtype=np.float32).ravel(order="F")
                assert len(vx_f) == n_cells, f"Vector {vname} size mismatch"

                vec_arr = np.empty((n_cells, 3), dtype=np.float32)
                vec_arr[:, 0] = vx_f
                vec_arr[:, 1] = vy_f
                vec_arr[:, 2] = vz_f

                cell_data_xml.append(_format_data_array(vname, vec_arr, ncomp=3))

        cell_data_str = "".join(cell_data_xml)

        xml = (
            '<?xml version="1.0"?>\n'
            '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">\n'
            f'  <ImageData WholeExtent="{extent_str}" '
            f'Origin="{x0:.8e} {y0:.8e} {z0:.8e}" '
            f'Spacing="{dx:.8e} {dy:.8e} {dz:.8e}">\n'
            f'    <Piece Extent="{extent_str}">\n'
            f'      <CellData Scalars="density" Vectors="velocity">\n'
            f"{cell_data_str}"
            f"      </CellData>\n"
            f"    </Piece>\n"
            f"  </ImageData>\n"
            f"</VTKFile>\n"
        )

        # Atomic write
        tmp_file = filepath.with_suffix(".vti.tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            f.write(xml)
        tmp_file.replace(filepath)

        # Update PVD collection file
        self.records.append((sim_time, filename))
        self._write_pvd()
        return filepath

    def _write_pvd(self):
        """Rewrites the ParaView Data collection XML index."""
        lines = [
            '<?xml version="1.0"?>',
            '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
            '  <Collection>',
        ]
        for t, fname in self.records:
            lines.append(f'    <DataSet timestep="{t:.8e}" group="" part="0" file="{fname}"/>')
        lines.append('  </Collection>')
        lines.append('</VTKFile>')
        lines.append('')

        tmp_pvd = self.pvd_path.with_suffix(".pvd.tmp")
        with open(tmp_pvd, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        tmp_pvd.replace(self.pvd_path)
