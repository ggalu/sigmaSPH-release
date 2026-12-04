#!/usr/bin/env python3
"""
Extract the velocity trace of Qamar, Barton and Benzerga (2025), Fig. 3b, from the PDF.

Source: S. B. Qamar, N. R. Barton, A. A. Benzerga, "Simulation of Non-Planar Spall under
Hypervelocity Impact", AIAA SciTech Forum 2025, LLNL-PROC-865094 (12-page PDF, MD5
e0283801f9f8e396b9ffe7fd960b10f9). Fig. 3b is on PDF page 8 (printed page 6). Its caption
reads "Velocity trace at the center of target showing pullback signal signifying spall". The
trace is the result of the authors' ALE3D simulation, not a measurement.

The figure is a vector plot. Poppler's pdftocairo converts the page to SVG, in which the curve
is one polyline with the matplotlib default colour (stroke rgb 12.2%, 46.7%, 70.5%) and the
tick marks are short black paths. Curve and ticks share one transform, so the data are
recovered by a linear map from the tick positions in the path's own coordinates:
x ticks 0, 10, 20, 30, 40 us and y ticks 0, 1, 2, 3, 4 km/s. The map is fitted by least
squares over the five ticks of each axis, and the largest tick residual is printed; it
measures how exactly the ticks are equally spaced, and so bounds the reading error.

Nothing is traced by hand. The polyline vertices are the points matplotlib drew, which may be
a subsample of the authors' data.

Usage: python3 extract_fig3b.py <Qamar.pdf> [out.csv]
"""
import re
import subprocess
import sys
import tempfile

import numpy as np

CURVE = "12.205505%, 46.702576%, 70.506287%"


def main():
    pdf = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "qamar2025_fig3b.csv"
    with tempfile.TemporaryDirectory() as d:
        svg_path = f"{d}/p8.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", "8", "-l", "8", pdf, svg_path], check=True)
        svg = open(svg_path).read()

    paths = re.findall(r'<path [^>]*stroke="rgb\(([^)]*)\)"[^>]*d="([^"]*)"[^>]*/>', svg)
    curve = [d for c, d in paths if c == CURVE]
    assert len(curve) == 1, f"expected one curve path, found {len(curve)}"
    pts = np.array([[float(a), float(b)] for a, b in re.findall(r"[ML] ([-\d.]+) ([-\d.]+)", curve[0])])

    black = [d for c, d in paths if c == "0%, 0%, 0%"]
    segs = [tuple(map(float, re.findall(r"[-\d.]+", d))) for d in black]
    # x ticks: vertical segments below the bottom spine (y from 520.38 down); y ticks: horizontal
    # segments left of the left spine (x from 789.37 to the left).
    xt = sorted(s[0] for s in segs if len(s) == 4 and s[0] == s[2] and s[3] < s[1] < 600)
    yt = sorted(s[1] for s in segs if len(s) == 4 and s[1] == s[3] and s[2] < s[0] < 800)
    assert len(xt) == 5 and len(yt) == 5, (xt, yt)

    def fit(pix, val):
        A = np.vstack([pix, np.ones_like(pix)]).T
        coef, *_ = np.linalg.lstsq(A, val, rcond=None)
        return coef, np.max(np.abs(A @ coef - val))

    (ax, bx), rx = fit(np.array(xt), np.array([0, 10, 20, 30, 40.0]))
    (ay, by), ry = fit(np.array(yt), np.array([0, 1, 2, 3, 4.0]))
    t = ax * pts[:, 0] + bx
    v = ay * pts[:, 1] + by

    with open(out, "w") as f:
        f.write("# Qamar, Barton, Benzerga (2025), LLNL-PROC-865094, Fig. 3b: velocity at the centre\n")
        f.write("# of the target (ALE3D simulation, not a measurement). Vector extraction, extract_fig3b.py.\n")
        f.write(f"# largest tick residual: {rx:.2e} us (time), {ry:.2e} km/s (velocity)\n")
        f.write("t_us,v_kms\n")
        for a, b in zip(t, v):
            f.write(f"{a:.4f},{b:.4f}\n")
    i = int(np.argmax(v))
    late = v[t > 20]
    print(f"{len(t)} points, t from {t[0]:.3f} to {t[-1]:.3f} us")
    print(f"tick residuals: {rx:.2e} us, {ry:.2e} km/s")
    print(f"peak {v[i]:.3f} km/s at {t[i]:.3f} us; mean after 20 us {late.mean():.3f} km/s "
          f"(min {late.min():.3f}, max {late.max():.3f})")
    on = t[np.argmax(v > 0.05)]
    print(f"first point above 0.05 km/s: {on:.3f} us")


if __name__ == "__main__":
    main()
