# -*- coding: utf-8 -*-
"""
Write the deck of application A2 of the CPC article: shot 4-1291 of Piekutowski (1996), a 9.53 mm
2017-T4 aluminium sphere at 6.71 km/s on a 1.549 mm 6061-T6 aluminium sheet (t/D = 0.163), as a
3D quarter model, at a given number of particle layers through the sheet.

Source of the configuration: A. J. Piekutowski, "Formation and Description of Debris Clouds
Produced by Hypervelocity Impact", NASA CR-4707 (1996), Tables 1, 3 and 4. The measured
quantities of the shot are collected in Publikationen/12_cpc_sigmaSPH/reference_data/
piekutowski1996_shot4-1291/ of the article folder.

The spacing is chosen so that the sheet holds a whole number of layers: dx0 = t / layers, with
t = 0.0610 in = 1.5494 mm; 8 layers give dx0 = 0.1937 mm and 16 layers 0.0968 mm. The sphere is
laid on the same lattice and carved by the sphere shape card. Lattice sites lie at
start + k dx0 (the convention of the quarter deck 06-03), so a block starts half a spacing inside
the body it represents, and the symmetry planes y = 0 and z = 0 lie half a spacing below the
first layer.

The sheet of the experiment is 152 mm square and held at its corners. The model keeps a disc of
radius 40 mm (a quarter of it), about 2.4 times the measured hole radius of 8.3 mm, with a free
rim. The elastic wave reflected at that rim returns to the hole after about 15 us, before the
last radiograph at 28.8 us; it can change the late hole and the ejecta of the sheet, and the
debris cloud only through the sheet material that joins the cloud after that time. This is a
difference of the model from the experiment and is stated as such.

Materials: the sphere takes the library card `al2017_t4` (a shock-fitted Mie-Grueneisen EOS of
2017 aluminium; Johnson-Cook strength constants of 2024-T351 substituted, as that card's comment
records). The sheet takes the library card `aluminium` (Johnson-Cook constants of 6061-T6) with
its linear EOS replaced by the Mie-Grueneisen EOS of the `al2017_t4` card, because a linear EOS
is not a shock model. The shock constants are therefore those of the 2017 fit and not a 6061
calibration. Neither card has a failure model; the cloud forms by the separation of particles. With --spall,
both materials take the threshold damage of the code (D = 1 once the tension -p exceeds the spall
strength), with the strengths of Piekutowski's own Table 16: 2.5 GPa for the 2017-T4 sphere, the
value he assumes for these spheres after Gilath et al., and 1.72 GPa for the 6061-T6 sheet after
Chhabildas et al. (as he lists it). This was added on 2026-11-12 at the author's request, because
without it the spall shell of the rear element does not form.

Numerics: those of the aluminium quarter deck 06-03, which ran to 1.5 M particles for the
SoftwareX version (quadratic bulk viscosity 1.5, the Monaghan viscosity alpha 0.1, the delta-SPH
diffusion 0.1 within a material, particle shifting with a small cap, volume-ratio cap, no
hourglass damper, no velocity-gradient correction). The repository's first preference for the
correction (full, with its consistent force) is not used here, because it was not tested on a
fragmenting impact; the deck header says so.

Usage: python preprocessor/make_piekutowski_deck.py --layers 8 --spall --out data/scenes/27-02_hvi_3d_quarter_piekutowski_4-1291_spall.json
"""
import argparse
import json

T_SHEET = 0.0610 * 25.4      # mm
D_SPHERE = 9.53              # mm
V0 = 6710.0                  # m/s = mm/ms
R_SHEET = 40.0               # mm, radius of the modelled disc
T_LAST = 0.0288              # ms, the last radiograph after impact


SPALL_SPHERE = 2.5      # GPa, Piekutowski (1996) p. 135 and Table 16: the value he assumes for
                        # the 2017-T4 spheres, after Gilath et al. (very high strain rates)
SPALL_SHEET = 1.72      # GPa, Piekutowski (1996) Table 16: 6061-T6, after Chhabildas et al.


def deck(layers, spall=False):
    dx = T_SHEET / layers
    h_support = 3.0 * dx
    x_sheet = 0.0                       # front face of the sheet
    gap = h_support                     # sphere surface one support radius before the sheet
    xc = x_sheet - gap - 0.5 * D_SPHERE
    t_contact = gap / V0                # ms
    r = 0.5 * D_SPHERE
    eps = 1.0e-3 * dx
    header = (
        "# ==============================================================================\n"
        f"# Piekutowski (1996) shot 4-1291, 3D quarter model, {layers} particle layers through the sheet\n"
        "# ==============================================================================\n"
        "# Application A2 of the CPC article. Written by preprocessor/make_piekutowski_deck.py, whose\n"
        "# docstring gives the sources, the materials and the differences from the experiment.\n"
        f"#   Sphere: 2017-T4, diameter {D_SPHERE} mm, {V0:.0f} m/s along +x.\n"
        f"#   Sheet: 6061-T6, {T_SHEET:.4f} mm thick, front face at x = 0, quarter disc of radius {R_SHEET} mm.\n"
        f"#   dx0 = {dx:.5f} mm; the sphere starts one support radius ({gap:.4f} mm) before the sheet,\n"
        f"#   so contact is at t = {t_contact*1e3:.4f} us; the run ends {T_LAST*1e3} us after contact,\n"
        "#   at the time of the last radiograph. Frames every 0.5 us of simulated time.\n"
        "#   The velocity-gradient correction is off, as on the aluminium quarter deck 06-03 that\n"
        "#   these numerics come from; the full correction was not tested on a fragmenting impact.\n"
        + ("#   Failure: the threshold (spall) damage, D = 1 once -p exceeds the spall strength:\n"
           f"#   {SPALL_SPHERE} GPa in the sphere and {SPALL_SHEET} GPa in the sheet (Piekutowski 1996, Table 16).\n"
           if spall else "#   No failure model in either material.\n") +
        "#   No restart files: a quarter model with frames this dense would need tens of GB of\n"
        "#   restart data; the run is short enough to repeat.\n"
        "# Unit system: mm, ms, GPa (density in kg/mm^3, velocity in mm/ms = m/s).\n"
        "# ==============================================================================\n")
    d = {
        "Domain": {"particleRadius": 0.5 * dx, "supportRadiusFactor": 6.0, "planeStrain": False,
                   "symmetryPlanes": "yz", "boundary": "open"},
        "Time": {"CFL": 0.3, "duration": round(t_contact + T_LAST, 7), "maxSteps": 2000000,
                 "stepsPerRenderUpdate": 1, "pairSoundSpeed": "off"},
        "Erosion": {"mode": "cap", "minVolumeRatio": 0.3, "maxVolumeRatio": 1.5},
        "Solver": {"type": "hypoElastic", "viscosity": 0.0, "allowNegativePressure": True,
                   "dampingCoefficient": 0.0, "kernelCorrection": False,
                   "bulkViscosity": {"quadratic": 1.5, "lengthScale": "dx0"},
                   "artificialViscosity": {"alpha": 0.1, "beta": 0.0}},
        "Materials": [
            dict({"name": "sphere", "library": "al2017_t4"},
                 **({"damage": {"model": "spall", "spallPressure": SPALL_SPHERE}} if spall else {})),
            dict({"name": "sheet", "library": "aluminium",
                  "eos": {"type": "mie_gruneisen", "c0": 5328.0, "s": 1.34, "gamma0": 2.0}},
                 **({"damage": {"model": "spall", "spallPressure": SPALL_SHEET}} if spall else {}))],
        "Load": {"gravitation": [0.0, 0.0, 0.0]},
        "Diffusion": {"delta": 0.1, "pairs": "sameMaterial"},
        "Shifting": {"enabled": True, "mode": "colle", "maMode": "fixed", "maFixed": 0.05,
                     "R": 0.2, "n": 4, "maxShift": 0.005, "aleMomentum": True, "aleHistory": True},
        "Output": {"netcdf": True, "timeInterval": 0.0005, "colorField": "pressure"},
        "SolidBlocks": [
            {"objectId": 0, "material": "sphere",
             "start": [xc - r + 0.5 * dx, 0.5 * dx, 0.5 * dx],
             "end": [xc + r + eps, r + eps, r + eps],
             "velocity": [V0, 0.0, 0.0], "density": 2.79e-06, "color": [210, 120, 60],
             "shape": {"type": "sphere", "radius": r, "center": [xc, 0.0, 0.0]}},
            {"objectId": 1, "material": "sheet",
             "start": [x_sheet + 0.5 * dx, 0.5 * dx, 0.5 * dx],
             "end": [x_sheet + T_SHEET - 0.5 * dx + eps, R_SHEET + eps, R_SHEET + eps],
             "velocity": [0.0, 0.0, 0.0], "density": 2.70e-06, "color": [160, 160, 175],
             "shape": {"type": "cylinder", "radius": R_SHEET, "axis": "x",
                       "center": [x_sheet + 0.5 * T_SHEET, 0.0, 0.0]}}]}
    return header + json.dumps(d, indent=2) + "\n", dx, t_contact


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spall", action="store_true",
                    help="threshold (spall) damage in both materials, strengths from Piekutowski Table 16")
    a = ap.parse_args()
    text, dx, tc = deck(a.layers, a.spall)
    with open(a.out, "w") as f:
        f.write(text)
    print(f"{a.out}: dx0 = {dx:.5f} mm, contact at {tc*1e3:.4f} us")


if __name__ == "__main__":
    main()
