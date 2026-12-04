#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The constants of the material library (src/warp_sph/material_library.py) as tables, for
CODE_DESCRIPTION §5.4 (Markdown) and the manual's materials chapter (LaTeX).

Why it exists.  The library is the source of every calibrated constant the decks use.  A table
typed by hand into the documentation drifts from it the first time a constant is corrected; a
table written from the dictionary itself cannot.  Each entry is expanded exactly as the solver
expands it (`material_library.expand_material_preset`), so the table shows what a deck naming
the material actually gets, defaults of the cards included where the library states them.

Usage:
    python3 tools/material_table.py --md              # Markdown, to standard output
    python3 tools/material_table.py --tex FILE        # LaTeX longtables, written to FILE
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from warp_sph.material_library import MATERIAL_LIBRARY  # noqa: E402

# (label, path in the entry, unit) per group; a row is printed only if some material has it
GROUPS = [
    ("Reference state", [("density0", ("density0",), "kg/mm^3"),
                         ("specificHeat", ("specificHeat",), "J/(kg K)")]),
    ("Equation of state", [("type", ("eos", "type"), ""), ("c0", ("eos", "c0"), "mm/ms"),
                           ("s", ("eos", "s"), ""), ("gamma0", ("eos", "gamma0"), ""),
                           ("crushPressure", ("eos", "crushPressure"), "GPa"),
                           ("crushStrain", ("eos", "crushStrain"), ""),
                           ("lockPressure", ("eos", "lockPressure"), "GPa"),
                           ("lockStrain", ("eos", "lockStrain"), ""),
                           ("K1", ("eos", "K1"), "GPa"), ("K2", ("eos", "K2"), "GPa"),
                           ("K3", ("eos", "K3"), "GPa"),
                           ("tensileStrength", ("eos", "tensileStrength"), "GPa"),
                           ("A", ("eos", "A"), "GPa"), ("B", ("eos", "B"), "GPa"),
                           ("C", ("eos", "C"), ""),
                           ("nair", ("eos", "nair"), ""),
                           ("p0", ("eos", "p0"), "GPa"), ("phi", ("eos", "phi"), ""),
                           ("jMin", ("eos", "jMin"), "GPa/(g/mm³)²"),
                           ("epsA", ("eos", "epsA"), "")]),
    ("Elasticity", [("youngsModulus", ("strength", "youngsModulus"), "GPa"),
                    ("poissonRatio", ("strength", "poissonRatio"), ""),
                    ("shearModulus", ("strength", "shearModulus"), "GPa")]),
    ("Plasticity", [("model", ("strength", "plasticity", "model"), ""),
                    ("A", ("strength", "plasticity", "A"), "GPa*"),
                    ("B", ("strength", "plasticity", "B"), "GPa*"),
                    ("n", ("strength", "plasticity", "n"), ""),
                    ("N", ("strength", "plasticity", "N"), ""),
                    ("C", ("strength", "plasticity", "C"), ""),
                    ("eps0_dot", ("strength", "plasticity", "eps0_dot"), "1/ms"),
                    ("T0", ("strength", "plasticity", "T0"), "K"),
                    ("Tm", ("strength", "plasticity", "Tm"), "K"),
                    ("m", ("strength", "plasticity", "m"), ""),
                    ("fc", ("strength", "plasticity", "fc"), "GPa"),
                    ("Smax", ("strength", "plasticity", "Smax"), ""),
                    ("yieldStress", ("strength", "plasticity", "yieldStress"), "GPa"),
                    ("hardeningModulus", ("strength", "plasticity", "hardeningModulus"), "GPa")]),
    ("Damage", [("model", ("damage", "model"), ""), ("D1", ("damage", "D1"), ""),
                ("D2", ("damage", "D2"), ""), ("EFMIN", ("damage", "EFMIN"), ""),
                ("c1", ("damage", "c1"), ""), ("c2", ("damage", "c2"), ""),
                ("c4", ("damage", "c4"), ""), ("c5", ("damage", "c5"), ""),
                ("a1", ("damage", "a1"), ""), ("fn0", ("damage", "fn0"), ""),
                ("sigma_hM", ("damage", "sigma_hM"), "GPa"),
                ("sigma_hS", ("damage", "sigma_hS"), "GPa"), ("m", ("damage", "m"), ""),
                ("f_max", ("damage", "f_max"), ""), ("rateMode", ("damage", "rateMode"), "")]),
]

# the materials in four tables, so that each fits a page width
TABLES = [["aluminium", "al2017_t4", "aluminium_kim2025", "construction_steel"],
          ["stainless_steel", "copper", "tantalum_spall", "gelatin_10", "gelatin_20"],
          ["concrete_hjc_20", "concrete_hjc_44", "concrete_hjc_150", "concrete_hjc_200"],
          ["lead_bullet_hornady", "copper_jacket_hornady", "cfrp_ud", "csic_woven",
           "aramid_kevlar"],
           ["foam_erofex"]]
NOTE = "GPa*: for the HJC strength model A and B are dimensionless, normalised by fc."


def _get(entry, path):
    v = entry
    for p in path:
        if not isinstance(v, dict) or p not in v:
            return None
        v = v[p]
    return v


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def rows(names):
    out = []
    for group, items in GROUPS:
        body = []
        for label, path, unit in items:
            vals = [_get(MATERIAL_LIBRARY[n], path) for n in names]
            if any(v is not None for v in vals):
                body.append((label, unit, [_fmt(v) for v in vals]))
        if body:
            out.append((group, body))
    return out


def markdown():
    lines = []
    for names in TABLES:
        lines.append("| constant | unit | " + " | ".join(f"`{n}`" for n in names) + " |")
        lines.append("|---|---|" + "---|" * len(names))
        for group, body in rows(names):
            lines.append(f"| *{group}* | | " + " | ".join("" for _ in names) + " |")
            for label, unit, vals in body:
                lines.append(f"| {label} | {unit} | " + " | ".join(vals) + " |")
        lines.append("")
    lines.append(NOTE)
    return "\n".join(lines)


def latex():
    esc = lambda s: s.replace("_", r"\_").replace("^", r"\^{}")
    lines = ["% Generated by tools/material_table.py from src/warp_sph/material_library.py;",
             "% do not edit by hand."]
    for names in TABLES:
        cols = "l l " + "r " * len(names)
        lines += [r"{\footnotesize\setlength{\tabcolsep}{3pt}",
                  r"\begin{longtable}{" + cols.strip() + "}", r"\toprule",
                  r"\textbf{Constant} & \textbf{Unit} & "
                  + " & ".join(r"\rotatebox{60}{\texttt{" + esc(n) + "}}" for n in names) + r" \\",
                  r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
        for group, body in rows(names):
            lines.append(r"\multicolumn{" + str(len(names) + 2) + r"}{l}{\textit{" + group + r"}} \\")
            for label, unit, vals in body:
                lines.append(r"\texttt{" + esc(label) + "} & " + esc(unit) + " & "
                             + " & ".join(esc(v) for v in vals) + r" \\")
        lines += [r"\end{longtable}}", ""]
    lines.append(r"{\footnotesize $^*$For the HJC strength model, $A$ and $B$ are dimensionless, "
                 r"normalised by $f_c$.\par}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--md", action="store_true", help="write Markdown to standard output")
    ap.add_argument("--tex", help="write LaTeX to this file")
    a = ap.parse_args()
    if a.md:
        print(markdown())
    if a.tex:
        with open(a.tex, "w") as f:
            f.write(latex() + "\n")
        print(f"wrote {a.tex}")


if __name__ == "__main__":
    main()
