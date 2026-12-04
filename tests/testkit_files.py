# -*- coding: utf-8 -*-
"""
Generated input files for the tests: particle files made by the tools that make the decks' files.

A particle file is not tracked by git (*.nc is ignored), so a test that loads a deck with a
ParticlesFile does not read the file the deck names.  It asks this module for the file, which
is generated once per process in a temporary directory with the same tool that makes the deck's
file, and loads a copy of the deck whose ParticlesFile points there (`deck_with_particles`).
The rule is in AGENTS.md ("A test generates every particle and mesh file it reads").

    efp_hex_particles()       the all-hex mesh of the EFP Type II warhead (charge, liner, casing):
                              preprocessor/build_revolved_hex_from_cad.py on the tracked
                              data/cad/efp_type_ii_config.json and its DXF
    efp_metal_particles()     its metal subset (liner and casing), the ParticlesFile of the
                              coupled deck: preprocessor/make_efp_metals_subset.py
    gurney_tube_particles()   the quarter copper tube of the Gurney cylinder deck:
                              tools/gurney_cylinder_particles.py at its defaults
"""
import atexit
import functools
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for _p in (REPO / "src", REPO / "preprocessor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EFP_CAD_CONFIG = REPO / "data" / "cad" / "efp_type_ii_config.json"
TEST_SCENES = REPO / "tests" / "data" / "scenes"


def scene(name):
    """The path of a deck a test reads: tests/data/scenes/<name> where that file exists, else
    data/scenes/<name>.  A release ships only the article's decks under data/scenes and the
    small decks of the tests under tests/data/scenes; the development tree keeps all decks in
    data/scenes."""
    path = TEST_SCENES / name
    return str(path if path.exists() else REPO / "data" / "scenes" / name)


@functools.lru_cache(maxsize=None)
def scratch_dir():
    """One temporary directory per process for the generated files and decks."""
    d = Path(tempfile.mkdtemp(prefix="sigmasph_test_files_"))
    atexit.register(shutil.rmtree, d, ignore_errors=True)
    return d


def deck_with_particles(deck_path, pfile, name=None):
    """A copy of the deck in the scratch directory whose ParticlesFile is `pfile`."""
    from warp_sph.scene_loader import strip_json_comments
    cfg = json.loads(strip_json_comments(Path(deck_path).read_text(encoding="utf-8")))
    assert "ParticlesFile" in cfg, f"{deck_path} names no ParticlesFile"
    cfg["ParticlesFile"] = str(Path(pfile).resolve())
    out = scratch_dir() / (name or Path(deck_path).name)
    out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out


@functools.lru_cache(maxsize=None)
def efp_hex_particles():
    """The all-hex EFP Type II file (data/scenes/14-01_efp_3d_quarter_hex_typeii.nc of the decks)."""
    from build_revolved_hex_from_cad import generate_all_hex_from_config, write_particles_netcdf
    from warp_sph.cad import read_dxf_layers
    from warp_sph.scene_loader import strip_json_comments

    config = json.loads(strip_json_comments(EFP_CAD_CONFIG.read_text(encoding="utf-8")))
    pos, vol, oid, den = generate_all_hex_from_config(
        config=config, dxf_layers=read_dxf_layers(REPO / config["dxf"]))
    out = scratch_dir() / "14-01_efp_3d_quarter_hex_typeii.nc"
    write_particles_netcdf(out, pos, vol, oid, den)
    return out


@functools.lru_cache(maxsize=None)
def efp_metal_particles():
    """The metal subset of the all-hex EFP file, the ParticlesFile of the coupled deck."""
    from make_efp_metals_subset import make_metals_subset
    out = scratch_dir() / "14-03_efp_3d_quarter_hex_typeii_metals.nc"
    n_metal, counts = make_metals_subset(efp_hex_particles(), out)
    assert n_metal > 0 and all(c > 0 for c in counts.values()), f"metal subset {counts}"
    return out


def gurney_tool():
    """tools/gurney_cylinder_particles.py as a module."""
    spec = importlib.util.spec_from_file_location(
        "gurney_cylinder_particles", REPO / "tools" / "gurney_cylinder_particles.py")
    gcp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcp)
    return gcp


@functools.lru_cache(maxsize=None)
def gurney_tube_particles():
    """The quarter-tube ParticlesFile of the Gurney deck, at the tool's defaults, which are the
    deck's geometry."""
    out = scratch_dir() / "15-00_gurney_cyl_pbx9404_copper_quarter_metals.nc"
    assert gurney_tool().main(["--out", str(out)]) == 0
    return out
