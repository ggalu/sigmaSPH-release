# -*- coding: utf-8 -*-
"""
JSON scene loader for the unified NVIDIA Warp SPH solver.
Parses domains, materials, solid/fluid blocks, constraints, detonators, and limiters.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from .geometry import lattice_points, region_from_spec
from .materials import MaterialRecord, parse_material


def strip_json_comments(text: str) -> str:
    """
    Remove whole-line and trailing '#' comments while strictly preserving '#'
    inside quoted string literals.
    """
    out = []
    in_string = False
    escape = False
    for line in text.splitlines():
        line_chars = []
        for ch in line:
            if escape:
                line_chars.append(ch)
                escape = False
            elif ch == "\\":
                line_chars.append(ch)
                escape = True
            elif ch == '"':
                in_string = not in_string
                line_chars.append(ch)
            elif ch == "#" and not in_string:
                break
            else:
                line_chars.append(ch)
        out.append("".join(line_chars))
    return "\n".join(out)


@dataclass
class SceneData:
    # Domain configuration
    domain_start: np.ndarray
    domain_end: np.ndarray
    particle_radius: float
    dx0: float
    support_radius_factor: float
    h: float
    dim_mode: int  # 0: 3D Cartesian, 1: 2D Plane Strain, 2: 2D Axisymmetric
    boundary_type: str  # "open" or "reflect"
    axi_r_min: float
    z_layer: float
    sym_y: bool = False
    sym_z: bool = False

    # Time parameters
    cfl: float = 0.3
    duration: float = 1.0
    max_steps: int = 100000
    step_size: Optional[float] = None

    # Solver parameters
    solver_type: str = "hypoElastic"
    viscosity: float = 0.0
    allow_negative_pressure: bool = True
    riemann_solver: bool = False
    riemann_sound_speed: str = "reference"

    # Physical properties & Materials
    density0: float = 1000.0
    c0: float = 1000.0
    gamma_eos: float = 7.0
    gravity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    materials: List[MaterialRecord] = field(default_factory=list)

    # Regularisation parameters
    delta_sph: float = 0.1
    pst_enabled: bool = True
    pst_mode: str = "colle"
    pst_r: float = 0.2
    pst_n: int = 4
    pst_max_shift: float = 0.05
    pst_lambda_lo: float = 0.2
    pst_lambda_hi: float = 0.75
    pst_ale_momentum: bool = True
    pst_ale_history: bool = True
    pst_ale_energy: bool = True
    pst_ale_diffusion: float = 1.0
    pst_ale_advection: str = "sameMaterial"
    pst_ma_mode: str = "local"
    pst_ma_fixed: float = 0.1
    pst_clamp: str = "both"
    pst_m_delta: float = 0.4
    pst_surface_shift: str = "tangential"
    pst_pairs: str = "all"
    # Shifting.gripHold (in units of the particle's own spacing), Shifting.initialRelaxation
    # and its tolerance, and Output.relaxationNetcdf (DSPH.mark_grip_hold,
    # relax_initial_configuration)
    pst_grip_hold: float = 0.0
    pst_relax_steps: int = 0
    pst_relax_tol: float = 0.03
    relax_netcdf: bool = False
    delta_pairs: str = "samematerial"
    dt_pair_mode: str = "samematerial"
    kernel_correction: Union[bool, str] = False
    damping: float = 0.0
    hg_sts_refresh: bool = True

    # Hourglass & Viscosity
    hourglass_alpha: float = 0.0
    hourglass_form: str = "rate"
    hourglass_xi_g: float = 2.0
    hourglass_limiter_beta: float = 0.5
    hg_sts_mode: str = "off"
    hg_sts_stages: int = 0
    bulk_q: float = 0.0
    bulk_len: str = "dx0"
    pst_ale_e_conservative: bool = False
    av_alpha: float = 0.0
    av_beta: float = 0.0
    av_eps: float = 0.01
    axi_conservative_x: bool = True
    axi_conservative_r: bool = False
    axi_image_radius: str = "ring"

    # Erosion (Cap)
    erosion_mode: str = "off"
    # Contact card (CODE_DESCRIPTION 6.8): stress pair forces across bodies
    contact_bodies: str = "weld"
    contact_max_volume_ratio: float = 0.0
    contact_gate_kinematics: bool = False
    contact_tangential: str = "kept"
    contact_riemann_normal: str = "pairline"
    contact_penalty: bool = False
    rpic_force: bool = False
    full_force: bool = False
    rotation_completion: bool = False
    erosion_min_v: float = 0.3
    erosion_max_v: float = 5.0

    # Detonators & Programmed Burn
    detonators: List[Dict[str, Any]] = field(default_factory=list)

    # Displacement Constraints & Ramping
    constraints: List[Dict[str, Any]] = field(default_factory=list)
    ramp_time: float = 0.0

    # Mesh Bodies (Static, Kinematic, Rigid 6-DOF)
    mesh_bodies: List[Dict[str, Any]] = field(default_factory=list)

    # Shell Bodies (Thin-Walled Elastoplastic Structures)
    shell_bodies: List[Dict[str, Any]] = field(default_factory=list)

    # Particle State Arrays
    num_particles: int = 0
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    velocities: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    masses: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    volumes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    densities: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    object_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    # body per particle for Contact.bodies (a block's `body`, by default its objectId);
    # None means the object ids
    body_ids: Optional[np.ndarray] = None
    mat_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    # smoothing length per particle; None means the one h above for every particle.  Only
    # the neighbour list reads unequal values so far (plans/PLAN_variable_smoothing_length_2026-10-20.md)
    h_particles: Optional[np.ndarray] = None
    # 3x3 material orientation matrix per particle (orthotropic constitutive models)
    material_frames: Optional[np.ndarray] = None
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    raw_config: Dict[str, Any] = field(default_factory=dict)
    mass_scaling: float = 1.0


def resolve_scene_file_path(pfile: Union[str, Path], deck_path: Optional[Union[str, Path]] = None,
                            file_kind: str = "file") -> Path:
    """Resolve a file path given by a deck: relative to the working directory as given,
    else relative to the deck's directory or to one of its parents, so that decks that
    name files (e.g. data/models/..., data/particles/...) can be executed from run
    directories below runs/ without failing."""
    p = Path(pfile)
    if p.is_absolute() or p.exists():
        return p
    if deck_path is not None:
        dp = Path(deck_path).resolve()
        deck_dir = dp.parent if (dp.is_file() or dp.suffix) else dp
        for base in [deck_dir] + list(deck_dir.parents):
            if (base / p).exists():
                return (base / p).resolve()
    cwd = Path.cwd().resolve()
    for base in list(cwd.parents):
        if (base / p).exists():
            return (base / p).resolve()
    # Check repository root where package lives
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / p).exists():
        return (repo_root / p).resolve()
    parent_info = f", to {Path(deck_path).parent}" if deck_path else ""
    raise FileNotFoundError(f"{file_kind} {str(pfile)!r} not found (relative to the working "
                            f"directory {Path.cwd()}{parent_info} or to their parents)")


def _resolve_particles_file(pfile: str, deck_path: Path) -> Path:
    """The ParticlesFile as given (relative to the working directory, as the Taichi solver
    reads it), else relative to the deck's directory or to one of its parents, so that a
    deck in data/scenes/ that names data/particles/... is found from anywhere."""
    return resolve_scene_file_path(pfile, deck_path, "ParticlesFile")


def _particles_from_file(pfile, deck_path, blocks, mat_name_to_id, dim_mode, dx0,
                         support_radius_factor, axi_r_min_factor):
    """The particles of a ParticlesFile (the preprocessor's NetCDF file,
    preprocessor/mesh_to_particles_2d.py), as the Taichi solver lays them
    (ParticleSystem._load_particles_from_file, _read_particle_sizes, _set_particle_sizes).

    The file holds `position`, `velocity`, `density` and `object_id` per particle, and
    optionally its size: `area` in a single layer (plane strain or axisymmetry, the area of
    the particle's cell in the (x, y) plane) or `volume` in 3D.  With the size, the particle's
    spacing is dx_i = area^(1/2) or volume^(1/3), its smoothing length is
    h_i = (supportRadiusFactor / 2) dx_i (the ratio of h to dx0 on a lattice), its volume is
    the size (times max(r, r_min) in axisymmetry, the ring per radian) and its mass rho V
    with the file's density.  Without it every particle has the lattice cell dx0^d and the
    one h.  Each object id must be the objectId of a block, which gives the material, the
    colour and the body.  The floor of the radius in axisymmetry is axisRadiusMin times the
    smallest spacing of the file (ParticleSystem.axi_r_min).  Returns the per-particle arrays
    in file order, h_i (or None) and that floor."""
    from netCDF4 import Dataset
    path = _resolve_particles_file(pfile, deck_path)
    by_obj = {}
    for b in blocks:
        by_obj[int(b.get("objectId", 0))] = b
    two_d = dim_mode != 0
    name, other = ("area", "volume") if two_d else ("volume", "area")
    with Dataset(str(path), "r") as ds:
        pts = np.asarray(ds.variables["position"][:], dtype=np.float64).reshape(-1, 3)
        vel = np.asarray(ds.variables["velocity"][:], dtype=np.float32).reshape(-1, 3)
        rho = np.asarray(ds.variables["density"][:], dtype=np.float64).reshape(-1)
        obj = np.asarray(ds.variables["object_id"][:], dtype=np.int32).reshape(-1)
        size = None
        if name in ds.variables:
            size = np.asarray(ds.variables[name][:], dtype=np.float64).reshape(-1)
        elif other in ds.variables:
            raise ValueError(f"ParticlesFile {pfile!r} carries `{other}`, but a "
                             f"{'single-layer' if two_d else '3D'} deck needs `{name}`")
    n = len(pts)
    missing = sorted(set(np.unique(obj).tolist()) - set(by_obj))
    if missing:
        raise ValueError(f"ParticlesFile {pfile!r}: object ids {missing} have no block "
                         f"(SolidBlocks or FluidBlocks with that objectId) to give them a material")
    if size is not None and (not np.all(np.isfinite(size)) or size.min() <= 0.0):
        raise ValueError(f"ParticlesFile {pfile!r}: every `{name}` must be positive and "
                         f"finite; the smallest is {size.min():g}")
    if two_d:
        pts[:, 2] = 0.0
    if size is None:
        cell = np.full(n, dx0 ** (2 if two_d else 3))
        axi_r_min = axi_r_min_factor * dx0
    else:
        cell = size
        axi_r_min = axi_r_min_factor * float((np.sqrt(size) if two_d else np.cbrt(size)).min())
    vol = cell * np.maximum(pts[:, 1], axi_r_min) if dim_mode == 2 else cell
    h_part = None
    if size is not None:
        dx = np.sqrt(size) if two_d else np.cbrt(size)
        h_part = (0.5 * support_radius_factor * dx).astype(np.float32)
    mat = np.array([mat_name_to_id.get(str(by_obj[o].get("material", "")).lower(), 0)
                    for o in obj], dtype=np.int32)
    body = np.array([int(by_obj[o].get("body", o)) for o in obj], dtype=np.int32)
    col = np.array([by_obj[o].get("color", [200, 120, 60]) for o in obj], dtype=np.float32)
    return (pts.astype(np.float32), vel, (vol * rho).astype(np.float32), vol.astype(np.float32),
            rho.astype(np.float32), obj, body, mat, col, h_part, axi_r_min)


_TOKEN_RE = re.compile(r"^([a-zA-Z0-9_]+)(?:\[([^\]]+)\])?$")


def _parse_dotted_path(path: str) -> List[Tuple[str, Optional[str]]]:
    """Parse a path like 'Materials[copper].eos.bulkModulus' into:
    [('Materials', 'copper'), ('eos', None), ('bulkModulus', None)]"""
    tokens = []
    for part in path.strip().split("."):
        part = part.strip()
        if not part:
            continue
        m = _TOKEN_RE.match(part)
        if not m:
            raise KeyError(f"Invalid path segment {part!r} in override key {path!r}")
        name, sub = m.group(1), m.group(2)
        tokens.append((name, sub))
    return tokens


def _find_list_item(lst: List[Any], key_name: str, sub: str) -> Tuple[int, Any]:
    """Find an element in a list by index or by name / objectId."""
    if sub.isdigit() or (sub.startswith("-") and sub[1:].isdigit()):
        idx = int(sub)
        if 0 <= idx < len(lst):
            return idx, lst[idx]
        if idx < 0 and -len(lst) <= idx:
            return idx, lst[idx]

    sub_lower = sub.lower()
    for i, item in enumerate(lst):
        if not isinstance(item, dict):
            continue
        # For materials: name or material
        if item.get("name", "").lower() == sub_lower or item.get("material", "").lower() == sub_lower:
            return i, item
        # For blocks: objectId or body
        if str(item.get("objectId", "")).lower() == sub_lower or str(item.get("body", "")).lower() == sub_lower:
            return i, item
        # For mesh bodies or shell bodies: name
        if item.get("name", "").lower() == sub_lower:
            return i, item

    raise KeyError(f"No item matching {sub!r} found in {key_name} (list has {len(lst)} items)")


def apply_single_override(cfg: Dict[str, Any], path: str, value: Any) -> None:
    """Apply a single override value at dotted path to cfg."""
    import copy
    tokens = _parse_dotted_path(path)
    if not tokens:
        return

    curr: Any = cfg
    for name, sub in tokens[:-1]:
        if sub is None:
            if not isinstance(curr, dict):
                raise TypeError(f"Cannot traverse key {name!r} in path {path!r}: parent is not a dict")
            if name not in curr or not isinstance(curr[name], (dict, list)):
                curr[name] = {}
            curr = curr[name]
        else:
            target_list_name = name
            if target_list_name not in curr:
                if target_list_name == "Blocks":
                    if "SolidBlocks" in curr:
                        target_list_name = "SolidBlocks"
                    elif "FluidBlocks" in curr:
                        target_list_name = "FluidBlocks"
            if target_list_name not in curr or not isinstance(curr[target_list_name], list):
                raise KeyError(f"Cannot index {name}[{sub}] in path {path!r}: {name!r} list not found")
            idx, item = _find_list_item(curr[target_list_name], target_list_name, sub)
            curr = item

    final_name, final_sub = tokens[-1]
    if final_sub is None:
        if not isinstance(curr, dict):
            raise TypeError(f"Cannot set key {final_name!r} in path {path!r}: parent is not a dict")
        if isinstance(value, dict) and isinstance(curr.get(final_name), dict):
            apply_overrides(curr[final_name], value)
        else:
            curr[final_name] = copy.deepcopy(value)
    else:
        target_list_name = final_name
        if target_list_name not in curr and target_list_name == "Blocks":
            if "SolidBlocks" in curr:
                target_list_name = "SolidBlocks"
            elif "FluidBlocks" in curr:
                target_list_name = "FluidBlocks"
        if target_list_name not in curr or not isinstance(curr[target_list_name], list):
            raise KeyError(f"Cannot index {final_name}[{final_sub}] in path {path!r}: list not found")
        idx, item = _find_list_item(curr[target_list_name], target_list_name, final_sub)
        if isinstance(value, dict) and isinstance(item, dict):
            apply_overrides(item, value)
        else:
            curr[target_list_name][idx] = copy.deepcopy(value)


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> None:
    """Apply a dictionary of overrides to cfg. Keys can be dotted paths or nested dicts."""
    import copy
    for k, v in overrides.items():
        if "." in k or "[" in k:
            apply_single_override(cfg, k, v)
        elif isinstance(v, dict):
            if k not in cfg or not isinstance(cfg[k], dict):
                cfg[k] = {}
            apply_overrides(cfg[k], v)
        else:
            cfg[k] = copy.deepcopy(v)


def load_raw_scene_dict(filepath: Union[str, Path], seen_paths: Optional[set] = None) -> Dict[str, Any]:
    """Load the raw scene dictionary from a JSON file, stripping comments and recursively
    resolving Base and Override inheritance."""
    import copy
    if seen_paths is None:
        seen_paths = set()
    path = Path(filepath).resolve()
    if path in seen_paths:
        raise ValueError(f"Circular Base dependency detected in scene deck: {path}")
    seen_paths.add(path)

    if not path.exists():
        raise FileNotFoundError(f"Scene file not found: {filepath}")

    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    clean_text = strip_json_comments(raw_text)
    cfg = json.loads(clean_text)

    if "Base" in cfg:
        base_ref = cfg["Base"]
        base_path = resolve_scene_file_path(base_ref, path, "Base scene deck")
        base_cfg = load_raw_scene_dict(base_path, seen_paths)
        merged_cfg = copy.deepcopy(base_cfg)

        overrides = cfg.get("Override", {})
        if isinstance(overrides, dict):
            apply_overrides(merged_cfg, overrides)

        for k, v in cfg.items():
            if k not in ("Base", "Override"):
                if isinstance(v, dict) and isinstance(merged_cfg.get(k), dict):
                    merged_cfg[k].update(copy.deepcopy(v))
                else:
                    merged_cfg[k] = copy.deepcopy(v)
        return merged_cfg

    return cfg


def load_json_scene(filepath: str) -> SceneData:
    """Load and parse a JSON scene deck for the unified Warp SPH solver."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Scene file not found: {filepath}")

    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    clean_text = strip_json_comments(raw_text)
    raw_dict = json.loads(clean_text)
    is_derived = "Base" in raw_dict or "Override" in raw_dict

    cfg = load_raw_scene_dict(path)
    if is_derived:
        from .deck_check import check_deck
        check_deck(cfg, "solid", str(path))

    # Time.massScaling (CODE_DESCRIPTION 6.17): densities and the constants tied to them
    from .mass_scaling import apply_mass_scaling, mass_scaling_factor
    cfg = apply_mass_scaling(cfg)

    # 1. Domain
    domain = cfg.get("Domain", {})
    start = np.array(domain.get("start", [0.0, 0.0, 0.0]), dtype=np.float32)
    end = np.array(domain.get("end", [1.0, 1.0, 1.0]), dtype=np.float32)
    particle_radius = float(domain["particleRadius"])
    dx0 = 2.0 * particle_radius
    support_radius_factor = float(domain.get("supportRadiusFactor", 4.0))
    h = particle_radius * support_radius_factor

    plane_strain = bool(domain.get("planeStrain", False))
    axisymmetric = bool(domain.get("axisymmetric", False))

    if plane_strain and axisymmetric:
        raise ValueError("Domain cannot be simultaneously planeStrain and axisymmetric")

    dim_mode = 1 if plane_strain else (2 if axisymmetric else 0)
    axi_conservative_x = bool(domain.get("conservativeAxialMomentum", True)) if axisymmetric else False
    axi_conservative_r = bool(domain.get("conservativeRadialForce", False)) if axisymmetric else False
    axi_image_radius = str(domain.get("axialImageRadius", "ring")).lower()
    boundary_type = str(domain.get("boundary", "open")).lower()
    # Domain.axisRadiusMin, in units of dx0 as in the Taichi solver
    axi_r_min_factor = float(domain.get("axisRadiusMin", 0.5))
    axi_r_min = axi_r_min_factor * dx0
    z_layer = float(domain.get("z_layer", 0.0))

    sym_planes = str(domain.get("symmetryPlanes", "")).lower()
    sym_y = "y" in sym_planes
    sym_z = "z" in sym_planes

    # 2. Time
    time_cfg = cfg.get("Time", {})
    cfl = float(time_cfg.get("CFL", 0.3))
    duration = float(time_cfg.get("duration", 1.0))
    max_steps = int(time_cfg.get("maxSteps", 100000))
    step_size = time_cfg.get("stepSize")
    if step_size is not None:
        step_size = float(step_size)

    # 3. Solver
    solver_cfg = cfg.get("Solver", {})
    solver_type = str(solver_cfg.get("type", "hypoElastic"))
    viscosity = float(solver_cfg.get("viscosity", 0.0))
    allow_negative_pressure = bool(solver_cfg.get("allowNegativePressure", True))
    riemann_solver = bool(solver_cfg.get("riemannSolver", False))
    riemann_sound_speed = str(solver_cfg.get("riemannSoundSpeed", "reference")).strip().lower()
    # false / "off", true / "full", or "rpic" (the values deck_keys accepts)
    raw_kc = solver_cfg.get("kernelCorrection", False)
    if isinstance(raw_kc, str):
        kc = raw_kc.strip().lower()
        kernel_correction = {"true": "full", "1": "full", "false": "off", "0": "off"}.get(kc, kc)
    else:
        kernel_correction = "full" if bool(raw_kc) else "off"
    rpic_force = bool(solver_cfg.get("rpicForce", False))
    full_force = bool(solver_cfg.get("fullForce", False))
    rotation_completion = bool(solver_cfg.get("rotationCompletion", False))
    damping = float(solver_cfg.get("dampingCoefficient", 0.0))

    bulk_cfg = solver_cfg.get("bulkViscosity", {})
    bulk_q = float(bulk_cfg.get("quadratic", 0.0))
    bulk_len = str(bulk_cfg.get("lengthScale", "dx0")).lower()

    av_cfg = solver_cfg.get("artificialViscosity", {})
    av_alpha = float(av_cfg.get("alpha", 0.0))
    av_beta = float(av_cfg.get("beta", 0.0))
    av_eps = float(av_cfg.get("epsilon", 0.01))

    # 4. Materials
    materials_list = cfg.get("Materials", [])
    if not materials_list:
        raise ValueError("Scene must declare at least one Material in Materials[]")

    parsed_materials: List[MaterialRecord] = []
    mat_name_to_id: Dict[str, int] = {}
    for idx, mat_entry in enumerate(materials_list):
        m_rec = parse_material(mat_entry, idx)
        parsed_materials.append(m_rec)
        mat_name_to_id[m_rec.name.lower()] = idx

    density0 = parsed_materials[0].density0
    c0 = parsed_materials[0].c0
    gamma_eos = float(parsed_materials[0].eos_params[2]) if parsed_materials[0].eos_params[2] > 0.0 else 7.0

    # 5. Load & Constraints
    load_cfg = cfg.get("Load", {})
    gravity = np.array(load_cfg.get("gravitation", [0.0, 0.0, 0.0]), dtype=np.float32)
    ramp_time = float(load_cfg.get("rampTime", 0.0))
    constraints = cfg.get("Constraints", [])

    # 6. Diffusion
    diff_cfg = cfg.get("Diffusion", {})
    delta_sph = float(diff_cfg.get("delta", 0.0))
    delta_pairs = str(diff_cfg.get("pairs", "samematerial")).lower()
    dt_pair_mode = str(time_cfg.get("pairSoundSpeed", "samematerial")).lower()

    # 7. Shifting (PST)
    shift_cfg = cfg.get("Shifting", {})
    pst_enabled = bool(shift_cfg.get("enabled", True)) if "Shifting" in cfg else False
    pst_mode = str(shift_cfg.get("mode", "sun")).lower()
    pst_r = float(shift_cfg.get("R", 0.2))
    pst_n = int(shift_cfg.get("n", 4))
    pst_max_shift = float(shift_cfg.get("maxShift", 0.05))
    pst_lambda_lo = float(shift_cfg.get("lambdaLo", 0.4 if pst_mode == "sun" else 0.2))
    pst_lambda_hi = float(shift_cfg.get("lambdaHi", 0.75))
    pst_ale_momentum = bool(shift_cfg.get("aleMomentum", True))
    pst_ale_history = bool(shift_cfg.get("aleHistory", True))
    pst_ale_energy = bool(shift_cfg.get("aleEnergy", pst_ale_history))
    pst_ale_diffusion = float(shift_cfg.get("aleDiffusion", 1.0))
    pst_ale_advection = str(shift_cfg.get("aleAdvection", "sameMaterial"))
    if pst_ale_advection.lower() not in ("neighbour", "samematerial", "ownshift"):
        raise ValueError(f"Shifting.aleAdvection must be 'neighbour', 'sameMaterial' or 'ownShift', "
                         f"not {pst_ale_advection!r}")
    pst_ale_e_conservative = bool(shift_cfg.get("aleEnergyConservative", False))
    pst_ma_mode = str(shift_cfg.get("maMode", "local")).lower()
    pst_ma_fixed = float(shift_cfg.get("maFixed", 0.1))
    # params._clamp_default: 'both' under colle unless the Mach number is fixed
    _clamp_def = "both" if (pst_mode == "colle" and pst_ma_mode != "fixed") else "displacement"
    pst_clamp = str(shift_cfg.get("clamp", _clamp_def)).lower()
    pst_m_delta = float(shift_cfg.get("mDelta", 0.4))
    pst_surface_shift = str(shift_cfg.get("surfaceShift", "tangential")).lower()
    pst_pairs = str(shift_cfg.get("pairs", "all")).lower()
    pst_grip_hold = float(shift_cfg.get("gripHold", 0.0) or 0.0)
    pst_relax_steps = int(shift_cfg.get("initialRelaxation", 0) or 0)
    _tol = shift_cfg.get("initialRelaxationTolerance")
    pst_relax_tol = 0.03 if _tol is None else float(_tol)
    relax_netcdf = bool((cfg.get("Output", {}) or {}).get("relaxationNetcdf", False))

    # 8. Hourglass
    hg_cfg = cfg.get("Hourglass", {})
    hourglass_alpha = float(hg_cfg.get("alpha", 0.0))
    hourglass_form = str(hg_cfg.get("form", "rate"))
    hourglass_xi_g = float(hg_cfg.get("xiG", 2.0))
    hourglass_limiter_beta = float(hg_cfg.get("limiterBeta", 0.5))
    sts_cfg = hg_cfg.get("superTimeStepping", {})
    hg_sts_mode = str(sts_cfg.get("mode", "off")).lower() if sts_cfg else "off"
    hg_sts_stages = int(sts_cfg.get("stages", 0)) if sts_cfg else 0
    hg_sts_refresh = bool(sts_cfg.get("refreshGradV", True)) if sts_cfg else True

    # 9. Erosion
    er_cfg = cfg.get("Erosion", {})
    erosion_mode = str(er_cfg.get("mode", "off")).lower()
    erosion_min_v = float(er_cfg.get("minVolumeRatio", 0.3))
    erosion_max_v = float(er_cfg.get("maxVolumeRatio", 5.0))

    # 9b. Contact: what the stress pair force passes between bodies
    ct_cfg = cfg.get("Contact", {}) or {}
    contact_bodies = str(ct_cfg.get("bodies", "weld")).lower()
    contact_max_volume_ratio = float(ct_cfg.get("maxVolumeRatio", 0.0))
    contact_gate_kinematics = bool(ct_cfg.get("gateKinematics", False))
    contact_tangential = str(ct_cfg.get("tangential", "kept")).strip().lower()
    contact_riemann_normal = str(ct_cfg.get("riemannNormal", "pairLine")).strip().lower()
    contact_penalty = bool(ct_cfg.get("penalty", False))

    # 11. Detonators
    detonators = cfg.get("Detonators", [])

    # 11b. Mesh Bodies (Static, Kinematic, Rigid 6-DOF)
    mesh_bodies = cfg.get("MeshBodies", [])
    for mb in mesh_bodies:
        mfile = mb.get("mesh_file") or mb.get("meshFile")
        if mfile:
            mb["mesh_file"] = str(resolve_scene_file_path(mfile, path, f"MeshBodies '{mb.get('name', '')}' mesh_file"))
        geom = mb.get("geometry")
        if isinstance(geom, dict):
            for k in ("file", "path", "mesh_file", "meshFile"):
                if geom.get(k):
                    geom[k] = str(resolve_scene_file_path(geom[k], path, f"MeshBodies '{mb.get('name', '')}' geometry.{k}"))

    # 11c. Shell Bodies (Thin-Walled Elastoplastic Structures)
    shell_bodies = cfg.get("ShellBodies", [])
    for sb in shell_bodies:
        for k in ("file", "path", "mesh_file", "meshFile"):
            if sb.get(k):
                sb[k] = str(resolve_scene_file_path(sb[k], path, f"ShellBodies '{sb.get('name', '')}' {k}"))
        geom = sb.get("geometry") or sb.get("mesh")
        if isinstance(geom, dict):
            for k in ("file", "path", "mesh_file", "meshFile"):
                if geom.get(k):
                    geom[k] = str(resolve_scene_file_path(geom[k], path, f"ShellBodies '{sb.get('name', '')}' geometry.{k}"))

    # 12. Blocks (FluidBlocks and SolidBlocks)
    blocks = cfg.get("FluidBlocks", []) + cfg.get("SolidBlocks", [])
    if not blocks:
        raise ValueError("Scene must define at least one block in FluidBlocks or SolidBlocks")

    pos_list = []
    vel_list = []
    mass_list = []
    vol_list = []
    dens_list = []
    obj_list = []
    body_list = []
    mat_id_list = []
    col_list = []
    frame_list = []

    # A ParticlesFile replaces the lattices of the blocks; the blocks then only tie each
    # object id of the file to its material, colour and body (_particles_from_file)
    pfile = cfg.get("ParticlesFile")
    h_particles = None
    if pfile:
        (pts_f, vel_f, mass_f, vol_f, dens_f, obj_f, body_f, mat_f, col_f,
         h_particles, axi_r_min) = _particles_from_file(
            pfile, path, blocks, mat_name_to_id, dim_mode, dx0, support_radius_factor,
            axi_r_min_factor)
        pos_list, vel_list, mass_list, vol_list = [pts_f], [vel_f], [mass_f], [vol_f]
        dens_list, obj_list, body_list, mat_id_list, col_list = (
            [dens_f], [obj_f], [body_f], [mat_f], [col_f])
        frame_list = [np.array([parsed_materials[int(m)].material_frame for m in mat_f], dtype=np.float32)]

    for b in ([] if pfile else blocks):
        obj_id = int(b.get("objectId", 0))
        body = int(b.get("body", obj_id))
        b_mat_name = str(b.get("material", parsed_materials[0].name)).lower()
        b_mat_id = mat_name_to_id.get(b_mat_name, 0)
        b_density = float(b.get("density", parsed_materials[b_mat_id].density0))

        # float64, as ParticleSystem builds them: a float32 lower corner and spacing put
        # the lattice off its nominal sites by up to ~1e-4 mm at 20 mm from the origin,
        # a seed of disorder the Taichi lattice does not have.
        b_start = np.array(b.get("start", [0.0, 0.0, 0.0]), dtype=np.float64)
        b_end = np.array(b.get("end", [1.0, 1.0, 1.0]), dtype=np.float64)
        b_trans = np.array(b.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        b_scale = np.array(b.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
        b_vel = np.array(b.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float32)
        b_color = np.array(b.get("color", [200, 120, 60]), dtype=np.float32)

        _lower = b_start + b_trans
        _size = (b_end - b_start) * b_scale

        pts = lattice_points(_lower, _size, dx0, dim=3)

        # Apply shape region filtering if specified
        shape_spec = b.get("shape")
        if shape_spec and len(pts) > 0:
            region = region_from_spec(shape_spec, pts.astype(np.float64).mean(axis=0))
            if region is not None:
                mask = region.contains(pts)
                pts = pts[mask]

        n_b = len(pts)
        if n_b == 0:
            continue

        # Particle volumes and masses
        if dim_mode == 1:
            # 2D Plane Strain: V0 = dx0^2
            vols = np.full(n_b, dx0 * dx0, dtype=np.float32)
        elif dim_mode == 2:
            # 2D Axisymmetry: ring volume V0 = dx0^2 * r
            vols = dx0 * dx0 * np.maximum(pts[:, 1], axi_r_min).astype(np.float32)
        else:
            # 3D: V0 = dx0^3
            vols = np.full(n_b, dx0 * dx0 * dx0, dtype=np.float32)

        masses = vols * b_density
        densities = np.full(n_b, b_density, dtype=np.float32)
        velocities = np.tile(b_vel, (n_b, 1)).astype(np.float32)

        rot_vel = b.get("rotVelocity", None)
        div_vel = b.get("divVelocity", None)
        if rot_vel is not None:
            if len(rot_vel) < 3:
                raise ValueError(f"rotVelocity must be a 3-element vector [wx, wy, wz], got {rot_vel!r}")
            if abs(float(rot_vel[0])) > 0.0 or abs(float(rot_vel[1])) > 0.0:
                from .deck_check import DeckRefusedError
                raise DeckRefusedError(
                    f"rotVelocity = {rot_vel!r} has non-zero x or y components; "
                    "only rotation about the z axis (rotVelocity[2]) is implemented "
                    "(orient the body so its spin axis is z)"
                )
            omega_z = float(rot_vel[2])
            is_fluid = not parsed_materials[b_mat_id].is_solid
            # A solid turns about the mass centre of its laid particles: the lattice runs from
            # start to below end, so the box centre lies dx0/2 off it, and a rotation about the
            # box centre would give the body a net momentum (1.25 m/s on a 1 m plate at 50 rad/s).
            # The fluid patch keeps the box centre, which its pressure field below assumes.
            if is_fluid:
                centroid = _lower + _size / 2.0
            else:
                centroid = (masses[:, None] * pts.astype(np.float64)).sum(0) / masses.sum()
            r = pts - centroid
            velocities[:, 0] += (-omega_z * r[:, 1]).astype(np.float32)
            velocities[:, 1] += (+omega_z * r[:, 0]).astype(np.float32)

            if is_fluid and abs(omega_z) > 1e-12:
                L = float(_size[0])
                x_star = pts[:, 0] - _lower[0]
                y_star = pts[:, 1] - _lower[1]
                p0 = np.zeros(n_b, dtype=np.float32)
                for m in range(1, 22, 2):
                    for n in range(1, 22, 2):
                        C_mn = -32.0 * (omega_z ** 2) / (m * n * (np.pi ** 2) * (((m * np.pi / L) ** 2) + ((n * np.pi / L) ** 2)))
                        p0 += b_density * C_mn * np.sin(m * np.pi * x_star / L) * np.sin(n * np.pi * y_star / L)

                c0_val = float(parsed_materials[b_mat_id].c0 or c0)
                gamma_val = float(parsed_materials[b_mat_id].eos_params[2]) if parsed_materials[b_mat_id].eos_params[2] > 0 else float(gamma_eos or 7.0)
                stiffness_cfg = cfg.get("Solver", {}).get("stiffness", None)
                if stiffness_cfg is not None:
                    stiffness = float(stiffness_cfg)
                else:
                    stiffness = (c0_val ** 2) * b_density / gamma_val

                densities = (b_density * np.power(
                    np.clip(p0.astype(np.float64) / stiffness + 1.0, 0.01, 10.0),
                    1.0 / gamma_val
                )).astype(np.float32)
                masses = vols * densities
        # The expansion adds to a rotation (until 2026-10-28 it was skipped when rotVelocity
        # was given). A solid expands about the mass centre of its particles, as it turns.
        if div_vel is not None:
            if parsed_materials[b_mat_id].is_solid:
                centroid = (masses[:, None] * pts.astype(np.float64)).sum(0) / masses.sum()
            else:
                centroid = _lower + _size / 2.0
            r = pts - centroid
            if isinstance(div_vel, (list, tuple, np.ndarray)):
                for d in range(min(len(div_vel), velocities.shape[1])):
                    velocities[:, d] += (float(div_vel[d]) * r[:, d]).astype(np.float32)
            else:
                velocities[:, 0] += (float(div_vel) * r[:, 0]).astype(np.float32)
                velocities[:, 1] += (float(div_vel) * r[:, 1]).astype(np.float32)

        obj_ids = np.full(n_b, obj_id, dtype=np.int32)
        mat_ids_arr = np.full(n_b, b_mat_id, dtype=np.int32)
        colors = np.tile(b_color, (n_b, 1)).astype(np.float32)

        pos_list.append(pts)
        vel_list.append(velocities)
        mass_list.append(masses)
        vol_list.append(vols)
        dens_list.append(densities)
        obj_list.append(obj_ids)
        body_list.append(np.full(n_b, body, dtype=np.int32))
        mat_id_list.append(mat_ids_arr)
        col_list.append(colors)
        b_frame_raw = b.get("materialFrame", b.get("material_frame", None))
        if b_frame_raw is not None:
            R_b = np.array(b_frame_raw, dtype=np.float32)
        else:
            R_b = parsed_materials[b_mat_id].material_frame
        frame_list.append(np.tile(R_b[None, :, :], (n_b, 1, 1)))

    if not pos_list:
        raise ValueError("No particles generated from block declarations")

    all_pos = np.vstack(pos_list)
    all_vel = np.vstack(vel_list)
    all_mass = np.concatenate(mass_list)
    all_vol = np.concatenate(vol_list)
    all_dens = np.concatenate(dens_list)
    all_obj = np.concatenate(obj_list)
    all_body = np.concatenate(body_list)
    all_mat = np.concatenate(mat_id_list)
    all_col = np.vstack(col_list)
    all_frames = np.vstack(frame_list) if frame_list else None

    return SceneData(
        domain_start=start,
        domain_end=end,
        particle_radius=particle_radius,
        dx0=dx0,
        support_radius_factor=support_radius_factor,
        h=h,
        dim_mode=dim_mode,
        boundary_type=boundary_type,
        axi_r_min=axi_r_min,
        z_layer=z_layer,
        sym_y=sym_y,
        sym_z=sym_z,
        cfl=cfl,
        duration=duration,
        max_steps=max_steps,
        step_size=step_size,
        solver_type=solver_type,
        viscosity=viscosity,
        allow_negative_pressure=allow_negative_pressure,
        riemann_solver=riemann_solver,
        riemann_sound_speed=riemann_sound_speed,
        density0=density0,
        c0=c0,
        mass_scaling=mass_scaling_factor(cfg),
        gamma_eos=gamma_eos,
        gravity=gravity,
        materials=parsed_materials,
        delta_sph=delta_sph,
        pst_enabled=pst_enabled,
        pst_mode=pst_mode,
        pst_r=pst_r,
        pst_n=pst_n,
        pst_max_shift=pst_max_shift,
        pst_lambda_lo=pst_lambda_lo,
        pst_lambda_hi=pst_lambda_hi,
        pst_ale_momentum=pst_ale_momentum,
        pst_ale_history=pst_ale_history,
        pst_ale_energy=pst_ale_energy,
        pst_ale_diffusion=pst_ale_diffusion,
        pst_ale_advection=pst_ale_advection,
        pst_ma_mode=pst_ma_mode,
        pst_ma_fixed=pst_ma_fixed,
        pst_clamp=pst_clamp,
        pst_m_delta=pst_m_delta,
        pst_surface_shift=pst_surface_shift,
        pst_pairs=pst_pairs,
        pst_grip_hold=pst_grip_hold,
        pst_relax_steps=pst_relax_steps,
        pst_relax_tol=pst_relax_tol,
        relax_netcdf=relax_netcdf,
        delta_pairs=delta_pairs,
        dt_pair_mode=dt_pair_mode,
        kernel_correction=kernel_correction,
        damping=damping,
        hg_sts_refresh=hg_sts_refresh,
        hourglass_alpha=hourglass_alpha,
        hourglass_form=hourglass_form,
        hourglass_xi_g=hourglass_xi_g,
        hourglass_limiter_beta=hourglass_limiter_beta,
        hg_sts_mode=hg_sts_mode,
        hg_sts_stages=hg_sts_stages,
        bulk_q=bulk_q,
        bulk_len=bulk_len,
        pst_ale_e_conservative=pst_ale_e_conservative,
        av_alpha=av_alpha,
        av_beta=av_beta,
        av_eps=av_eps,
        axi_conservative_x=axi_conservative_x,
        axi_conservative_r=axi_conservative_r,
        axi_image_radius=axi_image_radius,
        erosion_mode=erosion_mode,
        contact_bodies=contact_bodies,
        contact_max_volume_ratio=contact_max_volume_ratio,
        contact_gate_kinematics=contact_gate_kinematics,
        contact_tangential=contact_tangential,
        contact_riemann_normal=contact_riemann_normal,
        contact_penalty=contact_penalty,
        rpic_force=rpic_force,
        full_force=full_force,
        rotation_completion=rotation_completion,
        erosion_min_v=erosion_min_v,
        erosion_max_v=erosion_max_v,
        detonators=detonators,
        constraints=constraints,
        ramp_time=ramp_time,
        mesh_bodies=mesh_bodies,
        shell_bodies=shell_bodies,
        num_particles=len(all_pos),
        positions=all_pos,
        velocities=all_vel,
        masses=all_mass,
        volumes=all_vol,
        densities=all_dens,
        object_ids=all_obj,
        body_ids=all_body,
        mat_ids=all_mat,
        colors=all_col,
        h_particles=h_particles,
        material_frames=all_frames,
        raw_config=cfg,
    )
