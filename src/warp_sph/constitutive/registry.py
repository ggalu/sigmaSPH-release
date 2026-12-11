# -*- coding: utf-8 -*-
"""
The host-side registry of the constitutive models and the slot layout of their per-particle state
(plans/PLAN_constitutive_interface_2026-10-30.md, §2.3, §2.5, Stage 3).

Each model is described by a `Model`: its kind (elastic, strength, eos, damage), its integer
identifier (the value of its kind column in the material table `cm`), the names of its
constants (its slice of `cm`, §2.4), and the per-particle entries it declares:
- `history`: state carried from step to step (`hsv`);
- `props`: per-particle properties, set at load time and read-only during the step (`hprop`);
- `scratch`: values passed from one call site of the step to a later one (`hscr`).

An `Entry` has a name, a number of float components (1 for a scalar, 8 for a vector of eight, 9 for
a 3x3 matrix), an initial value, a transport mode for the ALE transport (§2.7), a clamp applied after
transport, and an optional output name. The output name is the name of the field in
the solver's dump, in the NetCDF file and in the viewer (§2.6); `output_fields` lists the fields of a
deck.

`build_layout` turns the models that a deck's materials use into the slot layout of §2.5. The slot
arrays are slot-major, shape (number of slots, N). Slots 0, 1 and 2 of `hsv` are the public
entries `damage`, `damage_t` and `eps_p`, which every deck has, because the solver itself reads
them. Then follows the shared block, slots 3 to 7: the entries that models of different kinds read
and write (`mu_max`, which the HJC equation of state, the HJC damage and the Grady-Kipp damage use,
and the Grady-Kipp damage can be used without the HJC equation of state; `p_c`, which the
orthotropic elastic model integrates and the orthotropic damage degrades; and the air pressure
`pair`, the deviatoric strain `ldf_dev` and the volumetric strain `ldf_ev` of the low density foam
model, whose strength and equation-of-state halves are always declared together). The whole block is
allocated as soon as one of its entries is declared, so that its slots are the same in every deck
and a model function can address them by a constant, as it addresses the public slots. Then one
block per kind, in the order elastic, strength, eos, damage, as
wide as the kind's widest model in the deck. A model's entries sit at fixed positions inside its
kind's block, so that two materials with the same model hold the same entry in the same slot, and
every slot index is known when the kernels are built.

A model lists in `transports` the entries that the ALE transport moves in the materials that use
it (Stage 4, §2.7): its own history entries, a shared entry, or a public one. The entry's
`transport` gives the mode: `SAME_MATERIAL` (only same-material pairs contribute) or `ALE_SETTING`
(the pairs that `Shifting.aleAdvection` selects; a neighbour of another material contributes its
value only if its material has the same model of the entry's kind, and zero otherwise). An entry
that no model of a material lists is not transported in that material. `transport_entries` gives the
transported entries of a deck and, per material, which of them the material transports.

The solver features that are not models (the scatter multipliers of the plasticity and damage cards)
declare their properties through `SOLVER_FEATURES`, and are given slots in a block of their own at
the start of `hprop`.

This module is plain Python and imports no Warp, so that the layout can be tested on the host.
"""
from dataclasses import dataclass, field

# the kinds, in the order of their blocks
KINDS = ("elastic", "strength", "eos", "damage")

# transport modes of §2.7
SAME_MATERIAL = "same_material"   # same-material pairs only, whatever the deck sets
ALE_SETTING = "ale_setting"       # the pairs that Shifting.aleAdvection selects
NO_TRANSPORT = None


@dataclass(frozen=True)
class Entry:
    name: str
    ncomp: int = 1
    init: object = 0.0              # a float, or "identity" for a 3x3 matrix, or "deck"
    transport: object = NO_TRANSPORT
    clamp: tuple = (None, None)
    output: object = None           # the output name, or None
    shared: bool = False
    # "model" for an entry the model's functions write; "solver" for one the solver writes, such
    # as the target of a non-local average (§2.8)
    written_by: str = "model"
    # the model integrates the entry with a rate of its own, to which it adds the transport rate
    # (p_c, whose elastic rate the orthotropic model forms); the solver's generic update leaves it
    own_rate: bool = False


@dataclass(frozen=True)
class Model:
    kind: str
    ident: int
    name: str
    history: tuple = ()
    props: tuple = ()
    scratch: tuple = ()
    # the public entries (PUBLIC_SHOWN_BY_MODEL) that the model makes visible in the output
    shows: tuple = ()
    # the names of the entries the ALE transport moves in a material with this model (§2.7)
    transports: tuple = ()
    # the fields of a non-local model (§2.8); a model that declares any of them is refused at
    # load time until the averaging kernel exists
    nonlocal_fields: dict = field(default_factory=dict)
    # the names of the model's constants, in the order of its slice of the material table cm
    # (§2.4, Stage 5); the model functions read them at cm[mat_id, off + index]
    constants: tuple = ()


# --------------------------------------------------------------------------- #
#  public entries (slots 0, 1, 2 of hsv)
# --------------------------------------------------------------------------- #
PUBLIC = (
    Entry("damage", transport=SAME_MATERIAL, clamp=(0.0, 1.0), output="damage"),
    Entry("damage_t", transport=SAME_MATERIAL, clamp=(0.0, 1.0), output="damage_t"),
    Entry("eps_p", transport=ALE_SETTING, clamp=(0.0, None), output="eps_plastic"),
)
PUBLIC_SLOT = {e.name: k for k, e in enumerate(PUBLIC)}
# public entries that are output only when a model of the deck shows them; the others are output
# on every deck with solids
PUBLIC_SHOWN_BY_MODEL = ("damage", "damage_t")

# the shared block (slots 3 to 7), in this fixed order: the HJC compaction history, the
# orthotropic coupling pressure, and the three low density foam histories.  None has an output
# name: the NetCDF file has never held them, and an output name would add a variable to it (the
# dump writes p_c on an orthotropic deck).  The foam set is always complete - the equation of
# state writes pair and ldf_ev and reads ldf_dev, the strength half reads pair and ldf_ev back
# and accumulates ldf_dev - so all three live in the shared block like mu_max does for the HJC
_MU_MAX = Entry("mu_max", transport=SAME_MATERIAL, clamp=(0.0, None), shared=True)
_P_C = Entry("p_c", transport=SAME_MATERIAL, shared=True, own_rate=True)
_PAIR = Entry("pair", transport=SAME_MATERIAL, shared=True)
_LDF_DEV = Entry("ldf_dev", transport=SAME_MATERIAL, clamp=(0.0, None), shared=True)
_LDF_EV = Entry("ldf_ev", transport=SAME_MATERIAL, shared=True)
_FP_P = Entry("fp_p", transport=SAME_MATERIAL, shared=True)
SHARED = (_MU_MAX, _P_C, _PAIR, _LDF_DEV, _LDF_EV, _FP_P)
SHARED_SLOT = {e.name: len(PUBLIC) + k for k, e in enumerate(SHARED)}

# --------------------------------------------------------------------------- #
#  the material table cm (§2.4, Stage 5)
# --------------------------------------------------------------------------- #
# The header of every row: the constants the solver itself reads, then the model identifier of
# each kind (as a float, the value the dispatch compares with the model constants of common.py).
# The plan's header has the first six; the melting temperature Tm is added because the hourglass
# damper and the Riemann term read it for every material, and the identifiers because the
# per-material dispatch and the transport rule of §2.7 read them.
HEADER = ("rho0", "G", "c0", "cv", "T0", "p_min", "Tm",
          "k_elastic", "k_strength", "k_eos", "k_damage")
KIND_COLUMN = {kind: HEADER.index("k_" + kind) for kind in KINDS}
# the per-material parameters of the solver that are not constitutive (mat_solver_params)
SOLVER_PARAMS = ("hg_alpha", "delta", "riemann_eta", "c_p", "melt_cutoff")

# Shared slices.  Two models that share a function must hold its constants at the same index:
# the HJC damage and the Grady-Kipp damage share udamage_hjc (GK_ON is 0 for the former).  That
# function also calls the EOS helper hjc_plastic_vol_strain with the damage offset, so the damage
# slice begins with a copy of the HJC EOS constants, in the order of the EOS slice
# (tests/test_constitutive_layout.py follows the calls of every model function and checks that
# each constant it reaches is declared by the model whose offset it is given, at the same index).
_HJC_EOS = ("HJC_PC", "HJC_MUC", "HJC_K", "HJC_KLOCK", "HJC_MUPL", "HJC_MUL", "HJC_K1", "HJC_K2",
            "HJC_K3", "HJC_K1MU", "HJC_MUPB")
_HJC_DAMAGE = _HJC_EOS + ("D1", "D2", "EFMIN", "HJC_FC", "HJC_T", "GK_ON", "GK_M", "GK_E",
                          "GK_CG", "GK_CAP", "GK_RS")
# The low density foam (LAMÉ 4.26): the hardening of the skeleton (A, B, C), the strain scale EPSA
# of its switch, the air term (NAIR, P0, PHI) and JMIN, the floor that keeps the air pressure
# finite as the cells close.  The strength and the equation-of-state half declare the same slice:
# both read the hardening, and pack_material_table copies the row by name.
_LDF = ("LDF_A", "LDF_B", "LDF_C", "LDF_EPSA", "LDF_NAIR", "LDF_P0", "LDF_PHI", "LDF_JMIN")
# The foam plasticity model (LAMÉ 4.27, Neilsen et al. 2006): coupled volumetric-deviatoric
# hardening (A0, A1, A2, B0, B1, B2), initial solid volume fraction PHI0, non-associated flow
# parameter BETA, pressure offset P0, and bulk modulus K. Both halves share one slice.
_FP = ("FP_PHI0", "FP_A0", "FP_A1", "FP_A2", "FP_B0", "FP_B1", "FP_B2", "FP_BETA", "FP_P0", "FP_K")
# The compliance terms SC12, SC23, SC31 are those of ortho_elastic_energy.  ORTHO_DMG_ON, which
# the orthotropic damage also declares, tells the elastic rate whether the damage degrades it.
_ORTHO_ELASTIC = ("C11", "C22", "C33", "C12", "C23", "C31", "G23", "G31", "G12",
                  "S11", "S22", "S33", "SC12", "SC23", "SC31", "SG23", "SG31", "SG12",
                  "ORTHO_DMG_ON")

# --------------------------------------------------------------------------- #
#  the models of the solver (identifiers as in constitutive/common.py and materials.py)
# --------------------------------------------------------------------------- #
MODELS = (
    Model("elastic", 0, "isotropic"),
    # the frame is rotated with the spin, not transported
    Model("elastic", 1, "orthotropic",
          history=(Entry("mat_frame", ncomp=9, init="deck"), _P_C),
          scratch=(Entry("d_pc"),), transports=("p_c",),
          constants=_ORTHO_ELASTIC),

    Model("strength", 0, "none"),
    Model("strength", 1, "linear", transports=("eps_p",), constants=("A", "B")),
    Model("strength", 2, "johnson_cook", transports=("eps_p",),
          constants=("A", "B", "N", "C", "EPS0", "M")),
    Model("strength", 3, "hjc", transports=("eps_p",),
          constants=("A", "B", "N", "C", "EPS0", "HJC_FC", "HJC_SMAX", "HJC_T", "GK_ON")),
    # the flow stress is written by the return map every step and so needs no transport; the
    # plastic strain rate of the last step only starts the next step's iteration
    Model("strength", 4, "zerilli_armstrong", transports=("eps_p",),
          history=(Entry("flow_stress", output="flow_stress"), Entry("eps_p_rate")),
          constants=("ZA_C0", "ZA_C1", "ZA_C2", "ZA_C3", "ZA_C4", "ZA_C5", "ZA_N", "EPS0")),
    # the low density foam strength: the yield stress of the skeleton and its current pressure are
    # rewritten every step (no transport); pair, ldf_dev and ldf_ev are shared with the EOS half
    Model("strength", 5, "low_density_foam", transports=("eps_p",),
          history=(_PAIR, _LDF_DEV, _LDF_EV,
                   Entry("sig_bar", output="foam_sig_bar"), Entry("p_skel", output="foam_p_skel")),
          constants=_LDF),
    Model("strength", 6, "foam_plasticity", transports=("eps_p",),
          history=(_FP_P, Entry("fp_ekk"), Entry("fp_phi", output="foam_phi"),
                   Entry("fp_a"), Entry("fp_b")),
          constants=_FP),

    # the linear and the Tait equation of state share their function and so their slice
    Model("eos", 0, "linear", constants=("S", "GAMMA")),
    Model("eos", 1, "tait", constants=("S", "GAMMA")),
    Model("eos", 2, "mie_gruneisen",
          constants=("MG_C0", "MG_C1", "MG_C2", "MG_C3", "MG_C4", "MG_C5", "MG_LIN", "MG_CREF",
                     "E0")),
    # mu_max is transported by the HJC and Grady-Kipp damage, which every HJC material has
    Model("eos", 3, "hjc", history=(_MU_MAX,), constants=_HJC_EOS),
    Model("eos", 4, "jwl",
          constants=("JWL_A", "JWL_B", "JWL_R1", "JWL_R2", "JWL_OMEGA", "JWL_D", "JWL_VCJ",
                     "JWL_VMIN", "JWL_TREF", "E0")),
    # the foam skeleton pressure is capped by the current yield stress and its air pressure is
    # written to pair, which the strength half reads back; both are declared shared
    Model("eos", 5, "low_density_foam", history=(_PAIR, _LDF_DEV, _LDF_EV), constants=_LDF),
    Model("eos", 6, "foam_plasticity", history=(_FP_P,), constants=_FP),

    Model("damage", 0, "none"),
    Model("damage", 1, "johnson_cook", shows=("damage",),
          history=(Entry("omega", transport=SAME_MATERIAL, clamp=(0.0, None),
                         output="jc_omega"),),
          transports=("omega", "damage"),
          constants=("D1", "D2", "D3", "D4", "D5", "EFMIN", "UF", "EPS0", "SPALL")),
    Model("damage", 2, "hjc", shows=("damage",), history=(_MU_MAX,),
          transports=("damage", "mu_max"), constants=_HJC_DAMAGE),
    Model("damage", 3, "grady_kipp", shows=("damage", "damage_t"), history=(_MU_MAX,),
          props=(Entry("flaw_eps_min", init="deck", output="flaw_eps_min"),
                 Entry("flaw_eps_max", init="deck"), Entry("flaw_n", init="deck")),
          transports=("damage", "mu_max", "damage_t"), constants=_HJC_DAMAGE),
    Model("damage", 4, "cocks_ashby", shows=("damage",),
          history=(Entry("porosity", transport=ALE_SETTING, clamp=(0.0, None), output="porosity"),
                   Entry("sigma_h_peak")),
          transports=("porosity",),
          constants=("CA_C1", "CA_C2", "CA_C4", "CA_C5", "CA_A1", "CA_FN0", "CA_SHM", "CA_SHS",
                     "CA_M", "CA_FMAX", "CA_RATE", "SPALL", "SY0", "C", "EPS0")),
    Model("damage", 5, "threshold", shows=("damage",), constants=("SPALL",)),
    # the dump writes the damage vector and its derived fields itself; the NetCDF file has
    # never held them, so the vector has no output name.  The vector is transported over
    # same-material pairs, as the second review of 2026-10-28 required: the eight modes are
    # irreversible crack states that must travel with the material (its ALE rate is integrated
    # into the entry and the entry's clamp keeps it in [0, 1])
    Model("damage", 6, "orthotropic", shows=("damage",),
          history=(Entry("ortho_damage", ncomp=8, clamp=(0.0, 1.0), transport=SAME_MATERIAL), _P_C),
          transports=("ortho_damage",),
          constants=("ORTHO_DMG_ON", "XT", "XC", "YT", "YC", "ZT", "S12", "S23", "S31", "GF_XT",
                     "GF_XC", "GF_YT", "GF_YC", "GF_ZT", "GF_S12", "GF_S23", "GF_S31",
                     "ORTHO_CRIT")),
    # Cockcroft-Latham: the plastic work of the largest tensile principal stress, W, against the
    # critical work WCR; UF the failure displacement of the softening (0: D = 1 at initiation).
    # Neither W nor D is transported by the shifting: the centred advection turned the jump of D
    # at a failed particle into partial damage of its neighbours and drove W to 2400 W_cr near the
    # hole of deck 30-00 (2026-12-10, plans/PLAN_cockcroft_latham_2026-12-10.md, section 9)
    Model("damage", 7, "cockcroft_latham", shows=("damage",),
          history=(Entry("cl_work", transport=SAME_MATERIAL, clamp=(0.0, None),
                         output="cl_work"),),
          transports=(),
          constants=("WCR", "UF", "SPALL")),
)

REGISTRY = {(m.kind, m.ident): m for m in MODELS}

# the fields a non-local model declares (§2.8): the source entry it writes from the local state,
# the target entry that receives the average (written_by="solver"), the material key of the
# averaging length l, the weight function, whether the average is normalised, which neighbours
# contribute ("same_material" by default), and an optional pair weight that stops the average
# across an open crack.  No model declares them yet; a deck that uses one is refused at load time
# until the averaging kernel exists.
NONLOCAL_KEYS = ("source", "target", "length", "weight", "normalised", "neighbours", "pair_weight")

# solver features that declare per-particle properties: name -> entries
SOLVER_FEATURES = {
    "strength_scatter": (Entry("sy_scale", init=1.0),),
    "failure_scatter": (Entry("ef_scale", init=1.0, output="ef_scale"),),
}


def model(kind, ident):
    try:
        return REGISTRY[(kind, int(ident))]
    except KeyError:
        raise KeyError(f"no {kind} model with identifier {ident} is registered") from None


@dataclass
class Layout:
    """The slot layout of one deck. `hsv`, `hprop` and `hscr` map an entry key to its first slot;
    the key is the entry's name for public and shared entries and for solver features, and
    (kind, ident, name) for a model's own entries. `n_*` are the numbers of slots, `block0` the
    first slot of each kind's block in hsv, `entries` the Entry of each key."""
    hsv: dict
    hprop: dict
    hscr: dict
    n_hsv: int
    n_hprop: int
    n_hscr: int
    block0: dict
    entries: dict

    def slot(self, key, array="hsv"):
        return getattr(self, array)[key]

    def find(self, name, array="hsv"):
        """The first slot of the entry `name`, whichever model declares it, or None. A name
        that two models of a kind declare at different positions is ambiguous and raises."""
        table = getattr(self, array)
        hits = {s for k, s in table.items() if (k == name or (isinstance(k, tuple) and k[2] == name))}
        if not hits:
            return None
        if len(hits) > 1:
            raise KeyError(f"entry {name!r} is held in several slots of {array}: {sorted(hits)}")
        return hits.pop()


def _place(entries_by_model, start, table, key_of, all_entries):
    """Place the non-shared entries of the models of one kind into one block starting at
    `start`; return the width of the block (the widest model)."""
    width = 0
    for m, entries in entries_by_model:
        pos = 0
        for e in entries:
            if e.shared:
                continue
            key = key_of(m, e)
            table[key] = start + pos
            all_entries[key] = e
            pos += e.ncomp
        width = max(width, pos)
    return width


def build_layout(models_by_kind, features=()):
    """The slot layout for a deck whose materials use, for each kind, the identifiers in
    `models_by_kind[kind]` (an iterable of ints; a missing kind means none), and the solver
    features named in `features`."""
    used = []
    for kind in KINDS:
        for ident in sorted({int(i) for i in models_by_kind.get(kind, ())}):
            used.append(model(kind, ident))

    entries = {}
    hsv, hprop, hscr = {}, {}, {}

    # public slots
    for k, e in enumerate(PUBLIC):
        hsv[e.name] = k
        entries[e.name] = e
    n = len(PUBLIC)

    # the shared block: whole, at fixed slots, once any of its entries is declared
    declared = {e.name for m in used for e in m.history if e.shared}
    unknown = declared - set(SHARED_SLOT)
    if unknown:
        raise ValueError(f"shared entries {sorted(unknown)} are not in registry.SHARED")
    if declared:
        for e in SHARED:
            hsv[e.name] = SHARED_SLOT[e.name]
            entries[e.name] = e
        n += sum(e.ncomp for e in SHARED)

    key_of = lambda m, e: (m.kind, m.ident, e.name)
    block0 = {}
    for kind in KINDS:
        block0[kind] = n
        n += _place([(m, m.history) for m in used if m.kind == kind], n, hsv, key_of, entries)
    n_hsv = n

    # properties: the solver features first, then the models' blocks
    p = 0
    for f in features:
        for e in SOLVER_FEATURES[f]:
            hprop[e.name] = p
            entries[("hprop", e.name)] = e
            p += e.ncomp
    for kind in KINDS:
        prop_entries = {}
        p += _place([(m, m.props) for m in used if m.kind == kind], p, hprop, key_of, prop_entries)
        entries.update({("hprop",) + k: e for k, e in prop_entries.items()})
    n_hprop = p

    q = 0
    for kind in KINDS:
        scr_entries = {}
        q += _place([(m, m.scratch) for m in used if m.kind == kind], q, hscr, key_of, scr_entries)
        entries.update({("hscr",) + k: e for k, e in scr_entries.items()})
    n_hscr = q

    return Layout(hsv=hsv, hprop=hprop, hscr=hscr, n_hsv=n_hsv, n_hprop=n_hprop, n_hscr=n_hscr,
                  block0=block0, entries=entries)


def nonlocal_models(models_by_kind):
    """The registered models in `models_by_kind` that declare non-local fields (§2.8); an
    identifier that is not registered is left to the solver's own refusal.  A field outside
    NONLOCAL_KEYS raises."""
    out = []
    for kind in KINDS:
        for ident in sorted({int(i) for i in models_by_kind.get(kind, ())}):
            m = REGISTRY.get((kind, ident))
            if m is None or not m.nonlocal_fields:
                continue
            unknown = set(m.nonlocal_fields) - set(NONLOCAL_KEYS)
            if unknown:
                raise ValueError(f"{kind} model {m.name!r}: unknown non-local fields "
                                 f"{sorted(unknown)} (registry.NONLOCAL_KEYS)")
            out.append(m)
    return out


@dataclass(frozen=True)
class OutputField:
    """One field of the output (§2.6): the output name, the slot array ("hsv" or "hprop") and
    the first slot, the Entry, and for each material whether the material declares the entry.
    Particles of a material that does not declare it are written as 0, because the slot may hold
    another model's entry there."""
    name: str
    array: str
    slot: int
    entry: Entry
    mat_mask: tuple


def output_fields(mat_models, layout):
    """The output fields of a deck whose material k uses, for each kind, the model identifier
    `mat_models[k][kind]`, with the slot layout `layout`.  In this order: the public entries
    (damage and damage_t only when a model of the deck shows them), the models' history entries,
    the properties of the solver features, the models' properties.  Entries without an output name
    are left out."""
    nmat = len(mat_models)
    every = (True,) * nmat
    used = {(kind, int(mm[kind])) for mm in mat_models for kind in KINDS}
    shown = {n for kind, ident in used for n in model(kind, ident).shows}
    out = []
    for e in PUBLIC:
        if e.output and (e.name not in PUBLIC_SHOWN_BY_MODEL or e.name in shown):
            out.append(OutputField(e.output, "hsv", layout.hsv[e.name], e, every))

    def declared(array, table, prefix):
        by_name = {}
        for key, slot in table.items():
            if isinstance(key, tuple):
                e = layout.entries[prefix + key]
                mask = tuple(int(mm[key[0]]) == key[1] for mm in mat_models)
            else:
                if array == "hsv":
                    continue        # public and shared entries, handled above
                e = layout.entries[prefix + (key,)]
                mask = every
            if not e.output:
                continue
            if e.output in by_name:
                f = by_name[e.output]
                if f.slot != slot:
                    raise ValueError(f"output {e.output!r} is held in slots {f.slot} and {slot}")
                mask = tuple(a or b for a, b in zip(f.mat_mask, mask))
            by_name[e.output] = OutputField(e.output, array, slot, e, mask)
        return list(by_name.values())

    out += declared("hsv", layout.hsv, ())
    hprop = declared("hprop", layout.hprop, ("hprop",))
    out += [f for f in hprop if all(f.mat_mask)] + [f for f in hprop if not all(f.mat_mask)]
    return out


@dataclass(frozen=True)
class TransportEntry:
    """One transported entry of a deck (§2.7): its name, its slot in hsv, its mode, the kind of
    the model that declares it (None for a public or shared entry, whose slot means the same in
    every material), its clamp, and whether the model integrates it itself (Entry.own_rate)."""
    name: str
    slot: int
    mode: str
    kind: object
    clamp: tuple
    own_rate: bool


def transport_entries(mat_models, layout):
    """The transported entries of a deck whose material k uses, for each kind, the model
    identifier `mat_models[k][kind]`, and per material the bit mask of the entries it transports
    (bit t for entry t).  The entries are those that some material's models list in
    `transports`, ordered by slot and then by name; two models of one kind may hold different
    entries in one slot, which are then two entries, each transported in its own materials."""
    found = {}
    per_mat = []
    for mm in mat_models:
        names = set()
        for kind in KINDS:
            m = model(kind, mm[kind])
            for name in m.transports:
                if name in PUBLIC_SLOT or name in SHARED_SLOT:
                    key, e, ekind = name, layout.entries[name], None
                else:
                    key = (kind, m.ident, name)
                    e, ekind = layout.entries[key], kind
                if e.transport is NO_TRANSPORT:
                    raise ValueError(f"{kind} model {m.name!r} transports {name!r}, which "
                                     "declares no transport mode")
                # a multi-component entry is transported component by component, its slots being
                # the contiguous columns from the entry's first slot (the eight modes of the
                # orthotropic damage vector, the second review of 2026-10-28)
                for c in range(e.ncomp):
                    kc = key if e.ncomp == 1 else key + (c,)
                    found[kc] = TransportEntry(name, layout.hsv[key] + c, e.transport, ekind,
                                               e.clamp, e.own_rate)
                    names.add(kc)
        per_mat.append(names)
    keys = sorted(found, key=lambda k: (found[k].slot, found[k].name))
    entries = tuple(found[k] for k in keys)
    masks = [sum(1 << t for t, k in enumerate(keys) if k in names) for names in per_mat]
    if len(entries) > 31:
        raise ValueError("more than 31 transported entries")
    return entries, masks


@dataclass(frozen=True)
class MaterialTable:
    """The column layout of the material table cm of a deck (§2.4): the first column of each
    kind's slice (`offset`), the width of the table, and per material the column of each named
    constant of its models (`columns`)."""
    offset: dict
    width: int
    columns: tuple


def constant_index(kind, ident, name):
    """The index of the constant `name` inside the slice of a model."""
    m = model(kind, ident)
    try:
        return m.constants.index(name)
    except ValueError:
        raise KeyError(f"{kind} model {m.name!r} declares no constant {name!r}") from None


def table_offsets(models_by_kind=None):
    """The first column of each kind's slice of cm, and the width of the table, for a deck whose
    materials use, for each kind, the identifiers in `models_by_kind[kind]`.  Without the argument,
    those of a deck with every model, which a test that builds its own table can use."""
    if models_by_kind is None:
        models_by_kind = {kind: [m.ident for m in MODELS if m.kind == kind] for kind in KINDS}
    offset = {}
    col = len(HEADER)
    for kind in KINDS:
        offset[kind] = col
        col += max((len(model(kind, i).constants) for i in models_by_kind.get(kind, ())),
                   default=0)
    return offset, col


def material_table(mat_models, every_model=False):
    """The layout of cm for a deck whose material k uses, for each kind, the model identifier
    `mat_models[k][kind]`.  The header comes first; then the slices in the order elastic,
    strength, eos, damage, each as wide as the kind's widest model among the deck's materials,
    so that the offsets are the same for every material and known when the kernels are built.
    With every_model, the offsets are those of a deck with every model (table_offsets()), at
    which the kernels compiled without the deck's offsets read the table."""
    if every_model:
        offset, col = table_offsets()
    else:
        offset, col = table_offsets({kind: {int(mm[kind]) for mm in mat_models} for kind in KINDS})
    columns = []
    for mm in mat_models:
        c = {name: k for k, name in enumerate(HEADER)}
        for kind in KINDS:
            for k, name in enumerate(model(kind, mm[kind]).constants):
                c[(kind, name)] = offset[kind] + k
        columns.append(c)
    return MaterialTable(offset=offset, width=col, columns=tuple(columns))


def pack_material_table(rows, mat_models=None, every_model=False):
    """The layout and the rows of cm, as lists of floats, from one dict of named values per
    material.  A header constant is read by its name; a model constant by its name, so that a
    constant that two kinds read (for example EPS0 of the Johnson-Cook strength, which the
    Johnson-Cook damage also reads) is copied into both slices.  A name the dict lacks is 0, as in
    the zeroed table it replaces.  Without `mat_models`, each material's models are read from the
    identifiers in its dict (k_elastic, k_strength, k_eos, k_damage); `every_model` as in
    material_table."""
    if mat_models is None:
        mat_models = [{kind: int(row.get("k_" + kind, 0)) for kind in KINDS} for row in rows]
    lay = material_table(mat_models, every_model)
    out = []
    for row, cols in zip(rows, lay.columns):
        r = [0.0] * lay.width
        for key, c in cols.items():
            name = key if isinstance(key, str) else key[1]
            r[c] = float(row.get(name, 0.0))
        out.append(r)
    return lay, out
