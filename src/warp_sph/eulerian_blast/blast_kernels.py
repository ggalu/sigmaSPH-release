# -*- coding: utf-8 -*-
"""
Warp GPU kernels for the 3D Eulerian compressible blast solver.
Implements primitive conversion, 3D slope-limited MUSCL reconstruction, HLLC numerical fluxes,
SSP-RK2 time integration, immersed moving slip-wall boundary conditions, cell covering/uncovering,
and acoustic CFL reduction.
"""
import warp as wp
from .blast_eos import (
    ideal_gas_pressure,
    ideal_gas_sound_speed_sq,
    ideal_gas_internal_energy,
    jwl_pressure,
    jwl_sound_speed_sq,
    jwl_internal_energy,
    mixture_pressure,
    mixture_sound_speed_sq,
    mixture_internal_energy,
    eval_programmed_burn,
)


# --------------------------------------------------------------------------- #
#  Slope Limiter Helper Function (Monotonized Central / Minmod)
# --------------------------------------------------------------------------- #
@wp.func
def minmod(a: float, b: float) -> float:
    if a * b <= 0.0:
        return 0.0
    if a > 0.0:
        return wp.min(a, b)
    return wp.max(a, b)


@wp.func
def mc_limiter(dl: float, dr: float) -> float:
    """Monotonized Central (MC) slope limiter: minmod(2*dl, 0.5*(dl+dr), 2*dr)."""
    if dl * dr <= 0.0:
        return 0.0
    c = 0.5 * (dl + dr)
    lim1 = minmod(2.0 * dl, c)
    return minmod(lim1, 2.0 * dr)


@wp.func
def compute_slip_wall_flux_left_solid(
    vw: float,
    u_fluid: float,
    rho_fluid: float,
    p_fluid: float,
    c_fluid: float,
    p_floor: float,
) -> wp.vec2:
    """Computes moving slip-wall Riemann flux where left state is solid and right is fluid.
    Unit normal pointing from fluid into solid is -x.
    Relative normal compression velocity towards solid is w = vw - u_fluid.
    """
    w = vw - u_fluid
    c_safe = wp.max(c_fluid, 1.0e-6)
    p_safe = wp.max(p_fluid, p_floor)
    gamma_eff = wp.clamp(rho_fluid * c_safe * c_safe / p_safe, 1.1, 3.0)

    pStar = p_safe
    if w >= 0.0:
        # Compression shock propagating into fluid
        pStar = p_safe + rho_fluid * c_safe * w * (1.0 + 0.25 * (gamma_eff + 1.0) * (w / c_safe))
    else:
        # Expansion rarefaction fan propagating into fluid
        # Cavitation / escape limit: |w| >= 2 * c / (gamma - 1)
        term = 1.0 + 0.5 * (gamma_eff - 1.0) * (w / c_safe)
        if term > 0.0:
            exponent = 2.0 * gamma_eff / (gamma_eff - 1.0)
            pStar = p_safe * wp.pow(term, exponent)
        else:
            pStar = p_floor

    pStar = wp.max(pStar, p_floor)
    return wp.vec2(pStar, pStar * vw)


@wp.func
def compute_slip_wall_flux_right_solid(
    vw: float,
    u_fluid: float,
    rho_fluid: float,
    p_fluid: float,
    c_fluid: float,
    p_floor: float,
) -> wp.vec2:
    """Computes moving slip-wall Riemann flux where left state is fluid and right is solid.
    Unit normal pointing from fluid into solid is +x.
    Relative normal compression velocity towards solid is w = u_fluid - vw.
    """
    w = u_fluid - vw
    c_safe = wp.max(c_fluid, 1.0e-6)
    p_safe = wp.max(p_fluid, p_floor)
    gamma_eff = wp.clamp(rho_fluid * c_safe * c_safe / p_safe, 1.1, 3.0)

    pStar = p_safe
    if w >= 0.0:
        # Compression shock propagating into fluid
        pStar = p_safe + rho_fluid * c_safe * w * (1.0 + 0.25 * (gamma_eff + 1.0) * (w / c_safe))
    else:
        # Expansion rarefaction fan propagating into fluid
        term = 1.0 + 0.5 * (gamma_eff - 1.0) * (w / c_safe)
        if term > 0.0:
            exponent = 2.0 * gamma_eff / (gamma_eff - 1.0)
            pStar = p_safe * wp.pow(term, exponent)
        else:
            pStar = p_floor

    pStar = wp.max(pStar, p_floor)
    return wp.vec2(pStar, pStar * vw)


# --------------------------------------------------------------------------- #
#  Gas-face kinetic-energy consistency (TODO item 77: momentum face split,
#  remedy 1 - energy-consistent gas-face fluxes next to walls)
# --------------------------------------------------------------------------- #
@wp.func
def cell_touches_solid(
    ii: int,
    jj: int,
    kk: int,
    solid_mask: wp.array3d(dtype=wp.int8),
    nx: int,
    ny: int,
    nz: int,
) -> int:
    """1 when any of the six face neighbours of the cell is a solid obstacle cell.
    Domain boundary faces do not count; only rasterised solids do."""
    r = 0
    if ii > 0:
        if solid_mask[ii - 1, jj, kk] == wp.int8(1):
            r = 1
    if r == 0 and ii < nx - 1:
        if solid_mask[ii + 1, jj, kk] == wp.int8(1):
            r = 1
    if r == 0 and jj > 0:
        if solid_mask[ii, jj - 1, kk] == wp.int8(1):
            r = 1
    if r == 0 and jj < ny - 1:
        if solid_mask[ii, jj + 1, kk] == wp.int8(1):
            r = 1
    if r == 0 and kk > 0:
        if solid_mask[ii, jj, kk - 1] == wp.int8(1):
            r = 1
    if r == 0 and kk < nz - 1:
        if solid_mask[ii, jj, kk + 1] == wp.int8(1):
            r = 1
    return r


@wp.func
def ke_consistency_theta(
    rho_c: float,
    cx: float,
    cy: float,
    cz: float,
    dm_x: float,
    dm_y: float,
    dm_z: float,
    dE: float,
    avail: float,
) -> float:
    """Largest theta in [0, 1] with theta^2 |dm|^2 / (2 rho) + theta (m . dm) / rho <=
    max(dE, 0) + max(avail, 0) / 6, i.e. the scale of the stage momentum input dm of one face
    whose kinetic-energy increment ke(m + theta dm) - ke(m) stays within the stage energy
    input dE of the same face plus that face's 1/6 share of the cell's internal energy avail
    above the floor: the first-order condition that the faces of the cell, each limited this
    way, cannot push it below the energy floor so no lower clamp is triggered. (cx, cy, cz)
    is the cell velocity so m . dm / rho reads v . dm. Returns 1.0 (no firing) unless the
    face feeds kinetic energy to first order, v . dm > budget, by more than the noise margin:
    balanced pressure fluxes between quiescent cells must not be scaled, only genuine
    over-feed."""
    a = 0.5 * (dm_x * dm_x + dm_y * dm_y + dm_z * dm_z) / rho_c
    b = cx * dm_x + cy * dm_y + cz * dm_z
    # Budget: the face's own energy input plus its 1/6 share of the cell's headroom (a cell
    # has at most six faces, each limited this way cannot together eat the reserve).
    c = wp.max(dE, 0.0) + wp.max(avail, 0.0) / 6.0
    # The face momentum input must feed kinetic energy to first order by a real margin, not
    # by float noise: v . dm of a balanced face (static pressure flux with a reconstructed
    # interface velocity differing from the cell velocity) is noise of order eps * |v| |dm|,
    # and with dE <= 0 (c = 0) it would fire theta = 0 and kill the whole face flux. A
    # transverse staircase of those sign-random kills is what drove spurious cross-flows.
    margin = 1.0e-4 * wp.sqrt((cx * cx + cy * cy + cz * cz)
                              * (dm_x * dm_x + dm_y * dm_y + dm_z * dm_z))
    if b <= c + margin:
        # Nothing to withhold: the momentum input opposes the velocity, or the face energy
        # flux plus the cell's internal reserve pay for it, or the imbalance is float noise.
        return 1.0
    # Positive root of a theta^2 + b theta - c = 0 in the cancellation-free rationalised
    # form 2c / (b + sqrt(b^2 + 4ac)): equals c/b as a -> 0 and 0 as c -> 0.
    theta = (2.0 * c) / (b + wp.sqrt(b * b + 4.0 * a * c))
    return wp.clamp(theta, 0.0, 1.0)


@wp.func
def gas_face_ke_consistency_scale(
    # The two gas cells sharing the face and the sign of this face for the first cell:
    # +1 when the face is on the lower side of (ci, cj, ck), -1 on the upper side. The
    # neighbour sees the same flux with the opposite sign, so both cell threads compute
    # the identical scale and the face keeps exchanging matched fluxes (total momentum
    # stays conserved; the withheld momentum simply never crosses the face).
    ci: int,
    cj: int,
    ck: int,
    ni: int,
    nj: int,
    nk: int,
    side: float,
    # The face's HLLC flux, momentum part, energy part and mass part (mass and phi fluxes
    # are of course never scaled, the mass flux only separates advection from pressure)
    f_mom_x: float,
    f_mom_y: float,
    f_mom_z: float,
    f_E: float,
    f_mass: float,
    beta_dt: float,
    inv_dn: float,
    e_floor: float,
    headroom_gate: float,
    # Fields and sizes
    rho: wp.array3d(dtype=float),
    u: wp.array3d(dtype=float),
    v: wp.array3d(dtype=float),
    w: wp.array3d(dtype=float),
    e_int: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    nx: int,
    ny: int,
    nz: int,
    clamp_stats: wp.array(dtype=float),
) -> float:
    """Kinetic-energy consistency scale of one gas face: the momentum part of a MUSCL-HLLC
    gas-face flux is scaled so its pressure part can never push a cell below the energy floor,
    i.e. the kinetic-energy increment it adds stays within the face's own energy flux plus its
    1/6 share of the cell's internal headroom above the floor. The advective part dmass * v of
    the momentum input is exempt from the budget: it is mass in motion that already carries its
    kinetic energy across the face inside the energy flux (F_E = v . F_m for pure upwind
    advection), and throttling it damps genuine expansion fans (plan §7). The scale
    is the min over the two adjacent cells of their own theta, taken only over cells passing
    the gate: (g1) a solid face neighbour and (g2) stage-start internal energy above the floor
    below headroom_gate - the near-vacuum corner regime the momentum face split localised the
    excess to (reports/blast_energy_face_split_2026-11-03.md). Returns 1.0 when nothing fires.
    The mass, energy and phi parts of the flux are never touched, so the booked energy balance
    and the slip-wall force on the solid are untouched. Counters 72-80 of clamp_stats; the
    limiter needs the stage weight, so callers pass beta * dt."""
    touch_c = cell_touches_solid(ci, cj, ck, solid_mask, nx, ny, nz)
    touch_n = cell_touches_solid(ni, nj, nk, solid_mask, nx, ny, nz)
    if touch_c == 0 and touch_n == 0:
        return 1.0

    rc = rho[ci, cj, ck]
    rn = rho[ni, nj, nk]
    # Stage input this face feeds into cell c: bdt * (+-F) * A / V = bdt * (+-F) / dn
    fac = side * beta_dt * inv_dn
    dm_x = fac * f_mom_x
    dm_y = fac * f_mom_y
    dm_z = fac * f_mom_z
    dmass = fac * f_mass
    dE = fac * f_E

    # Stage-start headroom: the internal energy density above the floor, the part of the
    # cell's energy bookkeeping that can pay for a kinetic-energy shift without clamping.
    avail_c = rc * (e_int[ci, cj, ck] - e_floor)
    avail_n = rn * (e_int[ni, nj, nk] - e_floor)

    th_c = 1.0
    if touch_c == 1:
        uc = u[ci, cj, ck]
        vc = v[ci, cj, ck]
        wc = w[ci, cj, ck]
        # Pressure part of the momentum input: the total input minus what the mass flux
        # advects through the face with the cell's own velocity.
        th_c = ke_consistency_theta(rc, uc, vc, wc,
                                    dm_x - dmass * uc, dm_y - dmass * vc, dm_z - dmass * wc,
                                    dE, avail_c)
    th_n = 1.0
    if touch_n == 1:
        un = u[ni, nj, nk]
        vn = v[ni, nj, nk]
        wn = w[ni, nj, nk]
        th_n = ke_consistency_theta(rn, un, vn, wn,
                                    -dm_x + dmass * un, -dm_y + dmass * vn, -dm_z + dmass * wn,
                                    -dE, avail_n)

    # Headroom gate on avail = rho * (e_int - e_floor), the stage-start internal energy above
    # the floor. s_raw is the ungated min, booked only so a test can assert the gate misses
    # no firing face (counter 77).
    s = 1.0
    s_raw = 1.0
    g_c = 0
    g_n = 0
    if touch_c == 1:
        s_raw = wp.min(s_raw, th_c)
        if avail_c < headroom_gate:
            g_c = 1
            s = wp.min(s, th_c)
    if touch_n == 1:
        s_raw = wp.min(s_raw, th_n)
        if avail_n < headroom_gate:
            g_n = 1
            s = wp.min(s, th_n)

    # Deadband: theta deficits below 1e-6 relative are float noise (quiescent faces), not
    # physics; scaling by them would perturb balanced states without doing any good.
    one_minus = 1.0 - s
    if one_minus < 1.0e-6:
        one_minus = 0.0
        s = 1.0
    if s_raw < 1.0 - 1.0e-6 and g_c == 0 and g_n == 0:
        wp.atomic_add(clamp_stats, 77, 1.0)
    if one_minus > 0.0:
        wp.atomic_max(clamp_stats, 80, one_minus)
        # Counted per side: each cell of the face books its own withheld input
        wp.atomic_add(clamp_stats, 72, 1.0)
        wp.atomic_add(clamp_stats, 73, one_minus * dm_x)
        wp.atomic_add(clamp_stats, 74, one_minus * dm_y)
        wp.atomic_add(clamp_stats, 75, one_minus * dm_z)
        # Withheld kinetic-energy density of the cell-c candidate: ke(m+dm) - ke(m+theta dm)
        a_ke = 0.5 * (dm_x * dm_x + dm_y * dm_y + dm_z * dm_z) / rc
        b_ke = u[ci, cj, ck] * dm_x + v[ci, cj, ck] * dm_y + w[ci, cj, ck] * dm_z
        wp.atomic_add(clamp_stats, 76, one_minus * (b_ke + a_ke * (1.0 + s)))
        if g_c == 1:
            wp.atomic_add(clamp_stats, 78, avail_c)
            wp.atomic_add(clamp_stats, 79, 1.0)
    return s


# --------------------------------------------------------------------------- #
#  Cell Covering and Uncovering Handler Kernels (Strictly Conservative)
# --------------------------------------------------------------------------- #
@wp.kernel
def conservative_cell_covering_kernel(
    rho: wp.array3d(dtype=float),
    rhou: wp.array3d(dtype=float),
    rhov: wp.array3d(dtype=float),
    rhow: wp.array3d(dtype=float),
    E: wp.array3d(dtype=float),
    rho_phi: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_mask_prev: wp.array3d(dtype=wp.int8),
    delta_rho: wp.array3d(dtype=float),
    delta_rhou: wp.array3d(dtype=float),
    delta_rhov: wp.array3d(dtype=float),
    delta_rhow: wp.array3d(dtype=float),
    delta_E: wp.array3d(dtype=float),
    delta_rho_phi: wp.array3d(dtype=float),
    nx: int,
    ny: int,
    nz: int,
):
    """
    Displaces conserved mass, momentum, energy, and species from newly covered cells
    (fluid -> solid) into active fluid neighbors, conserving total quantities exactly.
    """
    i, j, k = wp.tid()
    m_curr = solid_mask[i, j, k]
    m_prev = solid_mask_prev[i, j, k]

    if m_prev == wp.int8(0) and m_curr == wp.int8(1):
        # Newly covered cell: count surrounding active fluid neighbors at current step
        n_fluid = float(0.0)
        for di in range(-1, 2):
            ni = i + di
            if ni < 0 or ni >= nx:
                continue
            for dj in range(-1, 2):
                nj = j + dj
                if nj < 0 or nj >= ny:
                    continue
                for dk in range(-1, 2):
                    nk = k + dk
                    if nk < 0 or nk >= nz:
                        continue
                    if di == 0 and dj == 0 and dk == 0:
                        continue
                    if solid_mask[ni, nj, nk] == wp.int8(0):
                        n_fluid += 1.0

        c_rho = rho[i, j, k]
        c_rhou = rhou[i, j, k]
        c_rhov = rhov[i, j, k]
        c_rhow = rhow[i, j, k]
        c_E = E[i, j, k]
        c_phi = rho_phi[i, j, k]

        # Zero out covered cell
        rho[i, j, k] = 0.0
        rhou[i, j, k] = 0.0
        rhov[i, j, k] = 0.0
        rhow[i, j, k] = 0.0
        E[i, j, k] = 0.0
        rho_phi[i, j, k] = 0.0

        if n_fluid > 0.0:
            inv_n = 1.0 / n_fluid
            for di in range(-1, 2):
                ni = i + di
                if ni < 0 or ni >= nx:
                    continue
                for dj in range(-1, 2):
                    nj = j + dj
                    if nj < 0 or nj >= ny:
                        continue
                    for dk in range(-1, 2):
                        nk = k + dk
                        if nk < 0 or nk >= nz:
                            continue
                        if di == 0 and dj == 0 and dk == 0:
                            continue
                        if solid_mask[ni, nj, nk] == wp.int8(0):
                            wp.atomic_add(delta_rho, ni, nj, nk, c_rho * inv_n)
                            wp.atomic_add(delta_rhou, ni, nj, nk, c_rhou * inv_n)
                            wp.atomic_add(delta_rhov, ni, nj, nk, c_rhov * inv_n)
                            wp.atomic_add(delta_rhow, ni, nj, nk, c_rhow * inv_n)
                            wp.atomic_add(delta_E, ni, nj, nk, c_E * inv_n)
                            wp.atomic_add(delta_rho_phi, ni, nj, nk, c_phi * inv_n)


@wp.kernel
def count_uncovered_demands_kernel(
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_mask_prev: wp.array3d(dtype=wp.int8),
    donor_count: wp.array3d(dtype=wp.int32),
    uncovered_donors: wp.array3d(dtype=wp.int32),
    nx: int,
    ny: int,
    nz: int,
):
    """Counts how many newly uncovered cells demand fluid from each active fluid neighbor,
    and counts how many active fluid donors exist for each newly uncovered cell."""
    i, j, k = wp.tid()
    m_curr = solid_mask[i, j, k]
    m_prev = solid_mask_prev[i, j, k]

    if m_prev == wp.int8(1) and m_curr == wp.int8(0):
        # Newly uncovered cell: count its active fluid neighbors and register demand
        n_donors = int(0)
        for di in range(-1, 2):
            ni = i + di
            if ni < 0 or ni >= nx:
                continue
            for dj in range(-1, 2):
                nj = j + dj
                if nj < 0 or nj >= ny:
                    continue
                for dk in range(-1, 2):
                    nk = k + dk
                    if nk < 0 or nk >= nz:
                        continue
                    if di == 0 and dj == 0 and dk == 0:
                        continue
                    if solid_mask_prev[ni, nj, nk] == wp.int8(0) and solid_mask[ni, nj, nk] == wp.int8(0):
                        n_donors += 1
                        wp.atomic_add(donor_count, ni, nj, nk, 1)
        uncovered_donors[i, j, k] = n_donors


@wp.kernel
def conservative_cell_uncovering_kernel(
    rho: wp.array3d(dtype=float),
    rhou: wp.array3d(dtype=float),
    rhov: wp.array3d(dtype=float),
    rhow: wp.array3d(dtype=float),
    E: wp.array3d(dtype=float),
    rho_phi: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_mask_prev: wp.array3d(dtype=wp.int8),
    donor_count: wp.array3d(dtype=wp.int32),
    uncovered_donors: wp.array3d(dtype=wp.int32),
    delta_rho: wp.array3d(dtype=float),
    delta_rhou: wp.array3d(dtype=float),
    delta_rhov: wp.array3d(dtype=float),
    delta_rhow: wp.array3d(dtype=float),
    delta_E: wp.array3d(dtype=float),
    delta_rho_phi: wp.array3d(dtype=float),
    nx: int,
    ny: int,
    nz: int,
):
    """
    Donates fluid from existing fluid cells to newly uncovered cells, conserving mass,
    momentum, and energy exactly down to machine precision while maintaining intensive state continuity.
    """
    i, j, k = wp.tid()
    if solid_mask_prev[i, j, k] == wp.int8(0) and solid_mask[i, j, k] == wp.int8(0):
        k_demands = donor_count[i, j, k]
        if k_demands > 0:
            # First calculate total share requested by uncovered neighbors
            total_req = float(0.0)
            for di in range(-1, 2):
                ni = i + di
                if ni < 0 or ni >= nx:
                    continue
                for dj in range(-1, 2):
                    nj = j + dj
                    if nj < 0 or nj >= ny:
                        continue
                    for dk in range(-1, 2):
                        nk = k + dk
                        if nk < 0 or nk >= nz:
                            continue
                        if di == 0 and dj == 0 and dk == 0:
                            continue
                        if solid_mask_prev[ni, nj, nk] == wp.int8(1) and solid_mask[ni, nj, nk] == wp.int8(0):
                            n_u = uncovered_donors[ni, nj, nk]
                            if n_u > 0:
                                total_req += 1.0 / float(n_u + 1)

            # Cap total donation so donor retains at least 1 / (k_demands + 1) of its mass
            max_donated = float(k_demands) / float(k_demands + 1)
            scale = float(1.0)
            if total_req > max_donated and total_req > 0.0:
                scale = max_donated / total_req

            total_donated_rho = float(0.0)
            total_donated_rhou = float(0.0)
            total_donated_rhov = float(0.0)
            total_donated_rhow = float(0.0)
            total_donated_E = float(0.0)
            total_donated_phi = float(0.0)

            # Distribute shares to uncovered neighbors
            for di in range(-1, 2):
                ni = i + di
                if ni < 0 or ni >= nx:
                    continue
                for dj in range(-1, 2):
                    nj = j + dj
                    if nj < 0 or nj >= ny:
                        continue
                    for dk in range(-1, 2):
                        nk = k + dk
                        if nk < 0 or nk >= nz:
                            continue
                        if di == 0 and dj == 0 and dk == 0:
                            continue
                        if solid_mask_prev[ni, nj, nk] == wp.int8(1) and solid_mask[ni, nj, nk] == wp.int8(0):
                            n_u = uncovered_donors[ni, nj, nk]
                            if n_u > 0:
                                frac = (1.0 / float(n_u + 1)) * scale
                                d_rho = rho[i, j, k] * frac
                                d_rhou = rhou[i, j, k] * frac
                                d_rhov = rhov[i, j, k] * frac
                                d_rhow = rhow[i, j, k] * frac
                                d_E = E[i, j, k] * frac
                                d_phi = rho_phi[i, j, k] * frac

                                wp.atomic_add(delta_rho, ni, nj, nk, d_rho)
                                wp.atomic_add(delta_rhou, ni, nj, nk, d_rhou)
                                wp.atomic_add(delta_rhov, ni, nj, nk, d_rhov)
                                wp.atomic_add(delta_rhow, ni, nj, nk, d_rhow)
                                wp.atomic_add(delta_E, ni, nj, nk, d_E)
                                wp.atomic_add(delta_rho_phi, ni, nj, nk, d_phi)

                                total_donated_rho += d_rho
                                total_donated_rhou += d_rhou
                                total_donated_rhov += d_rhov
                                total_donated_rhow += d_rhow
                                total_donated_E += d_E
                                total_donated_phi += d_phi

            # Deduct the exact total donated portions from donor cell
            wp.atomic_add(delta_rho, i, j, k, -total_donated_rho)
            wp.atomic_add(delta_rhou, i, j, k, -total_donated_rhou)
            wp.atomic_add(delta_rhov, i, j, k, -total_donated_rhov)
            wp.atomic_add(delta_rhow, i, j, k, -total_donated_rhow)
            wp.atomic_add(delta_E, i, j, k, -total_donated_E)
            wp.atomic_add(delta_rho_phi, i, j, k, -total_donated_phi)


@wp.kernel
def apply_covering_uncovering_deltas_kernel(
    rho: wp.array3d(dtype=float),
    rhou: wp.array3d(dtype=float),
    rhov: wp.array3d(dtype=float),
    rhow: wp.array3d(dtype=float),
    E: wp.array3d(dtype=float),
    rho_phi: wp.array3d(dtype=float),
    delta_rho: wp.array3d(dtype=float),
    delta_rhou: wp.array3d(dtype=float),
    delta_rhov: wp.array3d(dtype=float),
    delta_rhow: wp.array3d(dtype=float),
    delta_E: wp.array3d(dtype=float),
    delta_rho_phi: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_mask_prev: wp.array3d(dtype=wp.int8),
    rho_air: float,
    p_air: float,
    gamma_air: float,
    rho_floor: float,
):
    """Applies accumulated conservative covering/uncovering deltas and updates previous mask."""
    i, j, k = wp.tid()
    m_curr = solid_mask[i, j, k]
    m_prev = solid_mask_prev[i, j, k]

    if m_curr == wp.int8(0):
        new_rho = rho[i, j, k] + delta_rho[i, j, k]
        new_rhou = rhou[i, j, k] + delta_rhou[i, j, k]
        new_rhov = rhov[i, j, k] + delta_rhov[i, j, k]
        new_rhow = rhow[i, j, k] + delta_rhow[i, j, k]
        new_E = E[i, j, k] + delta_E[i, j, k]
        new_phi = rho_phi[i, j, k] + delta_rho_phi[i, j, k]

        # For an isolated uncovered cell with no fluid neighbors, initialize to ambient air
        if m_prev == wp.int8(1) and new_rho <= rho_floor:
            e_air = p_air / ((gamma_air - 1.0) * rho_air)
            new_rho = rho_air
            new_rhou = 0.0
            new_rhov = 0.0
            new_rhow = 0.0
            new_E = rho_air * e_air
            new_phi = 0.0

        rho[i, j, k] = wp.max(new_rho, rho_floor)
        rhou[i, j, k] = new_rhou
        rhov[i, j, k] = new_rhov
        rhow[i, j, k] = new_rhow
        E[i, j, k] = wp.max(new_E, 0.0)
        rho_phi[i, j, k] = wp.max(new_phi, 0.0)
    else:
        # Solid cells hold zero fluid
        rho[i, j, k] = 0.0
        rhou[i, j, k] = 0.0
        rhov[i, j, k] = 0.0
        rhow[i, j, k] = 0.0
        E[i, j, k] = 0.0
        rho_phi[i, j, k] = 0.0

    # Record current mask as previous for the next time step
    solid_mask_prev[i, j, k] = m_curr


# --------------------------------------------------------------------------- #
#  1. Primitives Conversion Kernel
# --------------------------------------------------------------------------- #
@wp.kernel
def compute_primitives_kernel(
    # Conserved inputs
    rho: wp.array3d(dtype=float),
    rhou: wp.array3d(dtype=float),
    rhov: wp.array3d(dtype=float),
    rhow: wp.array3d(dtype=float),
    E: wp.array3d(dtype=float),
    rho_phi: wp.array3d(dtype=float),
    # Primitive outputs
    u: wp.array3d(dtype=float),
    v: wp.array3d(dtype=float),
    w: wp.array3d(dtype=float),
    p: wp.array3d(dtype=float),
    e_int: wp.array3d(dtype=float),
    c_sound: wp.array3d(dtype=float),
    burn_frac: wp.array3d(dtype=float),
    phi_he: wp.array3d(dtype=float),
    # Immersed solid obstacle inputs
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_vel: wp.array3d(dtype=wp.vec3),
    rho_air: float,
    p_air: float,
    # Numerical floors (scaled to reference state)
    rho_floor: float,
    p_floor: float,
    e_floor: float,
    e_max: float,
    # Grid parameters
    origin: wp.vec3,
    dx: float,
    dy: float,
    dz: float,
    current_time: float,
    # Detonation parameters
    det_pos: wp.vec3,
    det_time: float,
    det_vel: float,
    burn_width: float,
    # JWL constants
    he_rho0: float,
    jwl_A: float,
    jwl_B: float,
    jwl_R1: float,
    jwl_R2: float,
    jwl_omega: float,
    jwl_vmin: float,
    p0_unreacted: float,
    c0_unreacted: float,
    # Air constants
    gamma_air: float,
    clamp_stats: wp.array(dtype=float),
):
    i, j, k = wp.tid()
    if solid_mask[i, j, k] == wp.int8(1):
        s_vel = solid_vel[i, j, k]
        u[i, j, k] = s_vel[0]
        v[i, j, k] = s_vel[1]
        w[i, j, k] = s_vel[2]
        p[i, j, k] = p_air
        e_air = p_air / ((gamma_air - 1.0) * rho_air)
        e_int[i, j, k] = e_air
        c_sound[i, j, k] = wp.sqrt(gamma_air * p_air / rho_air)
        burn_frac[i, j, k] = 0.0
        phi_he[i, j, k] = 0.0
        rho[i, j, k] = 0.0
        rhou[i, j, k] = 0.0
        rhov[i, j, k] = 0.0
        rhow[i, j, k] = 0.0
        E[i, j, k] = 0.0
        rho_phi[i, j, k] = 0.0
        return

    r = wp.max(rho[i, j, k], rho_floor)
    inv_r = 1.0 / r

    vx = rhou[i, j, k] * inv_r
    vy = rhov[i, j, k] * inv_r
    vz = rhow[i, j, k] * inv_r

    # Physical escape velocity ceiling (Rankine-Hugoniot / C-J expansion limit u_max = 3*D).
    # The primitive-update clamps book their own counter entries 81 to 84 (retired sharing of
    # the stage counters 0 to 3, 2026-11-03, TODO item 77) so entries 0 to 3 stay a clean
    # measure of the Runge-Kutta stage clamps.
    v_sq = vx * vx + vy * vy + vz * vz
    u_max = 3.0 * det_vel
    if v_sq > u_max * u_max:
        wp.atomic_add(clamp_stats, 84, 1.0)
        scale = u_max / wp.sqrt(v_sq)
        vx = vx * scale
        vy = vy * scale
        vz = vz * scale
        rhou[i, j, k] = r * vx
        rhov[i, j, k] = r * vy
        rhow[i, j, k] = r * vz

    ke = 0.5 * r * (vx * vx + vy * vy + vz * vz)
    E_min = ke + r * e_floor
    E_max = ke + r * e_max
    if E[i, j, k] < E_min:
        wp.atomic_add(clamp_stats, 81, 1.0)
        wp.atomic_add(clamp_stats, 82, E_min - E[i, j, k])
    elif E[i, j, k] > E_max:
        wp.atomic_add(clamp_stats, 83, 1.0)
    etot = wp.max(E[i, j, k], E_min)
    ei = wp.clamp((etot - ke) * inv_r, e_floor, e_max)
    E[i, j, k] = ke + r * ei

    phi = wp.clamp(rho_phi[i, j, k] * inv_r, 0.0, 1.0)

    # Compute cell physical centroid
    pos = wp.vec3(
        origin[0] + (float(i) + 0.5) * dx,
        origin[1] + (float(j) + 0.5) * dy,
        origin[2] + (float(k) + 0.5) * dz,
    )

    lambda_burn = 0.0
    if phi > 0.0:
        lambda_burn = eval_programmed_burn(pos, det_pos, det_time, det_vel, burn_width, current_time)

    # Smooth multi-material mixture thermodynamics between unreacted HE, JWL products, and air
    p_air_val = ideal_gas_pressure(r, ei, gamma_air)
    c_air_sq = ideal_gas_sound_speed_sq(r, p_air_val, gamma_air, rho_floor)

    p_jwl = jwl_pressure(r, ei, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, rho_floor)
    c_jwl_sq = jwl_sound_speed_sq(r, ei, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)

    p_he = lambda_burn * p_jwl + (1.0 - lambda_burn) * p0_unreacted
    c_he_sq = lambda_burn * c_jwl_sq + (1.0 - lambda_burn) * (c0_unreacted * c0_unreacted)

    # Blend by HE mass fraction phi
    p_cell = (1.0 - phi) * p_air_val + phi * p_he
    c_sq = (1.0 - phi) * c_air_sq + phi * c_he_sq

    u[i, j, k] = vx
    v[i, j, k] = vy
    w[i, j, k] = vz
    p[i, j, k] = wp.max(p_cell, p_floor)
    e_int[i, j, k] = ei
    c_sound[i, j, k] = wp.sqrt(wp.max(c_sq, 1.0e-4 * (gamma_air * p_air / rho_air)))
    burn_frac[i, j, k] = lambda_burn
    phi_he[i, j, k] = phi


# --------------------------------------------------------------------------- #
#  2. Numerical Flux Assembly (3D Directional MUSCL-HLLC Solver)
# --------------------------------------------------------------------------- #
@wp.kernel
def compute_flux_divergence_kernel(
    # Primitives inputs
    rho: wp.array3d(dtype=float),
    u: wp.array3d(dtype=float),
    v: wp.array3d(dtype=float),
    w: wp.array3d(dtype=float),
    p: wp.array3d(dtype=float),
    e_int: wp.array3d(dtype=float),
    c_sound: wp.array3d(dtype=float),
    phi_he: wp.array3d(dtype=float),
    # Immersed solid obstacle inputs
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_vel: wp.array3d(dtype=wp.vec3),
    solid_force: wp.array3d(dtype=wp.vec3),
    # Residual outputs
    res_rho: wp.array3d(dtype=float),
    res_rhou: wp.array3d(dtype=float),
    res_rhov: wp.array3d(dtype=float),
    res_rhow: wp.array3d(dtype=float),
    res_E: wp.array3d(dtype=float),
    res_E_wall: wp.array3d(dtype=float),
    # Divergence part carried by wall faces only (moving slip walls and reflective
    # domain faces), for the momentum face split of the lower clamp (§4.6.2)
    res_rhou_wall: wp.array3d(dtype=float),
    res_rhov_wall: wp.array3d(dtype=float),
    res_rhow_wall: wp.array3d(dtype=float),
    res_rho_phi: wp.array3d(dtype=float),
    # Dimensions & spacing
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
    # Physical & numerical scale constants
    p_air: float,
    rho_floor: float,
    p_floor: float,
    eps_denom: float,
    gamma_air: float,
    he_rho0: float,
    jwl_A: float,
    jwl_B: float,
    jwl_R1: float,
    jwl_R2: float,
    jwl_omega: float,
    jwl_vmin: float,
    det_vel: float,
    burn_frac: wp.array3d(dtype=float),
    p0_unreacted: float,
    e0_unreacted: float,
    # Boundary conditions on 6 domain boundaries: 0 = transmissive, 1 = reflective
    bc_x_min: int,
    bc_x_max: int,
    bc_y_min: int,
    bc_y_max: int,
    bc_z_min: int,
    bc_z_max: int,
    dt: float,
    e_floor: float,
    # SSP-RK stage weight of this launch (1.0 at stage 1, 0.5 at stage 2) and the gas-face
    # kinetic-energy consistency limiter (TODO item 77, remedy 1)
    beta: float,
    face_consistency: int,
    headroom_gate: float,
    outflow_power: wp.array(dtype=float),
    clamp_stats: wp.array(dtype=float),
):
    i, j, k = wp.tid()

    if solid_mask[i, j, k] == wp.int8(1):
        res_rho[i, j, k] = 0.0
        res_rhou[i, j, k] = 0.0
        res_rhov[i, j, k] = 0.0
        res_rhow[i, j, k] = 0.0
        res_E[i, j, k] = 0.0
        res_E_wall[i, j, k] = 0.0
        res_rhou_wall[i, j, k] = 0.0
        res_rhov_wall[i, j, k] = 0.0
        res_rhow_wall[i, j, k] = 0.0
        res_rho_phi[i, j, k] = 0.0
        return

    # Clear residual initially
    div_rho = 0.0
    div_rhou = 0.0
    div_rhov = 0.0
    div_rhow = 0.0
    div_E = 0.0
    div_rho_phi = 0.0

    # Momentum flux of wall faces (diagnostic face split): the flux of the wall
    # face in each direction, zero on gas and transmissive faces
    wall_fx_m_rhou = 0.0
    wall_fx_p_rhou = 0.0
    wall_fy_m_rhov = 0.0
    wall_fy_p_rhov = 0.0
    wall_fz_m_rhow = 0.0
    wall_fz_p_rhow = 0.0

    area_x = dy * dz
    area_y = dx * dz
    area_z = dx * dy
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    inv_dz = 1.0 / dz

    # Energy flux positivity limiting: cell internal energy above floor,
    # budgeted over all six wall faces of the cell together
    avail_e = wp.max(rho[i, j, k] * (e_int[i, j, k] - e_floor), 0.0)
    budget = 0.85 * avail_e * dx * dy * dz / wp.max(dt, 1.0e-12)
    wall_out = 0.0
    fx_raw_xm = 0.0
    fx_raw_xp = 0.0
    fy_raw_ym = 0.0
    fy_raw_yp = 0.0
    fz_raw_zm = 0.0
    fz_raw_zp = 0.0
    if i > 0 and solid_mask[i - 1, j, k] == wp.int8(1):
        vw_x = solid_vel[i - 1, j, k][0]
        p_star = compute_slip_wall_flux_left_solid(vw_x, u[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fx_raw_xm = p_star * vw_x
        wall_out += wp.max(-fx_raw_xm, 0.0) * area_x
    if i < nx - 1 and solid_mask[i + 1, j, k] == wp.int8(1):
        vw_x = solid_vel[i + 1, j, k][0]
        p_star = compute_slip_wall_flux_right_solid(vw_x, u[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fx_raw_xp = p_star * vw_x
        wall_out += wp.max(fx_raw_xp, 0.0) * area_x
    if j > 0 and solid_mask[i, j - 1, k] == wp.int8(1):
        vw_y = solid_vel[i, j - 1, k][1]
        p_star = compute_slip_wall_flux_left_solid(vw_y, v[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fy_raw_ym = p_star * vw_y
        wall_out += wp.max(-fy_raw_ym, 0.0) * area_y
    if j < ny - 1 and solid_mask[i, j + 1, k] == wp.int8(1):
        vw_y = solid_vel[i, j + 1, k][1]
        p_star = compute_slip_wall_flux_right_solid(vw_y, v[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fy_raw_yp = p_star * vw_y
        wall_out += wp.max(fy_raw_yp, 0.0) * area_y
    if k > 0 and solid_mask[i, j, k - 1] == wp.int8(1):
        vw_z = solid_vel[i, j, k - 1][2]
        p_star = compute_slip_wall_flux_left_solid(vw_z, w[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fz_raw_zm = p_star * vw_z
        wall_out += wp.max(-fz_raw_zm, 0.0) * area_z
    if k < nz - 1 and solid_mask[i, j, k + 1] == wp.int8(1):
        vw_z = solid_vel[i, j, k + 1][2]
        p_star = compute_slip_wall_flux_right_solid(vw_z, w[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)[0]
        fz_raw_zp = p_star * vw_z
        wall_out += wp.max(fz_raw_zp, 0.0) * area_z
    s_cell = 1.0
    if wall_out > budget and wall_out > 0.0:
        s_cell = budget / wall_out
    fx_lim_xm = fx_raw_xm
    if fx_raw_xm < 0.0 and s_cell < 1.0:
        fx_lim_xm = fx_raw_xm * s_cell
    fx_lim_xp = fx_raw_xp
    if fx_raw_xp > 0.0 and s_cell < 1.0:
        fx_lim_xp = fx_raw_xp * s_cell
    fy_lim_ym = fy_raw_ym
    if fy_raw_ym < 0.0 and s_cell < 1.0:
        fy_lim_ym = fy_raw_ym * s_cell
    fy_lim_yp = fy_raw_yp
    if fy_raw_yp > 0.0 and s_cell < 1.0:
        fy_lim_yp = fy_raw_yp * s_cell
    fz_lim_zm = fz_raw_zm
    if fz_raw_zm < 0.0 and s_cell < 1.0:
        fz_lim_zm = fz_raw_zm * s_cell
    fz_lim_zp = fz_raw_zp
    if fz_raw_zp > 0.0 and s_cell < 1.0:
        fz_lim_zp = fz_raw_zp * s_cell

    # ----------------------------------------------------------------------- #
    # X-Direction Flux Difference
    # ----------------------------------------------------------------------- #
    i_prev = wp.max(i - 1, 0)
    i_prev2 = wp.max(i - 2, 0)
    i_next = wp.min(i + 1, nx - 1)
    i_next2 = wp.min(i + 2, nx - 1)

    fx_minus_rho = 0.0
    fx_minus_rhou = 0.0
    fx_minus_rhov = 0.0
    fx_minus_rhow = 0.0
    fx_minus_E = 0.0
    fx_minus_phi = 0.0

    if i == 0 and bc_x_min == 1:
        # Reflective domain boundary at x_min
        wall_f = compute_slip_wall_flux_left_solid(0.0, u[0, j, k], rho[0, j, k], p[0, j, k], c_sound[0, j, k], p_floor)
        fx_minus_rhou = wall_f[0]
        fx_minus_E = wall_f[1]
        wall_fx_m_rhou = wall_f[0]
    elif i == 0 and bc_x_min == 0:
        # Transmissive outflow-only domain boundary at x_min
        p_b = p[0, j, k]
        u_b = u[0, j, k]
        if u_b < 0.0:
            rho_b = rho[0, j, k]
            e_b = e_int[0, j, k]
            E_b = rho_b * (e_b + 0.5 * (u_b * u_b + v[0, j, k] * v[0, j, k] + w[0, j, k] * w[0, j, k]))
            fx_minus_rho = rho_b * u_b
            fx_minus_rhou = rho_b * u_b * u_b + p_b
            fx_minus_rhov = rho_b * u_b * v[0, j, k]
            fx_minus_rhow = rho_b * u_b * w[0, j, k]
            fx_minus_E = (E_b + p_b) * u_b
            fx_minus_phi = rho_b * u_b * phi_he[0, j, k]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * (-u_b) * area_x)
        else:
            fx_minus_rhou = p_b
    elif i > 0 and solid_mask[i - 1, j, k] == wp.int8(1):
        # Moving slip-wall at left solid face
        vw_x = solid_vel[i - 1, j, k][0]
        wall_f = compute_slip_wall_flux_left_solid(vw_x, u[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_x
        if e_flux < 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * (-e_flux) * (1.0 - s_cell) * area_x * dt)
            p_wall = p_wall * s_cell
        fx_minus_rhou = p_wall
        fx_minus_E = p_wall * vw_x
        wall_fx_m_rhou = p_wall
        # Conservative force on solid obstacle cell (i - 1, j, k): overpressure acts in -x direction
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i - 1, j, k, wp.vec3(-delta_p * area_x, 0.0, 0.0))
    else:
        # MUSCL 2nd-order reconstruction at face (i - 1/2) with obstacle boundary fallback
        d_L_prev = float(1 - int(solid_mask[i_prev2, j, k]))
        d_R_next = float(1 - int(solid_mask[i_next, j, k]))

        s_rho_L = mc_limiter(d_L_prev * (rho[i_prev, j, k] - rho[i_prev2, j, k]), rho[i, j, k] - rho[i_prev, j, k])
        s_rho_R = mc_limiter(rho[i, j, k] - rho[i_prev, j, k], d_R_next * (rho[i_next, j, k] - rho[i, j, k]))
        rho_L = wp.max(rho[i_prev, j, k] + 0.5 * s_rho_L, rho_floor)
        rho_R = wp.max(rho[i, j, k] - 0.5 * s_rho_R, rho_floor)

        s_u_L = mc_limiter(d_L_prev * (u[i_prev, j, k] - u[i_prev2, j, k]), u[i, j, k] - u[i_prev, j, k])
        s_u_R = mc_limiter(u[i, j, k] - u[i_prev, j, k], d_R_next * (u[i_next, j, k] - u[i, j, k]))
        u_L = u[i_prev, j, k] + 0.5 * s_u_L
        u_R = u[i, j, k] - 0.5 * s_u_R

        s_v_L = mc_limiter(d_L_prev * (v[i_prev, j, k] - v[i_prev2, j, k]), v[i, j, k] - v[i_prev, j, k])
        s_v_R = mc_limiter(v[i, j, k] - v[i_prev, j, k], d_R_next * (v[i_next, j, k] - v[i, j, k]))
        v_L = v[i_prev, j, k] + 0.5 * s_v_L
        v_R = v[i, j, k] - 0.5 * s_v_R

        s_w_L = mc_limiter(d_L_prev * (w[i_prev, j, k] - w[i_prev2, j, k]), w[i, j, k] - w[i_prev, j, k])
        s_w_R = mc_limiter(w[i, j, k] - w[i_prev, j, k], d_R_next * (w[i_next, j, k] - w[i, j, k]))
        w_L = w[i_prev, j, k] + 0.5 * s_w_L
        w_R = w[i, j, k] - 0.5 * s_w_R

        s_p_L = mc_limiter(d_L_prev * (p[i_prev, j, k] - p[i_prev2, j, k]), p[i, j, k] - p[i_prev, j, k])
        s_p_R = mc_limiter(p[i, j, k] - p[i_prev, j, k], d_R_next * (p[i_next, j, k] - p[i, j, k]))
        p_L = wp.max(p[i_prev, j, k] + 0.5 * s_p_L, p_floor)
        p_R = wp.max(p[i, j, k] - 0.5 * s_p_R, p_floor)

        s_phi_L = mc_limiter(d_L_prev * (phi_he[i_prev, j, k] - phi_he[i_prev2, j, k]), phi_he[i, j, k] - phi_he[i_prev, j, k])
        s_phi_R = mc_limiter(phi_he[i, j, k] - phi_he[i_prev, j, k], d_R_next * (phi_he[i_next, j, k] - phi_he[i, j, k]))
        phi_L = wp.clamp(phi_he[i_prev, j, k] + 0.5 * s_phi_L, 0.0, 1.0)
        phi_R = wp.clamp(phi_he[i, j, k] - 0.5 * s_phi_R, 0.0, 1.0)

        # Consistently reconstruct internal energy and sound speed from EOS
        lam_L = burn_frac[i_prev, j, k]
        lam_R = burn_frac[i, j, k]
        e_L = mixture_internal_energy(rho_L, p_L, phi_L, lam_L, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_R = mixture_internal_energy(rho_R, p_R, phi_R, lam_R, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        cL_sq = mixture_sound_speed_sq(rho_L, p_L, e_L, phi_L, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cR_sq = mixture_sound_speed_sq(rho_R, p_R, e_R, phi_R, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cL = wp.sqrt(wp.max(cL_sq, 1.0e-8))
        cR = wp.sqrt(wp.max(cR_sq, 1.0e-8))

        # Evaluate HLLC flux at face (i - 1/2)
        sL = wp.min(u_L - cL, u_R - cR)
        sR = wp.max(u_L + cL, u_R + cR)
        denom = rho_L * (sL - u_L) - rho_R * (sR - u_R)
        sStar = (p_R - p_L + rho_L * u_L * (sL - u_L) - rho_R * u_R * (sR - u_R)) / (denom + eps_denom)

        EL = rho_L * (e_L + 0.5 * (u_L * u_L + v_L * v_L + w_L * w_L))
        ER = rho_R * (e_R + 0.5 * (u_R * u_R + v_R * v_R + w_R * w_R))

        fl_rho = rho_L * u_L
        fl_rhou = rho_L * u_L * u_L + p_L
        fl_rhov = rho_L * u_L * v_L
        fl_rhow = rho_L * u_L * w_L
        fl_E = (EL + p_L) * u_L
        fl_phi = rho_L * u_L * phi_L

        fr_rho = rho_R * u_R
        fr_rhou = rho_R * u_R * u_R + p_R
        fr_rhov = rho_R * u_R * v_R
        fr_rhow = rho_R * u_R * w_R
        fr_E = (ER + p_R) * u_R
        fr_phi = rho_R * u_R * phi_R

        fx_minus_rho = fl_rho
        fx_minus_rhou = fl_rhou
        fx_minus_rhov = fl_rhov
        fx_minus_rhow = fl_rhow
        fx_minus_E = fl_E
        fx_minus_phi = fl_phi

        if sL <= 0.0 and 0.0 <= sStar:
            coeff = (sL - u_L) / (sL - sStar + eps_denom)
            ustar_rho = rho_L * coeff
            ustar_rhou = ustar_rho * sStar
            ustar_rhov = ustar_rho * v_L
            ustar_rhow = ustar_rho * w_L
            ustar_E = ustar_rho * (EL / rho_L + (sStar - u_L) * (sStar + p_L / (rho_L * (sL - u_L) + eps_denom)))
            ustar_phi = ustar_rho * phi_L
            fx_minus_rho = fl_rho + sL * (ustar_rho - rho_L)
            fx_minus_rhou = fl_rhou + sL * (ustar_rhou - rho_L * u_L)
            fx_minus_rhov = fl_rhov + sL * (ustar_rhov - rho_L * v_L)
            fx_minus_rhow = fl_rhow + sL * (ustar_rhow - rho_L * w_L)
            fx_minus_E = fl_E + sL * (ustar_E - EL)
            fx_minus_phi = fl_phi + sL * (ustar_phi - rho_L * phi_L)
        elif sStar <= 0.0 and 0.0 <= sR:
            coeff = (sR - u_R) / (sR - sStar + eps_denom)
            ustar_rho = rho_R * coeff
            ustar_rhou = ustar_rho * sStar
            ustar_rhov = ustar_rho * v_R
            ustar_rhow = ustar_rho * w_R
            ustar_E = ustar_rho * (ER / rho_R + (sStar - u_R) * (sStar + p_R / (rho_R * (sR - u_R) + eps_denom)))
            ustar_phi = ustar_rho * phi_R
            fx_minus_rho = fr_rho + sR * (ustar_rho - rho_R)
            fx_minus_rhou = fr_rhou + sR * (ustar_rhou - rho_R * u_R)
            fx_minus_rhov = fr_rhov + sR * (ustar_rhov - rho_R * v_R)
            fx_minus_rhow = fr_rhow + sR * (ustar_rhow - rho_R * w_R)
            fx_minus_E = fr_E + sR * (ustar_E - ER)
            fx_minus_phi = fr_phi + sR * (ustar_phi - rho_R * phi_R)
        elif 0.0 >= sR:
            fx_minus_rho = fr_rho
            fx_minus_rhou = fr_rhou
            fx_minus_rhov = fr_rhov
            fx_minus_rhow = fr_rhow
            fx_minus_E = fr_E
            fx_minus_phi = fr_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i_prev, j, k, 1.0,
                fx_minus_rhou, fx_minus_rhov, fx_minus_rhow, fx_minus_E, fx_minus_rho,
                beta * dt, inv_dx, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fx_minus_rhou = fx_minus_rhou * s_fc
                fx_minus_rhov = fx_minus_rhov * s_fc
                fx_minus_rhow = fx_minus_rhow * s_fc

    # Right face (i + 1/2)
    fx_plus_rho = 0.0
    fx_plus_rhou = 0.0
    fx_plus_rhov = 0.0
    fx_plus_rhow = 0.0
    fx_plus_E = 0.0
    fx_plus_phi = 0.0

    if i == nx - 1 and bc_x_max == 1:
        # Reflective domain boundary at x_max
        wall_f = compute_slip_wall_flux_right_solid(0.0, u[nx - 1, j, k], rho[nx - 1, j, k], p[nx - 1, j, k], c_sound[nx - 1, j, k], p_floor)
        fx_plus_rhou = wall_f[0]
        fx_plus_E = wall_f[1]
        wall_fx_p_rhou = wall_f[0]
    elif i == nx - 1 and bc_x_max == 0:
        # Transmissive outflow-only domain boundary at x_max
        p_b = p[nx - 1, j, k]
        u_b = u[nx - 1, j, k]
        if u_b > 0.0:
            rho_b = rho[nx - 1, j, k]
            e_b = e_int[nx - 1, j, k]
            E_b = rho_b * (e_b + 0.5 * (u_b * u_b + v[nx - 1, j, k] * v[nx - 1, j, k] + w[nx - 1, j, k] * w[nx - 1, j, k]))
            fx_plus_rho = rho_b * u_b
            fx_plus_rhou = rho_b * u_b * u_b + p_b
            fx_plus_rhov = rho_b * u_b * v[nx - 1, j, k]
            fx_plus_rhow = rho_b * u_b * w[nx - 1, j, k]
            fx_plus_E = (E_b + p_b) * u_b
            fx_plus_phi = rho_b * u_b * phi_he[nx - 1, j, k]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * u_b * area_x)
        else:
            fx_plus_rhou = p_b
    elif i < nx - 1 and solid_mask[i + 1, j, k] == wp.int8(1):
        # Moving slip-wall at right solid face
        vw_x = solid_vel[i + 1, j, k][0]
        wall_f = compute_slip_wall_flux_right_solid(vw_x, u[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_x
        if e_flux > 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * e_flux * (1.0 - s_cell) * area_x * dt)
            p_wall = p_wall * s_cell
        fx_plus_rhou = p_wall
        fx_plus_E = p_wall * vw_x
        wall_fx_p_rhou = p_wall
        # Conservative force on solid obstacle cell (i + 1, j, k): overpressure acts in +x direction
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i + 1, j, k, wp.vec3(delta_p * area_x, 0.0, 0.0))
    else:
        # MUSCL 2nd-order reconstruction at face (i + 1/2) with obstacle boundary fallback
        d_L_prev2 = float(1 - int(solid_mask[i_prev, j, k]))
        d_R_next2 = float(1 - int(solid_mask[i_next2, j, k]))

        s_rho_L2 = mc_limiter(d_L_prev2 * (rho[i, j, k] - rho[i_prev, j, k]), rho[i_next, j, k] - rho[i, j, k])
        s_rho_R2 = mc_limiter(rho[i_next, j, k] - rho[i, j, k], d_R_next2 * (rho[i_next2, j, k] - rho[i_next, j, k]))
        rho_L2 = wp.max(rho[i, j, k] + 0.5 * s_rho_L2, rho_floor)
        rho_R2 = wp.max(rho[i_next, j, k] - 0.5 * s_rho_R2, rho_floor)

        s_u_L2 = mc_limiter(d_L_prev2 * (u[i, j, k] - u[i_prev, j, k]), u[i_next, j, k] - u[i, j, k])
        s_u_R2 = mc_limiter(u[i_next, j, k] - u[i, j, k], d_R_next2 * (u[i_next2, j, k] - u[i_next, j, k]))
        u_L2 = u[i, j, k] + 0.5 * s_u_L2
        u_R2 = u[i_next, j, k] - 0.5 * s_u_R2

        s_v_L2 = mc_limiter(d_L_prev2 * (v[i, j, k] - v[i_prev, j, k]), v[i_next, j, k] - v[i, j, k])
        s_v_R2 = mc_limiter(v[i_next, j, k] - v[i, j, k], d_R_next2 * (v[i_next2, j, k] - v[i_next, j, k]))
        v_L2 = v[i, j, k] + 0.5 * s_v_L2
        v_R2 = v[i_next, j, k] - 0.5 * s_v_R2

        s_w_L2 = mc_limiter(d_L_prev2 * (w[i, j, k] - w[i_prev, j, k]), w[i_next, j, k] - w[i, j, k])
        s_w_R2 = mc_limiter(w[i_next, j, k] - w[i, j, k], d_R_next2 * (w[i_next2, j, k] - w[i_next, j, k]))
        w_L2 = w[i, j, k] + 0.5 * s_w_L2
        w_R2 = w[i_next, j, k] - 0.5 * s_w_R2

        s_p_L2 = mc_limiter(d_L_prev2 * (p[i, j, k] - p[i_prev, j, k]), p[i_next, j, k] - p[i, j, k])
        s_p_R2 = mc_limiter(p[i_next, j, k] - p[i, j, k], d_R_next2 * (p[i_next2, j, k] - p[i_next, j, k]))
        p_L2 = wp.max(p[i, j, k] + 0.5 * s_p_L2, p_floor)
        p_R2 = wp.max(p[i_next, j, k] - 0.5 * s_p_R2, p_floor)

        s_phi_L2 = mc_limiter(d_L_prev2 * (phi_he[i, j, k] - phi_he[i_prev, j, k]), phi_he[i_next, j, k] - phi_he[i, j, k])
        s_phi_R2 = mc_limiter(phi_he[i_next, j, k] - phi_he[i, j, k], d_R_next2 * (phi_he[i_next2, j, k] - phi_he[i_next, j, k]))
        phi_L2 = wp.clamp(phi_he[i, j, k] + 0.5 * s_phi_L2, 0.0, 1.0)
        phi_R2 = wp.clamp(phi_he[i_next, j, k] - 0.5 * s_phi_R2, 0.0, 1.0)

        lam_L2 = burn_frac[i, j, k]
        lam_R2 = burn_frac[i_next, j, k]
        e_L2 = mixture_internal_energy(rho_L2, p_L2, phi_L2, lam_L2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_R2 = mixture_internal_energy(rho_R2, p_R2, phi_R2, lam_R2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        cL2_sq = mixture_sound_speed_sq(rho_L2, p_L2, e_L2, phi_L2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cR2_sq = mixture_sound_speed_sq(rho_R2, p_R2, e_R2, phi_R2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cL2 = wp.sqrt(wp.max(cL2_sq, 1.0e-8))
        cR2 = wp.sqrt(wp.max(cR2_sq, 1.0e-8))

        sL2 = wp.min(u_L2 - cL2, u_R2 - cR2)
        sR2 = wp.max(u_L2 + cL2, u_R2 + cR2)
        denom2 = rho_L2 * (sL2 - u_L2) - rho_R2 * (sR2 - u_R2)
        sStar2 = (p_R2 - p_L2 + rho_L2 * u_L2 * (sL2 - u_L2) - rho_R2 * u_R2 * (sR2 - u_R2)) / (denom2 + eps_denom)

        EL2 = rho_L2 * (e_L2 + 0.5 * (u_L2 * u_L2 + v_L2 * v_L2 + w_L2 * w_L2))
        ER2 = rho_R2 * (e_R2 + 0.5 * (u_R2 * u_R2 + v_R2 * v_R2 + w_R2 * w_R2))

        fl2_rho = rho_L2 * u_L2
        fl2_rhou = rho_L2 * u_L2 * u_L2 + p_L2
        fl2_rhov = rho_L2 * u_L2 * v_L2
        fl2_rhow = rho_L2 * u_L2 * w_L2
        fl2_E = (EL2 + p_L2) * u_L2
        fl2_phi = rho_L2 * u_L2 * phi_L2

        fr2_rho = rho_R2 * u_R2
        fr2_rhou = rho_R2 * u_R2 * u_R2 + p_R2
        fr2_rhov = rho_R2 * u_R2 * v_R2
        fr2_rhow = rho_R2 * u_R2 * w_R2
        fr2_E = (ER2 + p_R2) * u_R2
        fr2_phi = rho_R2 * u_R2 * phi_R2

        fx_plus_rho = fl2_rho
        fx_plus_rhou = fl2_rhou
        fx_plus_rhov = fl2_rhov
        fx_plus_rhow = fl2_rhow
        fx_plus_E = fl2_E
        fx_plus_phi = fl2_phi

        if sL2 <= 0.0 and 0.0 <= sStar2:
            coeff = (sL2 - u_L2) / (sL2 - sStar2 + eps_denom)
            ustar_rho = rho_L2 * coeff
            ustar_rhou = ustar_rho * sStar2
            ustar_rhov = ustar_rho * v_L2
            ustar_rhow = ustar_rho * w_L2
            ustar_E = ustar_rho * (EL2 / rho_L2 + (sStar2 - u_L2) * (sStar2 + p_L2 / (rho_L2 * (sL2 - u_L2) + eps_denom)))
            ustar_phi = ustar_rho * phi_L2
            fx_plus_rho = fl2_rho + sL2 * (ustar_rho - rho_L2)
            fx_plus_rhou = fl2_rhou + sL2 * (ustar_rhou - rho_L2 * u_L2)
            fx_plus_rhov = fl2_rhov + sL2 * (ustar_rhov - rho_L2 * v_L2)
            fx_plus_rhow = fl2_rhow + sL2 * (ustar_rhow - rho_L2 * w_L2)
            fx_plus_E = fl2_E + sL2 * (ustar_E - EL2)
            fx_plus_phi = fl2_phi + sL2 * (ustar_phi - rho_L2 * phi_L2)
        elif sStar2 <= 0.0 and 0.0 <= sR2:
            coeff = (sR2 - u_R2) / (sR2 - sStar2 + eps_denom)
            ustar_rho = rho_R2 * coeff
            ustar_rhou = ustar_rho * sStar2
            ustar_rhov = ustar_rho * v_R2
            ustar_rhow = ustar_rho * w_R2
            ustar_E = ustar_rho * (ER2 / rho_R2 + (sStar2 - u_R2) * (sStar2 + p_R2 / (rho_R2 * (sR2 - u_R2) + eps_denom)))
            ustar_phi = ustar_rho * phi_R2
            fx_plus_rho = fr2_rho + sR2 * (ustar_rho - rho_R2)
            fx_plus_rhou = fr2_rhou + sR2 * (ustar_rhou - rho_R2 * u_R2)
            fx_plus_rhov = fr2_rhov + sR2 * (ustar_rhov - rho_R2 * v_R2)
            fx_plus_rhow = fr2_rhow + sR2 * (ustar_rhow - rho_R2 * w_R2)
            fx_plus_E = fr2_E + sR2 * (ustar_E - ER2)
            fx_plus_phi = fr2_phi + sR2 * (ustar_phi - rho_R2 * phi_R2)
        elif 0.0 >= sR2:
            fx_plus_rho = fr2_rho
            fx_plus_rhou = fr2_rhou
            fx_plus_rhov = fr2_rhov
            fx_plus_rhow = fr2_rhow
            fx_plus_E = fr2_E
            fx_plus_phi = fr2_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i_next, j, k, -1.0,
                fx_plus_rhou, fx_plus_rhov, fx_plus_rhow, fx_plus_E, fx_plus_rho,
                beta * dt, inv_dx, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fx_plus_rhou = fx_plus_rhou * s_fc
                fx_plus_rhov = fx_plus_rhov * s_fc
                fx_plus_rhow = fx_plus_rhow * s_fc

    div_rho += (fx_plus_rho - fx_minus_rho) * inv_dx
    div_rhou += (fx_plus_rhou - fx_minus_rhou) * inv_dx
    div_rhov += (fx_plus_rhov - fx_minus_rhov) * inv_dx
    div_rhow += (fx_plus_rhow - fx_minus_rhow) * inv_dx
    div_E += (fx_plus_E - fx_minus_E) * inv_dx
    div_rho_phi += (fx_plus_phi - fx_minus_phi) * inv_dx

    # ----------------------------------------------------------------------- #
    # Y-Direction Flux Difference (MUSCL 2nd order)
    # ----------------------------------------------------------------------- #
    j_prev = wp.max(j - 1, 0)
    j_prev2 = wp.max(j - 2, 0)
    j_next = wp.min(j + 1, ny - 1)
    j_next2 = wp.min(j + 2, ny - 1)

    fy_minus_rho = 0.0
    fy_minus_rhou = 0.0
    fy_minus_rhov = 0.0
    fy_minus_rhow = 0.0
    fy_minus_E = 0.0
    fy_minus_phi = 0.0

    if j == 0 and bc_y_min == 1:
        # Reflective domain boundary at y_min
        wall_f = compute_slip_wall_flux_left_solid(0.0, v[i, 0, k], rho[i, 0, k], p[i, 0, k], c_sound[i, 0, k], p_floor)
        fy_minus_rhov = wall_f[0]
        fy_minus_E = wall_f[1]
        wall_fy_m_rhov = wall_f[0]
    elif j == 0 and bc_y_min == 0:
        # Transmissive outflow-only domain boundary at y_min
        p_b = p[i, 0, k]
        v_b = v[i, 0, k]
        if v_b < 0.0:
            rho_b = rho[i, 0, k]
            e_b = e_int[i, 0, k]
            E_b = rho_b * (e_b + 0.5 * (u[i, 0, k] * u[i, 0, k] + v_b * v_b + w[i, 0, k] * w[i, 0, k]))
            fy_minus_rho = rho_b * v_b
            fy_minus_rhou = rho_b * v_b * u[i, 0, k]
            fy_minus_rhov = rho_b * v_b * v_b + p_b
            fy_minus_rhow = rho_b * v_b * w[i, 0, k]
            fy_minus_E = (E_b + p_b) * v_b
            fy_minus_phi = rho_b * v_b * phi_he[i, 0, k]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * (-v_b) * area_y)
        else:
            fy_minus_rhov = p_b
    elif j > 0 and solid_mask[i, j - 1, k] == wp.int8(1):
        # Moving slip-wall at left solid face
        vw_y = solid_vel[i, j - 1, k][1]
        wall_f = compute_slip_wall_flux_left_solid(vw_y, v[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_y
        if e_flux < 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * (-e_flux) * (1.0 - s_cell) * area_y * dt)
            p_wall = p_wall * s_cell
        fy_minus_rhov = p_wall
        fy_minus_E = p_wall * vw_y
        wall_fy_m_rhov = p_wall
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i, j - 1, k, wp.vec3(0.0, -delta_p * area_y, 0.0))
    else:
        # MUSCL reconstruction in Y at face (j - 1/2) with obstacle boundary fallback
        d_L_yprev = float(1 - int(solid_mask[i, j_prev2, k]))
        d_R_ynext = float(1 - int(solid_mask[i, j_next, k]))

        s_rho_yL = mc_limiter(d_L_yprev * (rho[i, j_prev, k] - rho[i, j_prev2, k]), rho[i, j, k] - rho[i, j_prev, k])
        s_rho_yR = mc_limiter(rho[i, j, k] - rho[i, j_prev, k], d_R_ynext * (rho[i, j_next, k] - rho[i, j, k]))
        rho_yL = wp.max(rho[i, j_prev, k] + 0.5 * s_rho_yL, rho_floor)
        rho_yR = wp.max(rho[i, j, k] - 0.5 * s_rho_yR, rho_floor)

        s_u_yL = mc_limiter(d_L_yprev * (u[i, j_prev, k] - u[i, j_prev2, k]), u[i, j, k] - u[i, j_prev, k])
        s_u_yR = mc_limiter(u[i, j, k] - u[i, j_prev, k], d_R_ynext * (u[i, j_next, k] - u[i, j, k]))
        u_yL = u[i, j_prev, k] + 0.5 * s_u_yL
        u_yR = u[i, j, k] - 0.5 * s_u_yR

        s_v_yL = mc_limiter(d_L_yprev * (v[i, j_prev, k] - v[i, j_prev2, k]), v[i, j, k] - v[i, j_prev, k])
        s_v_yR = mc_limiter(v[i, j, k] - v[i, j_prev, k], d_R_ynext * (v[i, j_next, k] - v[i, j, k]))
        v_yL = v[i, j_prev, k] + 0.5 * s_v_yL
        v_yR = v[i, j, k] - 0.5 * s_v_yR

        s_w_yL = mc_limiter(d_L_yprev * (w[i, j_prev, k] - w[i, j_prev2, k]), w[i, j, k] - w[i, j_prev, k])
        s_w_yR = mc_limiter(w[i, j, k] - w[i, j_prev, k], d_R_ynext * (w[i, j_next, k] - w[i, j, k]))
        w_yL = w[i, j_prev, k] + 0.5 * s_w_yL
        w_yR = w[i, j, k] - 0.5 * s_w_yR

        s_p_yL = mc_limiter(d_L_yprev * (p[i, j_prev, k] - p[i, j_prev2, k]), p[i, j, k] - p[i, j_prev, k])
        s_p_yR = mc_limiter(p[i, j, k] - p[i, j_prev, k], d_R_ynext * (p[i, j_next, k] - p[i, j, k]))
        p_yL = wp.max(p[i, j_prev, k] + 0.5 * s_p_yL, p_floor)
        p_yR = wp.max(p[i, j, k] - 0.5 * s_p_yR, p_floor)

        s_phi_yL = mc_limiter(d_L_yprev * (phi_he[i, j_prev, k] - phi_he[i, j_prev2, k]), phi_he[i, j, k] - phi_he[i, j_prev, k])
        s_phi_yR = mc_limiter(phi_he[i, j, k] - phi_he[i, j_prev, k], d_R_ynext * (phi_he[i, j_next, k] - phi_he[i, j, k]))
        phi_yL = wp.clamp(phi_he[i, j_prev, k] + 0.5 * s_phi_yL, 0.0, 1.0)
        phi_yR = wp.clamp(phi_he[i, j, k] - 0.5 * s_phi_yR, 0.0, 1.0)

        lam_yL = burn_frac[i, j_prev, k]
        lam_yR = burn_frac[i, j, k]
        e_yL = mixture_internal_energy(rho_yL, p_yL, phi_yL, lam_yL, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_yR = mixture_internal_energy(rho_yR, p_yR, phi_yR, lam_yR, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        cyL_sq = mixture_sound_speed_sq(rho_yL, p_yL, e_yL, phi_yL, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cyR_sq = mixture_sound_speed_sq(rho_yR, p_yR, e_yR, phi_yR, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cyL = wp.sqrt(wp.max(cyL_sq, 1.0e-8))
        cyR = wp.sqrt(wp.max(cyR_sq, 1.0e-8))

        syL = wp.min(v_yL - cyL, v_yR - cyR)
        syR = wp.max(v_yL + cyL, v_yR + cyR)
        denom_y = rho_yL * (syL - v_yL) - rho_yR * (syR - v_yR)
        syStar = (p_yR - p_yL + rho_yL * v_yL * (syL - v_yL) - rho_yR * v_yR * (syR - v_yR)) / (denom_y + eps_denom)

        EyL = rho_yL * (e_yL + 0.5 * (u_yL * u_yL + v_yL * v_yL + w_yL * w_yL))
        EyR = rho_yR * (e_yR + 0.5 * (u_yR * u_yR + v_yR * v_yR + w_yR * w_yR))

        fly_rho = rho_yL * v_yL
        fly_rhou = rho_yL * v_yL * u_yL
        fly_rhov = rho_yL * v_yL * v_yL + p_yL
        fly_rhow = rho_yL * v_yL * w_yL
        fly_E = (EyL + p_yL) * v_yL
        fly_phi = rho_yL * v_yL * phi_yL

        fry_rho = rho_yR * v_yR
        fry_rhou = rho_yR * v_yR * u_yR
        fry_rhov = rho_yR * v_yR * v_yR + p_yR
        fry_rhow = rho_yR * v_yR * w_yR
        fry_E = (EyR + p_yR) * v_yR
        fry_phi = rho_yR * v_yR * phi_yR

        fy_minus_rho = fly_rho
        fy_minus_rhou = fly_rhou
        fy_minus_rhov = fly_rhov
        fy_minus_rhow = fly_rhow
        fy_minus_E = fly_E
        fy_minus_phi = fly_phi

        if syL <= 0.0 and 0.0 <= syStar:
            c = (syL - v_yL) / (syL - syStar + eps_denom)
            urho = rho_yL * c
            fy_minus_rho = fly_rho + syL * (urho - rho_yL)
            fy_minus_rhou = fly_rhou + syL * (urho * u_yL - rho_yL * u_yL)
            fy_minus_rhov = fly_rhov + syL * (urho * syStar - rho_yL * v_yL)
            fy_minus_rhow = fly_rhow + syL * (urho * w_yL - rho_yL * w_yL)
            fy_minus_E = fly_E + syL * (urho * (EyL / rho_yL + (syStar - v_yL) * (syStar + p_yL / (rho_yL * (syL - v_yL) + eps_denom))) - EyL)
            fy_minus_phi = fly_phi + syL * (urho * phi_yL - rho_yL * phi_yL)
        elif syStar <= 0.0 and 0.0 <= syR:
            c = (syR - v_yR) / (syR - syStar + eps_denom)
            urho = rho_yR * c
            fy_minus_rho = fry_rho + syR * (urho - rho_yR)
            fy_minus_rhou = fry_rhou + syR * (urho * u_yR - rho_yR * u_yR)
            fy_minus_rhov = fry_rhov + syR * (urho * syStar - rho_yR * v_yR)
            fy_minus_rhow = fry_rhow + syR * (urho * w_yR - rho_yR * w_yR)
            fy_minus_E = fry_E + syR * (urho * (EyR / rho_yR + (syStar - v_yR) * (syStar + p_yR / (rho_yR * (syR - v_yR) + eps_denom))) - EyR)
            fy_minus_phi = fry_phi + syR * (urho * phi_yR - rho_yR * phi_yR)
        elif 0.0 >= syR:
            fy_minus_rho = fry_rho
            fy_minus_rhou = fry_rhou
            fy_minus_rhov = fry_rhov
            fy_minus_rhow = fry_rhow
            fy_minus_E = fry_E
            fy_minus_phi = fry_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i, j_prev, k, 1.0,
                fy_minus_rhou, fy_minus_rhov, fy_minus_rhow, fy_minus_E, fy_minus_rho,
                beta * dt, inv_dy, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fy_minus_rhou = fy_minus_rhou * s_fc
                fy_minus_rhov = fy_minus_rhov * s_fc
                fy_minus_rhow = fy_minus_rhow * s_fc

    # Face j + 1/2
    fy_plus_rho = 0.0
    fy_plus_rhou = 0.0
    fy_plus_rhov = 0.0
    fy_plus_rhow = 0.0
    fy_plus_E = 0.0
    fy_plus_phi = 0.0

    if j == ny - 1 and bc_y_max == 1:
        # Reflective domain boundary at y_max
        wall_f = compute_slip_wall_flux_right_solid(0.0, v[i, ny - 1, k], rho[i, ny - 1, k], p[i, ny - 1, k], c_sound[i, ny - 1, k], p_floor)
        fy_plus_rhov = wall_f[0]
        fy_plus_E = wall_f[1]
        wall_fy_p_rhov = wall_f[0]
    elif j == ny - 1 and bc_y_max == 0:
        # Transmissive outflow-only domain boundary at y_max
        p_b = p[i, ny - 1, k]
        v_b = v[i, ny - 1, k]
        if v_b > 0.0:
            rho_b = rho[i, ny - 1, k]
            e_b = e_int[i, ny - 1, k]
            E_b = rho_b * (e_b + 0.5 * (u[i, ny - 1, k] * u[i, ny - 1, k] + v_b * v_b + w[i, ny - 1, k] * w[i, ny - 1, k]))
            fy_plus_rho = rho_b * v_b
            fy_plus_rhou = rho_b * v_b * u[i, ny - 1, k]
            fy_plus_rhov = rho_b * v_b * v_b + p_b
            fy_plus_rhow = rho_b * v_b * w[i, ny - 1, k]
            fy_plus_E = (E_b + p_b) * v_b
            fy_plus_phi = rho_b * v_b * phi_he[i, ny - 1, k]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * v_b * area_y)
        else:
            fy_plus_rhov = p_b
    elif j < ny - 1 and solid_mask[i, j + 1, k] == wp.int8(1):
        vw_y = solid_vel[i, j + 1, k][1]
        wall_f = compute_slip_wall_flux_right_solid(vw_y, v[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_y
        if e_flux > 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * e_flux * (1.0 - s_cell) * area_y * dt)
            p_wall = p_wall * s_cell
        fy_plus_rhov = p_wall
        fy_plus_E = p_wall * vw_y
        wall_fy_p_rhov = p_wall
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i, j + 1, k, wp.vec3(0.0, delta_p * area_y, 0.0))
    else:
        # MUSCL reconstruction in Y at face (j + 1/2) with obstacle boundary fallback
        d_L_yprev2 = float(1 - int(solid_mask[i, j_prev, k]))
        d_R_ynext2 = float(1 - int(solid_mask[i, j_next2, k]))

        s_rho_yL2 = mc_limiter(d_L_yprev2 * (rho[i, j, k] - rho[i, j_prev, k]), rho[i, j_next, k] - rho[i, j, k])
        s_rho_yR2 = mc_limiter(rho[i, j_next, k] - rho[i, j, k], d_R_ynext2 * (rho[i, j_next2, k] - rho[i, j_next, k]))
        rho_yL2 = wp.max(rho[i, j, k] + 0.5 * s_rho_yL2, rho_floor)
        rho_yR2 = wp.max(rho[i, j_next, k] - 0.5 * s_rho_yR2, rho_floor)

        s_u_yL2 = mc_limiter(d_L_yprev2 * (u[i, j, k] - u[i, j_prev, k]), u[i, j_next, k] - u[i, j, k])
        s_u_yR2 = mc_limiter(u[i, j_next, k] - u[i, j, k], d_R_ynext2 * (u[i, j_next2, k] - u[i, j_next, k]))
        u_yL2 = u[i, j, k] + 0.5 * s_u_yL2
        u_yR2 = u[i, j_next, k] - 0.5 * s_u_yR2

        s_v_yL2 = mc_limiter(d_L_yprev2 * (v[i, j, k] - v[i, j_prev, k]), v[i, j_next, k] - v[i, j, k])
        s_v_yR2 = mc_limiter(v[i, j_next, k] - v[i, j, k], d_R_ynext2 * (v[i, j_next2, k] - v[i, j_next, k]))
        v_yL2 = v[i, j, k] + 0.5 * s_v_yL2
        v_yR2 = v[i, j_next, k] - 0.5 * s_v_yR2

        s_w_yL2 = mc_limiter(d_L_yprev2 * (w[i, j, k] - w[i, j_prev, k]), w[i, j_next, k] - w[i, j, k])
        s_w_yR2 = mc_limiter(w[i, j_next, k] - w[i, j, k], d_R_ynext2 * (w[i, j_next2, k] - w[i, j_next, k]))
        w_yL2 = w[i, j, k] + 0.5 * s_w_yL2
        w_yR2 = w[i, j_next, k] - 0.5 * s_w_yR2

        s_p_yL2 = mc_limiter(d_L_yprev2 * (p[i, j, k] - p[i, j_prev, k]), p[i, j_next, k] - p[i, j, k])
        s_p_yR2 = mc_limiter(p[i, j_next, k] - p[i, j, k], d_R_ynext2 * (p[i, j_next2, k] - p[i, j_next, k]))
        p_yL2 = wp.max(p[i, j, k] + 0.5 * s_p_yL2, p_floor)
        p_yR2 = wp.max(p[i, j_next, k] - 0.5 * s_p_yR2, p_floor)

        s_phi_yL2 = mc_limiter(d_L_yprev2 * (phi_he[i, j, k] - phi_he[i, j_prev, k]), phi_he[i, j_next, k] - phi_he[i, j, k])
        s_phi_yR2 = mc_limiter(phi_he[i, j_next, k] - phi_he[i, j, k], d_R_ynext2 * (phi_he[i, j_next2, k] - phi_he[i, j_next, k]))
        phi_yL2 = wp.clamp(phi_he[i, j, k] + 0.5 * s_phi_yL2, 0.0, 1.0)
        phi_yR2 = wp.clamp(phi_he[i, j_next, k] - 0.5 * s_phi_yR2, 0.0, 1.0)

        lam_yL2 = burn_frac[i, j, k]
        lam_yR2 = burn_frac[i, j_next, k]
        e_yL2 = mixture_internal_energy(rho_yL2, p_yL2, phi_yL2, lam_yL2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_yR2 = mixture_internal_energy(rho_yR2, p_yR2, phi_yR2, lam_yR2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        cyL2_sq = mixture_sound_speed_sq(rho_yL2, p_yL2, e_yL2, phi_yL2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cyR2_sq = mixture_sound_speed_sq(rho_yR2, p_yR2, e_yR2, phi_yR2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        cyL2 = wp.sqrt(wp.max(cyL2_sq, 1.0e-8))
        cyR2 = wp.sqrt(wp.max(cyR2_sq, 1.0e-8))

        syL2 = wp.min(v_yL2 - cyL2, v_yR2 - cyR2)
        syR2 = wp.max(v_yL2 + cyL2, v_yR2 + cyR2)
        denom_y2 = rho_yL2 * (syL2 - v_yL2) - rho_yR2 * (syR2 - v_yR2)
        syStar2 = (p_yR2 - p_yL2 + rho_yL2 * v_yL2 * (syL2 - v_yL2) - rho_yR2 * v_yR2 * (syR2 - v_yR2)) / (denom_y2 + eps_denom)

        EyL2 = rho_yL2 * (e_yL2 + 0.5 * (u_yL2 * u_yL2 + v_yL2 * v_yL2 + w_yL2 * w_yL2))
        EyR2 = rho_yR2 * (e_yR2 + 0.5 * (u_yR2 * u_yR2 + v_yR2 * v_yR2 + w_yR2 * w_yR2))

        fly2_rho = rho_yL2 * v_yL2
        fly2_rhou = rho_yL2 * v_yL2 * u_yL2
        fly2_rhov = rho_yL2 * v_yL2 * v_yL2 + p_yL2
        fly2_rhow = rho_yL2 * v_yL2 * w_yL2
        fly2_E = (EyL2 + p_yL2) * v_yL2
        fly2_phi = rho_yL2 * v_yL2 * phi_yL2

        fry2_rho = rho_yR2 * v_yR2
        fry2_rhou = rho_yR2 * v_yR2 * u_yR2
        fry2_rhov = rho_yR2 * v_yR2 * v_yR2 + p_yR2
        fry2_rhow = rho_yR2 * v_yR2 * w_yR2
        fry2_E = (EyR2 + p_yR2) * v_yR2
        fry2_phi = rho_yR2 * v_yR2 * phi_yR2

        fy_plus_rho = fly2_rho
        fy_plus_rhou = fly2_rhou
        fy_plus_rhov = fly2_rhov
        fy_plus_rhow = fly2_rhow
        fy_plus_E = fly2_E
        fy_plus_phi = fly2_phi

        if syL2 <= 0.0 and 0.0 <= syStar2:
            c = (syL2 - v_yL2) / (syL2 - syStar2 + eps_denom)
            urho = rho_yL2 * c
            fy_plus_rho = fly2_rho + syL2 * (urho - rho_yL2)
            fy_plus_rhou = fly2_rhou + syL2 * (urho * u_yL2 - rho_yL2 * u_yL2)
            fy_plus_rhov = fly2_rhov + syL2 * (urho * syStar2 - rho_yL2 * v_yL2)
            fy_plus_rhow = fly2_rhow + syL2 * (urho * w_yL2 - rho_yL2 * w_yL2)
            fy_plus_E = fly2_E + syL2 * (urho * (EyL2 / rho_yL2 + (syStar2 - v_yL2) * (syStar2 + p_yL2 / (rho_yL2 * (syL2 - v_yL2) + eps_denom))) - EyL2)
            fy_plus_phi = fly2_phi + syL2 * (urho * phi_yL2 - rho_yL2 * phi_yL2)
        elif syStar2 <= 0.0 and 0.0 <= syR2:
            c = (syR2 - v_yR2) / (syR2 - syStar2 + eps_denom)
            urho = rho_yR2 * c
            fy_plus_rho = fry2_rho + syR2 * (urho - rho_yR2)
            fy_plus_rhou = fry2_rhou + syR2 * (urho * u_yR2 - rho_yR2 * u_yR2)
            fy_plus_rhov = fry2_rhov + syR2 * (urho * syStar2 - rho_yR2 * v_yR2)
            fy_plus_rhow = fry2_rhow + syR2 * (urho * w_yR2 - rho_yR2 * w_yR2)
            fy_plus_E = fry2_E + syR2 * (urho * (EyR2 / rho_yR2 + (syStar2 - v_yR2) * (syStar2 + p_yR2 / (rho_yR2 * (syR2 - v_yR2) + eps_denom))) - EyR2)
            fy_plus_phi = fry2_phi + syR2 * (urho * phi_yR2 - rho_yR2 * phi_yR2)
        elif 0.0 >= syR2:
            fy_plus_rho = fry2_rho
            fy_plus_rhou = fry2_rhou
            fy_plus_rhov = fry2_rhov
            fy_plus_rhow = fry2_rhow
            fy_plus_E = fry2_E
            fy_plus_phi = fry2_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i, j_next, k, -1.0,
                fy_plus_rhou, fy_plus_rhov, fy_plus_rhow, fy_plus_E, fy_plus_rho,
                beta * dt, inv_dy, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fy_plus_rhou = fy_plus_rhou * s_fc
                fy_plus_rhov = fy_plus_rhov * s_fc
                fy_plus_rhow = fy_plus_rhow * s_fc

    div_rho += (fy_plus_rho - fy_minus_rho) * inv_dy
    div_rhou += (fy_plus_rhou - fy_minus_rhou) * inv_dy
    div_rhov += (fy_plus_rhov - fy_minus_rhov) * inv_dy
    div_rhow += (fy_plus_rhow - fy_minus_rhow) * inv_dy
    div_E += (fy_plus_E - fy_minus_E) * inv_dy
    div_rho_phi += (fy_plus_phi - fy_minus_phi) * inv_dy

    # ----------------------------------------------------------------------- #
    # Z-Direction Flux Difference (MUSCL 2nd order)
    # ----------------------------------------------------------------------- #
    k_prev = wp.max(k - 1, 0)
    k_prev2 = wp.max(k - 2, 0)
    k_next = wp.min(k + 1, nz - 1)
    k_next2 = wp.min(k + 2, nz - 1)

    fz_minus_rho = 0.0
    fz_minus_rhou = 0.0
    fz_minus_rhov = 0.0
    fz_minus_rhow = 0.0
    fz_minus_E = 0.0
    fz_minus_phi = 0.0

    if k == 0 and bc_z_min == 1:
        # Reflective domain boundary at z_min
        wall_f = compute_slip_wall_flux_left_solid(0.0, w[i, j, 0], rho[i, j, 0], p[i, j, 0], c_sound[i, j, 0], p_floor)
        fz_minus_rhow = wall_f[0]
        fz_minus_E = wall_f[1]
        wall_fz_m_rhow = wall_f[0]
    elif k == 0 and bc_z_min == 0:
        # Transmissive outflow-only domain boundary at z_min
        p_b = p[i, j, 0]
        w_b = w[i, j, 0]
        if w_b < 0.0:
            rho_b = rho[i, j, 0]
            e_b = e_int[i, j, 0]
            E_b = rho_b * (e_b + 0.5 * (u[i, j, 0] * u[i, j, 0] + v[i, j, 0] * v[i, j, 0] + w_b * w_b))
            fz_minus_rho = rho_b * w_b
            fz_minus_rhou = rho_b * w_b * u[i, j, 0]
            fz_minus_rhov = rho_b * w_b * v[i, j, 0]
            fz_minus_rhow = rho_b * w_b * w_b + p_b
            fz_minus_E = (E_b + p_b) * w_b
            fz_minus_phi = rho_b * w_b * phi_he[i, j, 0]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * (-w_b) * area_z)
        else:
            fz_minus_rhow = p_b
    elif k > 0 and solid_mask[i, j, k - 1] == wp.int8(1):
        # Moving slip-wall at left solid face
        vw_z = solid_vel[i, j, k - 1][2]
        wall_f = compute_slip_wall_flux_left_solid(vw_z, w[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_z
        if e_flux < 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * (-e_flux) * (1.0 - s_cell) * area_z * dt)
            p_wall = p_wall * s_cell
        fz_minus_rhow = p_wall
        fz_minus_E = p_wall * vw_z
        wall_fz_m_rhow = p_wall
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i, j, k - 1, wp.vec3(0.0, 0.0, -delta_p * area_z))
    else:
        # MUSCL reconstruction in Z at face (k - 1/2) with obstacle boundary fallback
        d_L_zprev = float(1 - int(solid_mask[i, j, k_prev2]))
        d_R_znext = float(1 - int(solid_mask[i, j, k_next]))

        s_rho_zL = mc_limiter(d_L_zprev * (rho[i, j, k_prev] - rho[i, j, k_prev2]), rho[i, j, k] - rho[i, j, k_prev])
        s_rho_zR = mc_limiter(rho[i, j, k] - rho[i, j, k_prev], d_R_znext * (rho[i, j, k_next] - rho[i, j, k]))
        rho_zL = wp.max(rho[i, j, k_prev] + 0.5 * s_rho_zL, rho_floor)
        rho_zR = wp.max(rho[i, j, k] - 0.5 * s_rho_zR, rho_floor)

        s_u_zL = mc_limiter(d_L_zprev * (u[i, j, k_prev] - u[i, j, k_prev2]), u[i, j, k] - u[i, j, k_prev])
        s_u_zR = mc_limiter(u[i, j, k] - u[i, j, k_prev], d_R_znext * (u[i, j, k_next] - u[i, j, k]))
        u_zL = u[i, j, k_prev] + 0.5 * s_u_zL
        u_zR = u[i, j, k] - 0.5 * s_u_zR

        s_v_zL = mc_limiter(d_L_zprev * (v[i, j, k_prev] - v[i, j, k_prev2]), v[i, j, k] - v[i, j, k_prev])
        s_v_zR = mc_limiter(v[i, j, k] - v[i, j, k_prev], d_R_znext * (v[i, j, k_next] - v[i, j, k]))
        v_zL = v[i, j, k_prev] + 0.5 * s_v_zL
        v_zR = v[i, j, k] - 0.5 * s_v_zR

        s_w_zL = mc_limiter(d_L_zprev * (w[i, j, k_prev] - w[i, j, k_prev2]), w[i, j, k] - w[i, j, k_prev])
        s_w_zR = mc_limiter(w[i, j, k] - w[i, j, k_prev], d_R_znext * (w[i, j, k_next] - w[i, j, k]))
        w_zL = w[i, j, k_prev] + 0.5 * s_w_zL
        w_zR = w[i, j, k] - 0.5 * s_w_zR

        s_p_zL = mc_limiter(d_L_zprev * (p[i, j, k_prev] - p[i, j, k_prev2]), p[i, j, k] - p[i, j, k_prev])
        s_p_zR = mc_limiter(p[i, j, k] - p[i, j, k_prev], d_R_znext * (p[i, j, k_next] - p[i, j, k]))
        p_zL = wp.max(p[i, j, k_prev] + 0.5 * s_p_zL, p_floor)
        p_zR = wp.max(p[i, j, k] - 0.5 * s_p_zR, p_floor)

        s_phi_zL = mc_limiter(d_L_zprev * (phi_he[i, j, k_prev] - phi_he[i, j, k_prev2]), phi_he[i, j, k] - phi_he[i, j, k_prev])
        s_phi_zR = mc_limiter(phi_he[i, j, k] - phi_he[i, j, k_prev], d_R_znext * (phi_he[i, j, k_next] - phi_he[i, j, k]))
        phi_zL = wp.clamp(phi_he[i, j, k_prev] + 0.5 * s_phi_zL, 0.0, 1.0)
        phi_zR = wp.clamp(phi_he[i, j, k] - 0.5 * s_phi_zR, 0.0, 1.0)

        lam_zL = burn_frac[i, j, k_prev]
        lam_zR = burn_frac[i, j, k]
        e_zL = mixture_internal_energy(rho_zL, p_zL, phi_zL, lam_zL, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_zR = mixture_internal_energy(rho_zR, p_zR, phi_zR, lam_zR, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        czL_sq = mixture_sound_speed_sq(rho_zL, p_zL, e_zL, phi_zL, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        czR_sq = mixture_sound_speed_sq(rho_zR, p_zR, e_zR, phi_zR, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        czL = wp.sqrt(wp.max(czL_sq, 1.0e-8))
        czR = wp.sqrt(wp.max(czR_sq, 1.0e-8))

        szL = wp.min(w_zL - czL, w_zR - czR)
        szR = wp.max(w_zL + czL, w_zR + czR)
        denom_z = rho_zL * (szL - w_zL) - rho_zR * (szR - w_zR)
        szStar = (p_zR - p_zL + rho_zL * w_zL * (szL - w_zL) - rho_zR * w_zR * (szR - w_zR)) / (denom_z + eps_denom)

        EzL = rho_zL * (e_zL + 0.5 * (u_zL * u_zL + v_zL * v_zL + w_zL * w_zL))
        EzR = rho_zR * (e_zR + 0.5 * (u_zR * u_zR + v_zR * v_zR + w_zR * w_zR))

        flz_rho = rho_zL * w_zL
        flz_rhou = rho_zL * w_zL * u_zL
        flz_rhov = rho_zL * w_zL * v_zL
        flz_rhow = rho_zL * w_zL * w_zL + p_zL
        flz_E = (EzL + p_zL) * w_zL
        flz_phi = rho_zL * w_zL * phi_zL

        frz_rho = rho_zR * w_zR
        frz_rhou = rho_zR * w_zR * u_zR
        frz_rhov = rho_zR * w_zR * v_zR
        frz_rhow = rho_zR * w_zR * w_zR + p_zR
        frz_E = (EzR + p_zR) * w_zR
        frz_phi = rho_zR * w_zR * phi_zR

        fz_minus_rho = flz_rho
        fz_minus_rhou = flz_rhou
        fz_minus_rhov = flz_rhov
        fz_minus_rhow = flz_rhow
        fz_minus_E = flz_E
        fz_minus_phi = flz_phi

        if szL <= 0.0 and 0.0 <= szStar:
            c = (szL - w_zL) / (szL - szStar + eps_denom)
            urho = rho_zL * c
            fz_minus_rho = flz_rho + szL * (urho - rho_zL)
            fz_minus_rhou = flz_rhou + szL * (urho * u_zL - rho_zL * u_zL)
            fz_minus_rhov = flz_rhov + szL * (urho * v_zL - rho_zL * v_zL)
            fz_minus_rhow = flz_rhow + szL * (urho * szStar - rho_zL * w_zL)
            fz_minus_E = flz_E + szL * (urho * (EzL / rho_zL + (szStar - w_zL) * (szStar + p_zL / (rho_zL * (szL - w_zL) + eps_denom))) - EzL)
            fz_minus_phi = flz_phi + szL * (urho * phi_zL - rho_zL * phi_zL)
        elif szStar <= 0.0 and 0.0 <= szR:
            c = (szR - w_zR) / (szR - szStar + eps_denom)
            urho = rho_zR * c
            fz_minus_rho = frz_rho + szR * (urho - rho_zR)
            fz_minus_rhou = frz_rhou + szR * (urho * u_zR - rho_zR * u_zR)
            fz_minus_rhov = frz_rhov + szR * (urho * v_zR - rho_zR * v_zR)
            fz_minus_rhow = frz_rhow + szR * (urho * szStar - rho_zR * w_zR)
            fz_minus_E = frz_E + szR * (urho * (EzR / rho_zR + (szStar - w_zR) * (szStar + p_zR / (rho_zR * (szR - w_zR) + eps_denom))) - EzR)
            fz_minus_phi = frz_phi + szR * (urho * phi_zR - rho_zR * phi_zR)
        elif 0.0 >= szR:
            fz_minus_rho = frz_rho
            fz_minus_rhou = frz_rhou
            fz_minus_rhov = frz_rhov
            fz_minus_rhow = frz_rhow
            fz_minus_E = frz_E
            fz_minus_phi = frz_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i, j, k_prev, 1.0,
                fz_minus_rhou, fz_minus_rhov, fz_minus_rhow, fz_minus_E, fz_minus_rho,
                beta * dt, inv_dz, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fz_minus_rhou = fz_minus_rhou * s_fc
                fz_minus_rhov = fz_minus_rhov * s_fc
                fz_minus_rhow = fz_minus_rhow * s_fc

    # Face k + 1/2
    fz_plus_rho = 0.0
    fz_plus_rhou = 0.0
    fz_plus_rhov = 0.0
    fz_plus_rhow = 0.0
    fz_plus_E = 0.0
    fz_plus_phi = 0.0

    if k == nz - 1 and bc_z_max == 1:
        # Reflective domain boundary at z_max
        wall_f = compute_slip_wall_flux_right_solid(0.0, w[i, j, nz - 1], rho[i, j, nz - 1], p[i, j, nz - 1], c_sound[i, j, nz - 1], p_floor)
        fz_plus_rhow = wall_f[0]
        fz_plus_E = wall_f[1]
        wall_fz_p_rhow = wall_f[0]
    elif k == nz - 1 and bc_z_max == 0:
        # Transmissive outflow-only domain boundary at z_max
        p_b = p[i, j, nz - 1]
        w_b = w[i, j, nz - 1]
        if w_b > 0.0:
            rho_b = rho[i, j, nz - 1]
            e_b = e_int[i, j, nz - 1]
            E_b = rho_b * (e_b + 0.5 * (u[i, j, nz - 1] * u[i, j, nz - 1] + v[i, j, nz - 1] * v[i, j, nz - 1] + w_b * w_b))
            fz_plus_rho = rho_b * w_b
            fz_plus_rhou = rho_b * w_b * u[i, j, nz - 1]
            fz_plus_rhov = rho_b * w_b * v[i, j, nz - 1]
            fz_plus_rhow = rho_b * w_b * w_b + p_b
            fz_plus_E = (E_b + p_b) * w_b
            fz_plus_phi = rho_b * w_b * phi_he[i, j, nz - 1]
            wp.atomic_add(outflow_power, 0, (E_b + p_b) * w_b * area_z)
        else:
            fz_plus_rhow = p_b
    elif k < nz - 1 and solid_mask[i, j, k + 1] == wp.int8(1):
        vw_z = solid_vel[i, j, k + 1][2]
        wall_f = compute_slip_wall_flux_right_solid(vw_z, w[i, j, k], rho[i, j, k], p[i, j, k], c_sound[i, j, k], p_floor)
        p_wall = wall_f[0]
        e_flux = p_wall * vw_z
        if e_flux > 0.0 and s_cell < 1.0:
            wp.atomic_add(clamp_stats, 4, 1.0)
            wp.atomic_add(clamp_stats, 5, 0.5 * e_flux * (1.0 - s_cell) * area_z * dt)
            p_wall = p_wall * s_cell
        fz_plus_rhow = p_wall
        fz_plus_E = p_wall * vw_z
        wall_fz_p_rhow = p_wall
        delta_p = p_wall - p_air
        wp.atomic_add(solid_force, i, j, k + 1, wp.vec3(0.0, 0.0, delta_p * area_z))
    else:
        # MUSCL reconstruction in Z at face (k + 1/2) with obstacle boundary fallback
        d_L_zprev2 = float(1 - int(solid_mask[i, j, k_prev]))
        d_R_znext2 = float(1 - int(solid_mask[i, j, k_next2]))

        s_rho_zL2 = mc_limiter(d_L_zprev2 * (rho[i, j, k] - rho[i, j, k_prev]), rho[i, j, k_next] - rho[i, j, k])
        s_rho_zR2 = mc_limiter(rho[i, j, k_next] - rho[i, j, k], d_R_znext2 * (rho[i, j, k_next2] - rho[i, j, k_next]))
        rho_zL2 = wp.max(rho[i, j, k] + 0.5 * s_rho_zL2, rho_floor)
        rho_zR2 = wp.max(rho[i, j, k_next] - 0.5 * s_rho_zR2, rho_floor)

        s_u_zL2 = mc_limiter(d_L_zprev2 * (u[i, j, k] - u[i, j, k_prev]), u[i, j, k_next] - u[i, j, k])
        s_u_zR2 = mc_limiter(u[i, j, k_next] - u[i, j, k], d_R_znext2 * (u[i, j, k_next2] - u[i, j, k_next]))
        u_zL2 = u[i, j, k] + 0.5 * s_u_zL2
        u_zR2 = u[i, j, k_next] - 0.5 * s_u_zR2

        s_v_zL2 = mc_limiter(d_L_zprev2 * (v[i, j, k] - v[i, j, k_prev]), v[i, j, k_next] - v[i, j, k])
        s_v_zR2 = mc_limiter(v[i, j, k_next] - v[i, j, k], d_R_znext2 * (v[i, j, k_next2] - v[i, j, k_next]))
        v_zL2 = v[i, j, k] + 0.5 * s_v_zL2
        v_zR2 = v[i, j, k_next] - 0.5 * s_v_zR2

        s_w_zL2 = mc_limiter(d_L_zprev2 * (w[i, j, k] - w[i, j, k_prev]), w[i, j, k_next] - w[i, j, k])
        s_w_zR2 = mc_limiter(w[i, j, k_next] - w[i, j, k], d_R_znext2 * (w[i, j, k_next2] - w[i, j, k_next]))
        w_zL2 = w[i, j, k] + 0.5 * s_w_zL2
        w_zR2 = w[i, j, k_next] - 0.5 * s_w_zR2

        s_p_zL2 = mc_limiter(d_L_zprev2 * (p[i, j, k] - p[i, j, k_prev]), p[i, j, k_next] - p[i, j, k])
        s_p_zR2 = mc_limiter(p[i, j, k_next] - p[i, j, k], d_R_znext2 * (p[i, j, k_next2] - p[i, j, k_next]))
        p_zL2 = wp.max(p[i, j, k] + 0.5 * s_p_zL2, p_floor)
        p_zR2 = wp.max(p[i, j, k_next] - 0.5 * s_p_zR2, p_floor)

        s_phi_zL2 = mc_limiter(d_L_zprev2 * (phi_he[i, j, k] - phi_he[i, j, k_prev]), phi_he[i, j, k_next] - phi_he[i, j, k])
        s_phi_zR2 = mc_limiter(phi_he[i, j, k_next] - phi_he[i, j, k], d_R_znext2 * (phi_he[i, j, k_next2] - phi_he[i, j, k_next]))
        phi_zL2 = wp.clamp(phi_he[i, j, k] + 0.5 * s_phi_zL2, 0.0, 1.0)
        phi_zR2 = wp.clamp(phi_he[i, j, k_next] - 0.5 * s_phi_zR2, 0.0, 1.0)

        lam_zL2 = burn_frac[i, j, k]
        lam_zR2 = burn_frac[i, j, k_next]
        e_zL2 = mixture_internal_energy(rho_zL2, p_zL2, phi_zL2, lam_zL2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        e_zR2 = mixture_internal_energy(rho_zR2, p_zR2, phi_zR2, lam_zR2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, p0_unreacted, e0_unreacted, rho_floor)
        czL2_sq = mixture_sound_speed_sq(rho_zL2, p_zL2, e_zL2, phi_zL2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        czR2_sq = mixture_sound_speed_sq(rho_zR2, p_zR2, e_zR2, phi_zR2, gamma_air, he_rho0, jwl_A, jwl_B, jwl_R1, jwl_R2, jwl_omega, jwl_vmin, det_vel, rho_floor)
        czL2 = wp.sqrt(wp.max(czL2_sq, 1.0e-8))
        czR2 = wp.sqrt(wp.max(czR2_sq, 1.0e-8))

        szL2 = wp.min(w_zL2 - czL2, w_zR2 - czR2)
        szR2 = wp.max(w_zL2 + czL2, w_zR2 + czR2)
        denom_z2 = rho_zL2 * (szL2 - w_zL2) - rho_zR2 * (szR2 - w_zR2)
        szStar2 = (p_zR2 - p_zL2 + rho_zL2 * w_zL2 * (szL2 - w_zL2) - rho_zR2 * w_zR2 * (szR2 - w_zR2)) / (denom_z2 + eps_denom)

        EzL2 = rho_zL2 * (e_zL2 + 0.5 * (u_zL2 * u_zL2 + v_zL2 * v_zL2 + w_zL2 * w_zL2))
        EzR2 = rho_zR2 * (e_zR2 + 0.5 * (u_zR2 * u_zR2 + v_zR2 * v_zR2 + w_zR2 * w_zR2))

        flz2_rho = rho_zL2 * w_zL2
        flz2_rhou = rho_zL2 * w_zL2 * u_zL2
        flz2_rhov = rho_zL2 * w_zL2 * v_zL2
        flz2_rhow = rho_zL2 * w_zL2 * w_zL2 + p_zL2
        flz2_E = (EzL2 + p_zL2) * w_zL2
        flz2_phi = rho_zL2 * w_zL2 * phi_zL2

        frz2_rho = rho_zR2 * w_zR2
        frz2_rhou = rho_zR2 * w_zR2 * u_zR2
        frz2_rhov = rho_zR2 * w_zR2 * v_zR2
        frz2_rhow = rho_zR2 * w_zR2 * w_zR2 + p_zR2
        frz2_E = (EzR2 + p_zR2) * w_zR2
        frz2_phi = rho_zR2 * w_zR2 * phi_zR2

        fz_plus_rho = flz2_rho
        fz_plus_rhou = flz2_rhou
        fz_plus_rhov = flz2_rhov
        fz_plus_rhow = flz2_rhow
        fz_plus_E = flz2_E
        fz_plus_phi = flz2_phi

        if szL2 <= 0.0 and 0.0 <= szStar2:
            c = (szL2 - w_zL2) / (szL2 - szStar2 + eps_denom)
            urho = rho_zL2 * c
            fz_plus_rho = flz2_rho + szL2 * (urho - rho_zL2)
            fz_plus_rhou = flz2_rhou + szL2 * (urho * u_zL2 - rho_zL2 * u_zL2)
            fz_plus_rhov = flz2_rhov + szL2 * (urho * v_zL2 - rho_zL2 * v_zL2)
            fz_plus_rhow = flz2_rhow + szL2 * (urho * szStar2 - rho_zL2 * w_zL2)
            fz_plus_E = flz2_E + szL2 * (urho * (EzL2 / rho_zL2 + (szStar2 - w_zL2) * (szStar2 + p_zL2 / (rho_zL2 * (szL2 - w_zL2) + eps_denom))) - EzL2)
            fz_plus_phi = flz2_phi + szL2 * (urho * phi_zL2 - rho_zL2 * phi_zL2)
        elif szStar2 <= 0.0 and 0.0 <= szR2:
            c = (szR2 - w_zR2) / (szR2 - szStar2 + eps_denom)
            urho = rho_zR2 * c
            fz_plus_rho = frz2_rho + szR2 * (urho - rho_zR2)
            fz_plus_rhou = frz2_rhou + szR2 * (urho * u_zR2 - rho_zR2 * u_zR2)
            fz_plus_rhov = frz2_rhov + szR2 * (urho * v_zR2 - rho_zR2 * v_zR2)
            fz_plus_rhow = frz2_rhow + szR2 * (urho * szStar2 - rho_zR2 * w_zR2)
            fz_plus_E = frz2_E + szR2 * (urho * (EzR2 / rho_zR2 + (szStar2 - w_zR2) * (szStar2 + p_zR2 / (rho_zR2 * (szR2 - w_zR2) + eps_denom))) - EzR2)
            fz_plus_phi = frz2_phi + szR2 * (urho * phi_zR2 - rho_zR2 * phi_zR2)
        elif 0.0 >= szR2:
            fz_plus_rho = frz2_rho
            fz_plus_rhou = frz2_rhou
            fz_plus_rhov = frz2_rhov
            fz_plus_rhow = frz2_rhow
            fz_plus_E = frz2_E
            fz_plus_phi = frz2_phi

        if face_consistency == 1:
            s_fc = gas_face_ke_consistency_scale(
                i, j, k, i, j, k_next, -1.0,
                fz_plus_rhou, fz_plus_rhov, fz_plus_rhow, fz_plus_E, fz_plus_rho,
                beta * dt, inv_dz, e_floor, headroom_gate,
                rho, u, v, w, e_int, solid_mask, nx, ny, nz, clamp_stats,
            )
            if s_fc < 1.0:
                fz_plus_rhou = fz_plus_rhou * s_fc
                fz_plus_rhov = fz_plus_rhov * s_fc
                fz_plus_rhow = fz_plus_rhow * s_fc

    div_rho += (fz_plus_rho - fz_minus_rho) * inv_dz
    div_rhou += (fz_plus_rhou - fz_minus_rhou) * inv_dz
    div_rhov += (fz_plus_rhov - fz_minus_rhov) * inv_dz
    div_rhow += (fz_plus_rhow - fz_minus_rhow) * inv_dz
    div_E += (fz_plus_E - fz_minus_E) * inv_dz
    div_rho_phi += (fz_plus_phi - fz_minus_phi) * inv_dz

    # Store flux divergences as residual (R = - div F)
    res_rho[i, j, k] = -div_rho
    res_rhou[i, j, k] = -div_rhou
    res_rhov[i, j, k] = -div_rhov
    res_rhow[i, j, k] = -div_rhow
    res_E[i, j, k] = -div_E
    res_E_wall[i, j, k] = -((fx_lim_xp - fx_lim_xm) * inv_dx + (fy_lim_yp - fy_lim_ym) * inv_dy + (fz_lim_zp - fz_lim_zm) * inv_dz)
    res_rhou_wall[i, j, k] = -((wall_fx_p_rhou - wall_fx_m_rhou) * inv_dx)
    res_rhov_wall[i, j, k] = -((wall_fy_p_rhov - wall_fy_m_rhov) * inv_dy)
    res_rhow_wall[i, j, k] = -((wall_fz_p_rhow - wall_fz_m_rhow) * inv_dz)
    res_rho_phi[i, j, k] = -div_rho_phi


# --------------------------------------------------------------------------- #
#  3. SSP-Runge-Kutta Stage Update Kernel
# --------------------------------------------------------------------------- #
@wp.kernel
def rk_update_kernel(
    rho: wp.array3d(dtype=float),
    rhou: wp.array3d(dtype=float),
    rhov: wp.array3d(dtype=float),
    rhow: wp.array3d(dtype=float),
    E: wp.array3d(dtype=float),
    rho_phi: wp.array3d(dtype=float),
    rho_orig: wp.array3d(dtype=float),
    rhou_orig: wp.array3d(dtype=float),
    rhov_orig: wp.array3d(dtype=float),
    rhow_orig: wp.array3d(dtype=float),
    E_orig: wp.array3d(dtype=float),
    rho_phi_orig: wp.array3d(dtype=float),
    res_rho: wp.array3d(dtype=float),
    res_rhou: wp.array3d(dtype=float),
    res_rhov: wp.array3d(dtype=float),
    res_rhow: wp.array3d(dtype=float),
    res_E: wp.array3d(dtype=float),
    res_E_wall: wp.array3d(dtype=float),
    res_rhou_wall: wp.array3d(dtype=float),
    res_rhov_wall: wp.array3d(dtype=float),
    res_rhow_wall: wp.array3d(dtype=float),
    res_rho_phi: wp.array3d(dtype=float),
    dt: float,
    alpha: float,
    beta: float,
    rho_floor: float,
    e_floor: float,
    e_max: float,
    det_vel: float,
    clamp_stats: wp.array(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    solid_mask_prev: wp.array3d(dtype=wp.int8),
    solid_vel: wp.array3d(dtype=wp.vec3),
    rho0_he: float,
    omega: float,
    p: wp.array3d(dtype=float),
    e_int: wp.array3d(dtype=float),
    nx: int,
    ny: int,
    nz: int,
    solid_force: wp.array3d(dtype=wp.vec3),
    dx: float,
    dy: float,
    dz: float,
    stage_weight: float,
):
    """
    Computes generic two-argument SSP-RK update:
    U_new = alpha * U_orig + (1 - alpha) * U + beta * dt * Res
    Stage 1: alpha = 0.0, beta = 1.0  => U1 = U0 + dt * Res(U0)
    Stage 2: alpha = 0.5, beta = 0.5  => U2 = 0.5 * U0 + 0.5 * (U1 + dt * Res(U1))
    A wall cell below its energy floor has its momentum density scaled to f and the
    removed momentum density (1 - f) * m handed to its solid neighbours as an impulse
    stage_weight * (1 - f) * m * V / n_s over the step (solid_force accumulates the
    force whose momentary effect over the step is force * dt, see the 0.5 stage average
    of solid_force in the step and distribute_blast_forces_to_sph_kernel).
    stage_weight is 1.0 for the stage-1 launch (the correction changes U1, which enters
    U2 with factor 0.5, matched by the 0.5 average of solid_force) and 2.0 for the
    stage-2 launch (the hand-over applies to the final state U2, so the 0.5 average of
    solid_force must be compensated by 2.0).
    """
    i, j, k = wp.tid()
    if solid_mask[i, j, k] == wp.int8(1):
        return
    one_minus_alpha = 1.0 - alpha
    bdt = beta * dt

    new_rho = wp.max(alpha * rho_orig[i, j, k] + one_minus_alpha * rho[i, j, k] + bdt * res_rho[i, j, k], rho_floor)
    new_rhou = alpha * rhou_orig[i, j, k] + one_minus_alpha * rhou[i, j, k] + bdt * res_rhou[i, j, k]
    new_rhov = alpha * rhov_orig[i, j, k] + one_minus_alpha * rhov[i, j, k] + bdt * res_rhov[i, j, k]
    new_rhow = alpha * rhow_orig[i, j, k] + one_minus_alpha * rhow[i, j, k] + bdt * res_rhow[i, j, k]

    inv_r = 1.0 / new_rho
    vx = new_rhou * inv_r
    vy = new_rhov * inv_r
    vz = new_rhow * inv_r
    v_sq = vx * vx + vy * vy + vz * vz
    u_max = 3.0 * det_vel
    if v_sq > u_max * u_max:
        wp.atomic_add(clamp_stats, 3, 1.0)
        scale = u_max / wp.sqrt(v_sq)
        vx = vx * scale
        vy = vy * scale
        vz = vz * scale
        new_rhou = new_rho * vx
        new_rhov = new_rho * vy
        new_rhow = new_rho * vz

    new_rho_phi = wp.max(alpha * rho_phi_orig[i, j, k] + one_minus_alpha * rho_phi[i, j, k] + bdt * res_rho_phi[i, j, k], 0.0)
    ke = 0.5 * new_rho * (vx * vx + vy * vy + vz * vz)
    E_min = ke + new_rho * e_floor
    E_max = ke + new_rho * e_max
    rho_ref = alpha * rho_orig[i, j, k] + one_minus_alpha * rho[i, j, k]
    m_ref_x = alpha * rhou_orig[i, j, k] + one_minus_alpha * rhou[i, j, k]
    m_ref_y = alpha * rhov_orig[i, j, k] + one_minus_alpha * rhov[i, j, k]
    m_ref_z = alpha * rhow_orig[i, j, k] + one_minus_alpha * rhow[i, j, k]
    E_ref = alpha * E_orig[i, j, k] + one_minus_alpha * E[i, j, k]
    ke_ref = 0.5 * (m_ref_x * m_ref_x + m_ref_y * m_ref_y + m_ref_z * m_ref_z) / rho_ref
    headroom_ref = E_ref - ke_ref - rho_ref * e_floor
    unclamped_E = alpha * E_orig[i, j, k] + one_minus_alpha * E[i, j, k] + bdt * res_E[i, j, k]
    low_handled = 0
    if unclamped_E < E_min:
        n_s = 0
        vw_sum = wp.vec3(0.0, 0.0, 0.0)
        if i > 0 and solid_mask[i - 1, j, k] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i - 1, j, k]
        if i < nx - 1 and solid_mask[i + 1, j, k] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i + 1, j, k]
        if j > 0 and solid_mask[i, j - 1, k] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i, j - 1, k]
        if j < ny - 1 and solid_mask[i, j + 1, k] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i, j + 1, k]
        if k > 0 and solid_mask[i, j, k - 1] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i, j, k - 1]
        if k < nz - 1 and solid_mask[i, j, k + 1] == wp.int8(1):
            n_s = n_s + 1
            vw_sum = vw_sum + solid_vel[i, j, k + 1]
        if n_s > 0:
            # Momentum hand-over: scale the momentum density to f * m and give the
            # removed (1 - f) * m and its work (1 - f) * dot(m, vw) to the solid
            m2 = new_rhou * new_rhou + new_rhov * new_rhov + new_rhow * new_rhow
            a = 0.5 * m2 / new_rho
            vw_mean = vw_sum * (1.0 / float(n_s))
            b = new_rhou * vw_mean[0] + new_rhov * vw_mean[1] + new_rhow * vw_mean[2]
            c = unclamped_E - new_rho * e_floor
            f = 1.0
            disc_ok = 0
            if a > 1.0e-30:
                disc = b * b - 4.0 * a * (b - c)
                if disc >= 0.0:
                    f = wp.clamp((b + wp.sqrt(disc)) / (2.0 * a), 0.0, 1.0)
                    disc_ok = 1
                else:
                    f = wp.clamp(b / (2.0 * a), 0.0, 1.0)
            m0 = wp.vec3(new_rhou, new_rhov, new_rhow)
            one_minus_f = 1.0 - f
            if one_minus_f > 1.0e-12:
                new_rhou = new_rhou * f
                new_rhov = new_rhov * f
                new_rhow = new_rhow * f
                vx = vx * f
                vy = vy * f
                vz = vz * f
                wp.atomic_add(clamp_stats, 46, 1.0)
                wp.atomic_add(clamp_stats, 47, a * (1.0 - f * f))
                wp.atomic_add(clamp_stats, 66, one_minus_f * m0[0])
                wp.atomic_add(clamp_stats, 67, one_minus_f * m0[1])
                wp.atomic_add(clamp_stats, 68, one_minus_f * m0[2])
                hand_force = one_minus_f * stage_weight * dx * dy * dz / (float(n_s) * dt)
                force_vec = hand_force * m0
                if i > 0 and solid_mask[i - 1, j, k] == wp.int8(1):
                    wp.atomic_add(solid_force, i - 1, j, k, force_vec)
                if i < nx - 1 and solid_mask[i + 1, j, k] == wp.int8(1):
                    wp.atomic_add(solid_force, i + 1, j, k, force_vec)
                if j > 0 and solid_mask[i, j - 1, k] == wp.int8(1):
                    wp.atomic_add(solid_force, i, j - 1, k, force_vec)
                if j < ny - 1 and solid_mask[i, j + 1, k] == wp.int8(1):
                    wp.atomic_add(solid_force, i, j + 1, k, force_vec)
                if k > 0 and solid_mask[i, j, k - 1] == wp.int8(1):
                    wp.atomic_add(solid_force, i, j, k - 1, force_vec)
                if k < nz - 1 and solid_mask[i, j, k + 1] == wp.int8(1):
                    wp.atomic_add(solid_force, i, j, k + 1, force_vec)
            new_E = unclamped_E - one_minus_f * b
            ke_new = a * f * f
            E_min_new = ke_new + new_rho * e_floor
            E_max_new = ke_new + new_rho * e_max
            if new_E < E_min_new:
                wp.atomic_add(clamp_stats, 0, 1.0)
                wp.atomic_add(clamp_stats, 1, E_min_new - new_E)
                # Momentum face split at a wall-adjacent lower-clamp event: entries
                # 60-62 the momentum density the stage fed in through wall faces,
                # 63-65 through gas faces, 69 the event count, 70 the kinetic energy
                # density change of the stage (all densities, multiply by the cell
                # volume; §4.6.2)
                wp.atomic_add(clamp_stats, 60, bdt * res_rhou_wall[i, j, k])
                wp.atomic_add(clamp_stats, 61, bdt * res_rhov_wall[i, j, k])
                wp.atomic_add(clamp_stats, 62, bdt * res_rhow_wall[i, j, k])
                wp.atomic_add(clamp_stats, 63, bdt * (res_rhou[i, j, k] - res_rhou_wall[i, j, k]))
                wp.atomic_add(clamp_stats, 64, bdt * (res_rhov[i, j, k] - res_rhov_wall[i, j, k]))
                wp.atomic_add(clamp_stats, 65, bdt * (res_rhow[i, j, k] - res_rhow_wall[i, j, k]))
                wp.atomic_add(clamp_stats, 69, 1.0)
                wp.atomic_add(clamp_stats, 70, ke - ke_ref)
                if c < 0.0:
                    wp.atomic_add(clamp_stats, 48, 1.0)
                    wp.atomic_add(clamp_stats, 49, E_min_new - new_E)
                elif disc_ok == 0:
                    wp.atomic_add(clamp_stats, 50, 1.0)
                    wp.atomic_add(clamp_stats, 51, E_min_new - new_E)
                    wp.atomic_add(clamp_stats, 54, bdt * res_E_wall[i, j, k])
                    wp.atomic_add(clamp_stats, 55, bdt * (res_E[i, j, k] - res_E_wall[i, j, k]))
                    wp.atomic_add(clamp_stats, 56, ke - ke_ref)
                    wp.atomic_add(clamp_stats, 57, headroom_ref)
                    if (-bdt * res_E_wall[i, j, k]) > headroom_ref:
                        wp.atomic_add(clamp_stats, 58, 1.0)
                    if (ke - ke_ref) > headroom_ref:
                        wp.atomic_add(clamp_stats, 59, 1.0)
                else:
                    wp.atomic_add(clamp_stats, 52, 1.0)
                    wp.atomic_add(clamp_stats, 53, E_min_new - new_E)
            new_E = wp.clamp(new_E, E_min_new, E_max_new)
            low_handled = 1
        else:
            # Interior lower clamp (no solid face neighbour, so the hand-over branch above
            # could not act). The category (entries 6-15) and wall-detail binnings (entries
            # 16-45) once booked here were retired on 2026-11-03: a cell reaching this branch
            # never has a solid face neighbour, so the wall categories and all five binnings
            # could never fire, and the momentum face split of entries 60-70 replaced the
            # whole diagnostic (reports/blast_energy_face_split_2026-11-03.md section 2).
            # Entries 0 and 1 are now the stage lower clamps proper: the primitive update
            # books its own floor violations in entries 81 and 82.
            wp.atomic_add(clamp_stats, 0, 1.0)
            wp.atomic_add(clamp_stats, 1, E_min - unclamped_E)
    elif unclamped_E > E_max:
        wp.atomic_add(clamp_stats, 2, 1.0)
    if low_handled == 0:
        new_E = wp.clamp(unclamped_E, E_min, E_max)

    rho[i, j, k] = new_rho
    rhou[i, j, k] = new_rhou
    rhov[i, j, k] = new_rhov
    rhow[i, j, k] = new_rhow
    E[i, j, k] = new_E
    rho_phi[i, j, k] = new_rho_phi


# --------------------------------------------------------------------------- #
#  4. Acoustic CFL Reduction Kernel
# --------------------------------------------------------------------------- #
@wp.kernel
def compute_max_speed_kernel(
    u: wp.array3d(dtype=float),
    v: wp.array3d(dtype=float),
    w: wp.array3d(dtype=float),
    c_sound: wp.array3d(dtype=float),
    solid_mask: wp.array3d(dtype=wp.int8),
    dx: float,
    dy: float,
    dz: float,
    max_wave_speed: float,
    out_max_speed: wp.array(dtype=float),
):
    i, j, k = wp.tid()
    if solid_mask[i, j, k] == wp.int8(1):
        return
    cs = wp.min(c_sound[i, j, k], max_wave_speed)
    ux = wp.min(wp.abs(u[i, j, k]), max_wave_speed)
    vy = wp.min(wp.abs(v[i, j, k]), max_wave_speed)
    wz = wp.min(wp.abs(w[i, j, k]), max_wave_speed)
    sx = (ux + cs) / dx
    sy = (vy + cs) / dy
    sz = (wz + cs) / dz
    total_signal = sx + sy + sz
    wp.atomic_max(out_max_speed, 0, total_signal)
