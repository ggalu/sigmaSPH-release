# -*- coding: utf-8 -*-
"""
A spatially correlated random multiplier of the flow stress, drawn once at load
(`Materials[].strength.plasticity.scatter`, CODE_DESCRIPTION §6.6).

Why it exists.  A stretched ductile sheet or ring parts through necks, and the necks form where
the material is weakest or thinnest.  On a perfectly uniform particle lattice nothing chooses
those sites except the lattice itself, and the fragment count then varies with the particle
spacing rather than with a physical parameter (reports/petalling_predictability_2026-10-07.md
§4).  A scatter of the flow stress with a stated amplitude and correlation length gives the
necks a physical seed whose statistics do not change when dx0 is refined.

The field.  A Gaussian random field Z of zero mean, unit variance and correlation function
exp(-r^2 / (2 l^2)) is built by smoothing white noise on an auxiliary grid of spacing l/4 with
a Gaussian filter of standard deviation l/sqrt(2), and is read at the particle positions by
multilinear interpolation.  The grid is anchored at the origin, and the white noise at a grid
node is a hash of the seed and the node's integer indices, so that the value of the field at a
point depends on the seed, l and the point only: not on the particle spacing, nor on the extent
of the material the field is drawn over.  The multiplier is the lognormal
g = exp(s Z - s^2/2), s^2 = ln(1 + cv^2), whose mean is one and whose coefficient of variation is
cv.  Plane-strain and axisymmetric decks draw a two-dimensional field over (x, y); in the
axisymmetric case each value is constant around its ring.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)
_PRIMES = (np.uint64(0x8CB92BA72F3D8DD7), np.uint64(0xD6E8FEB86659FD93),
           np.uint64(0xA0761D6478BD642F))


def _splitmix(z):
    z = z + _M1
    z = (z ^ (z >> np.uint64(30))) * _M2
    z = (z ^ (z >> np.uint64(27))) * _M3
    return z ^ (z >> np.uint64(31))


def _node_normals(idx, seed):
    """Standard normal deviates, one per grid node, from the node's integer indices: a list of
    int64 index arrays of equal shape."""
    with np.errstate(over="ignore"):
        z = np.full(idx[0].shape, np.uint64(seed) * _PRIMES[2] + np.uint64(1), dtype=np.uint64)
        for a, p in zip(idx, _PRIMES):
            z = _splitmix(z ^ (a.astype(np.int64).view(np.uint64) * p))
        z1 = _splitmix(z)
        z2 = _splitmix(z1)
    u1 = ((z1 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53
    u2 = (z2 >> np.uint64(11)).astype(np.float64) / 2.0 ** 53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def gaussian_field(points, ell, seed, ndim):
    """Z at `points` (n x 3, only the first `ndim` columns are read): zero mean, unit variance,
    correlation exp(-r^2 / (2 ell^2))."""
    p = np.asarray(points, dtype=np.float64)[:, :ndim]
    d = 0.25 * ell
    sig = (ell / math.sqrt(2.0)) / d          # filter standard deviation in grid nodes
    pad = int(math.ceil(4.0 * sig)) + 2
    lo = np.floor(p.min(axis=0) / d).astype(np.int64) - pad
    hi = np.ceil(p.max(axis=0) / d).astype(np.int64) + pad
    axes = [np.arange(l_, h_ + 1, dtype=np.int64) for l_, h_ in zip(lo, hi)]
    idx = np.meshgrid(*axes, indexing="ij")
    noise = _node_normals(idx, seed)
    z = gaussian_filter(noise, sig, mode="constant", truncate=4.0)
    # the filter's variance reduction, exactly: the product of the 1D kernels' squared norms
    delta = np.zeros(2 * pad + 1)
    delta[pad] = 1.0
    k1 = gaussian_filter1d(delta, sig, mode="constant", truncate=4.0)
    z /= math.sqrt(float(np.sum(k1 * k1)) ** ndim)
    coords = (p / d - lo).T
    return map_coordinates(z, coords, order=1, mode="nearest")


def flow_stress_multiplier(points, cv, ell, seed, ndim):
    """The lognormal multiplier g of mean one and coefficient of variation cv."""
    if cv <= 0.0:
        return np.ones(len(points))
    s2 = math.log1p(cv * cv)
    return np.exp(math.sqrt(s2) * gaussian_field(points, ell, seed, ndim) - 0.5 * s2)


def parse_scatter(card, error_cls=ValueError):
    """Validate `strength.plasticity.scatter`; returns (cv, correlationLength, seed)."""
    unknown = set(card) - {"cv", "correlationLength", "seed"}
    if unknown:
        raise error_cls(f"plasticity.scatter: unknown keys {sorted(unknown)}")
    try:
        cv = float(card["cv"])
        ell = float(card["correlationLength"])
    except KeyError as e:
        raise error_cls(f"plasticity.scatter requires {e.args[0]!r}")
    seed = card.get("seed", 0)
    if not isinstance(seed, int) or seed < 0:
        raise error_cls(f"plasticity.scatter: seed must be a non-negative integer, got {seed!r}")
    if not (cv >= 0.0 and ell > 0.0):
        raise error_cls("plasticity.scatter: cv must be >= 0 and correlationLength > 0")
    return cv, ell, seed
