# -*- coding: utf-8 -*-
"""
Spatially correlated random multipliers, drawn once at load: of the flow stress
(`Materials[].strength.plasticity.scatter`, CODE_DESCRIPTION §6.6) and of the Johnson-Cook
failure strain (`Materials[].damage.scatter`, §6.7).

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

The failure-strain multiplier.  Mott's statistical theory of fragmentation needs a fracture
strain that differs from site to site with an exponential hazard C exp(gamma eps)
(reports/fragmentation_scatter_investigations_2026-10/fragmentation_scatter_investigations_2026-10.md (Part III)).  The same field Z is turned into a uniform
variate U = Phi(Z) and mapped to the chosen marginal by its inverse distribution function (a
Gaussian copula), so that the correlation comes from Z and the marginal from the map.  The
default marginal is the Gumbel minimum, g = 1 + cv (sqrt(6)/pi)(ln E + gamma_E) with
E = -ln(1 - U), of mean one and standard deviation cv, whose hazard is exactly exponential:
with a constant failure strain D1 it gives Mott's gamma = pi / (sqrt(6) cv D1).  It is floored
at 0.05.  Weibull (the weakest-link distribution of brittle strength) and lognormal (the
distribution of the flow-stress scatter) are offered beside it.  The field is drawn on stream 1
of the node hash and the flow-stress field on stream 0, so that the two are independent even
with the same seed.

The grid build is tiled when the auxiliary grid would exceed MAX_NODES nodes: the points are
grouped by blocks of TILE nodes per axis, and each block's field is built on its own grid with
the filter's support as overlap.  Because the noise at a node is a hash of its indices, the
tiled field equals the untiled one to round-off, and a 3D deck needs only one block's grid in
memory at a time.  Below MAX_NODES the untiled build of the earlier code runs unchanged.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.special import gamma as _gamma_fn, log_ndtr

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


#: the untiled grid build runs up to this many nodes, and a tiled one above it
MAX_NODES = 2 ** 24
#: grid nodes per axis of a tile of the tiled build
TILE = 64
EULER_GAMMA = 0.5772156649015329
#: the floor of the Gumbel multiplier, whose lower tail reaches below zero
GUMBEL_FLOOR = 0.05
DISTRIBUTIONS = ("gumbel", "weibull", "lognormal")


def _node_normals(idx, seed, stream=0):
    """Standard normal deviates, one per grid node, from the node's integer indices: a list of
    int64 index arrays of equal shape.  Stream 0 is the flow-stress scatter's; another stream
    gives an independent field for the same seed."""
    with np.errstate(over="ignore"):
        z = np.full(idx[0].shape, np.uint64(seed) * _PRIMES[2] + np.uint64(1), dtype=np.uint64)
        if stream:
            z = _splitmix(z ^ (np.uint64(stream) * _M2))
        for a, p in zip(idx, _PRIMES):
            z = _splitmix(z ^ (a.astype(np.int64).view(np.uint64) * p))
        z1 = _splitmix(z)
        z2 = _splitmix(z1)
    u1 = ((z1 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53
    u2 = (z2 >> np.uint64(11)).astype(np.float64) / 2.0 ** 53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def _grid_field(lo, hi, seed, stream, sig, pad, ndim):
    """The normalised smoothed noise on the grid nodes lo..hi (inclusive, per axis)."""
    axes = [np.arange(l_, h_ + 1, dtype=np.int64) for l_, h_ in zip(lo, hi)]
    idx = np.meshgrid(*axes, indexing="ij")
    noise = _node_normals(idx, seed, stream)
    del idx
    z = gaussian_filter(noise, sig, mode="constant", truncate=4.0)
    # the filter's variance reduction, exactly: the product of the 1D kernels' squared norms
    delta = np.zeros(2 * pad + 1)
    delta[pad] = 1.0
    k1 = gaussian_filter1d(delta, sig, mode="constant", truncate=4.0)
    z /= math.sqrt(float(np.sum(k1 * k1)) ** ndim)
    return z


def gaussian_field(points, ell, seed, ndim, stream=0, max_nodes=None, tile=None):
    """Z at `points` (n x 3, only the first `ndim` columns are read): zero mean, unit variance,
    correlation exp(-r^2 / (2 ell^2)).  `stream` selects an independent field for the same
    seed; `max_nodes` and `tile` (default MAX_NODES, TILE) control the tiled build."""
    p = np.asarray(points, dtype=np.float64)[:, :ndim]
    d = 0.25 * ell
    sig = (ell / math.sqrt(2.0)) / d          # filter standard deviation in grid nodes
    pad = int(math.ceil(4.0 * sig)) + 2
    lo = np.floor(p.min(axis=0) / d).astype(np.int64) - pad
    hi = np.ceil(p.max(axis=0) / d).astype(np.int64) + pad
    max_nodes = MAX_NODES if max_nodes is None else max_nodes
    if float(np.prod((hi - lo + 1).astype(np.float64))) <= max_nodes:
        z = _grid_field(lo, hi, seed, stream, sig, pad, ndim)
        coords = (p / d - lo).T
        return map_coordinates(z, coords, order=1, mode="nearest")
    # tiled: the points of each block of `tile` nodes per axis, on the block's own grid with
    # the filter's support (and the interpolation's upper neighbour) as overlap
    tile = TILE if tile is None else int(tile)
    node = np.floor(p / d).astype(np.int64)
    blk = np.floor_divide(node, tile)
    keys, inv = np.unique(blk, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = np.empty(len(p))
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
    for b, key in enumerate(keys):
        sel = order[bounds[b]:bounds[b + 1]]
        lo_b = key * tile - pad
        hi_b = (key + 1) * tile + pad
        z = _grid_field(lo_b, hi_b, seed, stream, sig, pad, ndim)
        out[sel] = map_coordinates(z, (p[sel] / d - lo_b).T, order=1, mode="nearest")
    return out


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


def _weibull_shape(cv):
    """The Weibull shape k of coefficient of variation cv, cv^2 = G(1+2/k)/G(1+1/k)^2 - 1, by
    bisection on ln k (cv falls monotonically as k grows)."""
    def cv_of(k):
        g1 = _gamma_fn(1.0 + 1.0 / k)
        return math.sqrt(max(_gamma_fn(1.0 + 2.0 / k) / (g1 * g1) - 1.0, 0.0))
    a, b = math.log(0.2), math.log(1.0e3)
    if not (cv_of(math.exp(b)) < cv < cv_of(math.exp(a))):
        raise ValueError(f"damage.scatter: a Weibull cv of {cv:g} is outside the range "
                         f"[{cv_of(math.exp(b)):.4f}, {cv_of(math.exp(a)):.1f}] it covers")
    for _ in range(200):
        c = 0.5 * (a + b)
        if cv_of(math.exp(c)) > cv:
            a = c
        else:
            b = c
    return math.exp(0.5 * (a + b))


def marginal_multiplier(z, distribution, cv):
    """Map the standard normal field values z to the multiplier of mean one and coefficient
    of variation cv with the given marginal (a Gaussian copula); returns (g, n_floored), with
    n_floored the number of Gumbel values raised to GUMBEL_FLOOR."""
    z = np.asarray(z, dtype=np.float64)
    if cv <= 0.0:
        return np.ones(len(z)), 0
    if distribution == "lognormal":
        s2 = math.log1p(cv * cv)
        return np.exp(math.sqrt(s2) * z - 0.5 * s2), 0
    # E = -ln(1 - U) with U = Phi(z), i.e. -ln Phi(-z), accurate in both tails
    e = -log_ndtr(-z)
    if distribution == "gumbel":
        g = 1.0 + cv * (math.sqrt(6.0) / math.pi) * (np.log(e) + EULER_GAMMA)
        low = g < GUMBEL_FLOOR
        return np.where(low, GUMBEL_FLOOR, g), int(low.sum())
    if distribution == "weibull":
        k = _weibull_shape(cv)
        return e ** (1.0 / k) / _gamma_fn(1.0 + 1.0 / k), 0
    raise ValueError(f"damage.scatter: unknown distribution {distribution!r}")


def failure_strain_multiplier(points, distribution, cv, ell, seed, ndim):
    """The failure-strain multiplier g at `points`, drawn on stream 1; returns (g, n_floored)."""
    if cv <= 0.0:
        return np.ones(len(points)), 0
    return marginal_multiplier(gaussian_field(points, ell, seed, ndim, stream=1),
                               distribution, cv)


def parse_failure_scatter(card, error_cls=ValueError):
    """Validate `damage.scatter`; returns (distribution, cv, correlationLength, seed)."""
    if not isinstance(card, dict):
        raise error_cls("damage.scatter must be an object")
    unknown = set(card) - {"distribution", "cv", "correlationLength", "seed"}
    if unknown:
        raise error_cls(f"damage.scatter: unknown keys {sorted(unknown)}")
    dist = str(card.get("distribution", "gumbel")).lower()
    if dist not in DISTRIBUTIONS:
        raise error_cls(f"damage.scatter: distribution must be one of {list(DISTRIBUTIONS)}, "
                        f"got {card.get('distribution')!r}")
    try:
        cv = float(card["cv"])
        ell = float(card["correlationLength"])
    except KeyError as e:
        raise error_cls(f"damage.scatter requires {e.args[0]!r}")
    seed = card.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise error_cls(f"damage.scatter: seed must be a non-negative integer, got {seed!r}")
    if not (cv >= 0.0 and ell > 0.0):
        raise error_cls("damage.scatter: cv must be >= 0 and correlationLength > 0")
    if dist == "weibull" and cv > 0.0:
        try:
            _weibull_shape(cv)
        except ValueError as e:
            raise error_cls(str(e))
    return dist, cv, ell, seed
