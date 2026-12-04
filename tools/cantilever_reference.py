# -*- coding: utf-8 -*-
"""
Reference frequencies of the first bending mode of a clamped-free (cantilever) beam of
rectangular section, for the 3D cantilever example (tools/cantilever_e2.py).

Two beam theories are evaluated:

- Euler-Bernoulli: f1 = (beta1^2 / (2 pi L^2)) sqrt(E I / (rho A)), beta1 = 1.875104068711961,
  the first root of cos(b) cosh(b) = -1.
- Timoshenko: the same beam with shear deformation (shear coefficient kappa) and rotary
  inertia. It is evaluated by a finite-element discretisation of the Timoshenko beam
  (two-node elements, linear interpolation of deflection and rotation, the shear term
  under-integrated with one Gauss point to avoid shear locking, consistent mass for the
  deflection and for the rotary inertia), refined until the first frequency changes by
  less than 1e-6 relative between two meshes (at most 1600 elements). The finite elements are used rather than a
  printed frequency equation so that the result does not depend on transcribing that
  equation correctly. As a check of the eigenvalue assembly, an Euler-Bernoulli finite-element
  solution (Hermite cubic elements, consistent mass, the same clamp and solver) is compared
  with the closed form above.

The shear coefficient of a rectangular section is taken as kappa = 10 (1 + nu) / (12 + 11 nu)
(Cowper 1966). Neither theory accounts for the three-dimensional state of stress of a
square section (anticlastic bending, the Poisson effect at the clamp); the difference
between them shows the size of the shear and rotary-inertia correction, not the size of
those three-dimensional effects.

Usage: python tools/cantilever_reference.py --length 1 --depth 0.1 --width 0.1 --E 1e7 --nu 0.3 --rho 1000
"""
import argparse
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh


def lowest(K, M):
    """Smallest eigenvalue of K x = lam M x, by shift-invert about zero (sparse)."""
    lam = eigsh(csr_matrix(K), k=1, M=csr_matrix(M), sigma=0.0, which="LM",
                return_eigenvectors=False)
    return float(lam[0])

BETA1 = 1.875104068711961


def euler_bernoulli(L, b, d, E, rho):
    A, I = b * d, b * d ** 3 / 12.0
    return BETA1 ** 2 / (2.0 * math.pi * L ** 2) * math.sqrt(E * I / (rho * A))


def euler_bernoulli_fe(L, b, d, E, nu, rho, n_el):
    A, I = b * d, b * d ** 3 / 12.0
    le = L / n_el
    ndof = 2 * (n_el + 1)
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    l = le
    ke = E * I / l ** 3 * np.array([[12, 6 * l, -12, 6 * l], [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                                    [-12, -6 * l, 12, -6 * l], [6 * l, 2 * l * l, -6 * l, 4 * l * l]])
    me = rho * A * l / 420.0 * np.array([[156, 22 * l, 54, -13 * l], [22 * l, 4 * l * l, 13 * l, -3 * l * l],
                                         [54, 13 * l, 156, -22 * l], [-13 * l, -3 * l * l, -22 * l, 4 * l * l]])
    for e in range(n_el):
        i = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        K[np.ix_(i, i)] += ke
        M[np.ix_(i, i)] += me
    free = list(range(2, ndof))
    lam = lowest(K[np.ix_(free, free)], M[np.ix_(free, free)])
    return math.sqrt(lam) / (2.0 * math.pi)


def timoshenko_fe(L, b, d, E, nu, rho, n_el, rotary=True):
    A, I = b * d, b * d ** 3 / 12.0
    G = E / (2.0 * (1.0 + nu))
    kappa = 10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)
    le = L / n_el
    ndof = 2 * (n_el + 1)
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    kGA = kappa * G * A
    for e in range(n_el):
        i = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]   # w1, th1, w2, th2
        # bending: EI int th'^2
        kb = E * I / le * np.array([[0, 0, 0, 0], [0, 1, 0, -1], [0, 0, 0, 0], [0, -1, 0, 1]])
        # shear: kGA int (w' - th)^2, one Gauss point at the centre
        B = np.array([-1.0 / le, -0.5, 1.0 / le, -0.5])
        ks = kGA * le * np.outer(B, B)
        mw = rho * A * le / 6.0 * np.array([[2, 0, 1, 0], [0, 0, 0, 0], [1, 0, 2, 0], [0, 0, 0, 0]])
        mt = (rho * I * le / 6.0 * np.array([[0, 0, 0, 0], [0, 2, 0, 1], [0, 0, 0, 0], [0, 1, 0, 2]])
              if rotary else np.zeros((4, 4)))
        for a in range(4):
            for c in range(4):
                K[i[a], i[c]] += kb[a, c] + ks[a, c]
                M[i[a], i[c]] += mw[a, c] + mt[a, c]
    free = list(range(2, ndof))   # clamp: w = th = 0 at node 0
    Kf, Mf = K[np.ix_(free, free)], M[np.ix_(free, free)]
    if not rotary:
        # the rotations carry no mass: condense them statically
        wi = [k for k in range(len(free)) if free[k] % 2 == 0]
        ti = [k for k in range(len(free)) if free[k] % 2 == 1]
        Kww, Kwt, Ktt = Kf[np.ix_(wi, wi)], Kf[np.ix_(wi, ti)], Kf[np.ix_(ti, ti)]
        Kf = Kww - Kwt @ np.linalg.solve(Ktt, Kwt.T)
        Mf = Mf[np.ix_(wi, wi)]
    lam = lowest(Kf, Mf)
    return math.sqrt(lam) / (2.0 * math.pi)


def converged(L, b, d, E, nu, rho, fn=None, **kw):
    fn = fn or timoshenko_fe
    n, prev = 50, None
    while True:
        f = fn(L, b, d, E, nu, rho, n, **kw)
        if prev is not None and abs(f - prev) / f < 1.0e-6:
            return f, n
        prev, n = f, 2 * n
        if n > 1600:
            return f, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--depth", type=float, default=0.1, help="in the bending direction")
    ap.add_argument("--width", type=float, default=0.1)
    ap.add_argument("--E", type=float, default=1.0e7)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--rho", type=float, default=1000.0)
    a = ap.parse_args()
    f_eb = euler_bernoulli(a.length, a.width, a.depth, a.E, a.rho)
    f_eb_fe, n0 = converged(a.length, a.width, a.depth, a.E, a.nu, a.rho, fn=euler_bernoulli_fe)
    f_t, n1 = converged(a.length, a.width, a.depth, a.E, a.nu, a.rho)
    f_s, _ = converged(a.length, a.width, a.depth, a.E, a.nu, a.rho, rotary=False)
    print(f"Euler-Bernoulli, closed form:          f1 = {f_eb:.6f} Hz, T1 = {1/f_eb:.6f} s")
    print(f"Euler-Bernoulli, FE limit ({n0} el.):  f1 = {f_eb_fe:.6f} Hz "
          f"(differs from the closed form by {(f_eb_fe/f_eb-1):+.2e})")
    print(f"Timoshenko, shear only:                f1 = {f_s:.6f} Hz ({f_s/f_eb-1:+.4%} against EB)")
    print(f"Timoshenko, shear + rotary ({n1} el.): f1 = {f_t:.6f} Hz, T1 = {1/f_t:.6f} s "
          f"({f_t/f_eb-1:+.4%} against EB)")


if __name__ == "__main__":
    main()
