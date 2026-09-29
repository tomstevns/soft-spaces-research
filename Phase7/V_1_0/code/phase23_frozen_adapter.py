#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 7 adapter for the frozen Phase 2/3 Soft Spaces mechanism.

Scientific basis
----------------
This adapter implements the frozen quantities documented in the Phase 2/3
v25.30 source:

    C_matrix = ||sum_m A_m||_F / sum_m ||A_m||_F

with
    A_m = inv1_m * v_m^* v_m^T
    inv1_m = (Eref-E_m) / ((Eref-E_m)^2 + eta^2)

and the frozen cross-family/local score:

    DeltaC_f(k) = C_REAL,f(k) - C_NULL,f(k)
    S(k)        = min(DeltaC_dephasing(k), DeltaC_transverse(k))
    P(k)        = S(k) - median nearby S(k')

REAL uses the Hamiltonian eigenbasis.
NULL uses the same eigenvalues with a seeded Haar-random eigenbasis.

Molecular adaptation
--------------------
The perturbation families are the projected fixed-sector analogues of the
Phase 2/3 Z/ZZ ("dephasing") and X/XX ("transverse") families.

The provider must supply determinant_bitmasks and n_spin_orbitals in metadata.

Important:
This is NOT the v50_2-v50_6 EN2-like molecular REAL proxy.

The adapter includes a frozen H4 eligibility regression check based on the
published v50_7 bridge counts.  It refuses to score an H4 geometry if the
number of gap-eligible adjacent eigenpairs differs from the published count.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

EPS_NEIGHBOR = 0.05
ENERGY_REG = 1.0e-3
LOCAL_RADIUS = 10
LOCAL_STEP = 2
PERTURB_TERMS = 15

# Published v50_7 eligibility counts for H4/STO-3G.
EXPECTED_H4_ELIGIBLE = {
    0.75: 10,
    1.00: 14,
    1.25: 20,
    1.50: 22,
    1.75: 28,
    2.00: 29,
    2.50: 29,
    3.00: 30,
}


def _stable_hash_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _haar_unitary(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    phase = np.ones_like(diag, dtype=complex)
    nz = np.abs(diag) > 0
    phase[nz] = diag[nz] / np.abs(diag[nz])
    return q * phase.conj()


def _hermitize2(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.conj().T)


def _cancel_matrix_from_basis_transform(
    *,
    evals: np.ndarray,
    B: np.ndarray,
    i: int,
    eps_neighbor: float = EPS_NEIGHBOR,
    energy_reg: float = ENERGY_REG,
):
    """Frozen v25.30 C_matrix evaluation."""
    d = int(evals.size)
    j = int(i) + 1
    if i < 0 or j >= d:
        return None

    if abs(float(evals[j]) - float(evals[i])) >= float(eps_neighbor):
        return None

    qmask = np.ones(d, dtype=bool)
    qmask[[i, j]] = False

    Wq = np.asarray(B[qmask, :][:, [i, j]], dtype=complex)
    Eq = np.asarray(evals[qmask], dtype=float)
    Eref = 0.5 * (float(evals[i]) + float(evals[j]))
    de = Eref - Eq

    reg = max(float(energy_reg), 1e-15)
    inv1 = de / (de * de + reg * reg)

    sumA = np.zeros((2, 2), dtype=complex)
    sum_normA = 0.0

    for r in range(Wq.shape[0]):
        v = np.asarray(Wq[r, :], dtype=complex).reshape(2, 1)
        A = float(inv1[r]) * (v.conj() @ v.T)
        A = _hermitize2(A)
        sumA += A
        sum_normA += float(np.linalg.norm(A, ord="fro"))

    if sum_normA <= 0.0 or not np.isfinite(sum_normA):
        return None

    return float(np.linalg.norm(sumA, ord="fro") / sum_normA)


def _z_operator(bitmasks: Sequence[int], q: int) -> np.ndarray:
    vals = [1.0 if ((int(b) >> q) & 1) == 0 else -1.0 for b in bitmasks]
    return np.diag(np.asarray(vals, dtype=float))


def _zz_operator(bitmasks: Sequence[int], q1: int, q2: int) -> np.ndarray:
    z1 = np.diag(_z_operator(bitmasks, q1))
    z2 = np.diag(_z_operator(bitmasks, q2))
    return np.diag(z1 * z2)


def _x_operator_projected(bitmasks: Sequence[int], q: int) -> np.ndarray:
    # Single X leaves a fixed-particle sector, hence the projected operator is zero.
    return np.zeros((len(bitmasks), len(bitmasks)), dtype=float)


def _xx_operator_projected(bitmasks: Sequence[int], q1: int, q2: int) -> np.ndarray:
    index = {int(b): i for i, b in enumerate(bitmasks)}
    n = len(bitmasks)
    M = np.zeros((n, n), dtype=float)
    flip = (1 << q1) | (1 << q2)

    for col, b0 in enumerate(bitmasks):
        b1 = int(b0) ^ flip
        row = index.get(b1)
        if row is not None:
            M[row, col] = 1.0

    return 0.5 * (M + M.T)


def _x_operator_full(bitmasks: Sequence[int], q: int) -> np.ndarray:
    index = {int(b): i for i, b in enumerate(bitmasks)}
    n = len(bitmasks)
    M = np.zeros((n, n), dtype=float)
    flip = 1 << q
    for col, b0 in enumerate(bitmasks):
        row = index.get(int(b0) ^ flip)
        if row is not None:
            M[row, col] = 1.0
    return 0.5 * (M + M.T)


def _xx_operator_full(bitmasks: Sequence[int], q1: int, q2: int) -> np.ndarray:
    index = {int(b): i for i, b in enumerate(bitmasks)}
    n = len(bitmasks)
    M = np.zeros((n, n), dtype=float)
    flip = (1 << q1) | (1 << q2)
    for col, b0 in enumerate(bitmasks):
        row = index.get(int(b0) ^ flip)
        if row is not None:
            M[row, col] = 1.0
    return 0.5 * (M + M.T)


def _family_operator_pool(
    family: str,
    bitmasks: Sequence[int],
    n_spin_orbitals: int,
    full_qubit_space: bool = False,
) -> List[np.ndarray]:
    pool: List[np.ndarray] = []

    if family == "dephasing":
        for q in range(n_spin_orbitals):
            pool.append(_z_operator(bitmasks, q))
        for q1 in range(n_spin_orbitals):
            for q2 in range(q1 + 1, n_spin_orbitals):
                pool.append(_zz_operator(bitmasks, q1, q2))

    elif family == "transverse":
        for q in range(n_spin_orbitals):
            pool.append(
                _x_operator_full(bitmasks, q)
                if full_qubit_space
                else _x_operator_projected(bitmasks, q)
            )
        for q1 in range(n_spin_orbitals):
            for q2 in range(q1 + 1, n_spin_orbitals):
                pool.append(
                    _xx_operator_full(bitmasks, q1, q2)
                    if full_qubit_space
                    else _xx_operator_projected(bitmasks, q1, q2)
                )
    else:
        raise ValueError(f"Unknown perturbation family: {family}")

    return pool


def _build_family_perturbation(
    *,
    family: str,
    bitmasks: Sequence[int],
    n_spin_orbitals: int,
    seed: int,
    n_terms: int = PERTURB_TERMS,
    full_qubit_space: bool = False,
) -> np.ndarray:
    pool = _family_operator_pool(
        family, bitmasks, n_spin_orbitals, full_qubit_space=full_qubit_space
    )
    if not pool:
        raise RuntimeError(f"Empty perturbation pool for {family}")

    rng = np.random.default_rng(seed)
    take = min(int(n_terms), len(pool))
    idx = rng.choice(len(pool), size=take, replace=False)
    coeff = rng.normal(size=take)

    H = np.zeros_like(pool[0], dtype=complex)
    for c, ii in zip(coeff, idx):
        H += float(c) * np.asarray(pool[int(ii)], dtype=complex)

    norm = float(np.linalg.norm(H, ord="fro"))
    if norm > 0.0:
        H /= norm
    return H


def _local_controls(k: int, eligible: set[int], n_pairs: int) -> List[int]:
    lo = max(0, int(k) - LOCAL_RADIUS)
    hi = min(n_pairs - 1, int(k) + LOCAL_RADIUS)

    # Preserve the Phase2/3 +/-10, step-2 local geometry.
    ctrls = [
        c for c in range(lo, hi + 1, LOCAL_STEP)
        if c != int(k) and c in eligible
    ]

    # Parity of the clipped start can otherwise omit all controls near an edge.
    if not ctrls:
        ctrls = [
            c for c in range(max(0, k - 2), min(n_pairs - 1, k + 2) + 1)
            if c != k and c in eligible
        ]
    return ctrls


def _validate_h4_eligibility(evals: np.ndarray, system_meta: Dict[str, Any]) -> None:
    family = str(system_meta.get("family", "")).upper()
    if family != "H4":
        return

    geom = round(float(system_meta["geometry_angstrom"]), 2)
    expected = EXPECTED_H4_ELIGIBLE.get(geom)
    if expected is None:
        return

    gaps = np.diff(evals)
    actual = int(np.sum(np.abs(gaps) < EPS_NEIGHBOR))
    if actual != expected:
        raise RuntimeError(
            f"H4 eligibility regression failed at {geom:.2f} A: "
            f"expected {expected}, got {actual}. "
            "Do not run Phase 7 until the Phase5 Hamiltonian convention matches v50_7."
        )


def score_candidates(
    H: np.ndarray,
    discovery_seed: int,
    system_meta: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Return one frozen Soft-Spaces score for each eligible adjacent eigenpair.

    One call corresponds to one independent discovery seed.  v70_1 aggregates
    these seedwise values by median.
    """
    H = np.asarray(H, dtype=complex)
    evals, V_real = np.linalg.eigh(H)
    order = np.argsort(evals.real)
    evals = np.asarray(evals[order].real, dtype=float)
    V_real = np.asarray(V_real[:, order], dtype=complex)

    _validate_h4_eligibility(evals, system_meta)

    bitmasks = [int(x) for x in system_meta["determinant_bitmasks"]]
    n_spin_orbitals = int(system_meta["n_spin_orbitals"])

    if len(bitmasks) != H.shape[0]:
        raise ValueError("determinant_bitmasks length does not match H dimension")

    null_seed = _stable_hash_int(f"PHASE7|NULL|{discovery_seed}|{system_meta.get('instance_id','')}")
    V_null = _haar_unitary(H.shape[0], null_seed)

    per_family: Dict[str, Dict[int, float]] = {"dephasing": {}, "transverse": {}}

    for family in ("dephasing", "transverse"):
        pseed = _stable_hash_int(
            f"PHASE7|FROZEN|{family.upper()}|{discovery_seed}|{system_meta.get('instance_id','')}"
        )
        dH = _build_family_perturbation(
            family=family,
            bitmasks=bitmasks,
            n_spin_orbitals=n_spin_orbitals,
            seed=pseed,
            n_terms=PERTURB_TERMS,
            full_qubit_space=bool(system_meta.get("synthetic_full_qubit_space", False)),
        )

        B_real = V_real.conj().T @ (dH @ V_real)
        B_null = V_null.conj().T @ (dH @ V_null)

        for k in range(H.shape[0] - 1):
            cr = _cancel_matrix_from_basis_transform(evals=evals, B=B_real, i=k)
            cn = _cancel_matrix_from_basis_transform(evals=evals, B=B_null, i=k)
            if cr is not None and cn is not None:
                per_family[family][k] = float(cr - cn)

    eligible = set(per_family["dephasing"]).intersection(per_family["transverse"])
    n_pairs = H.shape[0] - 1

    robust = {
        k: min(per_family["dephasing"][k], per_family["transverse"][k])
        for k in eligible
    }

    rows: List[Dict[str, Any]] = []
    for k in sorted(eligible):
        controls = _local_controls(k, eligible, n_pairs)
        if not controls:
            continue

        bg = float(np.median([robust[c] for c in controls]))
        prom = float(robust[k] - bg)

        rows.append({
            "k": int(k),
            "soft_prominence": prom,
            "robust_score": float(robust[k]),
            "eligible": True,
            "delta_c_dephasing": float(per_family["dephasing"][k]),
            "delta_c_transverse": float(per_family["transverse"][k]),
            "local_background": bg,
        })

    return rows
