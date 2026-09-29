#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 7 molecular Hamiltonian provider.

Rebuilds the Phase-5 molecular test families with PySCF:
  * H4/STO-3G, 4 electrons, fixed (N_alpha,N_beta)=(2,2), 36 determinants.
  * LiH/STO-3G, 4 electrons, fixed (2,2), 225 determinants.

The returned determinant basis is sorted by the combined spin-orbital bitmask
    alpha_bits | (beta_bits << n_orb)
which reproduces the project convention in which the LiH RHF reference
configuration has bitmask 195.

PySCF is imported lazily, so v70_1 --preflight can run even from a Windows
Python environment without PySCF.  Actual --run should use the existing
Phase5 WSL environment (.venv_phase5).
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Tuple

import numpy as np

H4_GEOMETRIES = (0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00)
LIH_GEOMETRIES = (1.00, 1.20, 1.40, 1.60, 2.00, 2.50, 3.00, 4.00)


def _bitstrings(norb: int, nelec: int) -> List[int]:
    vals = []
    for occ in combinations(range(norb), nelec):
        b = 0
        for i in occ:
            b |= 1 << i
        vals.append(b)
    return vals


def _build_sector_hamiltonian(
    atom: str,
    basis: str,
    nalpha: int,
    nbeta: int,
) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    try:
        from pyscf import ao2mo, fci, gto, scf
    except Exception as exc:
        raise RuntimeError(
            "PySCF is required for Phase7 --run. "
            "Run inside Phase5/V_1_0/.venv_phase5 under WSL."
        ) from exc

    mol = gto.M(
        atom=atom,
        basis=basis,
        unit="Angstrom",
        charge=0,
        spin=nalpha - nbeta,
        verbose=0,
    )

    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RHF did not converge")

    C = mf.mo_coeff
    norb = int(C.shape[1])

    h1_ao = mf.get_hcore()
    h1 = C.T @ h1_ao @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), norb)

    nelec = (int(nalpha), int(nbeta))
    h2e = fci.direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)

    astrs = _bitstrings(norb, nalpha)
    bstrs = _bitstrings(norb, nbeta)

    # PySCF CI address for each bitstring.
    from pyscf.fci import cistring
    a_addr = {a: int(cistring.str2addr(norb, nalpha, a)) for a in astrs}
    b_addr = {b: int(cistring.str2addr(norb, nbeta, b)) for b in bstrs}

    na = len(astrs)
    nb = len(bstrs)
    dim = na * nb

    # Build H in native PySCF CI ordering.
    H_native = np.zeros((dim, dim), dtype=float)
    for col in range(dim):
        ci = np.zeros((na, nb), dtype=float)
        ia, ib = divmod(col, nb)
        ci[ia, ib] = 1.0
        out = fci.direct_spin1.contract_2e(h2e, ci, norb, nelec)
        H_native[:, col] = np.asarray(out).reshape(-1)

    H_native = 0.5 * (H_native + H_native.T)
    H_native += float(mol.energy_nuc()) * np.eye(dim)

    # Map native CI ordering -> combined spin-orbital bitmask ordering.
    records = []
    for a in astrs:
        for b in bstrs:
            native = a_addr[a] * nb + b_addr[b]
            combined = int(a | (b << norb))
            records.append((combined, native))

    records.sort(key=lambda x: x[0])
    bitmasks = [r[0] for r in records]
    perm = np.asarray([r[1] for r in records], dtype=int)
    H = H_native[np.ix_(perm, perm)]

    ref_a = sum(1 << i for i in range(nalpha))
    ref_b = sum(1 << i for i in range(nbeta))
    ref_mask = int(ref_a | (ref_b << norb))
    reference_index = bitmasks.index(ref_mask)

    meta = {
        "norb": norb,
        "n_spin_orbitals": 2 * norb,
        "nalpha": int(nalpha),
        "nbeta": int(nbeta),
        "sector_dimension": int(dim),
        "determinant_bitmasks": bitmasks,
        "reference_bitmask": ref_mask,
        "reference_index": int(reference_index),
        "rhf_energy": float(mf.e_tot),
    }
    return H, reference_index, meta


def _h4_atom_string(d: float) -> str:
    # Linear equally spaced H4 chain, the Phase-5 geometry parameter d.
    return "; ".join(
        [
            "H 0 0 0",
            f"H 0 0 {d:.12f}",
            f"H 0 0 {2*d:.12f}",
            f"H 0 0 {3*d:.12f}",
        ]
    )


def _lih_atom_string(r: float) -> str:
    return f"Li 0 0 0; H 0 0 {r:.12f}"


def build_h4_instances():
    out = []
    for d in H4_GEOMETRIES:
        H, ref, meta = _build_sector_hamiltonian(
            _h4_atom_string(d), "sto-3g", 2, 2
        )
        meta.update(
            {
                "family": "H4",
                "instance_id": f"H4_d_{d:.2f}",
                "geometry_angstrom": float(d),
                "basis": "STO-3G",
            }
        )

        if H.shape != (36, 36):
            raise RuntimeError(f"H4 d={d}: expected 36x36 sector, got {H.shape}")

        out.append((meta["instance_id"], H, ref, meta))
    return out


def build_lih_instances():
    out = []
    for r in LIH_GEOMETRIES:
        H, ref, meta = _build_sector_hamiltonian(
            _lih_atom_string(r), "sto-3g", 2, 2
        )
        meta.update(
            {
                "family": "LiH",
                "instance_id": f"LiH_R_{r:.2f}",
                "geometry_angstrom": float(r),
                "basis": "STO-3G",
            }
        )

        if H.shape != (225, 225):
            raise RuntimeError(f"LiH R={r}: expected 225x225 sector, got {H.shape}")

        # Project evidence reports the RHF reference bitmask 195 for LiH.
        if int(meta["reference_bitmask"]) != 195:
            raise RuntimeError(
                f"LiH R={r}: expected reference bitmask 195, got "
                f"{meta['reference_bitmask']}"
            )

        out.append((meta["instance_id"], H, ref, meta))
    return out
