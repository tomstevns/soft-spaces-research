#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Soft Spaces Phase 7 v70_2 — magnitude-weighted execution driver
==========================================================

Purpose
-------
Execute the frozen Phase 7 "Orthogonal Information Test" without silently
redefining the Phase 2/3 Soft Spaces mechanism.

IMPORTANT SCIENTIFIC GUARDRAIL
------------------------------
This driver deliberately refuses to manufacture an approximation of the
Phase 2/3 mechanism.  It requires a small adapter module exposing the frozen
mechanism.  This prevents v70_2 from silently changing anything except the explicitly defined magnitude weighting.

The driver CAN:
  * validate the Phase 7 directory/preregistration;
  * discover/validate the frozen adapter;
  * create the synthetic avoided-crossing Hamiltonian family;
  * compute held-out subspace-rotation targets using principal angles;
  * EN2-bin candidates;
  * perform grouped leave-one-instance-out evaluation;
  * compare EN2-only vs EN2 + Soft-Space prominence;
  * write a frozen-style summary and SHA-256 manifest.

Magnitude-weighted hypothesis
-----------------------------
v70_2 changes exactly one conceptual ingredient relative to v70_1.

The original cancellation/coherence functional was

    C = ||sum_m A_m||_F / sum_m ||A_m||_F

v70_2 retains the same A_m construction, eligibility, REAL-vs-NULL control,
cross-family MIN rule and local-prominence construction, but restores absolute
perturbative magnitude by using

    M = C * sum_m ||A_m||_F = ||sum_m A_m||_F

For each perturbation family it therefore forms DeltaM = M_REAL - M_NULL,
then applies the same robust MIN and local prominence logic as before.

This is a post-v70_1 hypothesis test.  It is not the original Phase2/3
Soft-Space observable and must not be reported as such.

The driver will NOT:
  * substitute the v50_2-v50_6 molecular REAL proxy for Soft Spaces;
  * tune thresholds after seeing results;
  * treat ineligible pairs as negatives;
  * claim a CLEAR PASS unless all preregistered gates are satisfied.

Required adapter
----------------
Create this file:

    Phase7/V_1_0/code/phase23_frozen_adapter.py

with the function:

    def score_candidates(H, discovery_seed, system_meta):
        ...

Return a list of dictionaries, one per eligible adjacent pair:

    {
        "k": int,                     # pair is (k, k+1)
        "soft_prominence": float,     # frozen Phase2/3 local prominence P(k)
        "robust_score": float,        # frozen cross-family score S(k)
        "eligible": True,
    }

The implementation must be copied/wrapped from the frozen Phase2/3 source.
Do not replace it with the molecular REAL proxy.

Usage
-----
From repository root:

    python Phase7/V_1_0/code/v70_2_phase7_execution.py --preflight

After the adapter is installed and preflight passes:

    python Phase7/V_1_0/code/v70_2_phase7_execution.py --run

Python requirements
-------------------
numpy, scipy, pandas, scikit-learn

The molecular H4/LiH providers are intentionally adapter-based as well,
because the exact Phase5 basis/sector conventions must be inherited rather
than guessed here.  See REQUIRED_PROVIDER_SCHEMA below.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

try:
    import pandas as pd
    from scipy.linalg import subspace_angles
    from scipy.stats import spearmanr
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
except Exception as exc:
    raise SystemExit(
        "Missing dependency. Install numpy scipy pandas scikit-learn.\n"
        f"Original import error: {exc}"
    )

VERSION = "v70_2"
DISCOVERY_SEEDS = tuple(range(25043000, 25043012))
HELDOUT_SEEDS = tuple(range(47043000, 47043016))
EPS = 1e-12
EN2_BINS = 5

# Frozen Phase-7 gates from v70_0.
GATE_POOLED_RHO = 0.25
GATE_DELTA_R2 = 0.05
GATE_FAMILY_RHO = 0.20
GATE_POSITIVE_INSTANCE_FRAC = 0.70

REQUIRED_PROVIDER_SCHEMA = """
Phase7/V_1_0/code/phase7_hamiltonian_provider.py must expose:

    def build_h4_instances():
        return [(instance_id, H, reference_index, metadata), ...]

    def build_lih_instances():
        return [(instance_id, H, reference_index, metadata), ...]

H must be a real or complex Hermitian numpy array.
reference_index identifies the determinant/configuration used for EN2 control.
metadata is a JSON-serialisable dict.

This provider must reproduce the Phase5 basis and fixed-sector conventions.
"""


@dataclass
class CandidateRow:
    family: str
    instance: str
    k: int
    en2: float
    soft_prominence: float
    robust_score: float
    r_subspace: float
    discovery_seed: int
    heldout_seed: int


def repo_root_from_script() -> Path:
    # .../Phase7/V_1_0/code/script.py -> repository root
    p = Path(__file__).resolve()
    return p.parents[3]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mw_cancel_magnitude(
    *,
    evals: np.ndarray,
    B: np.ndarray,
    i: int,
    eps_neighbor: float,
    energy_reg: float,
):
    """
    Magnitude-preserving counterpart of the frozen C_matrix construction.

    Same A_m terms as Phase2/3, but returns ||sum_m A_m||_F instead of
    ||sum_m A_m||_F / sum_m ||A_m||_F.
    """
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
        A = 0.5 * (A + A.conj().T)
        sumA += A
        sum_normA += float(np.linalg.norm(A, ord="fro"))

    if sum_normA <= 0.0 or not np.isfinite(sum_normA):
        return None

    magnitude = float(np.linalg.norm(sumA, ord="fro"))
    if not np.isfinite(magnitude):
        return None
    return magnitude


def score_candidates_magnitude_weighted(
    H: np.ndarray,
    discovery_seed: int,
    system_meta: Dict[str, Any],
    adapter,
) -> List[Dict[str, Any]]:
    """
    v70_2 score.

    Everything is inherited from the frozen adapter except the final
    cancellation observable: C -> M = ||sum A_m||_F.
    """
    H = np.asarray(H, dtype=complex)
    evals, V_real = np.linalg.eigh(H)
    order = np.argsort(evals.real)
    evals = np.asarray(evals[order].real, dtype=float)
    V_real = np.asarray(V_real[:, order], dtype=complex)

    # Preserve the frozen H4 eligibility regression check if present.
    if hasattr(adapter, "_validate_h4_eligibility"):
        adapter._validate_h4_eligibility(evals, system_meta)

    bitmasks = [int(x) for x in system_meta["determinant_bitmasks"]]
    n_spin_orbitals = int(system_meta["n_spin_orbitals"])
    if len(bitmasks) != H.shape[0]:
        raise ValueError("determinant_bitmasks length does not match H dimension")

    eps_neighbor = float(getattr(adapter, "EPS_NEIGHBOR", 0.05))
    energy_reg = float(getattr(adapter, "ENERGY_REG", 1e-3))
    n_terms = int(getattr(adapter, "PERTURB_TERMS", 15))

    null_seed = adapter._stable_hash_int(
        f"PHASE7|NULL|{discovery_seed}|{system_meta.get('instance_id','')}"
    )
    V_null = adapter._haar_unitary(H.shape[0], null_seed)

    per_family: Dict[str, Dict[int, float]] = {
        "dephasing": {},
        "transverse": {},
    }

    for family in ("dephasing", "transverse"):
        pseed = adapter._stable_hash_int(
            f"PHASE7|FROZEN|{family.upper()}|{discovery_seed}|"
            f"{system_meta.get('instance_id','')}"
        )

        dH = adapter._build_family_perturbation(
            family=family,
            bitmasks=bitmasks,
            n_spin_orbitals=n_spin_orbitals,
            seed=pseed,
            n_terms=n_terms,
            full_qubit_space=bool(
                system_meta.get("synthetic_full_qubit_space", False)
            ),
        )

        B_real = V_real.conj().T @ (dH @ V_real)
        B_null = V_null.conj().T @ (dH @ V_null)

        for k in range(H.shape[0] - 1):
            mr = _mw_cancel_magnitude(
                evals=evals,
                B=B_real,
                i=k,
                eps_neighbor=eps_neighbor,
                energy_reg=energy_reg,
            )
            mn = _mw_cancel_magnitude(
                evals=evals,
                B=B_null,
                i=k,
                eps_neighbor=eps_neighbor,
                energy_reg=energy_reg,
            )
            if mr is not None and mn is not None:
                per_family[family][k] = float(mr - mn)

    eligible = set(per_family["dephasing"]).intersection(
        per_family["transverse"]
    )
    n_pairs = H.shape[0] - 1

    robust = {
        k: min(
            per_family["dephasing"][k],
            per_family["transverse"][k],
        )
        for k in eligible
    }

    rows: List[Dict[str, Any]] = []
    for k in sorted(eligible):
        controls = adapter._local_controls(k, eligible, n_pairs)
        if not controls:
            continue

        bg = float(np.median([robust[c] for c in controls]))
        prom = float(robust[k] - bg)

        rows.append({
            "k": int(k),
            # Keep this field name so the frozen v70_1 evaluation machinery
            # can be reused without changing matching/regression code.
            "soft_prominence": prom,
            "robust_score": float(robust[k]),
            "eligible": True,
            "delta_m_dephasing": float(per_family["dephasing"][k]),
            "delta_m_transverse": float(per_family["transverse"][k]),
            "local_background": bg,
            "score_definition": "magnitude_weighted_M_equals_norm_sumA",
        })

    return rows


def assert_hermitian(H: np.ndarray, name: str) -> None:
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"{name}: H must be square, got {H.shape}")
    if not np.allclose(H, H.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError(f"{name}: H is not Hermitian")


def eigenpairs(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(H)
    order = np.argsort(vals.real)
    return vals[order].real, vecs[:, order]


def en2_for_eigenpair_proxy(
    H: np.ndarray,
    eigvecs: np.ndarray,
    k: int,
    reference_index: int,
) -> float:
    """
    Frozen Phase-7 energetic control for an eigenpair.

    Step 1: compute the project-consistent determinant/configuration EN2-like
    score relative to the reference determinant r:

        e_i = |H_ir|^2 / (|H_ii - H_rr| + eps)

    Step 2: map that determinant-level EN2 information into the adjacent
    eigenpair (k,k+1) by probability-weighted expectation over both eigenvectors:

        EN2_pair(k) =
            0.5 * sum_i e_i * (|V_ik|^2 + |V_i,k+1|^2)

    This is a control-variable bridge, not a claim that EN2 itself is an
    eigenstate-pair method.  It is frozen before Phase-7 outcomes are inspected.
    """
    n = H.shape[0]
    if not (0 <= reference_index < n):
        raise ValueError("reference_index out of range")

    diag = np.real(np.diag(H))
    er = float(diag[reference_index])

    scores = np.zeros(n, dtype=float)
    for i in range(n):
        if i == reference_index:
            continue
        coupling = abs(H[i, reference_index])
        denom = abs(float(diag[i]) - er) + EPS
        scores[i] = float((coupling * coupling) / denom)

    w0 = np.abs(eigvecs[:, k]) ** 2
    w1 = np.abs(eigvecs[:, k + 1]) ** 2
    return float(0.5 * (np.dot(scores, w0) + np.dot(scores, w1)))


def perturbation_matrix(n: int, seed: int, kind: str, scale: float = 1e-3) -> np.ndarray:
    """
    Held-out perturbations used ONLY for outcome measurement.
    These are not the perturbations used by the frozen adapter to score Soft Spaces.
    """
    rng = np.random.default_rng(seed)

    if kind == "dephasing":
        d = rng.normal(size=n)
        P = np.diag(d)
    elif kind == "transverse":
        A = rng.normal(size=(n, n))
        P = (A + A.T) / 2.0
        np.fill_diagonal(P, 0.0)
    elif kind == "mixed":
        A = rng.normal(size=(n, n))
        P = (A + A.T) / 2.0
    else:
        raise ValueError(kind)

    norm = np.linalg.norm(P, ord="fro")
    if norm <= EPS:
        return P
    return scale * P / norm


def subspace_rotation(H: np.ndarray, k: int, P: np.ndarray) -> float:
    _, V0 = eigenpairs(H)
    _, V1 = eigenpairs(H + P)

    U0 = V0[:, [k, k + 1]]
    U1 = V1[:, [k, k + 1]]

    angles = subspace_angles(U0, U1)
    theta_max = float(np.max(angles))
    return float(np.sin(theta_max))


def synthetic_avoided_crossing_instances() -> List[Tuple[str, np.ndarray, int, Dict[str, Any]]]:
    """
    Independent synthetic family frozen in v70_1.

    8x8 real-symmetric Hamiltonians.  A tunable 2x2 block generates an avoided
    crossing while weak fixed couplings connect it to six spectator levels.
    No Soft-Space outcome is used to choose parameters.
    """
    out = []
    lambdas = (-0.30, -0.20, -0.12, -0.06, 0.00, 0.06, 0.12, 0.20, 0.30)
    coupling = 0.035

    for idx, lam in enumerate(lambdas):
        H = np.diag(np.array([-1.4, -0.9, -0.45, -lam, lam, 0.55, 0.95, 1.45], dtype=float))
        H[3, 4] = H[4, 3] = coupling

        # Frozen weak spectator couplings.
        fixed = [
            (2, 3, 0.014),
            (2, 4, -0.011),
            (3, 5, 0.013),
            (4, 5, -0.016),
            (1, 3, 0.006),
            (4, 6, -0.007),
        ]
        for i, j, g in fixed:
            H[i, j] = H[j, i] = g

        out.append(
            (
                f"synthetic_lambda_{lam:+.2f}",
                H,
                0,
                {
                    "lambda": lam,
                    "family": "Synthetic",
                    "index": idx,
                    "instance_id": f"synthetic_lambda_{lam:+.2f}",
                    "determinant_bitmasks": list(range(8)),
                    "n_spin_orbitals": 3,
                    "synthetic_full_qubit_space": True,
                },
            )
        )
    return out


def validate_adapter(adapter_path: Path) -> Tuple[bool, str]:
    if not adapter_path.exists():
        return False, f"Missing frozen adapter: {adapter_path}"
    try:
        mod = load_module(adapter_path, "phase23_frozen_adapter")
    except Exception as exc:
        return False, f"Adapter import failed: {exc}"
    if not hasattr(mod, "score_candidates"):
        return False, "Adapter lacks score_candidates(H, discovery_seed, system_meta)"
    return True, "OK"


def validate_provider(provider_path: Path) -> Tuple[bool, str]:
    if not provider_path.exists():
        return False, f"Missing Hamiltonian provider: {provider_path}"
    try:
        mod = load_module(provider_path, "phase7_hamiltonian_provider")
    except Exception as exc:
        return False, f"Provider import failed: {exc}"
    missing = [name for name in ("build_h4_instances", "build_lih_instances") if not hasattr(mod, name)]
    if missing:
        return False, f"Provider missing: {', '.join(missing)}"
    return True, "OK"


def preflight(repo: Path) -> bool:
    p7 = repo / "Phase7" / "V_1_0"
    prereg = p7 / "docs" / "preregistration" / "v70_0_ORTHOGONAL_INFORMATION_PREREGISTRATION.md"
    adapter = p7 / "code" / "phase23_frozen_adapter.py"
    provider = p7 / "code" / "phase7_hamiltonian_provider.py"

    checks = []

    checks.append(("Repository", (repo / ".git").exists(), str(repo)))
    checks.append(("Phase7", p7.exists(), str(p7)))
    checks.append(("Preregistration", prereg.exists(), str(prereg)))

    a_ok, a_msg = validate_adapter(adapter)
    checks.append(("Frozen Phase2/3 adapter", a_ok, a_msg))

    h_ok, h_msg = validate_provider(provider)
    checks.append(("H4/LiH provider", h_ok, h_msg))

    print(f"\nSoft Spaces Phase 7 {VERSION} — PREFLIGHT")
    print("=" * 72)

    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("\nFrozen gates:")
    print(f"  pooled rho >= {GATE_POOLED_RHO:.2f}")
    print(f"  Delta R^2 >= {GATE_DELTA_R2:.2f}")
    print("  positive incremental effect in all 3 families")
    print(f"  >=2/3 families with rho >= {GATE_FAMILY_RHO:.2f}")
    print(f"  positive direction in >= {100*GATE_POSITIVE_INSTANCE_FRAC:.0f}% instances")
    print("  nearest-neighbour EN2 robustness required")

    if prereg.exists():
        print(f"\nPrereg SHA256: {sha256_file(prereg)}")

    all_ok = all(ok for _, ok, _ in checks)
    if not all_ok:
        print("\nSTATUS: BLOCKED")
        print("v70_1 will not execute until the frozen mechanism adapter and")
        print("the Phase5-compatible H4/LiH provider are explicitly installed.")
        print("\nProvider contract:")
        print(REQUIRED_PROVIDER_SCHEMA.strip())
    else:
        print("\nSTATUS: READY")
    return all_ok


def en2_bin_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for (_, _), g in df.groupby(["family", "instance"], sort=False):
        g = g.copy()
        # qcut can collapse duplicate edges; rank first for deterministic bins.
        ranks = g["en2"].rank(method="first")
        q = min(EN2_BINS, len(g))
        if q < 2:
            g["en2_bin"] = 0
        else:
            g["en2_bin"] = pd.qcut(ranks, q=q, labels=False, duplicates="drop")
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def residualize_within_bins(df: pd.DataFrame, col: str) -> np.ndarray:
    means = df.groupby(["family", "instance", "en2_bin"])[col].transform("mean")
    return (df[col] - means).to_numpy(dtype=float)


def grouped_cv_predictions(df: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    pred = np.full(len(df), np.nan, dtype=float)

    # Leave one Hamiltonian instance out globally.
    keys = df["family"].astype(str) + "::" + df["instance"].astype(str)
    for key in keys.unique():
        test = (keys == key).to_numpy()
        train = ~test
        if train.sum() < len(features) + 3 or test.sum() == 0:
            continue

        Xtr = df.loc[train, list(features)].to_numpy(dtype=float)
        ytr = df.loc[train, "r_subspace"].to_numpy(dtype=float)
        Xte = df.loc[test, list(features)].to_numpy(dtype=float)

        model = LinearRegression()
        model.fit(Xtr, ytr)
        pred[test] = model.predict(Xte)

    return pred


def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    df = en2_bin_dataframe(df)

    soft_resid = residualize_within_bins(df, "soft_prominence")
    target_resid = residualize_within_bins(df, "r_subspace")

    rho, p = spearmanr(soft_resid, target_resid, nan_policy="omit")
    out["pooled_matched_rho"] = float(rho)
    out["pooled_matched_rho_p"] = float(p)

    pred_a = grouped_cv_predictions(df, ["en2"])
    pred_b = grouped_cv_predictions(df, ["en2", "soft_prominence"])
    mask = np.isfinite(pred_a) & np.isfinite(pred_b)

    if mask.sum() >= 5:
        y = df.loc[mask, "r_subspace"].to_numpy(dtype=float)
        r2_a = r2_score(y, pred_a[mask])
        r2_b = r2_score(y, pred_b[mask])
    else:
        r2_a = float("nan")
        r2_b = float("nan")

    out["cv_r2_en2_only"] = float(r2_a)
    out["cv_r2_en2_plus_soft"] = float(r2_b)
    out["delta_cv_r2"] = float(r2_b - r2_a)

    family_stats = {}
    positive_families = 0
    family_rho_gate_count = 0

    for fam, g in df.groupby("family", sort=True):
        sr = residualize_within_bins(g, "soft_prominence")
        tr = residualize_within_bins(g, "r_subspace")
        frho, fp = spearmanr(sr, tr, nan_policy="omit")

        pa = grouped_cv_predictions(g, ["en2"])
        pb = grouped_cv_predictions(g, ["en2", "soft_prominence"])
        fm = np.isfinite(pa) & np.isfinite(pb)
        if fm.sum() >= 5:
            yy = g.loc[fm, "r_subspace"].to_numpy(dtype=float)
            fa = r2_score(yy, pa[fm])
            fb = r2_score(yy, pb[fm])
            d = float(fb - fa)
        else:
            fa = fb = d = float("nan")

        if np.isfinite(d) and d > 0:
            positive_families += 1
        if np.isfinite(frho) and frho >= GATE_FAMILY_RHO:
            family_rho_gate_count += 1

        family_stats[fam] = {
            "n": int(len(g)),
            "matched_rho": float(frho),
            "matched_rho_p": float(fp),
            "cv_r2_en2_only": float(fa),
            "cv_r2_en2_plus_soft": float(fb),
            "delta_cv_r2": float(d),
        }

    out["families"] = family_stats
    out["positive_incremental_families"] = int(positive_families)
    out["family_rho_gate_count"] = int(family_rho_gate_count)

    # Instance-level direction: matched-bin covariance sign.
    dirs = []
    for (_, _), g in df.groupby(["family", "instance"], sort=False):
        if len(g) < 3:
            continue
        sr = residualize_within_bins(g, "soft_prominence")
        tr = residualize_within_bins(g, "r_subspace")
        rr, _ = spearmanr(sr, tr, nan_policy="omit")
        if np.isfinite(rr):
            dirs.append(rr > 0)

    pos_frac = float(np.mean(dirs)) if dirs else float("nan")
    out["positive_instance_fraction"] = pos_frac
    out["n_direction_instances"] = len(dirs)

    # Secondary EN2 nearest-neighbour robustness:
    # Pair adjacent candidates in log-EN2 order within each instance and test whether
    # the higher Soft-Space item also has higher target more often than 50%.
    nn_votes = []
    for (_, _), g in df.groupby(["family", "instance"], sort=False):
        gg = g.assign(log_en2=np.log10(g["en2"].to_numpy(dtype=float) + EPS)).sort_values("log_en2")
        rows = list(gg.itertuples())
        for i in range(0, len(rows) - 1, 2):
            a, b = rows[i], rows[i + 1]
            ds = a.soft_prominence - b.soft_prominence
            dt = a.r_subspace - b.r_subspace
            if abs(ds) > EPS and abs(dt) > EPS:
                nn_votes.append(ds * dt > 0)

    nn_frac = float(np.mean(nn_votes)) if nn_votes else float("nan")
    out["nn_en2_direction_fraction"] = nn_frac
    out["nn_pairs"] = len(nn_votes)
    out["nn_robust_positive"] = bool(np.isfinite(nn_frac) and nn_frac > 0.5)

    gates = {
        "G1_pooled_rho": bool(np.isfinite(rho) and rho >= GATE_POOLED_RHO),
        "G2_delta_r2": bool(np.isfinite(out["delta_cv_r2"]) and out["delta_cv_r2"] >= GATE_DELTA_R2),
        "G3_all_families_positive_increment": bool(positive_families == 3),
        "G4_two_of_three_family_rho": bool(family_rho_gate_count >= 2),
        "G5_positive_instance_fraction": bool(np.isfinite(pos_frac) and pos_frac >= GATE_POSITIVE_INSTANCE_FRAC),
        "G6_nn_en2_robustness": bool(out["nn_robust_positive"]),
    }
    out["gates"] = gates
    out["clear_pass"] = bool(all(gates.values()))
    return out


def run_family(
    family: str,
    instances: Iterable[Tuple[str, np.ndarray, int, Dict[str, Any]]],
    adapter,
) -> List[CandidateRow]:
    rows: List[CandidateRow] = []

    perturb_kinds = ("dephasing", "transverse", "mixed")

    for instance_id, H, reference_index, meta in instances:
        H = np.asarray(H)
        assert_hermitian(H, f"{family}/{instance_id}")
        _, V = eigenpairs(H)

        # Freeze discovery seed aggregation exactly here: median over frozen seeds.
        seed_scores: Dict[int, List[Tuple[float, float]]] = {}

        for ds in DISCOVERY_SEEDS:
            cand = score_candidates_magnitude_weighted(H, discovery_seed=ds, system_meta=meta, adapter=adapter)
            for item in cand:
                if not bool(item.get("eligible", True)):
                    continue
                k = int(item["k"])
                if not (0 <= k < H.shape[0] - 1):
                    raise ValueError(f"{family}/{instance_id}: invalid k={k}")
                seed_scores.setdefault(k, []).append(
                    (float(item["soft_prominence"]), float(item.get("robust_score", np.nan)))
                )

        aggregated = {}
        for k, vals in seed_scores.items():
            pvals = np.array([v[0] for v in vals], dtype=float)
            svals = np.array([v[1] for v in vals], dtype=float)
            aggregated[k] = (
                float(np.nanmedian(pvals)),
                float(np.nanmedian(svals)),
            )

        for k, (prom, robust) in aggregated.items():
            en2 = en2_for_eigenpair_proxy(H, V, k, reference_index)

            # Outcome is median over genuinely held-out perturbations.
            target_vals = []
            for hs in HELDOUT_SEEDS:
                kind = perturb_kinds[hs % len(perturb_kinds)]
                P = perturbation_matrix(H.shape[0], hs, kind=kind)
                target_vals.append(subspace_rotation(H, k, P))

            r_sub = float(np.median(target_vals))
            rows.append(
                CandidateRow(
                    family=family,
                    instance=instance_id,
                    k=k,
                    en2=en2,
                    soft_prominence=prom,
                    robust_score=robust,
                    r_subspace=r_sub,
                    discovery_seed=-1,   # aggregated across frozen discovery seeds
                    heldout_seed=-1,     # aggregated across held-out seeds
                )
            )

        print(f"{family:10s} {instance_id:28s} candidates={len(aggregated):4d}")

    return rows


def execute(repo: Path) -> int:
    if not preflight(repo):
        return 2

    p7 = repo / "Phase7" / "V_1_0"
    adapter = load_module(p7 / "code" / "phase23_frozen_adapter.py", "phase23_frozen_adapter")
    provider = load_module(p7 / "code" / "phase7_hamiltonian_provider.py", "phase7_hamiltonian_provider")

    print("\nExecuting Phase 7 v70_2 magnitude-weighted families")
    print("=" * 72)

    rows: List[CandidateRow] = []
    rows.extend(run_family("H4", provider.build_h4_instances(), adapter))
    rows.extend(run_family("LiH", provider.build_lih_instances(), adapter))
    rows.extend(run_family("Synthetic", synthetic_avoided_crossing_instances(), adapter))

    if not rows:
        raise RuntimeError("No eligible candidate rows generated")

    df = pd.DataFrame([asdict(r) for r in rows])
    result = evaluate(df)

    result["version"] = VERSION
    result["soft_space_variant"] = (
        "post-v70_1 magnitude-weighted observable: "
        "M=||sum_m A_m||_F; DeltaM REAL-NULL; same cross-family MIN "
        "and local-prominence construction"
    )
    result["en2_pair_control"] = (
        "determinant EN2-like scores |H_ir|^2/(|H_ii-H_rr|+eps), "
        "probability-weighted over both eigenvectors of the adjacent pair"
    )
    result["n_rows"] = int(len(df))
    result["discovery_seeds"] = list(DISCOVERY_SEEDS)
    result["heldout_seeds"] = list(HELDOUT_SEEDS)
    result["frozen_thresholds"] = {
        "pooled_rho": GATE_POOLED_RHO,
        "delta_r2": GATE_DELTA_R2,
        "family_rho": GATE_FAMILY_RHO,
        "positive_instance_fraction": GATE_POSITIVE_INSTANCE_FRAC,
    }

    results_dir = p7 / "results" / VERSION
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "phase7_v70_2_candidate_metrics.csv"
    json_path = results_dir / "phase7_v70_2_summary.json"
    sha_path = results_dir / "phase7_v70_2_summary.sha256"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    sha = sha256_file(json_path)
    sha_path.write_text(f"{sha}  {json_path.name}\n", encoding="utf-8")

    print("\nRESULT")
    print("=" * 72)
    print(f"Pooled matched rho:        {result['pooled_matched_rho']:+.6f}")
    print(f"CV R2 EN2 only:            {result['cv_r2_en2_only']:+.6f}")
    print(f"CV R2 EN2 + Soft Space:    {result['cv_r2_en2_plus_soft']:+.6f}")
    print(f"Delta CV R2:               {result['delta_cv_r2']:+.6f}")
    print(f"Positive instance fraction:{result['positive_instance_fraction']:.6f}")
    print(f"NN EN2 direction fraction: {result['nn_en2_direction_fraction']:.6f}")
    print("\nGates:")
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")

    print("\nFINAL:")
    print("CLEAR PASS" if result["clear_pass"] else "FAIL")
    print(f"\nSummary SHA256: {sha}")
    print(f"Results: {results_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()

    repo = repo_root_from_script()

    if args.preflight:
        return 0 if preflight(repo) else 2
    return execute(repo)


if __name__ == "__main__":
    raise SystemExit(main())
