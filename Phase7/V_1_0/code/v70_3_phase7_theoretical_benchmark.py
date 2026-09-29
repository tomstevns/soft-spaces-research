#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Soft Spaces Phase 7 v70_3 — theoretical benchmark against eigenspace-sensitivity baselines
==========================================================================================

Purpose
-------
This is a post-v70_1/v70_2 theoretical clarification test.

The question is no longer "does Soft Spaces beat EN2?".
The question is:

    Does Soft-Space prominence predict perturbation-induced 2D eigenspace
    rotation comparably to, or independently of, standard eigenspace-
    perturbation quantities that are closer to the target itself?

Primary systems
---------------
H4/STO-3G and LiH/STO-3G from the existing Phase7 Hamiltonian provider.

Synthetic is deliberately excluded from the primary benchmark because both
v70_1 and v70_2 produced zero eligible Soft-Space candidates for every
synthetic instance under the frozen Phase2/3 eligibility rule.  This script
does not change that rule merely to manufacture synthetic candidates.

Soft-Space scores
-----------------
1) Original frozen Phase2/3 prominence:
       median across DISCOVERY_SEEDS of adapter.score_candidates(...)

2) Magnitude-weighted Phase7 v70_2 prominence:
       M = ||sum_m A_m||_F
   with the same REAL-vs-NULL, dephasing/transverse MIN rule and local
   prominence construction as v70_2.

Established comparison quantities
---------------------------------
For each eligible adjacent eigenspace pair U = span{|k>, |k+1>}:

A) inverse_external_gap
   Reciprocal of the spectral separation between the 2D cluster and the
   nearest eigenvalue outside it.  This is the natural spectral-separation
   quantity appearing in Davis-Kahan-type subspace perturbation bounds.

B) heldout_coupling
   Median over held-out perturbations of ||Q dH U||_F.
   This isolates perturbation coupling strength without energy denominators.

C) subspace_susceptibility
   Median over held-out perturbations of

       chi_U = sum_{a in U} sum_{q outside U}
               |<q|dH|a>|^2 / (E_a - E_q)^2

   This is the first-order squared tangent/leakage norm of the subspace and
   is closely related to fidelity susceptibility / quantum metric ideas.

D) EN2 pair control
   Kept only as a secondary energetic reference, using the same pair-level
   aggregation as v70_1/v70_2.

Outcome
-------
The actual finite perturbation target remains

    R_subspace = sin(theta_max(U, U'))

where U' is the corresponding 2D eigenspace after a held-out perturbation.

Evaluation
----------
For each score:
  * pooled Spearman rho with R_subspace;
  * H4 and LiH Spearman rho separately;
  * grouped leave-one-Hamiltonian-instance-out CV R^2.

Incremental tests:
  * susceptibility only
  * susceptibility + original Soft Space
  * susceptibility + magnitude-weighted Soft Space

No preregistered CLEAR-PASS gate is claimed here.  v70_3 is a descriptive,
theory-facing benchmark intended to identify whether Soft Spaces measures
information beyond the standard perturbative sensitivity of the eigenspace.

Requirements
------------
numpy scipy pandas scikit-learn

Run in WSL with the existing Phase5 PySCF environment:

    source Phase5/V_1_0/.venv_phase5/bin/activate
    python -X utf8 -u Phase7/V_1_0/code/v70_3_phase7_theoretical_benchmark.py --preflight
    python -X utf8 -u Phase7/V_1_0/code/v70_3_phase7_theoretical_benchmark.py --run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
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
    from sklearn.preprocessing import StandardScaler
except Exception as exc:
    raise SystemExit(
        "Missing dependency. Install numpy scipy pandas scikit-learn.\n"
        f"Original import error: {exc}"
    )

VERSION = "v70_3"
DISCOVERY_SEEDS = tuple(range(25043000, 25043012))
HELDOUT_SEEDS = tuple(range(47043000, 47043016))
EPS = 1e-12


@dataclass
class CandidateRow:
    family: str
    instance: str
    k: int
    original_soft_prominence: float
    magnitude_soft_prominence: float
    inverse_external_gap: float
    heldout_coupling: float
    subspace_susceptibility: float
    en2_pair: float
    r_subspace: float


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parents[3]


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


def assert_hermitian(H: np.ndarray, label: str) -> None:
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"{label}: Hamiltonian must be square")
    if not np.allclose(H, H.conj().T, atol=1e-10, rtol=1e-10):
        raise ValueError(f"{label}: Hamiltonian is not Hermitian")


def eigenpairs(H: np.ndarray):
    e, V = np.linalg.eigh(np.asarray(H, dtype=complex))
    order = np.argsort(e.real)
    return np.asarray(e[order].real, dtype=float), np.asarray(V[:, order], dtype=complex)


def perturbation_matrix(n: int, seed: int, kind: str, scale: float = 1e-3) -> np.ndarray:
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
        return np.asarray(P, dtype=complex)
    return np.asarray(scale * P / norm, dtype=complex)


def subspace_rotation(H: np.ndarray, k: int, P: np.ndarray) -> float:
    _, V0 = eigenpairs(H)
    _, V1 = eigenpairs(H + P)
    U0 = V0[:, [k, k + 1]]
    U1 = V1[:, [k, k + 1]]
    theta_max = float(np.max(subspace_angles(U0, U1)))
    return float(np.sin(theta_max))


def external_cluster_gap(evals: np.ndarray, k: int) -> float:
    """Distance from the 2D cluster {k,k+1} to the nearest outside eigenvalue."""
    n = len(evals)
    candidates = []
    if k > 0:
        candidates.append(float(evals[k] - evals[k - 1]))
    if k + 2 < n:
        candidates.append(float(evals[k + 2] - evals[k + 1]))
    if not candidates:
        return float("inf")
    positive = [x for x in candidates if x > EPS]
    return min(positive) if positive else EPS


def coupling_and_susceptibility(
    evals: np.ndarray,
    V: np.ndarray,
    k: int,
    P: np.ndarray,
) -> Tuple[float, float]:
    """
    Returns:
      coupling = ||Q P U||_F
      chi      = sum_{a in U,q in Q} |<q|P|a>|^2 / (E_a-E_q)^2
    """
    n = len(evals)
    pair = [k, k + 1]
    q_idx = [i for i in range(n) if i not in pair]

    U = V[:, pair]
    Q = V[:, q_idx]
    C = Q.conj().T @ P @ U
    coupling = float(np.linalg.norm(C, ord="fro"))

    chi = 0.0
    for qi, q in enumerate(q_idx):
        for ai, a in enumerate(pair):
            denom = float(evals[a] - evals[q])
            denom2 = max(denom * denom, EPS * EPS)
            chi += float(abs(C[qi, ai]) ** 2 / denom2)
    return coupling, float(chi)


def en2_for_eigenpair(
    H: np.ndarray,
    eigvecs: np.ndarray,
    k: int,
    reference_index: int,
) -> float:
    """
    Same secondary energetic control used in v70_1/v70_2:
      e_i = |H_ir|^2 / (|H_ii-H_rr| + eps)
      EN2_pair = 0.5 sum_i e_i (|V_ik|^2 + |V_i,k+1|^2)
    """
    n = H.shape[0]
    diag = np.real(np.diag(H))
    er = float(diag[reference_index])

    score = np.zeros(n, dtype=float)
    for i in range(n):
        if i == reference_index:
            continue
        coupling = abs(H[i, reference_index])
        denom = abs(float(diag[i]) - er) + EPS
        score[i] = float((coupling * coupling) / denom)

    w0 = np.abs(eigvecs[:, k]) ** 2
    w1 = np.abs(eigvecs[:, k + 1]) ** 2
    return float(0.5 * (np.dot(score, w0) + np.dot(score, w1)))


def _mw_cancel_magnitude(
    *,
    evals: np.ndarray,
    B: np.ndarray,
    i: int,
    eps_neighbor: float,
    energy_reg: float,
):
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
    return magnitude if np.isfinite(magnitude) else None


def magnitude_score_candidates(
    H: np.ndarray,
    discovery_seed: int,
    system_meta: Dict[str, Any],
    adapter,
) -> List[Dict[str, Any]]:
    H = np.asarray(H, dtype=complex)
    evals, V_real = eigenpairs(H)

    if hasattr(adapter, "_validate_h4_eligibility"):
        adapter._validate_h4_eligibility(evals, system_meta)

    bitmasks = [int(x) for x in system_meta["determinant_bitmasks"]]
    n_spin_orbitals = int(system_meta["n_spin_orbitals"])
    eps_neighbor = float(getattr(adapter, "EPS_NEIGHBOR", 0.05))
    energy_reg = float(getattr(adapter, "ENERGY_REG", 1e-3))
    n_terms = int(getattr(adapter, "PERTURB_TERMS", 15))

    null_seed = adapter._stable_hash_int(
        f"PHASE7|NULL|{discovery_seed}|{system_meta.get('instance_id','')}"
    )
    V_null = adapter._haar_unitary(H.shape[0], null_seed)

    per_family: Dict[str, Dict[int, float]] = {"dephasing": {}, "transverse": {}}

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
            full_qubit_space=bool(system_meta.get("synthetic_full_qubit_space", False)),
        )

        B_real = V_real.conj().T @ (dH @ V_real)
        B_null = V_null.conj().T @ (dH @ V_null)

        for k in range(H.shape[0] - 1):
            mr = _mw_cancel_magnitude(
                evals=evals, B=B_real, i=k,
                eps_neighbor=eps_neighbor, energy_reg=energy_reg
            )
            mn = _mw_cancel_magnitude(
                evals=evals, B=B_null, i=k,
                eps_neighbor=eps_neighbor, energy_reg=energy_reg
            )
            if mr is not None and mn is not None:
                per_family[family][k] = float(mr - mn)

    eligible = set(per_family["dephasing"]).intersection(per_family["transverse"])
    n_pairs = H.shape[0] - 1
    robust = {
        k: min(per_family["dephasing"][k], per_family["transverse"][k])
        for k in eligible
    }

    rows = []
    for k in sorted(eligible):
        controls = adapter._local_controls(k, eligible, n_pairs)
        if not controls:
            continue
        bg = float(np.median([robust[c] for c in controls]))
        rows.append({
            "k": int(k),
            "soft_prominence": float(robust[k] - bg),
            "robust_score": float(robust[k]),
            "eligible": True,
        })
    return rows


def aggregate_soft_scores(
    H: np.ndarray,
    meta: Dict[str, Any],
    adapter,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    original: Dict[int, List[float]] = {}
    magnitude: Dict[int, List[float]] = {}

    for ds in DISCOVERY_SEEDS:
        for item in adapter.score_candidates(H, discovery_seed=ds, system_meta=meta):
            if bool(item.get("eligible", True)):
                original.setdefault(int(item["k"]), []).append(float(item["soft_prominence"]))

        for item in magnitude_score_candidates(H, discovery_seed=ds, system_meta=meta, adapter=adapter):
            if bool(item.get("eligible", True)):
                magnitude.setdefault(int(item["k"]), []).append(float(item["soft_prominence"]))

    original_med = {k: float(np.nanmedian(v)) for k, v in original.items()}
    magnitude_med = {k: float(np.nanmedian(v)) for k, v in magnitude.items()}
    return original_med, magnitude_med


def grouped_cv_r2(df: pd.DataFrame, features: Sequence[str]) -> float:
    pred = np.full(len(df), np.nan, dtype=float)
    keys = df["family"].astype(str) + "::" + df["instance"].astype(str)

    for key in keys.unique():
        test = (keys == key).to_numpy()
        train = ~test
        if train.sum() < len(features) + 5 or test.sum() == 0:
            continue

        Xtr = df.loc[train, list(features)].to_numpy(dtype=float)
        Xte = df.loc[test, list(features)].to_numpy(dtype=float)
        ytr = df.loc[train, "r_subspace"].to_numpy(dtype=float)

        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)

        model = LinearRegression()
        model.fit(Xtr_s, ytr)
        pred[test] = model.predict(Xte_s)

    mask = np.isfinite(pred)
    if mask.sum() < 5:
        return float("nan")
    return float(r2_score(df.loc[mask, "r_subspace"].to_numpy(dtype=float), pred[mask]))


def rho_safe(x, y) -> float:
    r, _ = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float), nan_policy="omit")
    return float(r)


def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    scores = [
        "original_soft_prominence",
        "magnitude_soft_prominence",
        "inverse_external_gap",
        "heldout_coupling",
        "subspace_susceptibility",
        "en2_pair",
    ]

    out: Dict[str, Any] = {"scores": {}, "families": {}}

    for score in scores:
        out["scores"][score] = {
            "pooled_rho": rho_safe(df[score], df["r_subspace"]),
            "grouped_cv_r2": grouped_cv_r2(df, [score]),
        }

    for fam, g in df.groupby("family", sort=True):
        out["families"][fam] = {}
        for score in scores:
            out["families"][fam][score] = {
                "n": int(len(g)),
                "rho": rho_safe(g[score], g["r_subspace"]),
                "grouped_cv_r2": grouped_cv_r2(g, [score]),
            }

    base = grouped_cv_r2(df, ["subspace_susceptibility"])
    plus_original = grouped_cv_r2(
        df, ["subspace_susceptibility", "original_soft_prominence"]
    )
    plus_magnitude = grouped_cv_r2(
        df, ["subspace_susceptibility", "magnitude_soft_prominence"]
    )

    out["incremental"] = {
        "susceptibility_only_cv_r2": base,
        "susceptibility_plus_original_soft_cv_r2": plus_original,
        "delta_original_soft": float(plus_original - base),
        "susceptibility_plus_magnitude_soft_cv_r2": plus_magnitude,
        "delta_magnitude_soft": float(plus_magnitude - base),
    }
    return out


def run_family(
    family: str,
    instances: Iterable[Tuple[str, np.ndarray, int, Dict[str, Any]]],
    adapter,
) -> List[CandidateRow]:
    rows: List[CandidateRow] = []
    perturb_kinds = ("dephasing", "transverse", "mixed")

    for instance_id, H, reference_index, meta in instances:
        H = np.asarray(H, dtype=complex)
        assert_hermitian(H, f"{family}/{instance_id}")
        evals, V = eigenpairs(H)

        original, magnitude = aggregate_soft_scores(H, meta, adapter)
        common = sorted(set(original).intersection(magnitude))

        for k in common:
            target_vals = []
            coupling_vals = []
            chi_vals = []

            for hs in HELDOUT_SEEDS:
                kind = perturb_kinds[hs % len(perturb_kinds)]
                P = perturbation_matrix(H.shape[0], hs, kind=kind)
                target_vals.append(subspace_rotation(H, k, P))
                coupling, chi = coupling_and_susceptibility(evals, V, k, P)
                coupling_vals.append(coupling)
                chi_vals.append(chi)

            gap = external_cluster_gap(evals, k)

            rows.append(
                CandidateRow(
                    family=family,
                    instance=instance_id,
                    k=int(k),
                    original_soft_prominence=float(original[k]),
                    magnitude_soft_prominence=float(magnitude[k]),
                    inverse_external_gap=float(1.0 / max(gap, EPS)),
                    heldout_coupling=float(np.median(coupling_vals)),
                    subspace_susceptibility=float(np.median(chi_vals)),
                    en2_pair=float(en2_for_eigenpair(H, V, k, reference_index)),
                    r_subspace=float(np.median(target_vals)),
                )
            )

        print(f"{family:6s} {instance_id:28s} common_candidates={len(common):4d}")

    return rows


def validate_adapter(path: Path):
    if not path.exists():
        return False, f"Missing adapter: {path}"
    try:
        mod = load_module(path, "phase23_frozen_adapter")
    except Exception as exc:
        return False, f"Adapter import failed: {exc}"
    required = [
        "score_candidates", "_stable_hash_int", "_haar_unitary",
        "_build_family_perturbation", "_local_controls"
    ]
    missing = [x for x in required if not hasattr(mod, x)]
    return (not missing), ("OK" if not missing else "Missing: " + ", ".join(missing))


def validate_provider(path: Path):
    if not path.exists():
        return False, f"Missing provider: {path}"
    try:
        mod = load_module(path, "phase7_hamiltonian_provider")
    except Exception as exc:
        return False, f"Provider import failed: {exc}"
    required = ["build_h4_instances", "build_lih_instances"]
    missing = [x for x in required if not hasattr(mod, x)]
    return (not missing), ("OK" if not missing else "Missing: " + ", ".join(missing))


def preflight(repo: Path) -> bool:
    p7 = repo / "Phase7" / "V_1_0"
    adapter_path = p7 / "code" / "phase23_frozen_adapter.py"
    provider_path = p7 / "code" / "phase7_hamiltonian_provider.py"

    checks = [
        ("Repository", (repo / ".git").exists(), str(repo)),
        ("Phase7", p7.exists(), str(p7)),
    ]
    aok, amsg = validate_adapter(adapter_path)
    pok, pmsg = validate_provider(provider_path)
    checks += [
        ("Frozen Phase2/3 adapter", aok, amsg),
        ("H4/LiH provider", pok, pmsg),
    ]

    print(f"\nSoft Spaces Phase 7 {VERSION} — PREFLIGHT")
    print("=" * 72)
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print("\nPrimary theoretical comparators:")
    print("  inverse external spectral gap     [Davis-Kahan inspired]")
    print("  held-out Q dH U coupling norm     [coupling-only control]")
    print("  subspace susceptibility chi_U      [Kato/QGT inspired]")
    print("  EN2 pair score                     [secondary energetic control]")
    print("\nSynthetic: excluded; v70_1/v70_2 had zero eligible frozen-mechanism candidates.")

    ready = all(ok for _, ok, _ in checks)
    print("\nSTATUS:", "READY" if ready else "BLOCKED")
    return ready


def execute(repo: Path) -> int:
    if not preflight(repo):
        return 2

    p7 = repo / "Phase7" / "V_1_0"
    adapter = load_module(p7 / "code" / "phase23_frozen_adapter.py", "phase23_frozen_adapter")
    provider = load_module(p7 / "code" / "phase7_hamiltonian_provider.py", "phase7_hamiltonian_provider")

    print("\nExecuting Phase 7 v70_3 theoretical benchmark")
    print("=" * 72)

    rows: List[CandidateRow] = []
    rows.extend(run_family("H4", provider.build_h4_instances(), adapter))
    rows.extend(run_family("LiH", provider.build_lih_instances(), adapter))

    if not rows:
        raise RuntimeError("No common eligible H4/LiH candidates generated")

    df = pd.DataFrame([asdict(r) for r in rows])
    result = evaluate(df)
    result["version"] = VERSION
    result["purpose"] = (
        "Post-v70_1/v70_2 theoretical benchmark of Soft Space against "
        "direct eigenspace-sensitivity quantities."
    )
    result["synthetic_status"] = (
        "Excluded from primary benchmark because frozen mechanism produced "
        "zero eligible synthetic candidates in both v70_1 and v70_2."
    )
    result["n_rows"] = int(len(df))
    result["discovery_seeds"] = list(DISCOVERY_SEEDS)
    result["heldout_seeds"] = list(HELDOUT_SEEDS)

    results_dir = p7 / "results" / VERSION
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "phase7_v70_3_candidate_metrics.csv"
    json_path = results_dir / "phase7_v70_3_summary.json"
    sha_path = results_dir / "phase7_v70_3_summary.sha256"

    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    sha = sha256_file(json_path)
    sha_path.write_text(f"{sha}  {json_path.name}\n", encoding="utf-8")

    print("\nRESULT — pooled")
    print("=" * 72)
    for name, stats in result["scores"].items():
        print(
            f"{name:30s} "
            f"rho={stats['pooled_rho']:+.6f}  "
            f"CV_R2={stats['grouped_cv_r2']:+.6f}"
        )

    inc = result["incremental"]
    print("\nIncremental beyond subspace susceptibility:")
    print(f"  susceptibility only CV_R2:       {inc['susceptibility_only_cv_r2']:+.6f}")
    print(f"  + original Soft Space:           {inc['susceptibility_plus_original_soft_cv_r2']:+.6f}")
    print(f"    Delta R2:                      {inc['delta_original_soft']:+.6f}")
    print(f"  + magnitude-weighted Soft Space: {inc['susceptibility_plus_magnitude_soft_cv_r2']:+.6f}")
    print(f"    Delta R2:                      {inc['delta_magnitude_soft']:+.6f}")

    print("\nFamily rhos:")
    for fam, methods in result["families"].items():
        print(f"  {fam}")
        for name, stats in methods.items():
            print(f"    {name:28s} rho={stats['rho']:+.6f}")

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
