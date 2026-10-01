#!/usr/bin/env python3
"""Opret Soft Spaces II-strukturen fra whitepaper v0.2.

Gem filen i roden af SoftSpaces_Phase2 og kør:
    python bootstrap_softspaces_ii_structure.py

Alternativt:
    python bootstrap_softspaces_ii_structure.py --root "C:\\Users\\tomst\\PycharmProjects\\SoftSpaces_Phase2"
    python bootstrap_softspaces_ii_structure.py --dry-run

Kun Python-standardbiblioteket bruges. Eksisterende filer bevares.
"""

from pathlib import Path
import argparse
import sys


PROGRAMME = "SoftSpaces_II_Geometric_Extensions"
VERSION = "V_1_0"

# Whitepaperets struktur, suppleret med undervisningsnoter,
# adskilte forsøgsmapper og mapper til hver af de seks etaper.
DIRECTORIES = (
    "docs/whitepaper",
    "docs/theory_ledger",
    "docs/preregistration",
    "docs/learning_notes",
    "docs/decisions",
    "code/core",
    "code/analytic_models",
    "code/experiments/exploratory",
    "code/experiments/confirmatory",
    "config",
    "results/G0",
    "results/G1",
    "results/G2",
    "results/G3",
    "results/G4",
    "results/G5",
    "figures",
    "logs",
    "references",
)

README = """# Soft Spaces II — Geometric and Continuous Extensions

Programme structure based on whitepaper v0.2, 1 October 2026.
V_1_0 is the directory version; v0.2 is the whitepaper version.

## Scientific boundary

Phase 1–7 remain closed historical evidence. This programme does not
change their definitions, thresholds, results or claim boundaries.
Architecture comes before metrics. New observables require a mathematical
construction, invariance principle, physical model or operational task.

## Directory guide

| Directory | Purpose |
|---|---|
| docs/whitepaper | Authoritative whitepaper and subsequent explicit revisions |
| docs/theory_ledger | Definitions, proofs, invariance requirements and open questions |
| docs/preregistration | Frozen protocols and their hashes before confirmatory runs |
| docs/learning_notes | Danish explanations at upper-secondary-school level |
| docs/decisions | Dated decisions and relevant conclusions from conversations |
| code/core | Implementations of audited definitions |
| code/analytic_models | Exact 2x2, 3x3 and rank-2 4x4 models |
| code/experiments/exploratory | Exploratory work, clearly labelled |
| code/experiments/confirmatory | Confirmatory work under frozen protocols |
| config | Explicit parameter, measure and run configurations |
| results/G0–G5 | Outputs separated by programme stage |
| figures | Figures with provenance to source results |
| logs | Run logs |
| references | Bibliography and reference notes |

## Stages and stop conditions

| Stage | Work | Stop condition |
|---|---|---|
| G0 | Theory lock: definitions, invariance, discrete limit and kernel identity | No coherent invariant formulation |
| G1 | Exact small models and numerical checks | New quantities reduce trivially to known susceptibility |
| G2 | Synthetic separation of magnitude, gap and coherence | Orthogonality is a parameterization artefact |
| G3 | Frozen cross-family benchmark | No independent held-out information |
| G4 | Physical transfer | Failed independent replication |
| G5 | Task-level QC/hardware relevance | No task-level advantage against a fair baseline |

Progress depends on these gates, not calendar deadlines.
Neither the bootstrap nor this README constitutes a preregistration.

## Next files to write

- docs/theory_ledger/THEORY_LEDGER_v0_2.md
- docs/preregistration/G1_ANALYTIC_MODELS_PREREG.md
- code/core/continuous_softspace.py
- code/core/projector_geometry.py
- code/analytic_models/model_2x2.py
- code/analytic_models/model_3x3_cancellation.py
- code/analytic_models/model_4x4_rank2.py

These files are intentionally not created as empty implementations.
Place the full whitepaper v0.2 in docs/whitepaper; the bootstrap does not
embed or reconstruct the whitepaper.

## Working rules

Preserve magnitude, activity and coherence alongside the operator family.
Use physically justified measures and compare with established projector
geometry. Do not select metrics because they happen to improve a benchmark.
Explain theory through intuition, symbols and concrete examples before
advanced derivations. Save important decisions in docs/decisions.
Never overwrite historical outputs. Hash frozen protocols before runs.
Commit new material using the existing repository; no new repository or
closure tag is created by this script.

The .gitkeep files allow initially empty directories to be tracked by Git.
"""


def create_file_once(path: Path, content: str) -> bool:
    """Exclusive creation also prevents overwriting during a concurrent run."""
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except FileExistsError:
        if not path.is_file():
            raise OSError(f"Forventede en fil, men fandt en mappe: {path}")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Eksisterende PyCharm-projektrod; standard er scriptets mappe.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Vis mapperne uden at oprette noget.")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Projektroden findes ikke som mappe: {root}")
    if root.name.casefold() in {PROGRAMME.casefold(), VERSION.casefold()}:
        parser.error("Vælg roden af SoftSpaces_Phase2, ikke programmets undermappe.")

    target = root / PROGRAMME / VERSION
    print(f"Projektrod: {root}")
    print(f"Nyt program: {target}")
    if args.dry_run:
        for directory in DIRECTORIES:
            print(f"  {target / directory}")
        print("Plan: README.md og .gitkeep i hver mappe. Ingen ændringer udført.")
        return 0

    # Detect path conflicts before starting the creation work.
    expected_dirs = {target, target.parent}
    for directory in DIRECTORIES:
        path = target / directory
        while path != target:
            expected_dirs.add(path)
            path = path.parent
    for path in expected_dirs:
        if path.exists() and not path.is_dir():
            raise OSError(f"En fil spærrer for den ønskede mappe: {path}")
    expected_files = [target / "README.md"] + [
        target / directory / ".gitkeep" for directory in DIRECTORIES
    ]
    for path in expected_files:
        if path.exists() and not path.is_file():
            raise OSError(f"En mappe spærrer for den ønskede fil: {path}")

    created_dirs = 0
    created_files = 0
    for directory in DIRECTORIES:
        path = target / directory
        existed = path.is_dir()
        path.mkdir(parents=True, exist_ok=True)
        created_dirs += not existed
        created_files += create_file_once(path / ".gitkeep", "")
    created_files += create_file_once(target / "README.md", README)
    print(f"Færdig: {created_dirs} nye undermapper og {created_files} nye filer.")
    print("Eksisterende filer er bevaret. Phase 1–7 er ikke ændret.")
    print("Næste skridt: læg whitepaper v0.2 i docs/whitepaper.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as error:
        print(f"Kunne ikke fuldføre oprettelsen: {error}", file=sys.stderr)
        print("Ret problemet og kør igen; allerede oprettede filer bevares.",
              file=sys.stderr)
        sys.exit(1)
