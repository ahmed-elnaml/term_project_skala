"""Main Benchmark Solver CLI and Batch Orchestrator.

Executes quantum chemical and machine learning benchmarks for any molecule
using MACE-OFF23 (analytical Hessian), Skala-1.1 (analytical gradients),
and PySCF DFT (PBE, B3LYP) with def2-TZVPPD.
"""

import os
import sys
import argparse
import csv
import time
from typing import List, Dict, Optional

# Set environment before any scientific packages load
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

from .config import (
    BENCHMARK_MOLECULES,
    AVAILABLE_METHODS,
    DEFAULT_BASIS_SET,
    MoleculeSpec
)
from .solvers import BenchmarkSolver, CalculationResult


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified Quantum & ML Benchmark Solver (MACE, Skala, PBE, B3LYP with def2-TZVPPD)"
    )
    parser.add_argument(
        "--molecules", "-m",
        nargs="+",
        default=["H2O", "NH3", "CH4", "CO2", "H2CO", "C2H4"],
        help="List of molecule formulas to benchmark (e.g. H2O NH3 CH4 CO2 H2CO C2H4) or 'all'."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["mace", "pbe", "b3lyp", "wb97m-d3bj", "skala-1.1"],
        help=f"List of methods to benchmark (Available: {AVAILABLE_METHODS})."
    )
    parser.add_argument(
        "--basis",
        type=str,
        default=DEFAULT_BASIS_SET,
        help=f"Electronic structure basis set (Default: {DEFAULT_BASIS_SET})."
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="quantum_benchmark_outputs",
        help="Directory to store CSVs, cubes, molden, and Avogadro logs."
    )
    parser.add_argument(
        "--no-cubes",
        action="store_true",
        help="Skip generating large 3D volumetric .cube files for faster execution."
    )
    parser.add_argument(
        "--opt-fmax",
        type=float,
        default=0.005,
        help="Force convergence threshold in eV/Angstrom for geometry relaxation (Default: 0.005)."
    )
    return parser.parse_args()


def run_benchmark_suite(
    molecule_keys: List[str],
    methods: List[str],
    basis_set: str = DEFAULT_BASIS_SET,
    output_dir: str = "benchmark_outputs",
    export_visualizations: bool = True,
    opt_fmax: float = 0.005
) -> List[CalculationResult]:
    """Programmatic entry point for running the benchmark suite."""
    print("=" * 80)
    print(" QUANTUM & MACHINE LEARNING BENCHMARK SUITE")
    print(f" Target Basis Set: {basis_set}")
    print(f" Methods:          {', '.join([m.upper() for m in methods])}")
    print(f" Molecules:        {', '.join(molecule_keys)}")
    print(f" Output Directory: {output_dir}")
    print("=" * 80)

    solver = BenchmarkSolver(
        basis_set=basis_set,
        opt_fmax=opt_fmax,
        export_visualizations=export_visualizations,
        output_dir=output_dir
    )

    results_csv = os.path.join(solver.dirs["csv"], "benchmark_results.csv")
    freqs_csv = os.path.join(solver.dirs["csv"], "vibrational_frequencies_detailed.csv")

    # Check existing completed runs to avoid duplicate execution
    existing_completed = set()
    results_file_exists = os.path.exists(results_csv) and os.path.getsize(results_csv) > 0
    freqs_file_exists = os.path.exists(freqs_csv) and os.path.getsize(freqs_csv) > 0

    if results_file_exists:
        try:
            with open(results_csv, mode="r", encoding="utf-8") as f_chk:
                reader = csv.DictReader(f_chk)
                for row in reader:
                    formula = row.get("Formula", "").strip()
                    method = row.get("Method", "").strip().upper()
                    if formula and method:
                        existing_completed.add((formula, method))
        except Exception as e:
            print(f"[Warning] Failed reading existing CSV: {e}")

    all_results: List[CalculationResult] = []

    # Open CSVs in append mode if existing, else write mode with headers
    f_res = open(results_csv, mode="a" if results_file_exists else "w", newline="", encoding="utf-8")
    f_frq = open(freqs_csv, mode="a" if freqs_file_exists else "w", newline="", encoding="utf-8")

    try:
        res_writer = csv.writer(f_res)
        if not results_file_exists:
            res_writer.writerow([
                "Molecule", "Formula", "Point_Group", "Method", "Basis",
                "Energy_Hartree", "Total_Time_s", "Opt_Time_s", "Vib_Time_s",
                "N_Frequencies", "Min_Freq_cm-1", "Max_Freq_cm-1"
            ])
            f_res.flush()

        frq_writer = csv.writer(f_frq)
        if not freqs_file_exists:
            frq_writer.writerow([
                "Molecule", "Method", "Mode_Index", "Computed_Freq_cm-1"
            ])
            f_frq.flush()

        total_runs = len(molecule_keys) * len(methods)
        run_count = 0

        for mol_key in molecule_keys:
            if mol_key not in BENCHMARK_MOLECULES:
                print(f"\n[Warning] Molecule '{mol_key}' not found in registry; skipping.")
                continue

            mol_spec = BENCHMARK_MOLECULES[mol_key]
            print(f"\n{'#'*80}")
            print(f" MOLECULE: {mol_spec.name.upper()} ({mol_spec.formula}) | Point Group: {mol_spec.point_group} | Modes: {mol_spec.n_modes}")
            print(f"{'#'*80}")

            for method in methods:
                run_count += 1
                method_tag = method.upper()
                canonical_tag = "WB97M-D3BJ" if "WB97M" in method_tag else method_tag

                if (mol_spec.formula, canonical_tag) in existing_completed:
                    print(f"\n[{run_count}/{total_runs}] Skipping {canonical_tag} on {mol_spec.formula} (already computed).")
                    continue

                print(f"\n[{run_count}/{total_runs}] Running {canonical_tag} on {mol_spec.formula}...")

                try:
                    res = solver.solve(mol_spec, method)
                    all_results.append(res)

                    min_f = min(res.frequencies) if res.frequencies else 0.0
                    max_f = max(res.frequencies) if res.frequencies else 0.0

                    print(f"      Status:     SUCCESS")
                    print(f"      Energy:     {res.energy_hartree:.8f} Ha")
                    print(f"      Wall Time:  {res.total_time_s:.2f} s (Opt: {res.opt_time_s:.2f} s | Vib: {res.vib_time_s:.2f} s)")
                    print(f"      Modes ({len(res.frequencies)}): {[round(f, 1) for f in res.frequencies]}")

                    # Write master row
                    res_writer.writerow([
                        mol_spec.name, mol_spec.formula, mol_spec.point_group,
                        res.method, res.basis,
                        f"{res.energy_hartree:.8f}",
                        f"{res.total_time_s:.2f}",
                        f"{res.opt_time_s:.2f}",
                        f"{res.vib_time_s:.2f}",
                        len(res.frequencies),
                        f"{min_f:.1f}",
                        f"{max_f:.1f}"
                    ])
                    f_res.flush()

                    # Write detailed mode-by-mode rows
                    for m_idx, freq_val in enumerate(res.frequencies, start=1):
                        frq_writer.writerow([
                            mol_spec.formula, res.method, m_idx, f"{freq_val:.2f}"
                        ])
                    f_frq.flush()

                except Exception as e:
                    print(f"      Status:     ERROR - {str(e)}")
                    import traceback
                    traceback.print_exc()
    finally:
        f_res.close()
        f_frq.close()

    print(f"\n{'='*80}")
    print(f" Benchmark calculations complete!")
    print(f" Master summary exported to:     {results_csv}")
    print(f" Frequency details exported to:  {freqs_csv}")
    print(f"{'='*80}")

    return all_results


def main():
    args = parse_arguments()

    # Handle 'all' molecule selection
    if "all" in [m.lower() for m in args.molecules]:
        selected_molecules = list(BENCHMARK_MOLECULES.keys())
    else:
        selected_molecules = args.molecules

    run_benchmark_suite(
        molecule_keys=selected_molecules,
        methods=args.methods,
        basis_set=args.basis,
        output_dir=args.output_dir,
        export_visualizations=not args.no_cubes,
        opt_fmax=args.opt_fmax
    )


if __name__ == "__main__":
    main()
