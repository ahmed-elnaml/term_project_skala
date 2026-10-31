"""Top-Level Runner for Quantum Chemical & ML Vibrational Benchmarking.

Runs the complete workflow:
1. Executes quantum chemical & machine learning solvers for H2O, NH3, CH4, CO2, H2CO, C2H4
   with the def2-TZVPPD basis set across MACE (analytical Hessian), Skala-1.1, PBE, and B3LYP.
2. Generates Avogadro visualization files (.cube, .molden, .log, .xyz).
3. Executes post-processing, comparing against NIST CCCBDB experimental & CCSD(T) benchmarks.
4. Generates publication-ready figures and reports in the output folder.
"""

import os
import sys

# Critical thread and memory settings before any library imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

from quantum_benchmarking.config import (
    BENCHMARK_MOLECULES,
    AVAILABLE_METHODS,
    DEFAULT_BASIS_SET
)
from quantum_benchmarking.main_solver import run_benchmark_suite
from quantum_benchmarking.post_processor import BenchmarkPostProcessor


def run_full_pipeline(
    molecules=None,
    methods=None,
    basis_set=DEFAULT_BASIS_SET,
    output_dir="quantum_benchmark_outputs",
    export_visualizations=True
):
    if molecules is None:
        molecules = ["H2O", "NH3", "CH4", "CO2", "H2CO", "C2H4"]
    if methods is None:
        methods = ["mace", "pbe", "b3lyp", "wb97m-d3bj", "skala-1.1"]

    print("\n" + "=" * 80)
    print(" STARTING COMPLETE QUANTUM & ML BENCHMARK PIPELINE")
    print(f" Target Molecules:  {molecules}")
    print(f" Target Methods:    {methods}")
    print(f" Basis Function:    {basis_set}")
    print(f" Output Directory:  {output_dir}")
    print("=" * 80 + "\n")

    # Step 1: Run Calculations
    run_benchmark_suite(
        molecule_keys=molecules,
        methods=methods,
        basis_set=basis_set,
        output_dir=output_dir,
        export_visualizations=export_visualizations
    )

    # Step 2: Run Post-Processing & Comparative Evaluation
    processor = BenchmarkPostProcessor(output_dir=output_dir)
    processor.run_all()

    print("\n" + "=" * 80)
    print(" ALL TASKS SUCCESSFULLY COMPLETED!")
    print(f" Check '{output_dir}/' for all results, Avogadro files, plots, and reports.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Full Benchmark Pipeline")
    parser.add_argument("--molecules", "-m", nargs="+", default=["H2O", "NH3", "CH4", "CO2", "H2CO", "C2H4"])
    parser.add_argument("--methods", nargs="+", default=["mace", "pbe", "b3lyp", "wb97m-d3bj", "skala-1.1"])
    parser.add_argument("--basis", type=str, default=DEFAULT_BASIS_SET)
    parser.add_argument("--output-dir", "-o", type=str, default="quantum_benchmark_outputs")
    parser.add_argument("--no-cubes", action="store_true")
    args = parser.parse_args()

    run_full_pipeline(
        molecules=args.molecules,
        methods=args.methods,
        basis_set=args.basis,
        output_dir=args.output_dir,
        export_visualizations=not args.no_cubes
    )
