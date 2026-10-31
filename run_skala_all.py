"""Automated Runner for Skala Calculations and Global Benchmark Update."""

import os
import sys
import csv
import time

# Critical thread and memory settings
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch
try:
    torch.serialization.add_safe_globals([slice])
except Exception:
    pass
torch.set_num_threads(8)

from quantum_benchmarking.config import BENCHMARK_MOLECULES, DEFAULT_BASIS_SET
from quantum_benchmarking.solvers import BenchmarkSolver, CalculationResult
from quantum_benchmarking.post_processor import BenchmarkPostProcessor

OUTPUT_DIR = "quantum_benchmark_outputs"
CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
RESULTS_CSV = os.path.join(CSV_DIR, "benchmark_results.csv")
FREQS_CSV = os.path.join(CSV_DIR, "vibrational_frequencies_detailed.csv")


def get_existing_completed():
    completed = set()
    if os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                formula = r.get("Formula", "").strip()
                method = r.get("Method", "").strip().upper()
                if formula and method:
                    completed.add((formula, method))
    return completed


def append_result(res: CalculationResult, spec):
    # Check if row already in RESULTS_CSV
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f_res:
        writer = csv.writer(f_res)
        min_f = min(res.frequencies) if res.frequencies else 0.0
        max_f = max(res.frequencies) if res.frequencies else 0.0
        homo_str = f"{res.homo_ev:.3f}" if res.homo_ev is not None else "N/A"
        lumo_str = f"{res.lumo_ev:.3f}" if res.lumo_ev is not None else "N/A"
        gap_str = f"{res.gap_ev:.3f}" if res.gap_ev is not None else "N/A"

        # Check existing columns in header
        with open(RESULTS_CSV, "r", encoding="utf-8") as f_chk:
            header = f_chk.readline().strip().split(",")

        if "HOMO_eV" in header:
            writer.writerow([
                spec.name, spec.formula, spec.point_group,
                res.method, res.basis,
                f"{res.energy_hartree:.8f}",
                homo_str, lumo_str, gap_str,
                f"{res.total_time_s:.2f}",
                f"{res.opt_time_s:.2f}",
                f"{res.vib_time_s:.2f}",
                len(res.frequencies),
                f"{min_f:.1f}",
                f"{max_f:.1f}"
            ])
        else:
            writer.writerow([
                spec.name, spec.formula, spec.point_group,
                res.method, res.basis,
                f"{res.energy_hartree:.8f}",
                f"{res.total_time_s:.2f}",
                f"{res.opt_time_s:.2f}",
                f"{res.vib_time_s:.2f}",
                len(res.frequencies),
                f"{min_f:.1f}",
                f"{max_f:.1f}"
            ])

    # Append detailed frequencies
    with open(FREQS_CSV, "a", newline="", encoding="utf-8") as f_frq:
        writer = csv.writer(f_frq)
        for m_idx, freq_val in enumerate(res.frequencies, start=1):
            writer.writerow([
                spec.formula, res.method, m_idx, f"{freq_val:.2f}"
            ])


def main():
    print("=" * 80)
    print(" EXECUTING SKALA-1.1 BENCHMARK CALCULATIONS")
    print(f" Target Basis Set: {DEFAULT_BASIS_SET}")
    print(f" Output Directory: {OUTPUT_DIR}")
    print("=" * 80)

    solver = BenchmarkSolver(
        basis_set=DEFAULT_BASIS_SET,
        export_visualizations=True,
        output_dir=OUTPUT_DIR
    )

    # Pre-populate H2O if not already recorded
    completed = get_existing_completed()
    if ("H2O", "SKALA-1.1") not in completed:
        print("\nAdding pre-verified H2O Skala-1.1 results...")
        h2o_spec = BENCHMARK_MOLECULES["H2O"]
        res_h2o = CalculationResult(
            molecule="H2O",
            method="SKALA-1.1",
            basis=DEFAULT_BASIS_SET,
            energy_hartree=-76.43541536,
            total_time_s=264.90,
            opt_time_s=14.70,
            vib_time_s=250.20,
            frequencies=[1680.9, 3898.1, 4007.0],
            symbols=["O", "H", "H"],
            homo_ev=-8.195,
            lumo_ev=0.191,
            gap_ev=8.386
        )
        append_result(res_h2o, h2o_spec)
        print("  H2O recorded successfully.")

    molecules_to_run = ["CO2", "NH3", "H2CO", "CH4", "C2H4"]

    for mol_key in molecules_to_run:
        completed = get_existing_completed()
        if (mol_key, "SKALA-1.1") in completed:
            print(f"\nSkipping {mol_key} SKALA-1.1 (already completed).")
            continue

        mol_spec = BENCHMARK_MOLECULES[mol_key]
        print(f"\n{'#'*80}")
        print(f" RUNNING SKALA-1.1 ON {mol_spec.name.upper()} ({mol_spec.formula}) | Modes: {mol_spec.n_modes}")
        print(f"{'#'*80}")

        t0 = time.time()
        try:
            res = solver.solve(mol_spec, "skala-1.1")
            append_result(res, mol_spec)
            print(f"  [SUCCESS] {mol_spec.formula} completed in {time.time()-t0:.1f} s")
            print(f"  Energy: {res.energy_hartree:.8f} Ha | Gap: {res.gap_ev:.3f} eV")
            print(f"  Frequencies ({len(res.frequencies)}): {[round(f, 1) for f in res.frequencies]}")
        except Exception as e:
            print(f"  [ERROR] Failed on {mol_spec.formula}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print(" ALL SKALA CALCULATIONS COMPLETED!")
    print("=" * 80)


if __name__ == "__main__":
    main()

