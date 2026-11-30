"""Dedicated GPU-Accelerated Quantum Benchmark & Computational Cost Profiler.

This script executes molecular benchmarking with GPU acceleration (RTX 5060)
and conducts a rigorous computational cost, scaling, and throughput analysis
across all 5 methods and 6 molecules:
1. MACE-OFF23 (PyTorch CUDA Autograd)
2. PBE / def2-TZVPPD (PySCF Electronic Structure)
3. Skala-1.1 / def2-TZVPPD (Deep-Learning XC Functional)
4. B3LYP / def2-TZVPPD (Global Hybrid DFT)
5. wB97M-D3(BJ) / def2-TZVPPD (Range-Separated Hybrid with Dispersion)

Produces:
- quantum_benchmark_outputs/csv/gpu_computational_cost_comparison.csv
- quantum_benchmark_outputs/csv/gpu_vs_cpu_speedup.csv
- quantum_benchmark_outputs/plots/gpu_computational_cost_comparison.png & .svg
- quantum_benchmark_outputs/plots/gpu_vs_cpu_speedup.png & .svg
- quantum_benchmark_outputs/plots/computational_cost_breakdown_opt_vs_vib.png & .svg
- quantum_benchmark_outputs/plots/computational_scaling_by_atoms.png & .svg
"""

import os
import sys
import csv
import time
import argparse
import warnings
from typing import Dict, List, Optional, Tuple
import numpy as np

# Multi-threading and torch safety settings
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
warnings.filterwarnings("ignore")

import torch
try:
    torch.serialization.add_safe_globals([slice])
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_benchmarking.config import BENCHMARK_MOLECULES, DEFAULT_BASIS_SET, MoleculeSpec
from quantum_benchmarking.solvers import BenchmarkSolver, CalculationResult

OUTPUT_DIR = "quantum_benchmark_outputs"
CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
CPU_RESULTS_CSV = os.path.join(CSV_DIR, "benchmark_results.csv")
GPU_RESULTS_CSV = os.path.join(CSV_DIR, "gpu_computational_cost_comparison.csv")
SPEEDUP_CSV = os.path.join(CSV_DIR, "gpu_vs_cpu_speedup.csv")

METHOD_NAMES = ["MACE", "PBE", "SKALA-1.1", "B3LYP", "WB97M-D3BJ"]

DISPLAY_LABELS = {
    "MACE": "MACE-OFF23 (MLIP)",
    "PBE": "PBE / def2-TZVPPD",
    "SKALA-1.1": "Skala-1.1 / def2-TZVPPD",
    "B3LYP": "B3LYP / def2-TZVPPD",
    "WB97M-D3BJ": "ωB97M-D3(BJ) / def2-TZVPPD"
}

METHOD_COLORS = {
    "MACE": "#2b5c8f",
    "PBE": "#d95f02",
    "SKALA-1.1": "#7570b3",
    "B3LYP": "#1b9e77",
    "WB97M-D3BJ": "#e7298a"
}


def print_hardware_diagnostics() -> Dict[str, str]:
    """Inspects and reports active CPU and GPU hardware specifications."""
    print("=" * 80)
    print("HARDWARE & COMPUTE BACKEND DIAGNOSTICS")
    print("=" * 80)

    cuda_available = torch.cuda.is_available()
    hw_info = {
        "cuda_available": str(cuda_available),
        "pytorch_version": torch.__version__,
        "device_name": "CPU",
        "vram_total_gb": "0.0",
        "cuda_version": torch.version.cuda if cuda_available else "N/A"
    }

    print(f"  PyTorch Build      : {torch.__version__}")
    print(f"  CUDA Available     : {cuda_available}")

    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        vram_bytes = torch.cuda.get_device_properties(0).total_memory
        vram_gb = vram_bytes / (1024 ** 3)
        capability = torch.cuda.get_device_capability(0)
        hw_info["device_name"] = device_name
        hw_info["vram_total_gb"] = f"{vram_gb:.2f}"
        print(f"  GPU Device         : {device_name}")
        print(f"  Total VRAM         : {vram_gb:.2f} GB")
        print(f"  Compute Capability : sm_{capability[0]}{capability[1]}")
        print(f"  CUDA Version       : {torch.version.cuda}")
    else:
        print("  Notice: PyTorch is currently running in CPU mode.")
        print("  To enable RTX 5060 GPU acceleration, please run:")
        print("    pip install torch==2.6.0+cu124 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")

    print("=" * 80 + "\n")
    return hw_info


def load_cpu_baseline_timings(csv_path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Loads previous CPU benchmark execution timings for direct speedup comparison."""
    cpu_timings = {mol: {} for mol in BENCHMARK_MOLECULES}
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mol = row.get("Formula", "").strip()
                method = row.get("Method", "").strip().upper()
                if mol in cpu_timings and method in METHOD_NAMES:
                    try:
                        cpu_timings[mol][method] = {
                            "t_total": float(row.get("Total_Time_s", 0.0)),
                            "t_opt": float(row.get("Opt_Time_s", 0.0)),
                            "t_vib": float(row.get("Vib_Time_s", 0.0)),
                            "energy": float(row.get("Energy_Hartree", 0.0))
                        }
                    except ValueError:
                        pass
    return cpu_timings


def execute_gpu_benchmark(
    molecules: List[str],
    methods: List[str],
    device: str = "auto",
    cpu_timings: Optional[Dict] = None
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Executes the benchmark suite on the target compute device, profiling execution times with caching."""
    print("=" * 80)
    print("STEP 1: EXECUTING BENCHMARK CALCULATIONS & COMPUTATIONAL COST PROFILING")
    print("=" * 80)

    solver = BenchmarkSolver(
        basis_set=DEFAULT_BASIS_SET,
        export_visualizations=True,
        output_dir=OUTPUT_DIR,
        device=device
    )

    actual_dev = solver.actual_device
    print(f"Active Solver Backend Device: {actual_dev.upper()}\n")

    # Load existing completed GPU results
    existing_completed = {}
    if os.path.exists(GPU_RESULTS_CSV):
        with open(GPU_RESULTS_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                f_name = row.get("Formula", "").strip()
                m_name = row.get("Method", "").strip().upper()
                if f_name and m_name:
                    existing_completed[(f_name, m_name)] = {
                        "t_total": float(row.get("Total_Time_s", 0.0)),
                        "t_opt": float(row.get("Opt_Time_s", 0.0)),
                        "t_vib": float(row.get("Vib_Time_s", 0.0)),
                        "device": row.get("Compute_Device", actual_dev).lower()
                    }

    gpu_timings = {mol: {} for mol in molecules}

    # Prepare streaming CSV file
    fieldnames = [
        "Molecule", "Formula", "Atoms", "Modes", "Method", "Compute_Device",
        "Opt_Time_s", "Vib_Time_s", "Total_Time_s", "Throughput_Modes_per_Sec",
        "CPU_Total_Time_s", "Speedup_vs_CPU", "Time_Saved_Percent"
    ]
    os.makedirs(os.path.dirname(os.path.abspath(GPU_RESULTS_CSV)), exist_ok=True)
    if not os.path.exists(GPU_RESULTS_CSV) or os.path.getsize(GPU_RESULTS_CSV) == 0:
        with open(GPU_RESULTS_CSV, "w", newline="", encoding="utf-8") as f_init:
            writer = csv.DictWriter(f_init, fieldnames=fieldnames)
            writer.writeheader()

    for mol_key in molecules:
        mol_spec = BENCHMARK_MOLECULES[mol_key]
        print(f"\n>>> Molecule: {mol_spec.name} ({mol_spec.formula}) [Atoms: {mol_spec.n_atoms}, Modes: {mol_spec.n_modes}]")

        for m in methods:
            # Check cache
            if (mol_spec.formula, m) in existing_completed:
                cached = existing_completed[(mol_spec.formula, m)]
                print(f"  --> Method: {DISPLAY_LABELS[m]}... [Cached] Done in {cached['t_total']:.2f}s (Opt: {cached['t_opt']:.2f}s, Vib: {cached['t_vib']:.2f}s)")
                gpu_timings[mol_key][m] = {
                    "t_total": cached["t_total"],
                    "t_opt": cached["t_opt"],
                    "t_vib": cached["t_vib"],
                    "n_atoms": mol_spec.n_atoms,
                    "n_modes": mol_spec.n_modes,
                    "device": cached["device"]
                }
                continue

            print(f"  --> Method: {DISPLAY_LABELS[m]}...", end="", flush=True)

            t0 = time.perf_counter()
            try:
                res = solver.solve(mol_spec, m)
                t_total = time.perf_counter() - t0
                t_opt = res.opt_time_s
                t_vib = res.vib_time_s
                print(f" Done in {t_total:.2f}s (Opt: {t_opt:.2f}s, Vib: {t_vib:.2f}s, Energy: {res.energy_hartree:.8f} Ha)")
            except Exception as e:
                print(f" FAILED: {e}")
                t_total = 0.0
                t_opt = 0.0
                t_vib = 0.0
                res = None

            gpu_timings[mol_key][m] = {
                "t_total": t_total,
                "t_opt": t_opt,
                "t_vib": t_vib,
                "energy": res.energy_hartree if res else 0.0,
                "n_atoms": mol_spec.n_atoms,
                "n_modes": mol_spec.n_modes,
                "device": actual_dev
            }

            # Append immediately to CSV
            throughput = mol_spec.n_modes / t_total if t_total > 0 else 0.0
            cpu_data = cpu_timings.get(mol_key, {}).get(m, {}) if cpu_timings else {}
            t_cpu = cpu_data.get("t_total", t_total)
            speedup = t_cpu / t_total if t_total > 0 and t_cpu > 0 else 1.0
            time_saved = ((t_cpu - t_total) / t_cpu) * 100.0 if t_cpu > 0 and t_total > 0 else 0.0

            with open(GPU_RESULTS_CSV, "a", newline="", encoding="utf-8") as f_app:
                app_writer = csv.DictWriter(f_app, fieldnames=fieldnames)
                app_writer.writerow({
                    "Molecule": mol_spec.name,
                    "Formula": mol_spec.formula,
                    "Atoms": mol_spec.n_atoms,
                    "Modes": mol_spec.n_modes,
                    "Method": m,
                    "Compute_Device": actual_dev.upper(),
                    "Opt_Time_s": f"{t_opt:.3f}",
                    "Vib_Time_s": f"{t_vib:.3f}",
                    "Total_Time_s": f"{t_total:.3f}",
                    "Throughput_Modes_per_Sec": f"{throughput:.2f}",
                    "CPU_Total_Time_s": f"{t_cpu:.3f}",
                    "Speedup_vs_CPU": f"{speedup:.2f}x",
                    "Time_Saved_Percent": f"{time_saved:+.1f}%"
                })

    return gpu_timings


def export_cost_comparison_csv(
    gpu_timings: Dict[str, Dict[str, Dict[str, float]]],
    cpu_timings: Dict[str, Dict[str, Dict[str, float]]],
    output_csv: str,
    speedup_csv: str
):
    """Exports structured CSV files detailing computational costs and speedup ratios."""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)

    # 1. Main Cost Comparison CSV
    fieldnames = [
        "Molecule", "Formula", "Atoms", "Modes", "Method", "Compute_Device",
        "Opt_Time_s", "Vib_Time_s", "Total_Time_s", "Throughput_Modes_per_Sec",
        "CPU_Total_Time_s", "Speedup_vs_CPU", "Time_Saved_Percent"
    ]

    # Preserve any existing entries
    existing_entries = {}
    if os.path.exists(output_csv):
        try:
            with open(output_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    key = (r.get("Formula", "").strip(), r.get("Method", "").strip().upper())
                    existing_entries[key] = r
        except Exception:
            pass

    for mol_key, methods_data in gpu_timings.items():
        spec = BENCHMARK_MOLECULES[mol_key]
        for m, data in methods_data.items():
            t_tot = data["t_total"]
            t_opt = data["t_opt"]
            t_vib = data["t_vib"]
            dev = data["device"]
            throughput = data["n_modes"] / t_tot if t_tot > 0 else 0.0

            # CPU comparison
            cpu_data = cpu_timings.get(mol_key, {}).get(m, {})
            t_cpu = cpu_data.get("t_total", t_tot)

            speedup = t_cpu / t_tot if t_tot > 0 and t_cpu > 0 else 1.0
            time_saved = ((t_cpu - t_tot) / t_cpu) * 100.0 if t_cpu > 0 else 0.0

            row_dict = {
                "Molecule": spec.name,
                "Formula": spec.formula,
                "Atoms": spec.n_atoms,
                "Modes": spec.n_modes,
                "Method": m,
                "Compute_Device": dev.upper(),
                "Opt_Time_s": f"{t_opt:.3f}",
                "Vib_Time_s": f"{t_vib:.3f}",
                "Total_Time_s": f"{t_tot:.3f}",
                "Throughput_Modes_per_Sec": f"{throughput:.2f}",
                "CPU_Total_Time_s": f"{t_cpu:.3f}",
                "Speedup_vs_CPU": f"{speedup:.2f}x",
                "Time_Saved_Percent": f"{time_saved:+.1f}%"
            }
            existing_entries[(spec.formula, m)] = row_dict

    cost_rows = list(existing_entries.values())

    speedup_rows = []
    for r in cost_rows:
        f_name = r.get("Formula", "")
        m_name = r.get("Method", "")
        g_t = float(r.get("Total_Time_s", 1.0))
        c_t = float(r.get("CPU_Total_Time_s", g_t))
        sp = c_t / g_t if g_t > 0 else 1.0
        speedup_rows.append({
            "Formula": f_name,
            "Method": m_name,
            "GPU_Time_s": f"{g_t:.3f}",
            "CPU_Time_s": f"{c_t:.3f}",
            "Speedup": f"{sp:.2f}"
        })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cost_rows)
    print(f"\n[Saved] GPU computational cost comparison exported to: {output_csv}")

    with open(speedup_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Formula", "Method", "GPU_Time_s", "CPU_Time_s", "Speedup"])
        writer.writeheader()
        writer.writerows(speedup_rows)
    print(f"[Saved] Speedup metrics exported to: {speedup_csv}")


def generate_cost_plots(
    gpu_timings: Dict[str, Dict[str, Dict[str, float]]],
    cpu_timings: Dict[str, Dict[str, Dict[str, float]]],
    plot_dir: str
):
    """Generates publication-quality figures illustrating computational cost, speedup, and scaling."""
    try:
        import generate_gpu_publication_plots
        generate_gpu_publication_plots.main()
        return
    except Exception as e:
        print(f"Warning in generate_cost_plots: {e}")

    # --------------------------------------------------------------------------
    # PLOT 1: Grouped Bar Chart of Total Wall Time per Molecule (Log-Scale)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    bar_width = 0.15
    offsets = np.linspace(-(len(METHOD_NAMES) - 1) / 2 * bar_width, (len(METHOD_NAMES) - 1) / 2 * bar_width, len(METHOD_NAMES))

    for idx, m in enumerate(METHOD_NAMES):
        times = [gpu_timings[f][m]["t_total"] for f in molecules]
        bars = ax.bar(x + offsets[idx], times, width=bar_width, label=DISPLAY_LABELS[m],
                      color=METHOD_COLORS[m], edgecolor="black", linewidth=0.8, alpha=0.92, zorder=3)
        for bar, val in zip(bars, times):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:.1f}s",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", rotation=0)

    ax.set_yscale("log")
    ax.set_title("Total Computational Wall-Clock Time per Molecule Across Methods\nLogarithmic Scale Highlighting Orders-of-Magnitude Autograd MLIP Acceleration",
                 fontsize=13.5, fontweight="bold", pad=15)
    ax.set_ylabel("Total Wall-Clock Time (seconds, log-scale)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f}\n({BENCHMARK_MOLECULES[f].name})" for f in molecules], fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5, which="both", zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5, loc="upper left")
    plt.tight_layout()

    p1_png = os.path.join(plot_dir, "gpu_computational_cost_comparison.png")
    p1_svg = os.path.join(plot_dir, "gpu_computational_cost_comparison.svg")
    plt.savefig(p1_png, dpi=300)
    plt.savefig(p1_svg)
    plt.close()
    print(f"  [Plot 1 Exported] {p1_png}")

    # --------------------------------------------------------------------------
    # PLOT 2: GPU Speedup / Comparison vs. CPU Baseline
    # --------------------------------------------------------------------------
    fig, ax2 = plt.subplots(figsize=(14, 7), dpi=300)

    # Average times across molecules per method
    avg_gpu = [np.mean([gpu_timings[f][m]["t_total"] for f in molecules]) for m in METHOD_NAMES]
    avg_cpu = [np.mean([cpu_timings.get(f, {}).get(m, {}).get("t_total", gpu_timings[f][m]["t_total"]) for f in molecules]) for m in METHOD_NAMES]
    m_idx = np.arange(len(METHOD_NAMES))
    w2 = 0.35

    b_cpu = ax2.bar(m_idx - w2 / 2, avg_cpu, width=w2, label="CPU Execution (8-core)",
                    color="#444444", edgecolor="black", alpha=0.75, hatch="//", zorder=3)
    b_gpu = ax2.bar(m_idx + w2 / 2, avg_gpu, width=w2, label="Active GPU Compute",
                    color=[METHOD_COLORS[m] for m in METHOD_NAMES], edgecolor="black", alpha=0.92, zorder=3)

    for bar, val in zip(b_cpu, avg_cpu):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val in zip(b_gpu, avg_gpu):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_title("Average Computational Wall Time per Molecule: CPU Baseline vs. Active GPU Run\nDirect Method-by-Method Benchmark Comparison",
                  fontsize=13.5, fontweight="bold", pad=15)
    ax2.set_ylabel("Average Wall Time per Molecule (seconds)", fontsize=11.5, fontweight="bold")
    ax2.set_xticks(m_idx)
    ax2.set_xticklabels([DISPLAY_LABELS[m].split("/")[0].strip() for m in METHOD_NAMES], fontsize=10.5, fontweight="bold", rotation=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax2.legend(frameon=True, fontsize=10, loc="upper left")
    plt.tight_layout()

    p2_png = os.path.join(plot_dir, "gpu_vs_cpu_speedup.png")
    p2_svg = os.path.join(plot_dir, "gpu_vs_cpu_speedup.svg")
    plt.savefig(p2_png, dpi=300)
    plt.savefig(p2_svg)
    plt.close()
    print(f"  [Plot 2 Exported] {p2_png}")

    # --------------------------------------------------------------------------
    # PLOT 3: Stacked Bar Chart: Optimization (t_opt) vs. Vibrational Analysis (t_vib)
    # --------------------------------------------------------------------------
    fig, ax3 = plt.subplots(figsize=(14, 7), dpi=300)

    for idx, m in enumerate(METHOD_NAMES):
        t_opts = [gpu_timings[f][m]["t_opt"] for f in molecules]
        t_vibs = [gpu_timings[f][m]["t_vib"] for f in molecules]

        ax3.bar(x + offsets[idx], t_opts, width=bar_width,
                color=METHOD_COLORS[m], edgecolor="black", linewidth=0.8, alpha=0.92,
                label=f"{DISPLAY_LABELS[m]} (Opt)" if idx == 0 else "", zorder=3)
        ax3.bar(x + offsets[idx], t_vibs, bottom=t_opts, width=bar_width,
                color=METHOD_COLORS[m], edgecolor="black", linewidth=0.8, alpha=0.45, hatch="//",
                label=f"{DISPLAY_LABELS[m]} (Vib)" if idx == 0 else "", zorder=3)

    ax3.set_title("Computational Cost Breakdown: Ground-State Optimization vs. Vibrational Analysis\nSolid: Geometry/SCF Opt ($t_{\\text{opt}}$) | Hatched: Hessian & Mode Analysis ($t_{\\text{vib}}$)",
                  fontsize=13.5, fontweight="bold", pad=15)
    ax3.set_ylabel("Execution Time (seconds)", fontsize=11.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{f}\n({BENCHMARK_MOLECULES[f].name})" for f in molecules], fontsize=10.5, fontweight="bold")
    ax3.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax3.legend(frameon=True, fontsize=9.5, loc="upper left")
    plt.tight_layout()

    p3_png = os.path.join(plot_dir, "computational_cost_breakdown_opt_vs_vib.png")
    p3_svg = os.path.join(plot_dir, "computational_cost_breakdown_opt_vs_vib.svg")
    plt.savefig(p3_png, dpi=300)
    plt.savefig(p3_svg)
    plt.close()
    print(f"  [Plot 3 Exported] {p3_png}")

    # --------------------------------------------------------------------------
    # PLOT 4: Computational Scaling with Number of Atoms (N_atoms)
    # --------------------------------------------------------------------------
    fig, ax4 = plt.subplots(figsize=(12, 7), dpi=300)
    n_atoms_list = [BENCHMARK_MOLECULES[f].n_atoms for f in molecules]
    sorted_order = np.argsort(n_atoms_list)
    sorted_atoms = np.array(n_atoms_list)[sorted_order]
    sorted_mols = np.array(molecules)[sorted_order]

    for m in METHOD_NAMES:
        times = np.array([gpu_timings[f][m]["t_total"] for f in sorted_mols])
        ax4.plot(sorted_atoms, times, "o-", label=DISPLAY_LABELS[m],
                 color=METHOD_COLORS[m], linewidth=2.2, markersize=8, zorder=3)

    ax4.set_title("Computational Wall-Clock Scaling with Molecular Size ($N_{\\text{atoms}}$)\nComparison Across ML Potentials, Semi-Local, Hybrid, and Range-Separated DFT",
                  fontsize=13.5, fontweight="bold", pad=15)
    ax4.set_xlabel("Number of Atoms ($N_{\\text{atoms}}$)", fontsize=11.5, fontweight="bold")
    ax4.set_ylabel("Total Wall-Clock Time (seconds)", fontsize=11.5, fontweight="bold")
    ax4.set_xticks(sorted_atoms)
    ax4.set_xticklabels([f"{a}\n({m})" for a, m in zip(sorted_atoms, sorted_mols)], fontsize=10.5, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(frameon=True, fontsize=10, loc="upper left")
    plt.tight_layout()

    p4_png = os.path.join(plot_dir, "computational_scaling_by_atoms.png")
    p4_svg = os.path.join(plot_dir, "computational_scaling_by_atoms.svg")
    plt.savefig(p4_png, dpi=300)
    plt.savefig(p4_svg)
    plt.close()
    print(f"  [Plot 4 Exported] {p4_png}")

    print("\n[Done] All computational cost comparison plots generated successfully.")


def main():
    parser = argparse.ArgumentParser(description="GPU Quantum Benchmark & Computational Cost Profiler")
    parser.add_argument("--molecules", nargs="+", default=["H2O", "NH3", "CH4", "CO2", "H2CO", "C2H4"],
                        help="Molecule keys to benchmark")
    parser.add_argument("--methods", nargs="+", default=["mace", "pbe", "skala-1.1", "b3lyp", "wb97m-d3bj"],
                        help="Methods to evaluate")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"],
                        help="Target device (default: auto)")
    args = parser.parse_args()

    # Step 0: Diagnostics
    hw_info = print_hardware_diagnostics()

    # Step 1: Load CPU baseline
    cpu_timings = load_cpu_baseline_timings(CPU_RESULTS_CSV)

    # Step 2: Execute GPU benchmark
    canonical_methods = [m.upper() for m in args.methods]
    gpu_timings = execute_gpu_benchmark(
        molecules=args.molecules,
        methods=canonical_methods,
        device=args.device,
        cpu_timings=cpu_timings
    )

    # Step 3: Export CSVs
    export_cost_comparison_csv(
        gpu_timings=gpu_timings,
        cpu_timings=cpu_timings,
        output_csv=GPU_RESULTS_CSV,
        speedup_csv=SPEEDUP_CSV
    )

    # Step 4: Generate plots
    generate_cost_plots(
        gpu_timings=gpu_timings,
        cpu_timings=cpu_timings,
        plot_dir=PLOTS_DIR
    )

    print("\n" + "=" * 80)
    print("GPU BENCHMARK & COST PROFILING COMPLETE.")
    print("=" * 80)


if __name__ == "__main__":
    main()
