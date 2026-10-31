import os
import time
import csv
import warnings
import numpy as np
import torch

# --- MUST BE SET BEFORE ANY OTHER IMPORTS (Memory/Thread Safety) ---
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count() or 4)

from ase import Atoms
from ase.optimize import BFGS
from ase.vibrations import Vibrations
from mace.calculators import mace_off
from skala.ase import Skala

from pyscf import gto, dft
from pyscf.hessian import thermo

def run_project_benchmark():
    # Initial geometries set to NIST experimental values
    systems = {
        "N2": {
            "ase": Atoms('N2', positions=[[0, 0, 0], [0, 0, 1.0977]]),
            "pyscf_xyz": "N 0 0 0; N 0 0 1.0977"
        },
        "H2O": {
            "ase": Atoms('H2O', positions=[
                [0.0, 0.0, 0.119], 
                [0.0, 0.763, -0.477], 
                [0.0, -0.763, -0.477]
            ]),
            "pyscf_xyz": "O 0.0 0.0 0.119; H 0.0 0.763 -0.477; H 0.0 -0.763 -0.477"
        }
    }
    
    methods = ["mace", "skala-1.1", "pbe", "b3lyp"]
    basis_set = "def2-tzvp"
    csv_file = "project_benchmark_results_relaxed.csv"
    
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Molecule", "Method", "Total_Time_s", "Freq_1", "Freq_2", "Freq_3"])
        
        for mol_name, data in systems.items():
            print(f"\n{'='*50}\n Analyzing: {mol_name}\n{'='*50}")
            
            for method in methods:
                print(f"  --> Running {method.upper()}...")
                start_time = time.perf_counter()
                vib_modes = []
                
                # --- A. Machine Learning Evaluators (ASE with Pre-Optimization) ---
                if method in ["mace", "skala-1.1"]:
                    atoms = data["ase"].copy()
                    
                    if method == "mace":
                        calc = mace_off(model="medium", device="cpu", default_dtype="float64")
                    else:
                        calc = Skala(xc=method, basis=basis_set)
                        
                    atoms.calc = calc
                    
                    # 1. Geometry Optimization (Eliminates rotational/imaginary artifacts)
                    print("      [Opt] Relaxing geometry to local minimum...")
                    opt = BFGS(atoms, logfile=None)
                    opt.run(fmax=0.005)
                    
                    # 2. Vibrational Hessian via finite differences
                    print("      [Vib] Computing frequencies...")
                    vib = Vibrations(atoms, name=f'vib_{mol_name}_{method}', delta=0.01)
                    vib.run()
                    freqs = vib.get_frequencies()
                    vib.clean()
                    
                    # Filter out strict translations and rotations
                    vib_modes = [f.real for f in freqs if f.real > 50]
                
                # --- B. Traditional DFT Evaluators (PySCF Analytical) ---
                else:
                    # PySCF memory strictly capped to 1000 MB to prevent CVHFallocate_JKArray crashes
                    mol = gto.M(atom=data["pyscf_xyz"], basis=basis_set, max_memory=1000, verbose=0)
                    mf = dft.RKS(mol)
                    mf.xc = method
                    
                    print("      [SCF] Converging electronic ground state...")
                    mf.kernel()
                    
                    # 1. Compute exact analytical CPKS Hessian
                    print("      [Vib] Computing analytical Hessian...")
                    hess = mf.Hessian().kernel()
                    
                    # 2. Harmonic analysis automatically projects out rotations via Eckart frame
                    freq_data = thermo.harmonic_analysis(mol, hess)
                    vib_modes = [f.real for f in np.array(freq_data['freq_wavenumber'], dtype=complex) if f.real > 50]
                
                elapsed = time.perf_counter() - start_time
                vib_modes.sort()
                
                print(f"      Total Time: {elapsed:.2f} s | Physical Frequencies: {[round(f, 1) for f in vib_modes]}")
                
                # Format output row (padding missing columns with None up to 3 modes)
                row = [mol_name, method.upper(), round(elapsed, 2)] + [round(f, 1) for f in vib_modes]
                row += [None] * (6 - len(row)) 
                writer.writerow(row)
                f.flush()
                
    print(f"\nBenchmarking complete. Data exported to {csv_file}")

if __name__ == "__main__":
    # Warm up models to prevent timing bias (H2 ensures unoccupied orbitals exist)
    dummy_h2 = Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]])
    Skala(xc="skala-1.1", basis="sto-3g").calculate(dummy_h2)
    
    run_project_benchmark()
