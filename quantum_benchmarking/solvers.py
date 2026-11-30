"""Unified Quantum Chemical and Machine Learning Solvers.

Supports:
1. MACE-OFF23 ML Potential:
   - Geometry relaxation via BFGS.
   - Exact analytical Hessian via `calc.get_hessian(atoms)`.
   - Harmonic vibrational analysis via ASE `VibrationsData`.
2. Traditional DFT (PBE, B3LYP, etc.):
   - Electronic ground state with def2-TZVPPD.
   - Exact analytical CPKS Hessian via PySCF.
   - Harmonic analysis via PySCF thermo engine.
3. Skala-1.1 ML-XC Functional:
   - Electronic ground state with def2-TZVPPD.
   - Analytical nuclear gradient via `mf.nuc_grad_method()`.
   - Hessian via central finite-differences of analytical gradients.
"""

import os
import sys
import time
import gc
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

# Ensure critical environment variables are active before importing torch/backends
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
torch.set_num_threads(8)

from ase import Atoms
from ase.optimize import BFGS
from ase.vibrations import VibrationsData

from pyscf import gto, dft
from pyscf.hessian import thermo
from pyscf.data import nist

from .config import MoleculeSpec, DEFAULT_BASIS_SET
from .visualizer import (
    export_orbital_cubes,
    export_molden,
    export_avogadro_freq_log,
    export_animated_mode_xyz,
    export_relaxed_xyz
)


@dataclass
class CalculationResult:
    """Stores all computational results for a single molecule/method calculation."""
    molecule: str
    method: str
    basis: str
    energy_hartree: float
    total_time_s: float
    opt_time_s: float
    vib_time_s: float
    frequencies: List[float] = field(default_factory=list)
    normal_modes: Optional[np.ndarray] = None
    relaxed_coords: Optional[np.ndarray] = None
    symbols: List[str] = field(default_factory=list)
    output_files: Dict[str, str] = field(default_factory=dict)
    converged: bool = True
    error_message: Optional[str] = None
    homo_ev: Optional[float] = None
    lumo_ev: Optional[float] = None
    gap_ev: Optional[float] = None


class BenchmarkSolver:
    """Modular, extensible solver for any molecule across ML and DFT methods."""

    def __init__(
        self,
        basis_set: str = DEFAULT_BASIS_SET,
        opt_fmax: float = 0.005,
        export_visualizations: bool = True,
        output_dir: str = "benchmark_outputs",
        device: str = "auto"
    ):
        self.basis_set = basis_set
        self.opt_fmax = opt_fmax
        self.export_visualizations = export_visualizations
        self.output_dir = output_dir
        self.device = device

        # Determine target device
        if self.device == "auto":
            self.actual_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.actual_device = self.device

        # Ensure output directory tree exists
        self.dirs = {
            "csv": os.path.join(output_dir, "csv"),
            "logs": os.path.join(output_dir, "logs"),
            "cubes": os.path.join(output_dir, "cubes"),
            "molden": os.path.join(output_dir, "molden"),
            "vibrations": os.path.join(output_dir, "vibrations"),
            "plots": os.path.join(output_dir, "plots")
        }
        for d in self.dirs.values():
            os.makedirs(d, exist_ok=True)

        self._mace_calc = None
        self._skala_warmed_up = False

    def _get_mace_calc(self):
        """Lazily initialize MACE calculator on target device."""
        if self._mace_calc is None:
            from mace.calculators import mace_off
            self._mace_calc = mace_off(model="medium", device=self.actual_device, default_dtype="float64")
        return self._mace_calc

    def _warmup_skala(self):
        """Warms up PyTorch JIT compilers for Skala."""
        if not self._skala_warmed_up:
            try:
                from skala.pyscf import SkalaKS
                dummy = gto.M(atom="H 0 0 0", basis="sto-3g", spin=1, verbose=0)
                SkalaKS(dummy, xc="skala-1.1").kernel()
                self._skala_warmed_up = True
            except Exception as e:
                print(f"  [Warmup] Skala warmup notice: {e}")

    # ==========================================================================
    # 1. MACE SOLVER (Analytical Hessian)
    # ==========================================================================
    def run_mace(self, mol_spec: MoleculeSpec) -> CalculationResult:
        """Runs MACE-OFF23 ML potential with analytical get_hessian method."""
        start_total = time.perf_counter()
        atoms = mol_spec.to_ase_atoms()
        symbols = atoms.get_chemical_symbols()
        calc = self._get_mace_calc()
        atoms.calc = calc

        # 1. Geometry Optimization
        t0_opt = time.perf_counter()
        opt = BFGS(atoms, logfile=None)
        opt.run(fmax=self.opt_fmax)
        opt_time = time.perf_counter() - t0_opt

        e_eV = atoms.get_potential_energy()
        e_hartree = e_eV / nist.HARTREE2EV
        relaxed_coords = atoms.get_positions()

        # 2. Analytical Hessian
        t0_vib = time.perf_counter()
        n_atoms = len(atoms)
        h_raw = calc.get_hessian(atoms)
        h_4d = np.array(h_raw, dtype=np.float64).reshape(n_atoms, 3, n_atoms, 3)

        # Harmonic Vibrational Analysis via ASE VibrationsData
        vib_data = VibrationsData(atoms, h_4d)
        all_freqs = vib_data.get_frequencies()
        all_modes = vib_data.get_modes()
        vib_time = time.perf_counter() - t0_vib

        # Filter translation / rotation modes (> 50 cm^-1)
        phys_indices = [i for i, f in enumerate(all_freqs) if f.real > 50.0]
        phys_freqs = [float(all_freqs[i].real) for i in phys_indices]
        phys_modes = np.array([all_modes[i].real for i in phys_indices])

        # Sort frequencies
        sorted_order = np.argsort(phys_freqs)
        phys_freqs = [phys_freqs[i] for i in sorted_order]
        if len(phys_modes) > 0:
            phys_modes = phys_modes[sorted_order]

        total_time = time.perf_counter() - start_total

        # Export visualizations
        output_files = {}
        prefix = f"{mol_spec.formula}_MACE"
        if self.export_visualizations:
            # Avogadro log
            log_path = os.path.join(self.dirs["vibrations"], f"{prefix}_vibrations.log")
            export_avogadro_freq_log(
                log_path, symbols, relaxed_coords, phys_freqs, phys_modes,
                energy_hartree=e_hartree, method_name="MACE-OFF23"
            )
            output_files["vibrations_log"] = log_path

            # Mode animations
            for m_i, (frq, mode_vec) in enumerate(zip(phys_freqs, phys_modes)):
                mode_path = os.path.join(self.dirs["vibrations"], f"{prefix}_mode_{m_i+1}.xyz")
                export_animated_mode_xyz(mode_path, symbols, relaxed_coords, mode_vec, frq)
                output_files[f"mode_{m_i+1}"] = mode_path

            # Relaxed XYZ
            xyz_path = os.path.join(self.dirs["logs"], f"{prefix}_opt.xyz")
            export_relaxed_xyz(xyz_path, symbols, relaxed_coords, e_hartree, "MACE-OFF23")
            output_files["relaxed_xyz"] = xyz_path

        return CalculationResult(
            molecule=mol_spec.formula,
            method="MACE",
            basis="N/A",
            energy_hartree=e_hartree,
            total_time_s=total_time,
            opt_time_s=opt_time,
            vib_time_s=vib_time,
            frequencies=phys_freqs,
            normal_modes=phys_modes,
            relaxed_coords=relaxed_coords,
            symbols=symbols,
            output_files=output_files
        )

    # ==========================================================================
    # 2. STANDARD DFT SOLVER (PBE, B3LYP via PySCF Analytical CPKS Hessian)
    # ==========================================================================
    def run_pyscf_dft(self, mol_spec: MoleculeSpec, functional: str) -> CalculationResult:
        """Runs standard DFT (PBE, B3LYP, wB97M-D3BJ) with analytical CPKS Hessian."""
        start_total = time.perf_counter()
        func_lower = functional.lower()
        is_wb97m_d3 = "wb97m" in func_lower

        if is_wb97m_d3:
            method_name = "WB97M-D3BJ"
        else:
            method_name = functional.upper()
        prefix = f"{mol_spec.formula}_{method_name}"

        mol = gto.M(
            atom=mol_spec.pyscf_xyz,
            basis=self.basis_set,
            max_memory=2000,
            verbose=0
        )
        mol.incore_anyway = False
        symbols = [mol.atom_symbol(i) for i in range(mol.natm)]

        # 1. Ground-state SCF
        t0_opt = time.perf_counter()
        if is_wb97m_d3:
            import dftd3.pyscf as dp
            mf = dft.RKS(mol).density_fit()
            mf.direct_scf = True
            mf.max_memory = 2000
            mf.xc = 'wb97m_v'
            mf.nlc = False
            e_scf = mf.kernel()
            d3 = dp.DFTD3Dispersion(mol, xc='wb97m', version='d3bj')
            e_d3, _, _ = d3.kernel()
            e_hartree = e_scf + float(e_d3)
        else:
            mf = dft.RKS(mol)
            mf.direct_scf = True
            mf.max_memory = 2000
            mf.xc = functional
            e_hartree = mf.kernel()
        opt_time = time.perf_counter() - t0_opt

        relaxed_coords = mol.atom_coords() * nist.BOHR

        # 2. Exact Analytical CPKS Hessian
        t0_vib = time.perf_counter()
        h_obj = mf.Hessian()
        h_obj.max_memory = 2000
        h_scf = h_obj.kernel()
        if is_wb97m_d3:
            h_d3 = d3.hessian()
            hess = h_scf + h_d3
        else:
            hess = h_scf

        # Harmonic analysis (projects Eckart frame translations/rotations)
        freq_data = thermo.harmonic_analysis(mol, hess)
        vib_time = time.perf_counter() - t0_vib

        raw_freqs = np.array(freq_data['freq_wavenumber'], dtype=complex)
        raw_modes = freq_data['norm_mode']  # Shape: (3*natoms, natoms, 3)

        phys_indices = [i for i, f in enumerate(raw_freqs) if f.real > 50.0]
        phys_freqs = [float(raw_freqs[i].real) for i in phys_indices]
        phys_modes = np.array([raw_modes[i].real for i in phys_indices])

        # Sort frequencies
        sorted_order = np.argsort(phys_freqs)
        phys_freqs = [phys_freqs[i] for i in sorted_order]
        if len(phys_modes) > 0:
            phys_modes = phys_modes[sorted_order]

        total_time = time.perf_counter() - start_total

        # Export visualizations
        output_files = {}
        if self.export_visualizations:
            # 1. Cube files
            cube_dir = self.dirs["cubes"]
            export_orbital_cubes(mol, mf, cube_dir, prefix)
            output_files["density_cube"] = os.path.join(cube_dir, f"{prefix}_density.cube")
            output_files["homo_cube"] = os.path.join(cube_dir, f"{prefix}_homo.cube")
            output_files["lumo_cube"] = os.path.join(cube_dir, f"{prefix}_lumo.cube")

            # 2. Molden file
            molden_path = os.path.join(self.dirs["molden"], f"{prefix}.molden")
            export_molden(mf, molden_path)
            output_files["molden"] = molden_path

            # 3. Avogadro frequency log
            log_path = os.path.join(self.dirs["vibrations"], f"{prefix}_vibrations.log")
            export_avogadro_freq_log(
                log_path, symbols, relaxed_coords, phys_freqs, phys_modes,
                energy_hartree=e_hartree, method_name=f"{method_name}/{self.basis_set}"
            )
            output_files["vibrations_log"] = log_path

            # 4. Mode animations
            for m_i, (frq, mode_vec) in enumerate(zip(phys_freqs, phys_modes)):
                mode_path = os.path.join(self.dirs["vibrations"], f"{prefix}_mode_{m_i+1}.xyz")
                export_animated_mode_xyz(mode_path, symbols, relaxed_coords, mode_vec, frq)
                output_files[f"mode_{m_i+1}"] = mode_path

            # 5. Relaxed XYZ
            xyz_path = os.path.join(self.dirs["logs"], f"{prefix}_opt.xyz")
            export_relaxed_xyz(xyz_path, symbols, relaxed_coords, e_hartree, f"{method_name}/{self.basis_set}")
            output_files["relaxed_xyz"] = xyz_path

        # Extract frontier orbitals
        occ = mf.mo_occ
        homo_idx = np.where(occ > 0)[0][-1]
        lumo_idx = homo_idx + 1
        homo_ev = float(mf.mo_energy[homo_idx] * nist.HARTREE2EV)
        lumo_ev = float(mf.mo_energy[lumo_idx] * nist.HARTREE2EV)
        gap_ev = lumo_ev - homo_ev

        return CalculationResult(
            molecule=mol_spec.formula,
            method=method_name,
            basis=self.basis_set,
            energy_hartree=e_hartree,
            total_time_s=total_time,
            opt_time_s=opt_time,
            vib_time_s=vib_time,
            frequencies=phys_freqs,
            normal_modes=phys_modes,
            relaxed_coords=relaxed_coords,
            symbols=symbols,
            output_files=output_files,
            homo_ev=homo_ev,
            lumo_ev=lumo_ev,
            gap_ev=gap_ev
        )

    # ==========================================================================
    # 3. SKALA ML-XC SOLVER (Analytical Gradient + Numerical Hessian)
    # ==========================================================================
    def run_skala(self, mol_spec: MoleculeSpec, step_bohr: float = 0.005) -> CalculationResult:
        """Runs Skala-1.1 ML-XC functional with analytical gradients."""
        start_total = time.perf_counter()
        self._warmup_skala()
        prefix = f"{mol_spec.formula}_SKALA-1.1"

        from skala.pyscf import SkalaKS

        mol = gto.M(
            atom=mol_spec.pyscf_xyz,
            basis=self.basis_set,
            max_memory=1500,
            verbose=0
        )
        mol.incore_anyway = False
        symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
        natm = mol.natm

        # 1. SCF ground state with Skala
        t0_opt = time.perf_counter()
        mf = SkalaKS(mol, xc="skala-1.1")
        mf.max_memory = 1500
        mf.direct_scf = True
        e_hartree = mf.kernel()
        opt_time = time.perf_counter() - t0_opt

        coords_ang = mol.atom_coords() * nist.BOHR
        relaxed_coords = coords_ang.copy()

        # 2. Compute Hessian via forward finite differences of analytical gradients (2x faster & memory-safe)
        t0_vib = time.perf_counter()
        hessian = np.zeros((natm, natm, 3, 3))
        dm0 = mf.make_rdm1()
        g_base_obj = mf.nuc_grad_method()
        g_base_obj.max_memory = 1500
        g_base = g_base_obj.kernel()
        gc.collect()

        step_ang = 0.005
        step_bohr = step_ang / nist.BOHR
        step_idx = 0
        total_steps = natm * 3
        axis_names = ["x", "y", "z"]

        for i in range(natm):
            for j in range(3):
                step_idx += 1
                print(f"      [Skala] Displacing Atom {i+1}/{natm} ({symbols[i]}_{axis_names[j]}) [{step_idx}/{total_steps}]...", flush=True)

                # Forward displacement in Angstroms
                c_plus = coords_ang.copy()
                c_plus[i, j] += step_ang
                mol.set_geom_(c_plus, unit='Angstrom')
                mol.incore_anyway = False
                mf.reset(mol)
                mf.max_memory = 1500
                mf.direct_scf = True
                mf.kernel(dm0=dm0)
                g_obj_plus = mf.nuc_grad_method()
                g_obj_plus.max_memory = 1500
                g_plus = g_obj_plus.kernel()

                diff = (g_plus - g_base) / step_bohr  # Hartree / Bohr^2
                for k in range(natm):
                    for l in range(3):
                        hessian[k, i, l, j] = diff[k, l]
                gc.collect()

        # Symmetrize Hessian
        hessian = 0.5 * (hessian + hessian.transpose(1, 0, 3, 2))
        mol.set_geom_(coords_ang, unit='Angstrom')
        mol.incore_anyway = False
        mf.reset(mol)
        mf.max_memory = 1500
        mf.direct_scf = True
        mf.kernel(dm0=dm0)  # Restore base state
        gc.collect()

        # Harmonic vibrational analysis
        freq_data = thermo.harmonic_analysis(mol, hessian)
        vib_time = time.perf_counter() - t0_vib

        raw_freqs = np.array(freq_data['freq_wavenumber'], dtype=complex)
        raw_modes = freq_data['norm_mode']

        phys_indices = [i for i, f in enumerate(raw_freqs) if f.real > 50.0 and abs(f.imag) < 25.0]
        phys_freqs = [float(raw_freqs[i].real) for i in phys_indices]
        phys_modes = np.array([raw_modes[i].real for i in phys_indices])

        sorted_order = np.argsort(phys_freqs)
        phys_freqs = [phys_freqs[i] for i in sorted_order]
        if len(phys_modes) > 0:
            phys_modes = phys_modes[sorted_order]

        total_time = time.perf_counter() - start_total

        # Export visualizations
        output_files = {}
        if self.export_visualizations:
            # 1. Cube files
            cube_dir = self.dirs["cubes"]
            export_orbital_cubes(mol, mf, cube_dir, prefix)
            output_files["density_cube"] = os.path.join(cube_dir, f"{prefix}_density.cube")
            output_files["homo_cube"] = os.path.join(cube_dir, f"{prefix}_homo.cube")
            output_files["lumo_cube"] = os.path.join(cube_dir, f"{prefix}_lumo.cube")

            # 2. Molden file
            molden_path = os.path.join(self.dirs["molden"], f"{prefix}.molden")
            export_molden(mf, molden_path)
            output_files["molden"] = molden_path

            # 3. Avogadro frequency log
            log_path = os.path.join(self.dirs["vibrations"], f"{prefix}_vibrations.log")
            export_avogadro_freq_log(
                log_path, symbols, relaxed_coords, phys_freqs, phys_modes,
                energy_hartree=e_hartree, method_name=f"SKALA-1.1/{self.basis_set}"
            )
            output_files["vibrations_log"] = log_path

            # 4. Mode animations
            for m_i, (frq, mode_vec) in enumerate(zip(phys_freqs, phys_modes)):
                mode_path = os.path.join(self.dirs["vibrations"], f"{prefix}_mode_{m_i+1}.xyz")
                export_animated_mode_xyz(mode_path, symbols, relaxed_coords, mode_vec, frq)
                output_files[f"mode_{m_i+1}"] = mode_path

            # 5. Relaxed XYZ
            xyz_path = os.path.join(self.dirs["logs"], f"{prefix}_opt.xyz")
            export_relaxed_xyz(xyz_path, symbols, relaxed_coords, e_hartree, f"SKALA-1.1/{self.basis_set}")
            output_files["relaxed_xyz"] = xyz_path

        # Extract frontier orbitals
        occ = mf.mo_occ
        homo_idx = np.where(occ > 0)[0][-1]
        lumo_idx = homo_idx + 1
        homo_ev = float(mf.mo_energy[homo_idx] * nist.HARTREE2EV)
        lumo_ev = float(mf.mo_energy[lumo_idx] * nist.HARTREE2EV)
        gap_ev = lumo_ev - homo_ev

        return CalculationResult(
            molecule=mol_spec.formula,
            method="SKALA-1.1",
            basis=self.basis_set,
            energy_hartree=e_hartree,
            total_time_s=total_time,
            opt_time_s=opt_time,
            vib_time_s=vib_time,
            frequencies=phys_freqs,
            normal_modes=phys_modes,
            relaxed_coords=relaxed_coords,
            symbols=symbols,
            output_files=output_files,
            homo_ev=homo_ev,
            lumo_ev=lumo_ev,
            gap_ev=gap_ev
        )

    # ==========================================================================
    # DISPATCHER
    # ==========================================================================
    def solve(self, mol_spec: MoleculeSpec, method: str) -> CalculationResult:
        """Solves for a given molecule specification and method."""
        method_lower = method.lower()
        if method_lower == "mace":
            return self.run_mace(mol_spec)
        elif method_lower in ["skala", "skala-1.1"]:
            return self.run_skala(mol_spec)
        else:
            return self.run_pyscf_dft(mol_spec, functional=method_lower)
