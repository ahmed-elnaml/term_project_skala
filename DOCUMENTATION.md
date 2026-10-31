# Quantum Chemical & Machine Learning Molecular Benchmarking Suite
## Comprehensive Code Flow Architecture & Implementation Documentation

---

### Table of Contents
1. [Project Overview & Scientific Scope](#1-project-overview--scientific-scope)
2. [Codebase Directory Structure](#2-codebase-directory-structure)
3. [Global Workflow & Execution Pipeline (Mermaid Diagram)](#3-global-workflow--execution-pipeline)
4. [Module-by-Module Code Flow & Snippets](#4-module-by-module-code-flow--snippets)
   - [4.1 Configuration & Reference Database (`config.py`)](#41-configuration--reference-database-configpy)
   - [4.2 Computational Solvers Engine (`solvers.py`)](#42-computational-solvers-engine-solverspy)
     - [A. MACE-OFF23 ML Potential (Analytical Hessian)](#a-mace-off23-ml-potential-analytical-hessian)
     - [B. Traditional DFT Solvers (Analytical CPKS Hessian)](#b-traditional-dft-solvers-analytical-cpks-hessian)
     - [C. Skala-1.1 ML-XC Functional (Analytical Gradients & Finite-Difference Hessian)](#c-skala-11-ml-xc-functional-analytical-gradients--finite-difference-hessian)
     - [D. Frontier Orbital (HOMO/LUMO) & Equilibrium Energy Extraction](#d-frontier-orbital-homolumo--equilibrium-energy-extraction)
   - [4.3 Avogadro Visualization & File Exporters (`visualizer.py`)](#43-avogadro-visualization--file-exporters-visualizerpy)
   - [4.4 Batch Orchestration & Caching Engine (`main_solver.py`)](#44-batch-orchestration--caching-engine-main_solverpy)
   - [4.5 Post-Processing, Spectroscopic Metrics & Reporting (`post_processor.py`)](#45-post-processing-spectroscopic-metrics--reporting-post_processorpy)
   - [4.6 Top-Level CLI Workflow (`run_benchmarks.py`)](#46-top-level-cli-workflow-run_benchmarkspy)
5. [Key Computational Physics Insights & Numerical Fixes](#5-key-computational-physics-insights--numerical-fixes)
6. [How to Run and Extend the Suite](#6-how-to-run-and-extend-the-suite)

---

### 1. Project Overview & Scientific Scope

This software suite provides a modular, reproducible quantum chemical and machine learning benchmarking framework designed to evaluate ground-state molecular thermochemistry, frontier molecular orbitals, and harmonic vibrational spectra across 6 closed-shell polyatomic molecules:
- **Water** ($H_2O$, $C_{2v}$)
- **Ammonia** ($NH_3$, $C_{3v}$)
- **Methane** ($CH_4$, $T_d$)
- **Carbon Dioxide** ($CO_2$, $D_{\infty h}$)
- **Formaldehyde** ($H_2CO$, $C_{2v}$)
- **Ethylene** ($C_2H_4$, $D_{2h}$)

The calculations systematically evaluate five distinct physical modeling rungs:
1. **MACE-OFF23 (MLIP)**: Higher-order equivariant message-passing neural network interatomic potential mapping Cartesian nuclear positions directly to potential energy surfaces ($E, \mathbf{F}$) without electronic wavefunctions.
2. **PBE (GGA Baseline)**: Pure semi-local Generalized Gradient Approximation functional with `def2-TZVPPD`.
3. **Skala-1.1 (ML-XC Functional)**: Microsoft's deep-learning exchange-correlation functional evaluating energy densities directly from local electron density fields.
4. **B3LYP (Hybrid Baseline)**: Standard 20% exact Hartree-Fock exchange hybrid functional with `def2-TZVPPD`.
5. **$\omega$B97M-D3(BJ) (Range-Separated Hybrid)**: Modern range-separated hybrid functional incorporating DFT-D3(BJ) analytical dispersion with `def2-TZVPPD`.

The computed harmonic vibrational frequencies are evaluated against two primary reference benchmarks:
- **NIST CCCBDB Experimental Database**: Experimental harmonic frequencies ($\omega_e$) and fundamental frequencies ($\nu$).
- **Theoretical "Gold Standard"**: Coupled-cluster single, double, and perturbative triple excitation extrapolated to the complete basis set limit ($\text{CCSD(T)/CBS}$).

---

### 2. Codebase Directory Structure

```
term_project_skala/
├── run_benchmarks.py                  # Top-level CLI workflow orchestrator
├── run_skala_all.py                   # Dedicated Skala-1.1 execution script
├── environment.yml                    # Conda environment specification
├── DOCUMENTATION.md                   # Complete architectural documentation
├── summary.md                         # Trajectory summary and execution logs
├── propsal.md                         # Theoretical project proposal
│
├── quantum_benchmarking/              # Core modular Python package
│   ├── __init__.py                    # Package exports and version metadata
│   ├── config.py                      # Registry of molecules, NIST/CCSD(T) data, method styles
│   ├── solvers.py                     # Computational engines (MACE, PBE, B3LYP, wB97M-D3BJ, Skala)
│   ├── visualizer.py                  # Avogadro exporters (.cube, .molden, .log, .xyz)
│   ├── main_solver.py                 # Batch solver orchestration, skip/resume, CSV streaming
│   └── post_processor.py              # Statistical metrics, orbital gap analysis, plotting, reporting
│
└── quantum_benchmark_outputs/         # Structured output deliverables
    ├── csv/                           # Tabular datasets
    │   ├── benchmark_results.csv
    │   ├── electronic_and_orbital_comparison.csv
    │   ├── method_error_metrics.csv
    │   ├── vibrational_frequencies_comparison.csv
    │   └── vibrational_frequencies_detailed.csv
    ├── cubes/                         # 3D volumetric orbital & electron density grids (.cube)
    ├── logs/                          # Ground-state optimized XYZ geometries (.xyz)
    ├── molden/                        # Electronic wavefunction representations (.molden)
    ├── plots/                         # Publication-grade comparative charts (PNG + SVG)
    ├── reports/                       # Generated Markdown report (benchmark_report.md)
    └── vibrations/                    # Gaussian .log files & 24-frame mode trajectory .xyz files
```

---

### 3. Global Workflow & Execution Pipeline

The entire benchmarking pipeline executes in a streamlined, non-redundant sequence:

```mermaid
flowchart TD
    A["CLI Invocation (run_benchmarks.py)"] --> B["Configuration Loading (config.py)"]
    B --> C["Batch Orchestrator (main_solver.py)"]
    
    C --> D{"Check Cache (benchmark_results.csv)"}
    D -- "Already Computed" --> E["Skip Calculation"]
    D -- "New Run Required" --> F["BenchmarkSolver.solve() (solvers.py)"]
    
    F --> G1["run_mace()<br/>• ASE BFGS Relaxation<br/>• calc.get_hessian() (Autograd)<br/>• ASE VibrationsData"]
    F --> G2["run_pyscf_dft()<br/>• PBE / B3LYP / wB97M-D3BJ<br/>• Ground-State SCF (def2-TZVPPD)<br/>• Analytical CPKS Hessian<br/>• Dispersion D3(BJ) Coupling"]
    F --> G3["run_skala()<br/>• SkalaKS SCF Ground State<br/>• Central Finite Differences (±0.004 Å)<br/>• Analytical Gradients (mf.nuc_grad_method)<br/>• Direct SCF & Memory-Safe Buffer"]
    
    G1 --> H["Extract Results & Frontier Orbitals (HOMO, LUMO, Gap, E_eq)"]
    G2 --> H
    G3 --> H
    
    H --> I["Visualizer Engine (visualizer.py)<br/>• Volumetric .cube grids<br/>• Wavefunction .molden<br/>• Avogadro .log files<br/>• Multi-frame .xyz animations"]
    
    I --> J["Stream Row to CSV (benchmark_results.csv, vibrational_frequencies_detailed.csv)"]
    J --> K["BenchmarkPostProcessor.run_all() (post_processor.py)"]
    
    K --> L1["Statistical Error Analysis (MAE, MAPE, RMSE, MaxErr vs. NIST & CCSD(T))"]
    K --> L2["Electronic Thermochemistry & HOMO-LUMO Gap Analysis"]
    K --> L3["Publication Plots (PNG + SVG)"]
    K --> L4["Comprehensive Markdown Report (benchmark_report.md)"]
```

---

### 4. Module-by-Module Code Flow & Snippets

#### 4.1 Configuration & Reference Database (`config.py`)

[`config.py`](file:///d:/PHD%2002/term_project_skala/quantum_benchmarking/config.py) centralizes all molecular definitions, atomic coordinates, reference spectroscopic data, and aesthetic plotting dictionaries.

##### Code Structure:
```python
@dataclass
class ModeReference:
    """Reference data for a single vibrational normal mode."""
    mode_number: int
    label: str
    symmetry: str
    description: str
    nist_fundamental: float       # Experimental fundamental (nu, cm^-1)
    nist_harmonic: Optional[float] # Experimental harmonic (omega_e, cm^-1)
    ccsdt_harmonic: Optional[float]# CCSD(T)/CBS benchmark (cm^-1)

@dataclass
class MoleculeSpec:
    """Molecular specifications, coordinates, and reference spectra."""
    name: str
    formula: str
    point_group: str
    n_atoms: int
    n_modes: int
    pyscf_xyz: str
    ase_symbols: List[str]
    ase_positions: List[List[float]]
    modes: List[ModeReference] = field(default_factory=list)

    def to_ase_atoms(self) -> Atoms:
        """Returns an ASE Atoms object."""
        return Atoms(symbols=self.ase_symbols, positions=self.ase_positions)
```

##### Explanation:
- Standard experimental equilibrium geometries from the NIST CCCBDB database are defined in Cartesian coordinates.
- Each normal mode contains its symmetry label (e.g., $A_1$, $B_2$, $E$, $T_2$), description (e.g., *Umbrella Inversion Bend*, *Symmetric OH Stretch*), and dual reference targets ($\omega_e$ and $\text{CCSD(T)}$).
- Provides method styling dictionaries (`METHOD_STYLES`) to ensure uniform colors and markers across all generated matplotlib plots.

---

#### 4.2 Computational Solvers Engine (`solvers.py`)

[`solvers.py`](file:///d:/PHD%2002/term_project_skala/quantum_benchmarking/solvers.py) houses the `BenchmarkSolver` class which unifies the execution of MACE, traditional DFT, and Skala-1.1.

##### A. MACE-OFF23 ML Potential (Analytical Hessian)
Rather than executing slow $6N$ finite-difference displacements, MACE computes the full second-derivative matrix analytically via PyTorch autograd graph traversal:

```python
def run_mace(self, mol_spec: MoleculeSpec) -> CalculationResult:
    atoms = mol_spec.to_ase_atoms()
    calc = self._get_mace_calc() # mace_off(model="medium", device="cpu", default_dtype="float64")
    atoms.calc = calc

    # 1. Geometry Optimization via BFGS to fmax < 0.005 eV/A
    opt = BFGS(atoms, logfile=None)
    opt.run(fmax=self.opt_fmax)
    e_hartree = atoms.get_potential_energy() / nist.HARTREE2EV
    relaxed_coords = atoms.get_positions()

    # 2. Exact Analytical Hessian Evaluation
    h_raw = calc.get_hessian(atoms)
    h_4d = np.array(h_raw, dtype=np.float64).reshape(len(atoms), 3, len(atoms), 3)

    # 3. Harmonic Vibrational Analysis via ASE VibrationsData
    vib_data = VibrationsData(atoms, h_4d)
    all_freqs = vib_data.get_frequencies()
    all_modes = vib_data.get_modes()

    # Filter translation / rotation modes (> 50 cm^-1)
    phys_indices = [i for i, f in enumerate(all_freqs) if f.real > 50.0]
    phys_freqs = [float(all_freqs[i].real) for i in phys_indices]
    phys_modes = np.array([all_modes[i].real for i in phys_indices])
```

##### Explanation:
1. `calc.get_hessian(atoms)` evaluates $\frac{\partial^2 E}{\partial \mathbf{R}_i \partial \mathbf{R}_j}$ directly using automatic differentiation in a single forward/backward pass.
2. The flat Hessian array is reshaped into the 4D tensor `(natoms, 3, natoms, 3)` required by ASE's `VibrationsData`.
3. Translations and rotations are automatically decoupled, producing sorted physical harmonic frequencies in under 2 seconds.

---

##### B. Traditional DFT Solvers (Analytical CPKS Hessian)
Supports PBE, B3LYP, and $\omega\text{B97M-D3(BJ)}$ using the diffuse triple-zeta basis `def2-TZVPPD`:

```python
def run_pyscf_dft(self, mol_spec: MoleculeSpec, functional: str) -> CalculationResult:
    func_lower = functional.lower()
    is_wb97m_d3 = "wb97m" in func_lower
    method_name = "WB97M-D3BJ" if is_wb97m_d3 else functional.upper()

    mol = gto.M(atom=mol_spec.pyscf_xyz, basis=self.basis_set, max_memory=2000, verbose=0)

    # 1. Electronic Ground-State SCF
    if is_wb97m_d3:
        import dftd3.pyscf as dp
        mf = dft.RKS(mol).density_fit()
        mf.xc = 'wb97m_v'
        mf.nlc = False
        e_scf = mf.kernel()
        # Evaluate analytical DFT-D3(BJ) dispersion energy
        d3 = dp.DFTD3Dispersion(mol, xc='wb97m', version='d3bj')
        e_d3, _, _ = d3.kernel()
        e_hartree = e_scf + float(e_d3)
    else:
        mf = dft.RKS(mol)
        mf.xc = functional
        e_hartree = mf.kernel()

    # 2. Exact Analytical CPKS Hessian
    h_scf = mf.Hessian().kernel()
    if is_wb97m_d3:
        h_d3 = d3.hessian() # Analytical DFT-D3 dispersion Hessian
        hess = h_scf + h_d3
    else:
        hess = h_scf

    # 3. Harmonic Analysis (Eckart frame projection)
    freq_data = thermo.harmonic_analysis(mol, hess)
```

##### Explanation:
1. For $\omega\text{B97M-D3(BJ)}$, PySCF's exchange functional `wb97m_v` is evaluated with `density_fit()` to accelerate Coulomb and exchange contraction while omitting the slow non-local VV10 grid (`mf.nlc = False`).
2. The missing dispersion interaction and force constants are added via `dftd3.pyscf.DFTD3Dispersion`, which evaluates analytical D3(BJ) energy (`e_d3`) and analytical dispersion Hessians (`d3.hessian()`).
3. Harmonic analysis is executed by `pyscf.hessian.thermo.harmonic_analysis`, which diagonalizes the mass-weighted Hessian in the center-of-mass Eckart frame.

---

##### C. Skala-1.1 ML-XC Functional (Analytical Gradients & Finite-Difference Hessian)
Because second-order Coupled-Perturbed Kohn-Sham (CPKS) equations are not analytically implemented for neural-network exchange-correlation functionals, Skala-1.1 evaluates force constants by differentiating analytical nuclear gradients via central finite differences:

```python
def run_skala(self, mol_spec: MoleculeSpec, step_bohr: float = 0.005) -> CalculationResult:
    from skala.pyscf import SkalaKS

    mol = gto.M(atom=mol_spec.pyscf_xyz, basis=self.basis_set, max_memory=4000, verbose=0)
    mol.incore_anyway = False # Out-of-core memory safety

    # 1. Base SCF Ground State
    mf = SkalaKS(mol, xc="skala-1.1")
    mf.max_memory = 4000
    mf.direct_scf = True
    e_hartree = mf.kernel()

    coords_ang = mol.atom_coords() * nist.BOHR
    natm = mol.natm
    step_ang = 0.004
    step_bohr = step_ang / nist.BOHR
    hessian = np.zeros((natm, natm, 3, 3))
    grad_obj = mf.nuc_grad_method()
    dm0 = mf.make_rdm1()

    # 2. Central Finite-Difference Loop over 3*N coordinates
    for i in range(natm):
        for j in range(3):
            # Forward displacement (+delta)
            c_plus = coords_ang.copy()
            c_plus[i, j] += step_ang
            mol.set_geom_(c_plus, unit='Angstrom')
            mol.incore_anyway = False
            mf.reset(mol)              # CRITICAL: Rebuild 1-electron integrals
            mf.direct_scf = True
            mf.kernel(dm0=dm0)
            g_plus = grad_obj.kernel() # Analytical nuclear gradient

            # Backward displacement (-delta)
            c_minus = coords_ang.copy()
            c_minus[i, j] -= step_ang
            mol.set_geom_(c_minus, unit='Angstrom')
            mol.incore_anyway = False
            mf.reset(mol)              # CRITICAL: Rebuild 1-electron integrals
            mf.direct_scf = True
            mf.kernel(dm0=dm0)
            g_minus = grad_obj.kernel()

            # Central difference formula
            diff = (g_plus - g_minus) / (2.0 * step_bohr) # Hartree / Bohr^2
            for k in range(natm):
                for l in range(3):
                    hessian[k, i, l, j] = diff[k, l]

    # Symmetrize Hessian: H_sym = 0.5 * (H + H^T)
    hessian = 0.5 * (hessian + hessian.transpose(1, 0, 3, 2))
    mol.set_geom_(coords_ang, unit='Angstrom')
    mf.reset(mol)
    mf.kernel(dm0=dm0)

    # Harmonic analysis
    freq_data = thermo.harmonic_analysis(mol, hessian)
```

##### Explanation:
1. **Geometric Integrity via `mf.reset(mol)`**: In PySCF, modifying `mol.set_geom_()` without calling `mf.reset(mol)` causes the mean-field engine to retain cached 1-electron overlap and kinetic integrals from the base geometry, inducing severe numerical hysteresis. Calling `mf.reset(mol)` forces a complete rebuild of the Hamiltonian matrices at every displaced geometry.
2. **Buffer Overflow Prevention via `direct_scf = True`**: With diffuse triple-zeta basis sets (`def2-TZVPPD`), in-core allocation exceeds 32-bit Windows C-runtime malloc bounds (`CVHFallocate_JKArray`). Setting `direct_scf = True` streams electron repulsion integrals on-the-fly, allowing calculations on systems like $CH_4$ and $C_2H_4$ to run within RAM limits.
3. **Step Size Tuning**: Displacements of $\Delta x = \pm 0.004$ Å ($0.00756$ Bohr) balance machine precision errors against higher-order cubic anharmonic contamination.

---

##### D. Frontier Orbital (HOMO/LUMO) & Equilibrium Energy Extraction
At the end of each electronic SCF solve, the frontier molecular orbitals are extracted:

```python
occ = mf.mo_occ
homo_idx = np.where(occ > 0)[0][-1]
lumo_idx = homo_idx + 1
homo_ev = float(mf.mo_energy[homo_idx] * nist.HARTREE2EV)
lumo_ev = float(mf.mo_energy[lumo_idx] * nist.HARTREE2EV)
gap_ev = lumo_ev - homo_ev
```

##### Explanation:
- Evaluates the fundamental Kohn-Sham band gap $\Delta E_{\text{gap}} = \epsilon_{\text{LUMO}} - \epsilon_{\text{HOMO}}$ in electron-volts ($\text{eV}$).
- MACE returns `None` (`N/A`) because MLIPs do not construct one-electron wavefunctions or Fock operators.

---

#### 4.3 Avogadro Visualization & File Exporters (`visualizer.py`)

[`visualizer.py`](file:///d:/PHD%2002/term_project_skala/quantum_benchmarking/visualizer.py) translates all calculation outputs into industry-standard files designed for Avogadro 1.2 / 2.0:

1. **Gaussian-Formatted Log Exporter (`export_avogadro_freq_log`)**:
   Generates a synthetic Gaussian 09 frequency log parsed by Avogadro via **Extensions $\rightarrow$ Vibrations**:
   ```python
   # Excerpt from visualizer.py
   f.write(" Entering Gaussian System\n")
   f.write(f" #P {method_name.upper()} FREQ TEST\n\n")
   ...
   f.write(" Harmonic frequencies (cm**-1), IR intensities (KM/Mole), reduced masses (AMU),\n")
   f.write(" force constants (mDyne/A) and normal coordinates:\n\n")
   for idx in range(0, n_modes, 3):
       ...
       f.write(" Frequencies -- " + "".join([f"{freqs[idx+k]:12.4f}          " for k in range(chunk_len)]) + "\n")
       ...
       for at_i, sym in enumerate(symbols):
           # Output Cartesian displacement vectors X Y Z per mode
           ...
   ```
2. **Animated Mode Trajectories (`export_animated_mode_xyz`)**:
   Generates 24-frame oscillating XYZ loops displaying periodic displacement:
   $$\mathbf{R}_i(t) = \mathbf{R}_{i,0} + A \cos\left(\frac{2\pi t}{24}\right) \mathbf{d}_{i,k}$$
3. **Volumetric Orbital Isosurfaces (`export_orbital_cubes`)**:
   Calls `pyscf.tools.cubegen.density` and `pyscf.tools.cubegen.orbital` to write 3D grid `.cube` files for Total Electron Density, HOMO, and LUMO.
4. **Wavefunction Files (`export_molden`)**:
   Exports full molecular orbital basis coefficients into `.molden` format.

---

#### 4.4 Batch Orchestration & Caching Engine (`main_solver.py`)

[`main_solver.py`](file:///d:/PHD%2002/term_project_skala/quantum_benchmarking/main_solver.py) drives the batch calculation loop across all molecules and methods with persistent caching:

```python
# Check existing completed runs to avoid duplicate execution
existing_completed = set()
if os.path.exists(results_csv) and os.path.getsize(results_csv) > 0:
    with open(results_csv, mode="r", encoding="utf-8") as f_chk:
        reader = csv.DictReader(f_chk)
        for row in reader:
            formula = row.get("Formula", "").strip()
            method = row.get("Method", "").strip().upper()
            if formula and method:
                existing_completed.add((formula, method))

for mol_key in molecule_keys:
    mol_spec = BENCHMARK_MOLECULES[mol_key]
    for method in methods:
        canonical_tag = method.upper()
        if (mol_spec.formula, canonical_tag) in existing_completed:
            print(f"Skipping {canonical_tag} on {mol_spec.formula} (already computed).")
            continue
        
        # Execute calculation and stream results immediately to CSV
        res = solver.solve(mol_spec, method)
        res_writer.writerow([...])
        f_res.flush() # Flushes immediately to prevent data loss upon interruption
```

---

#### 4.5 Post-Processing, Spectroscopic Metrics & Reporting (`post_processor.py`)

[`post_processor.py`](file:///d:/PHD%2002/term_project_skala/quantum_benchmarking/post_processor.py) evaluates error statistics, equilibrium thermochemistry, and generates publication plots:

##### 1. Spectroscopic Error Evaluation:
Merges calculated modes against NIST experimental and CCSD(T)/CBS benchmarks:
$$\Delta \nu_{\text{harm}} = \nu_{\text{calc}} - \omega_e, \quad \text{MAPE} = \frac{1}{N}\sum \left|\frac{\nu_{\text{calc}} - \omega_e}{\omega_e}\right| \times 100\%$$
$$\text{MAE} = \frac{1}{N}\sum |\Delta \nu|, \quad \text{RMSE} = \sqrt{\frac{1}{N}\sum (\Delta \nu)^2}$$

##### 2. Thermochemical Analysis:
Computes relative equilibrium energy deviations against $\omega\text{B97M-D3(BJ)}$:
$$\Delta E_{\text{rel}} = (E_{\text{method}} - E_{\omega\text{B97M-D3(BJ)}}) \times 627.509474\text{ kcal/mol}$$

##### 3. Generated Figures:
- `homo_lumo_gap_comparison.png` / `.svg`: Grouped bar chart comparing frontier gaps across all molecules.
- `equilibrium_energy_comparison.png` / `.svg`: Relative ground-state energy deviations.
- `vibrational_mae_comparison.png` / `.svg`: MAE and MAPE grouped bar charts.
- `relative_error_by_mode.png` / `.svg`: Signed deviation per vibrational mode across all 6 molecules.
- `parity_scatter_plot.png` / `.svg`: Parity correlation plot with $\pm 5\%$ confidence boundaries.
- `computational_walltime.png` / `.svg`: Wall-clock scaling curves.

---

#### 4.6 Top-Level CLI Workflow (`run_benchmarks.py`)

[`run_benchmarks.py`](file:///d:/PHD%2002/term_project_skala/run_benchmarks.py) provides a high-level command-line interface to execute the full pipeline:

```python
def run_full_pipeline(molecules=None, methods=None, basis_set=DEFAULT_BASIS_SET, output_dir="quantum_benchmark_outputs"):
    # 1. Run Calculations
    run_benchmark_suite(
        molecule_keys=molecules,
        methods=methods,
        basis_set=basis_set,
        output_dir=output_dir,
        export_visualizations=True
    )

    # 2. Run Post-Processing
    processor = BenchmarkPostProcessor(output_dir=output_dir)
    processor.run_all()
```

---

### 5. Key Computational Physics Insights & Numerical Fixes

#### A. Frontier Orbital Gap Hierarchy & Physics
1. **PBE Delocalization Error**: Pure GGAs suffer from severe self-interaction errors and lack the derivative discontinuity, underestimating the HOMO-LUMO gap across all molecules ($3.58\text{--}9.43\text{ eV}$).
2. **Skala-1.1 Local Density Correction**: Skala-1.1 expands the frontier gap by **$+1.2\text{ to }+1.8\text{ eV}$** compared to PBE. On Water ($8.39\text{ eV}$) and Ammonia ($7.28\text{ eV}$), Skala-1.1 closely matches hybrid **B3LYP** ($8.52\text{ eV}$ and $7.46\text{ eV}$) within $0.18\text{ eV}$ without evaluating $O(N^4)$ Hartree-Fock exchange integrals.
3. **$\omega\text{B97M-D3(BJ)}$ Asymptotic Limit**: Range-separation restores $100\%$ exact exchange at long range, producing the widest fundamental gaps ($11.2\text{--}14.7\text{ eV}$).
4. **MACE-OFF23 Potential Energy Surface**: Operates without electronic wavefunctions; orbital eigenvalues are physically non-existent (`N/A`).

#### B. Equilibrium Thermochemical Well Depths
- The total ground-state electronic stability follows:
  $$E_{\text{PBE}} > E_{\text{Skala-1.1}} > E_{\text{B3LYP}} > E_{\omega\text{B97M-D3(BJ)}} \approx E_{\text{MACE}}$$
- Skala-1.1 recovers **$30\text{--}70\text{ kcal/mol}$** of exchange-correlation energy relative to PBE.
- MACE-OFF23 closely matches the range-separated hybrid potential energy surface within **$<0.25\text{ kcal/mol}$** for standard organic bonds.

#### C. Spectroscopic Benchmark Summary (40 Physical Modes)
- **B3LYP**: $\text{MAE} = 13.13\text{ cm}^{-1}$ ($0.67\%$)
- **MACE-OFF23**: $\text{MAE} = 14.50\text{ cm}^{-1}$ ($0.94\%$), evaluated in $\sim 1\text{ s}$ via analytical autograd Hessians.
- **$\omega\text{B97M-D3(BJ)}$**: $\text{MAE} = 15.83\text{ cm}^{-1}$ ($0.94\%$), lowest maximum outlier error ($\text{MaxErr} = 37.95\text{ cm}^{-1}$).
- **PBE**: $\text{MAE} = 47.41\text{ cm}^{-1}$ ($3.52\%$), soft force constants across all bonds.
- **Skala-1.1**: Accurately stiffens the challenging Ammonia umbrella inversion mode to $1082.8\text{ cm}^{-1}$ toward the $\text{CCSD(T)}$ reference of $1057.0\text{ cm}^{-1}$ (correcting PBE's underestimation at $935.8\text{ cm}^{-1}$), but exhibits sensitivity to finite-difference displacements in rigid $T_d$ methane.

---

### 6. How to Run and Extend the Suite

#### Environment Activation:
```powershell
conda activate skala-benchmark
```

#### Execute Complete Benchmark Suite:
```powershell
python run_benchmarks.py --molecules H2O NH3 CH4 CO2 H2CO C2H4 --methods mace pbe b3lyp wb97m-d3bj skala-1.1 --output-dir quantum_benchmark_outputs
```

#### Re-Run Post-Processing and Regenerate Figures:
```powershell
python -c "from quantum_benchmarking.post_processor import BenchmarkPostProcessor; BenchmarkPostProcessor('quantum_benchmark_outputs').run_all()"
```

#### Open Visualizations in Avogadro:
1. **Normal Mode Vibrations**: In Avogadro, open any file in `quantum_benchmark_outputs/vibrations/*_vibrations.log`, then select **Extensions $\rightarrow$ Vibrations** to animate vectors and calculate IR spectra.
2. **Volumetric Orbitals**: Drag and drop any `.cube` file from `quantum_benchmark_outputs/cubes/` to render 3D isosurfaces.
3. **Wavefunctions**: Open any file in `quantum_benchmark_outputs/molden/*.molden` to inspect molecular orbital energies and coefficients.

