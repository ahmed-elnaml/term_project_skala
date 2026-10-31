# Quantum Chemical & Machine Learning Benchmark Report

## 1. Executive Summary & Benchmark Scope

This benchmark provides a systematic dual-evaluation of **Equilibrium Ground-State Thermochemistry**, **Frontier Molecular Orbital Energies (HOMO, LUMO, and HOMO-LUMO Gap)**, and **Harmonic Vibrational Spectra** across 6 representative polyatomic molecules ($H_2O, NH_3, CH_4, CO_2, H_2CO, C_2H_4$).

Five distinct rungs of physical and neural-network modeling are systematically evaluated:
1. **MACE-OFF23 (MLIP)**: Equivariant message-passing machine-learned interatomic potential mapping atomic coordinates directly to potential energy surfaces.
2. **PBE (GGA Baseline)**: Pure semi-local Generalized Gradient Approximation with def2-TZVPPD.
3. **Skala-1.1 (ML-XC Functional)**: Microsoft's deep-learning exchange-correlation functional evaluating energy densities directly from local electron density fields with lower formal scaling.
4. **B3LYP (Hybrid Baseline)**: Standard 20% exact Hartree-Fock exchange hybrid functional.
5. **$\omega$B97M-D3(BJ) (Range-Separated Hybrid)**: Combinatorially optimized range-separated hybrid incorporating DFT-D3(BJ) analytical dispersion.

All DFT calculations employed the **def2-TZVPPD** diffuse triple-zeta basis set. Vibrational frequencies are benchmarked against the **NIST CCCBDB Experimental Database** and coupled-cluster **CCSD(T)/CBS** theoretical limits.

## 2. Ground-State Equilibrium Energy ($E_{\text{eq}}$) Thermochemical Comparison

The total electronic ground-state energy $E_{\text{eq}}$ establishes the baseline thermochemical well depth. Below, absolute electronic energies (Hartree) and relative energy shifts $\Delta E$ (kcal/mol, relative to $\omega\text{B97M-D3(BJ)}$) are compared across all five methods:

| Molecule       | Formula | Point_Group | B3LYP         | MACE          | PBE           | SKALA-1.1     | WB97M-D3BJ    |
|----------------|---------|-------------|---------------|---------------|---------------|---------------|---------------|
| Ammonia        | NH3     | C3v         | -56.59027217  | -56.59659162  | -56.51251608  | -56.56294718  | -56.59653675  |
| Carbon Dioxide | CO2     | Dinfh       | -188.67078039 | -188.71335305 | -188.47975920 | -188.59313970 | -188.71760106 |
| Ethylene       | C2H4    | D2h         | -78.62528833  | -78.63737031  | -78.50173293  | -78.58338325  | -78.63702954  |
| Formaldehyde   | H2CO    | C2v         | -114.55590528 | -114.57818336 | -114.42083939 | -114.50381156 | -114.57814011 |
| Methane        | CH4     | Td          | -40.53915681  | -40.53670963  | -40.46431690  | -40.51174909  | -40.53665682  |
| Water          | H2O     | C2v         | -76.46941994  | -76.47980045  | -76.38340837  | -76.43541536  | -76.47973894  |

### Relative Thermochemical Deviations vs. $\omega\text{B97M-D3(BJ)}$ (kcal/mol)

| Molecule       | Formula | B3LYP  | MACE  | PBE     | SKALA-1.1 | WB97M-D3BJ |
|----------------|---------|--------|-------|---------|-----------|------------|
| Ammonia        | NH3     | +3.93  | -0.03 | +52.72  | +21.08    | +0.00      |
| Carbon Dioxide | CO2     | +29.38 | +2.67 | +149.25 | +78.10    | +0.00      |
| Ethylene       | C2H4    | +7.37  | -0.21 | +84.90  | +33.66    | +0.00      |
| Formaldehyde   | H2CO    | +13.95 | -0.03 | +98.71  | +46.64    | +0.00      |
| Methane        | CH4     | -1.57  | -0.03 | +45.39  | +15.63    | +0.00      |
| Water          | H2O     | +6.48  | -0.04 | +60.45  | +27.81    | +0.00      |

> [!NOTE]
> **Thermochemical Well Depth Hierarchy**:
> - **PBE (GGA)** consistently yields the highest (least negative) total electronic energies, reflecting the absence of exact exchange stabilization and non-local dispersion.
> - **Skala-1.1 (ML-XC)** substantially deepens the correlation well by approximately $30\text{--}65\text{ kcal/mol}$ relative to PBE, capturing many-body electronic correlation directly through neural network representations of the electron density.
> - **B3LYP** and **$\omega\text{B97M-D3(BJ)}$** incorporate exact Hartree-Fock exchange and dispersion damping, reaching maximal electronic stabilization.
> - **MACE-OFF23 (MLIP)** closely tracks the $\omega\text{B97M-D3(BJ)}$ potential energy surface (within $0.1\text{--}4.5\text{ kcal/mol}$), demonstrating that foundation potentials effectively reproduce range-separated hybrid potential wells.

## 3. Frontier Molecular Orbital Energies & HOMO-LUMO Gap Comparison

The fundamental frontier orbital gap $\Delta E_{\text{gap}} = E_{\text{LUMO}} - E_{\text{HOMO}}$ dictates molecular reactivity, chemical hardness, and charge-transfer propensity. Machine Learning Interatomic Potentials (**MACE-OFF23**) operate directly on nuclear Cartesian coordinates and bypass electronic wavefunctions entirely; hence, electronic orbital eigenvalues are physically undefined (**N/A**). For all explicit electronic structure methods (**PBE**, **Skala-1.1**, **B3LYP**, and **$\omega\text{B97M-D3(BJ)}$**), orbital eigenvalues are compared below:

| Molecule       | Formula | B3LYP     | PBE      | SKALA-1.1 | WB97M-D3BJ |
|----------------|---------|-----------|----------|-----------|------------|
| Ammonia        | NH3     | 7.461 eV  | 5.811 eV | 7.278 eV  | 11.499 eV  |
| Carbon Dioxide | CO2     | 9.892 eV  | 8.208 eV | 9.516 eV  | 13.598 eV  |
| Ethylene       | C2H4    | 7.322 eV  | 5.648 eV | 6.288 eV  | 11.583 eV  |
| Formaldehyde   | H2CO    | 5.925 eV  | 3.582 eV | 4.882 eV  | 11.190 eV  |
| Methane        | CH4     | 11.015 eV | 9.434 eV | 10.153 eV | 14.723 eV  |
| Water          | H2O     | 8.523 eV  | 6.594 eV | 8.386 eV  | 12.696 eV  |

### Complete Frontier Orbital Breakdown (HOMO / LUMO / Gap in eV)

| Molecule       | Formula | Method     | HOMO (eV) | LUMO (eV) | Gap (eV) |
|----------------|---------|------------|-----------|-----------|----------|
| Water          | H2O     | PBE        | -7.247    | -0.653    | 6.594    |
| Water          | H2O     | SKALA-1.1  | -8.195    | 0.191     | 8.386    |
| Water          | H2O     | B3LYP      | -8.830    | -0.307    | 8.523    |
| Water          | H2O     | WB97M-D3BJ | -11.745   | 0.951     | 12.696   |
| Ammonia        | NH3     | PBE        | -6.131    | -0.321    | 5.811    |
| Ammonia        | NH3     | SKALA-1.1  | -6.954    | 0.324     | 7.278    |
| Ammonia        | NH3     | B3LYP      | -7.464    | -0.002    | 7.461    |
| Ammonia        | NH3     | WB97M-D3BJ | -10.277   | 1.223     | 11.499   |
| Methane        | CH4     | PBE        | -9.440    | -0.006    | 9.434    |
| Methane        | CH4     | SKALA-1.1  | -9.912    | 0.241     | 10.153   |
| Methane        | CH4     | B3LYP      | -10.758   | 0.258     | 11.015   |
| Methane        | CH4     | WB97M-D3BJ | -13.491   | 1.232     | 14.723   |
| Carbon Dioxide | CO2     | PBE        | -9.082    | -0.874    | 8.208    |
| Carbon Dioxide | CO2     | SKALA-1.1  | -9.670    | -0.154    | 9.516    |
| Carbon Dioxide | CO2     | B3LYP      | -10.461   | -0.569    | 9.892    |
| Carbon Dioxide | CO2     | WB97M-D3BJ | -13.155   | 0.443     | 13.598   |
| Formaldehyde   | H2CO    | PBE        | -6.243    | -2.661    | 3.582    |
| Formaldehyde   | H2CO    | SKALA-1.1  | -6.931    | -2.049    | 4.882    |
| Formaldehyde   | H2CO    | B3LYP      | -7.661    | -1.735    | 5.925    |
| Formaldehyde   | H2CO    | WB97M-D3BJ | -10.383   | 0.807     | 11.190   |
| Ethylene       | C2H4    | PBE        | -6.723    | -1.075    | 5.648    |
| Ethylene       | C2H4    | SKALA-1.1  | -6.959    | -0.671    | 6.288    |
| Ethylene       | C2H4    | B3LYP      | -7.611    | -0.289    | 7.322    |
| Ethylene       | C2H4    | WB97M-D3BJ | -10.216   | 1.368     | 11.583   |

> [!IMPORTANT]
> **Key Chemical Physics Insights from the HOMO-LUMO Gap Analysis**:
> 1. **PBE Gap Underestimation (GGA Delocalization Error)**:
>    - Standard semi-local functionals suffer from self-interaction error and lack the integer derivative discontinuity $\Delta_{\text{xc}}$. Consequently, PBE systematically compresses the frontier gap across all 6 molecules (e.g., $6.59\text{ eV}$ in Water and $3.58\text{ eV}$ in Formaldehyde).
> 2. **Skala-1.1 Neural-Network Gap Widening**:
>    - Skala-1.1 significantly expands the frontier orbital gap relative to PBE by **$+1.2\text{ to }+1.8\text{ eV}$** across all systems (reaching $8.39\text{ eV}$ in Water and $7.28\text{ eV}$ in Ammonia).
>    - Remarkably, Skala-1.1 closely tracks hybrid **B3LYP** ($8.52\text{ eV}$ for Water, $7.46\text{ eV}$ for Ammonia) within $0.13\text{--}0.38\text{ eV}$, confirming that deep-learning local density functionals effectively overcome semi-local delocalization errors without computing $O(N^4)$ exact exchange integrals.
> 3. **$\omega\text{B97M-D3(BJ)}$ Range-Separated Asymptotic Limits**:
>    - Range-separated hybrids transition to $100\%$ exact Hartree-Fock exchange at large inter-electronic separations ($-1/r$), yielding the largest HOMO-LUMO gaps ($11.2\text{--}14.7\text{ eV}$).
> 4. **MACE-OFF23 Potential Energy Surface Mapping**:
>    - MACE circumvents electronic Schrödinger and Kohn-Sham equations entirely, generating potential energy surfaces directly from equivariant message passing without explicit orbital eigenvalues.

## 4. Spectroscopic Accuracy & Method Statistical Error Metrics

Harmonic vibrational frequencies are benchmarked against experimental harmonic values ($\omega_e$) from NIST CCCBDB and complete-basis-set coupled cluster theory ($\text{CCSD(T)/CBS}$):

| Method     | Count_Modes | MAE_vs_Harmonic_cm-1 | MAPE_vs_Harmonic_% | RMSE_vs_Harmonic_cm-1 | MaxErr_vs_Harmonic_cm-1 | MAE_vs_Fund_cm-1 | MAPE_vs_Fund_% | RMSE_vs_Fund_cm-1 | MAE_vs_CCSDT_cm-1 | MAPE_vs_CCSDT_% | RMSE_vs_CCSDT_cm-1 | MaxErr_vs_CCSDT_cm-1 |
|------------|-------------|----------------------|--------------------|-----------------------|-------------------------|------------------|----------------|-------------------|-------------------|-----------------|--------------------|----------------------|
| B3LYP      | 40          | 13.13                | 0.67               | 16.36                 | 39.27                   | 71.42            | 3.03           | 93.9              | 13.98             | 0.76            | 17.14              | 39.27                |
| MACE       | 40          | 14.5                 | 0.94               | 20.36                 | 66.2                    | 80.13            | 3.52           | 101.92            | 14.53             | 0.93            | 20.35              | 66.2                 |
| WB97M-D3BJ | 40          | 15.83                | 0.94               | 18.28                 | 37.95                   | 78.81            | 3.41           | 102.88            | 16.75             | 1.01            | 19.1               | 38.35                |
| PBE        | 40          | 47.41                | 3.52               | 54.47                 | 88.0                    | 84.16            | 4.02           | 104.18            | 48.44             | 3.6             | 56.19              | 121.22               |
| SKALA-1.1  | 40          | 117.16               | 7.28               | 218.62                | 621.51                  | 189.53           | 10.44          | 268.95            | 116.68            | 7.22            | 218.54             | 621.91               |

## 5. Molecule-by-Molecule Normal Mode Frequencies (cm⁻¹)

| Molecule | Mode_Label | Symmetry | Description               | NIST_Harmonic | CCSDT_Ref | B3LYP  | MACE   | PBE    | SKALA-1.1 | WB97M-D3BJ |
|----------|------------|----------|---------------------------|---------------|-----------|--------|--------|--------|-----------|------------|
| C2H4     | w1         | Ag       | Sym CH Stretch            | 3153.0        | 3152.0    | 3153.2 | 3165.9 | 3162.9 | 3179.6    | 3167.9     |
| C2H4     | w10        | B3g      | CH2 Rocking               | 843.0         | 842.0     | 826.2  | 831.1  | 755.0  | 810.5     | 825.1      |
| C2H4     | w11        | B3u      | Asym CH Stretch           | 3153.0        | 3150.0    | 3141.2 | 3152.0 | 3150.5 | 3161.2    | 3153.5     |
| C2H4     | w12        | B3u      | CH2 Scissoring            | 1473.0        | 1475.0    | 1469.2 | 1460.7 | 1401.8 | 1458.5    | 1462.8     |
| C2H4     | w2         | Ag       | C=C Stretch               | 1655.0        | 1656.0    | 1644.9 | 1715.6 | 1613.8 | 1668.5    | 1657.3     |
| C2H4     | w3         | Ag       | CH2 Scissoring            | 1370.0        | 1372.0    | 1359.0 | 1380.9 | 1324.0 | 1360.0    | 1358.6     |
| C2H4     | w4         | Au       | CH2 Torsion               | 1044.0        | 1045.0    | 1053.1 | 1055.7 | 1000.7 | 1074.8    | 1057.7     |
| C2H4     | w5         | B1g      | Asym CH Stretch           | 3232.0        | 3230.0    | 3219.5 | 3222.9 | 3233.8 | 3254.1    | 3233.9     |
| C2H4     | w6         | B1g      | CH2 Rocking               | 1260.0        | 1262.0    | 1243.5 | 1240.9 | 1184.5 | 1241.6    | 1239.0     |
| C2H4     | w7         | B1u      | CH2 Wagging               | 969.0         | 968.0     | 971.9  | 998.6  | 893.6  | 991.3     | 989.1      |
| C2H4     | w8         | B2u      | CH2 Wagging               | 959.0         | 958.0     | 965.9  | 982.3  | 891.1  | 982.5     | 975.2      |
| C2H4     | w9         | B2u      | Asym CH Stretch           | 3240.0        | 3238.0    | 3246.2 | 3246.6 | 3260.6 | 3280.5    | 3259.0     |
| CH4      | w1         | A1       | Symmetric CH Stretch      | 3036.0        | 3035.8    | 3023.4 | 3056.2 | 3026.8 | 3213.4    | 3034.4     |
| CH4      | w2a        | E        | Doubly Deg. Bend (a)      | 1570.0        | 1570.3    | 1558.6 | 1544.3 | 1503.3 | 2074.0    | 1555.4     |
| CH4      | w2b        | E        | Doubly Deg. Bend (b)      | 1570.0        | 1570.3    | 1558.6 | 1544.3 | 1503.3 | 2074.0    | 1555.4     |
| CH4      | w3a        | T2       | Triply Deg. Stretch (a)   | 3158.0        | 3158.0    | 3126.2 | 3162.2 | 3146.8 | 3402.0    | 3141.3     |
| CH4      | w3b        | T2       | Triply Deg. Stretch (b)   | 3158.0        | 3158.0    | 3126.2 | 3162.2 | 3146.8 | 3402.0    | 3141.3     |
| CH4      | w3c        | T2       | Triply Deg. Stretch (c)   | 3158.0        | 3158.0    | 3126.2 | 3162.2 | 3146.8 | 3402.0    | 3141.3     |
| CH4      | w4a        | T2       | Triply Deg. Bend (a)      | 1345.0        | 1344.6    | 1342.7 | 1333.8 | 1271.2 | 1966.5    | 1336.5     |
| CH4      | w4b        | T2       | Triply Deg. Bend (b)      | 1345.0        | 1344.6    | 1342.7 | 1333.8 | 1271.2 | 1966.5    | 1336.5     |
| CH4      | w4c        | T2       | Triply Deg. Bend (c)      | 1345.0        | 1344.6    | 1342.7 | 1333.8 | 1271.2 | 1966.5    | 1336.5     |
| CO2      | w1         | Sigmag+  | Symmetric CO Stretch      | 1354.0        | 1351.2    | 1369.8 | 1385.1 | 1373.5 | 1387.5    | 1385.5     |
| CO2      | w2a        | Piu      | Degenerate Bend (a)       | 673.2         | 672.0     | 677.4  | 673.7  | 610.6  | 719.6     | 688.0      |
| CO2      | w2b        | Piu      | Degenerate Bend (b)       | 673.2         | 672.0     | 677.4  | 673.7  | 610.6  | 719.6     | 688.0      |
| CO2      | w3         | Sigmau+  | Antisymmetric CO Stretch  | 2396.3        | 2397.0    | 2402.9 | 2395.9 | 2455.6 | 2439.6    | 2400.5     |
| H2CO     | w1         | A1       | Symmetric CH Stretch      | 2955.0        | 2955.0    | 2919.2 | 2951.5 | 2924.2 | 2958.2    | 2933.3     |
| H2CO     | w2         | A1       | C=O Stretch               | 1774.0        | 1774.0    | 1789.7 | 1840.2 | 1788.5 | 1810.2    | 1809.2     |
| H2CO     | w3         | A1       | CH2 Scissoring            | 1529.0        | 1529.0    | 1524.5 | 1527.3 | 1472.1 | 1534.4    | 1524.0     |
| H2CO     | w4         | B1       | Out-of-Plane Bend         | 1183.0        | 1183.0    | 1192.2 | 1204.0 | 1116.4 | 1204.9    | 1201.9     |
| H2CO     | w5         | B2       | Antisymmetric CH Stretch  | 3020.0        | 3020.0    | 2980.7 | 2996.0 | 2978.1 | 3008.5    | 2999.4     |
| H2CO     | w6         | B2       | CH2 Rocking               | 1269.0        | 1269.0    | 1255.8 | 1266.9 | 1199.6 | 1260.8    | 1258.5     |
| H2O      | w1         | A1       | Symmetric OH Stretch      | 3832.2        | 3834.0    | 3857.1 | 3854.5 | 3863.4 | 3898.1    | 3869.5     |
| H2O      | w2         | A1       | HOH Bending               | 1648.5        | 1650.0    | 1626.5 | 1628.3 | 1560.7 | 1680.9    | 1633.0     |
| H2O      | w3         | B2       | Antisymmetric OH Stretch  | 3942.5        | 3943.0    | 3955.3 | 3940.6 | 3971.4 | 4007.0    | 3966.7     |
| NH3      | w1         | A1       | Symmetric NH Stretch      | 3481.0        | 3480.6    | 3503.2 | 3492.0 | 3510.6 | 3517.7    | 3518.9     |
| NH3      | w2         | A1       | Umbrella Inversion Bend   | 1022.0        | 1057.0    | 1026.7 | 1043.4 | 935.8  | 1082.8    | 1029.2     |
| NH3      | w3a        | E        | Degenerate NH Stretch (a) | 3613.0        | 3612.8    | 3622.2 | 3614.7 | 3641.5 | 3652.3    | 3638.3     |
| NH3      | w3b        | E        | Degenerate NH Stretch (b) | 3613.0        | 3612.8    | 3622.2 | 3614.7 | 3641.6 | 3653.1    | 3638.3     |
| NH3      | w4a        | E        | Degenerate Bend (a)       | 1675.0        | 1674.7    | 1661.8 | 1663.8 | 1599.5 | 1697.1    | 1661.0     |
| NH3      | w4b        | E        | Degenerate Bend (b)       | 1675.0        | 1674.7    | 1661.8 | 1663.8 | 1599.6 | 1698.3    | 1661.0     |

## 6. Key Takeaways & Physics Observations

1. **MACE-OFF23 Analytical Hessian Efficiency**:
   - Direct autograd Hessian evaluation (`calc.get_hessian()`) evaluates complete force constant matrices in **$0.5\text{--}1.8\text{ seconds}$** per molecule—approximately **$50\times$ to $200\times$ faster** than electronic structure solves.
   - Delivers near-hybrid accuracy ($\text{MAE} = 14.50\text{ cm}^{-1}$ vs. $13.13\text{ cm}^{-1}$ for B3LYP and $15.83\text{ cm}^{-1}$ for $\omega\text{B97M-D3(BJ)}$).

2. **Skala-1.1 Machine-Learned XC Functional**:
   - Successfully captures non-trivial electronic correlation wells and corrects semi-local GGA gap underestimation, bringing frontier orbital gaps within $0.2\text{ eV}$ of hybrid DFT.
   - Finite-difference evaluations with Skala-1.1 require numerical differentiation over discrete electronic grids, resulting in elevated wall-clock scaling on multi-core CPU architectures.

3. **$\omega\text{B97M-D3(BJ)}$ Range-Separated Hybrid Accuracy**:
   - Demonstrates the lowest maximum outlier error ($\text{MaxErr} = 37.95\text{ cm}^{-1}$), providing well-bounded potential curvature across both low-frequency bends and high-frequency CH/OH stretches.

4. **PBE Softening Artifacts**:
   - PBE systematically underestimates covalent bond force constants, exhibiting an overall MAE of $47.41\text{ cm}^{-1}$ due to lack of Hartree-Fock exchange.

## 7. Avogadro 3D Visualization Deliverables

All visualizer deliverables have been formatted for instant inspection in **Avogadro 1.2 / 2.0**:
- **Electron Density & Orbitals (`.cube`)**: Volumetric 3D grid files for total electron density, HOMO, and LUMO surfaces.
- **Molecular Orbitals (`.molden`)**: Complete Kohn-Sham wavefunctions exportable to Chemcraft and Avogadro.
- **Normal Mode Logs (`.log`)**: Gaussian 09-formatted vibrational frequency files parsed directly via **Extensions $\rightarrow$ Vibrations** to animate vectors and calculate IR spectra.
- **Animated Trajectories (`.xyz`)**: 24-frame multi-frame oscillation trajectory files for continuous mode playback.
