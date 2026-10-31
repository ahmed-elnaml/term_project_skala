"""Configuration and Reference Database for Molecular Vibrational Benchmarks.

Includes:
1. Standard molecular geometries (NIST experimental structures).
2. Reference NIST CCCBDB experimental harmonic & fundamental vibrational frequencies.
3. Reference High-Level Ab Initio CCSD(T)/CBS benchmark harmonic frequencies.
4. Default computational methods and basis set specifications.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from ase import Atoms


@dataclass
class ModeReference:
    """Reference data for a single vibrational mode."""
    mode_number: int
    label: str
    symmetry: str
    description: str
    nist_fundamental: float  # Experimental fundamental frequency (cm^-1)
    nist_harmonic: Optional[float]  # Experimental harmonic frequency (cm^-1)
    ccsdt_harmonic: Optional[float]  # CCSD(T)/CBS benchmark frequency (cm^-1)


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


# ==============================================================================
# NIST EXPERIMENTAL GEOMETRIES & SPECTROSCOPIC REFERENCE DATABASE
# Source: NIST CCCBDB (https://cccbdb.nist.gov/) and CCSD(T)/CBS benchmarks
# (Tew et al. J. Phys. Chem. A 2007; Martin et al.)
# ==============================================================================

BENCHMARK_MOLECULES: Dict[str, MoleculeSpec] = {
    # --------------------------------------------------------------------------
    # 1. Water (H2O, C2v)
    # --------------------------------------------------------------------------
    "H2O": MoleculeSpec(
        name="Water",
        formula="H2O",
        point_group="C2v",
        n_atoms=3,
        n_modes=3,
        pyscf_xyz="O 0.0000 0.0000 0.1173; H 0.0000 0.7572 -0.4692; H 0.0000 -0.7572 -0.4692",
        ase_symbols=["O", "H", "H"],
        ase_positions=[
            [0.0000, 0.0000, 0.1173],
            [0.0000, 0.7572, -0.4692],
            [0.0000, -0.7572, -0.4692]
        ],
        modes=[
            ModeReference(1, "w2", "A1", "HOH Bending", 1595.0, 1648.5, 1650.0),
            ModeReference(2, "w1", "A1", "Symmetric OH Stretch", 3657.0, 3832.2, 3834.0),
            ModeReference(3, "w3", "B2", "Antisymmetric OH Stretch", 3756.0, 3942.5, 3943.0),
        ]
    ),

    # --------------------------------------------------------------------------
    # 2. Ammonia (NH3, C3v)
    # --------------------------------------------------------------------------
    "NH3": MoleculeSpec(
        name="Ammonia",
        formula="NH3",
        point_group="C3v",
        n_atoms=4,
        n_modes=6,
        pyscf_xyz="N 0.0000 0.0000 0.1130; H 0.0000 0.9377 -0.2637; H 0.8121 -0.4688 -0.2637; H -0.8121 -0.4688 -0.2637",
        ase_symbols=["N", "H", "H", "H"],
        ase_positions=[
            [0.0000, 0.0000, 0.1130],
            [0.0000, 0.9377, -0.2637],
            [0.8121, -0.4688, -0.2637],
            [-0.8121, -0.4688, -0.2637]
        ],
        modes=[
            ModeReference(1, "w2", "A1", "Umbrella Inversion Bend", 950.0, 1022.0, 1057.0),
            ModeReference(2, "w4a", "E", "Degenerate Bend (a)", 1627.0, 1675.0, 1674.7),
            ModeReference(3, "w4b", "E", "Degenerate Bend (b)", 1627.0, 1675.0, 1674.7),
            ModeReference(4, "w1", "A1", "Symmetric NH Stretch", 3337.0, 3481.0, 3480.6),
            ModeReference(5, "w3a", "E", "Degenerate NH Stretch (a)", 3444.0, 3613.0, 3612.8),
            ModeReference(6, "w3b", "E", "Degenerate NH Stretch (b)", 3444.0, 3613.0, 3612.8),
        ]
    ),

    # --------------------------------------------------------------------------
    # 3. Methane (CH4, Td)
    # --------------------------------------------------------------------------
    "CH4": MoleculeSpec(
        name="Methane",
        formula="CH4",
        point_group="Td",
        n_atoms=5,
        n_modes=9,
        pyscf_xyz="C 0.0000 0.0000 0.0000; H 0.6289 0.6289 0.6289; H -0.6289 -0.6289 0.6289; H 0.6289 -0.6289 -0.6289; H -0.6289 0.6289 -0.6289",
        ase_symbols=["C", "H", "H", "H", "H"],
        ase_positions=[
            [0.0000, 0.0000, 0.0000],
            [0.6289, 0.6289, 0.6289],
            [-0.6289, -0.6289, 0.6289],
            [0.6289, -0.6289, -0.6289],
            [-0.6289, 0.6289, -0.6289]
        ],
        modes=[
            ModeReference(1, "w4a", "T2", "Triply Deg. Bend (a)", 1306.0, 1345.0, 1344.6),
            ModeReference(2, "w4b", "T2", "Triply Deg. Bend (b)", 1306.0, 1345.0, 1344.6),
            ModeReference(3, "w4c", "T2", "Triply Deg. Bend (c)", 1306.0, 1345.0, 1344.6),
            ModeReference(4, "w2a", "E", "Doubly Deg. Bend (a)", 1534.0, 1570.0, 1570.3),
            ModeReference(5, "w2b", "E", "Doubly Deg. Bend (b)", 1534.0, 1570.0, 1570.3),
            ModeReference(6, "w1", "A1", "Symmetric CH Stretch", 2917.0, 3036.0, 3035.8),
            ModeReference(7, "w3a", "T2", "Triply Deg. Stretch (a)", 3019.0, 3158.0, 3158.0),
            ModeReference(8, "w3b", "T2", "Triply Deg. Stretch (b)", 3019.0, 3158.0, 3158.0),
            ModeReference(9, "w3c", "T2", "Triply Deg. Stretch (c)", 3019.0, 3158.0, 3158.0),
        ]
    ),

    # --------------------------------------------------------------------------
    # 4. Carbon Dioxide (CO2, D_inf_h)
    # --------------------------------------------------------------------------
    "CO2": MoleculeSpec(
        name="Carbon Dioxide",
        formula="CO2",
        point_group="Dinfh",
        n_atoms=3,
        n_modes=4,
        pyscf_xyz="C 0.0000 0.0000 0.0000; O 0.0000 0.0000 1.1600; O 0.0000 0.0000 -1.1600",
        ase_symbols=["C", "O", "O"],
        ase_positions=[
            [0.0000, 0.0000, 0.0000],
            [0.0000, 0.0000, 1.1600],
            [0.0000, 0.0000, -1.1600]
        ],
        modes=[
            ModeReference(1, "w2a", "Piu", "Degenerate Bend (a)", 667.4, 673.2, 672.0),
            ModeReference(2, "w2b", "Piu", "Degenerate Bend (b)", 667.4, 673.2, 672.0),
            ModeReference(3, "w1", "Sigmag+", "Symmetric CO Stretch", 1333.0, 1354.0, 1351.2),
            ModeReference(4, "w3", "Sigmau+", "Antisymmetric CO Stretch", 2349.2, 2396.3, 2397.0),
        ]
    ),

    # --------------------------------------------------------------------------
    # 5. Formaldehyde (H2CO, C2v)
    # --------------------------------------------------------------------------
    "H2CO": MoleculeSpec(
        name="Formaldehyde",
        formula="H2CO",
        point_group="C2v",
        n_atoms=4,
        n_modes=6,
        pyscf_xyz="C 0.0000 0.0000 -0.5285; O 0.0000 0.0000 0.6755; H 0.0000 0.9355 -1.1115; H 0.0000 -0.9355 -1.1115",
        ase_symbols=["C", "O", "H", "H"],
        ase_positions=[
            [0.0000, 0.0000, -0.5285],
            [0.0000, 0.0000, 0.6755],
            [0.0000, 0.9355, -1.1115],
            [0.0000, -0.9355, -1.1115]
        ],
        modes=[
            ModeReference(1, "w4", "B1", "Out-of-Plane Bend", 1167.0, 1183.0, 1183.0),
            ModeReference(2, "w6", "B2", "CH2 Rocking", 1249.0, 1269.0, 1269.0),
            ModeReference(3, "w3", "A1", "CH2 Scissoring", 1500.0, 1529.0, 1529.0),
            ModeReference(4, "w2", "A1", "C=O Stretch", 1746.0, 1774.0, 1774.0),
            ModeReference(5, "w1", "A1", "Symmetric CH Stretch", 2782.0, 2955.0, 2955.0),
            ModeReference(6, "w5", "B2", "Antisymmetric CH Stretch", 2843.0, 3020.0, 3020.0),
        ]
    ),

    # --------------------------------------------------------------------------
    # 6. Ethylene (C2H4, D2h)
    # --------------------------------------------------------------------------
    "C2H4": MoleculeSpec(
        name="Ethylene",
        formula="C2H4",
        point_group="D2h",
        n_atoms=6,
        n_modes=12,
        pyscf_xyz="C 0.0000 0.0000 0.6695; C 0.0000 0.0000 -0.6695; H 0.0000 0.9230 1.2325; H 0.0000 -0.9230 1.2325; H 0.0000 0.9230 -1.2325; H 0.0000 -0.9230 -1.2325",
        ase_symbols=["C", "C", "H", "H", "H", "H"],
        ase_positions=[
            [0.0000, 0.0000, 0.6695],
            [0.0000, 0.0000, -0.6695],
            [0.0000, 0.9230, 1.2325],
            [0.0000, -0.9230, 1.2325],
            [0.0000, 0.9230, -1.2325],
            [0.0000, -0.9230, -1.2325]
        ],
        modes=[
            ModeReference(1, "w10", "B3g", "CH2 Rocking", 826.0, 843.0, 842.0),
            ModeReference(2, "w8", "B2u", "CH2 Wagging", 943.0, 959.0, 958.0),
            ModeReference(3, "w7", "B1u", "CH2 Wagging", 949.0, 969.0, 968.0),
            ModeReference(4, "w4", "Au", "CH2 Torsion", 1023.0, 1044.0, 1045.0),
            ModeReference(5, "w6", "B1g", "CH2 Rocking", 1236.0, 1260.0, 1262.0),
            ModeReference(6, "w3", "Ag", "CH2 Scissoring", 1342.0, 1370.0, 1372.0),
            ModeReference(7, "w12", "B3u", "CH2 Scissoring", 1444.0, 1473.0, 1475.0),
            ModeReference(8, "w2", "Ag", "C=C Stretch", 1623.0, 1655.0, 1656.0),
            ModeReference(9, "w11", "B3u", "Asym CH Stretch", 2989.0, 3153.0, 3150.0),
            ModeReference(10, "w1", "Ag", "Sym CH Stretch", 3026.0, 3153.0, 3152.0),
            ModeReference(11, "w5", "B1g", "Asym CH Stretch", 3103.0, 3232.0, 3230.0),
            ModeReference(12, "w9", "B2u", "Asym CH Stretch", 3106.0, 3240.0, 3238.0),
        ]
    ),
}

# Supported methods
AVAILABLE_METHODS = ["mace", "skala-1.1", "pbe", "b3lyp", "wb97m-d3bj"]

# Primary basis set requested
DEFAULT_BASIS_SET = "def2-tzvppd"

# Method aesthetic styling for plots
METHOD_STYLES = {
    "MACE": {"color": "#1f77b4", "name": "MACE-OFF23 (MLIP)", "marker": "o"},
    "SKALA-1.1": {"color": "#d62728", "name": "Skala-1.1 (ML-XC)", "marker": "s"},
    "PBE": {"color": "#ff7f0e", "name": "PBE (GGA)", "marker": "^"},
    "B3LYP": {"color": "#2ca02c", "name": "B3LYP (Hybrid)", "marker": "D"},
    "WB97M-D3BJ": {"color": "#9467bd", "name": "ωB97M-D3(BJ) (RSH)", "marker": "v"}
}
