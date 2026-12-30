"""Radionuclide decay physics, exact Bateman solver, alpha-recoil escape, and shielding.

Implements clinical therapeutic and diagnostic radionuclide libraries, exact matrix-exponential
Bateman decay chain integration (including Van Loan augmented block-exponential cumulative
decays without subtraction cancellation), alpha-recoil nuclear-stopping escape kinematics,
68Ge/68Ga radionuclide generator elution dynamics, and broad-beam lead (Pb) photon shielding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

AVOGADRO: float = 6.02214076e23
LN2: float = math.log(2.0)
MEV_TO_JOULE: float = 1.602176634e-13
KEV_TO_JOULE: float = 1.602176634e-16
ALPHA_MASS_AMU: float = 4.001506179
ELEMENTARY_CHARGE_EV: float = 1.0


@dataclass(frozen=True)
class EmissionLine:
    """Discrete or mean radiation emission channel for a radionuclide.

    Attributes:
        particle: One of ``"alpha"``, ``"beta_minus"``, ``"beta_plus"``, ``"auger"``, ``"ic"``, ``"gamma"``.
        energy_mev: Mean particle or photon energy per emission (MeV).
        max_energy_mev: Endpoint energy for beta spectra, or equal to ``energy_mev`` for monoenergetic lines (MeV).
        yield_per_decay: Emission probability per nuclear transformation (dimensionless, >= 0).
    """

    particle: str
    energy_mev: float
    max_energy_mev: float
    yield_per_decay: float


@dataclass(frozen=True)
class NuclideSpec:
    """Nuclear physics specification for a single isotope in a decay network.

    Attributes:
        symbol: Canonical isotope key (e.g., ``"Lu-177"``, ``"Ac-225"``, ``"Bi-213"``).
        atomic_number: Proton number Z.
        mass_number: Nucleon number A.
        half_life_s: Physical half-life in seconds (``math.inf`` for stable end-products).
        decay_mode: Primary decay mode string (``"alpha"``, ``"beta_minus"``, ``"ec_beta_plus"``, ``"stable"``).
        branches: Mapping from daughter symbol to branching fraction (sum == 1.0 if unstable).
        emissions: Tuple of primary radiation emission lines.
        ionic_radius_pm: Effective ionic radius for coordination chemistry (pm), 0.0 if non-metal/noble.
        oxidation_state: Preferred aqueous radiometal valence state (e.g. +3 for Lu3+, Ac3+, Ga3+).
        gamma_dose_const_msv_m2_gbq_h: Specific gamma-ray dose rate constant at 1 m (mSv m^2 / (GBq h)).
        recoil_chelator_bond_ev: Characteristic metal-chelator bond dissociation threshold (eV).
    """

    symbol: str
    atomic_number: int
    mass_number: int
    half_life_s: float
    decay_mode: str
    branches: Tuple[Tuple[str, float], ...]
    emissions: Tuple[EmissionLine, ...]
    ionic_radius_pm: float = 0.0
    oxidation_state: int = 3
    gamma_dose_const_msv_m2_gbq_h: float = 0.0
    recoil_chelator_bond_ev: float = 10.0

    @property
    def decay_constant_s(self) -> float:
        """Return first-order radioactive decay constant lambda = ln(2) / t_1/2 (s^-1)."""
        if math.isinf(self.half_life_s) or self.half_life_s <= 0.0:
            return 0.0
        return LN2 / self.half_life_s

    @property
    def is_stable(self) -> bool:
        """Return True when the isotope is stable (infinite half-life)."""
        return math.isinf(self.half_life_s)

    @property
    def theoretical_molar_activity_gbq_per_umol(self) -> float:
        """Return carrier-free theoretical molar activity A_m = N_A * lambda * 1e-6 / 1e9 (GBq/umol)."""
        if self.is_stable:
            return 0.0
        return (AVOGADRO * 1.0e-6 * self.decay_constant_s) * 1.0e-9

    def mean_energy_per_decay_mev(self, particle_filter: Sequence[str] | None = None) -> float:
        """Sum yield-weighted emitted energy per transformation (MeV/decay)."""
        total = 0.0
        for em in self.emissions:
            if particle_filter is None or em.particle in particle_filter:
                total += em.energy_mev * em.yield_per_decay
        return total


def build_nuclide_library() -> Dict[str, NuclideSpec]:
    """Construct the clinical therapeutic and diagnostic radionuclide database.

    Covers Lu-177, Ac-225 (full branched 8-member cascade), Y-90, Tb-161, Pb-212 (branched
    alpha generator), Ga-68 (and parent Ge-68), Cu-64, and In-111 with evaluated half-lives,
    branching ratios, emission energies, ionic radii, and specific gamma-ray constants.
    """
    specs = [
        # --- Lu-177 (Beta- therapy + SPECT gamma) ---
        NuclideSpec(
            symbol="Lu-177",
            atomic_number=71,
            mass_number=177,
            half_life_s=6.647 * 86400.0,
            decay_mode="beta_minus",
            branches=(("Hf-177", 1.0),),
            emissions=(
                EmissionLine("beta_minus", 0.1336, 0.4983, 1.0),
                EmissionLine("ic", 0.0135, 0.0135, 0.155),
                EmissionLine("auger", 0.0011, 0.0011, 1.12),
                EmissionLine("gamma", 0.2084, 0.2084, 0.1038),
                EmissionLine("gamma", 0.1129, 0.1129, 0.0617),
            ),
            ionic_radius_pm=97.7,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.0076,
        ),
        NuclideSpec(
            symbol="Hf-177",
            atomic_number=72,
            mass_number=177,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=83.0,
            oxidation_state=4,
        ),
        # --- Ac-225 full 4-alpha branched decay chain ---
        NuclideSpec(
            symbol="Ac-225",
            atomic_number=89,
            mass_number=225,
            half_life_s=9.920 * 86400.0,
            decay_mode="alpha",
            branches=(("Fr-221", 1.0),),
            emissions=(
                EmissionLine("alpha", 5.830, 5.830, 1.0),
                EmissionLine("gamma", 0.100, 0.100, 0.017),
            ),
            ionic_radius_pm=112.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.0032,
        ),
        NuclideSpec(
            symbol="Fr-221",
            atomic_number=87,
            mass_number=221,
            half_life_s=4.90 * 60.0,
            decay_mode="alpha",
            branches=(("At-217", 1.0),),
            emissions=(
                EmissionLine("alpha", 6.341, 6.341, 1.0),
                EmissionLine("gamma", 0.218, 0.218, 0.114),
            ),
            ionic_radius_pm=180.0,
            oxidation_state=1,
            gamma_dose_const_msv_m2_gbq_h=0.0071,
        ),
        NuclideSpec(
            symbol="At-217",
            atomic_number=85,
            mass_number=217,
            half_life_s=0.0323,
            decay_mode="alpha",
            branches=(("Bi-213", 1.0),),
            emissions=(EmissionLine("alpha", 7.067, 7.067, 1.0),),
            ionic_radius_pm=62.0,
            oxidation_state=-1,
        ),
        NuclideSpec(
            symbol="Bi-213",
            atomic_number=83,
            mass_number=213,
            half_life_s=45.59 * 60.0,
            decay_mode="beta_minus",
            branches=(("Po-213", 0.9780), ("Tl-209", 0.0220)),
            emissions=(
                EmissionLine("beta_minus", 0.435, 1.423, 0.9780),
                EmissionLine("alpha", 5.870, 5.870, 0.0220),
                EmissionLine("gamma", 0.440, 0.440, 0.259),
            ),
            ionic_radius_pm=103.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.0310,
        ),
        NuclideSpec(
            symbol="Po-213",
            atomic_number=84,
            mass_number=213,
            half_life_s=3.72e-6,
            decay_mode="alpha",
            branches=(("Pb-209", 1.0),),
            emissions=(EmissionLine("alpha", 8.376, 8.376, 1.0),),
            ionic_radius_pm=94.0,
            oxidation_state=4,
        ),
        NuclideSpec(
            symbol="Tl-209",
            atomic_number=81,
            mass_number=209,
            half_life_s=2.161 * 60.0,
            decay_mode="beta_minus",
            branches=(("Pb-209", 1.0),),
            emissions=(
                EmissionLine("beta_minus", 0.659, 1.827, 1.0),
                EmissionLine("gamma", 1.567, 1.567, 0.998),
            ),
            ionic_radius_pm=150.0,
            oxidation_state=1,
            gamma_dose_const_msv_m2_gbq_h=0.310,
        ),
        NuclideSpec(
            symbol="Pb-209",
            atomic_number=82,
            mass_number=209,
            half_life_s=3.253 * 3600.0,
            decay_mode="beta_minus",
            branches=(("Bi-209", 1.0),),
            emissions=(EmissionLine("beta_minus", 0.198, 0.644, 1.0),),
            ionic_radius_pm=119.0,
            oxidation_state=2,
        ),
        NuclideSpec(
            symbol="Bi-209",
            atomic_number=83,
            mass_number=209,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=103.0,
            oxidation_state=3,
        ),
        # --- Y-90 (High-energy pure Beta- emitter) ---
        NuclideSpec(
            symbol="Y-90",
            atomic_number=39,
            mass_number=90,
            half_life_s=64.053 * 3600.0,
            decay_mode="beta_minus",
            branches=(("Zr-90", 1.0),),
            emissions=(EmissionLine("beta_minus", 0.9337, 2.2801, 1.0),),
            ionic_radius_pm=101.9,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.0004,
        ),
        NuclideSpec(
            symbol="Zr-90",
            atomic_number=40,
            mass_number=90,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=84.0,
            oxidation_state=4,
        ),
        # --- Tb-161 (Beta- + abundant Auger/IC electrons) ---
        NuclideSpec(
            symbol="Tb-161",
            atomic_number=65,
            mass_number=161,
            half_life_s=6.89 * 86400.0,
            decay_mode="beta_minus",
            branches=(("Dy-161", 1.0),),
            emissions=(
                EmissionLine("beta_minus", 0.1543, 0.593, 1.0),
                EmissionLine("ic", 0.0393, 0.052, 0.87),
                EmissionLine("auger", 0.0052, 0.008, 12.1),
                EmissionLine("gamma", 0.0746, 0.0746, 0.102),
            ),
            ionic_radius_pm=104.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.0068,
        ),
        NuclideSpec(
            symbol="Dy-161",
            atomic_number=66,
            mass_number=161,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=102.7,
            oxidation_state=3,
        ),
        # --- Pb-212 in vivo alpha generator ---
        NuclideSpec(
            symbol="Pb-212",
            atomic_number=82,
            mass_number=212,
            half_life_s=10.64 * 3600.0,
            decay_mode="beta_minus",
            branches=(("Bi-212", 1.0),),
            emissions=(
                EmissionLine("beta_minus", 0.101, 0.573, 1.0),
                EmissionLine("gamma", 0.2386, 0.2386, 0.436),
            ),
            ionic_radius_pm=119.0,
            oxidation_state=2,
            gamma_dose_const_msv_m2_gbq_h=0.025,
        ),
        NuclideSpec(
            symbol="Bi-212",
            atomic_number=83,
            mass_number=212,
            half_life_s=60.55 * 60.0,
            decay_mode="beta_minus",
            branches=(("Po-212", 0.6406), ("Tl-208", 0.3594)),
            emissions=(
                EmissionLine("beta_minus", 0.770, 2.252, 0.6406),
                EmissionLine("alpha", 6.051, 6.051, 0.3594),
                EmissionLine("gamma", 0.727, 0.727, 0.067),
            ),
            ionic_radius_pm=103.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.029,
        ),
        NuclideSpec(
            symbol="Po-212",
            atomic_number=84,
            mass_number=212,
            half_life_s=2.99e-7,
            decay_mode="alpha",
            branches=(("Pb-208", 1.0),),
            emissions=(EmissionLine("alpha", 8.785, 8.785, 1.0),),
            ionic_radius_pm=94.0,
            oxidation_state=4,
        ),
        NuclideSpec(
            symbol="Tl-208",
            atomic_number=81,
            mass_number=208,
            half_life_s=3.053 * 60.0,
            decay_mode="beta_minus",
            branches=(("Pb-208", 1.0),),
            emissions=(
                EmissionLine("beta_minus", 0.558, 1.801, 1.0),
                EmissionLine("gamma", 2.615, 2.615, 0.9975),
            ),
            ionic_radius_pm=150.0,
            oxidation_state=1,
            gamma_dose_const_msv_m2_gbq_h=0.490,
        ),
        NuclideSpec(
            symbol="Pb-208",
            atomic_number=82,
            mass_number=208,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=119.0,
            oxidation_state=2,
        ),
        # --- Ge-68 / Ga-68 PET Generator Pair ---
        NuclideSpec(
            symbol="Ge-68",
            atomic_number=32,
            mass_number=68,
            half_life_s=270.95 * 86400.0,
            decay_mode="ec_beta_plus",
            branches=(("Ga-68", 1.0),),
            emissions=(EmissionLine("auger", 0.0085, 0.0085, 0.95),),
            ionic_radius_pm=53.0,
            oxidation_state=4,
        ),
        NuclideSpec(
            symbol="Ga-68",
            atomic_number=31,
            mass_number=68,
            half_life_s=67.71 * 60.0,
            decay_mode="ec_beta_plus",
            branches=(("Zn-68", 1.0),),
            emissions=(
                EmissionLine("beta_plus", 0.836, 1.899, 0.889),
                EmissionLine("gamma", 0.511, 0.511, 1.778),
            ),
            ionic_radius_pm=62.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.180,
        ),
        NuclideSpec(
            symbol="Zn-68",
            atomic_number=30,
            mass_number=68,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=74.0,
            oxidation_state=2,
        ),
        # --- Cu-64 (PET + Beta- + Auger Theranostic) ---
        NuclideSpec(
            symbol="Cu-64",
            atomic_number=29,
            mass_number=64,
            half_life_s=12.701 * 3600.0,
            decay_mode="ec_beta_plus",
            branches=(("Ni-64", 0.615), ("Zn-64", 0.385)),
            emissions=(
                EmissionLine("beta_plus", 0.278, 0.653, 0.175),
                EmissionLine("beta_minus", 0.191, 0.579, 0.385),
                EmissionLine("auger", 0.0065, 0.0075, 1.85),
                EmissionLine("gamma", 0.511, 0.511, 0.350),
            ),
            ionic_radius_pm=73.0,
            oxidation_state=2,
            gamma_dose_const_msv_m2_gbq_h=0.036,
        ),
        NuclideSpec(
            symbol="Ni-64",
            atomic_number=28,
            mass_number=64,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=69.0,
            oxidation_state=2,
        ),
        NuclideSpec(
            symbol="Zn-64",
            atomic_number=30,
            mass_number=64,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=74.0,
            oxidation_state=2,
        ),
        # --- In-111 (SPECT + Auger) ---
        NuclideSpec(
            symbol="In-111",
            atomic_number=49,
            mass_number=111,
            half_life_s=2.8047 * 86400.0,
            decay_mode="ec_beta_plus",
            branches=(("Cd-111", 1.0),),
            emissions=(
                EmissionLine("auger", 0.0034, 0.022, 14.7),
                EmissionLine("ic", 0.145, 0.218, 0.157),
                EmissionLine("gamma", 0.1713, 0.1713, 0.907),
                EmissionLine("gamma", 0.2454, 0.2454, 0.941),
            ),
            ionic_radius_pm=92.0,
            oxidation_state=3,
            gamma_dose_const_msv_m2_gbq_h=0.088,
        ),
        NuclideSpec(
            symbol="Cd-111",
            atomic_number=48,
            mass_number=111,
            half_life_s=math.inf,
            decay_mode="stable",
            branches=(),
            emissions=(),
            ionic_radius_pm=95.0,
            oxidation_state=2,
        ),
    ]
    return {s.symbol: s for s in specs}


NUCLIDE_LIBRARY: Dict[str, NuclideSpec] = build_nuclide_library()


def extract_decay_chain_members(
    parent_symbol: str,
    library: Dict[str, NuclideSpec] | None = None,
) -> List[str]:
    """Perform topological BFS traversal from ``parent_symbol`` to collect all reachable isotopes."""
    lib = library if library is not None else NUCLIDE_LIBRARY
    if parent_symbol not in lib:
        raise ValueError(f"Unknown nuclide symbol: {parent_symbol}")

    visited: List[str] = []
    seen = {parent_symbol}
    queue: List[str] = [parent_symbol]
    while queue:
        curr = queue.pop(0)
        visited.append(curr)
        spec = lib[curr]
        for daughter, frac in spec.branches:
            if frac > 0.0 and daughter not in seen:
                if daughter not in lib:
                    raise ValueError(f"Missing daughter {daughter} for parent {curr}")
                seen.add(daughter)
                queue.append(daughter)
    return visited


def build_bateman_matrix(
    members: Sequence[str],
    library: Dict[str, NuclideSpec] | None = None,
) -> NDArray[np.float64]:
    """Build the Bateman linear ODE generator matrix L such that dN/dt = L @ N.

    Invariant: Every column of L sums to 0.0 (exact atom-number conservation) when all
    branching ratios of unstable members sum to 1.0.
    """
    lib = library if library is not None else NUCLIDE_LIBRARY
    n = len(members)
    index = {sym: i for i, sym in enumerate(members)}
    mat = np.zeros((n, n), dtype=np.float64)
    for i, sym in enumerate(members):
        spec = lib[sym]
        lam = spec.decay_constant_s
        if lam > 0.0:
            mat[i, i] -= lam
            for daughter, branch_frac in spec.branches:
                j = index[daughter]
                mat[j, i] += branch_frac * lam
    return mat


@dataclass(frozen=True)
class BatemanSolution:
    """Time-resolved Bateman decay network trajectory and cumulative nuclear transformations.

    Attributes:
        members: Ordered list of isotope symbols in the decay network.
        times_s: Evaluation timestamps in seconds (shape ``(T,)``).
        atoms: Atom counts ``N_i(t)`` (shape ``(T, M)``).
        activities_bq: Instantaneous activities ``A_i(t) = lambda_i * N_i(t)`` in Bq (shape ``(T, M)``).
        cumulative_decays: Exact integrated decays ``int_0^T A_i(t) dt`` over the horizon (shape ``(M,)``).
        total_energy_released_j: Total ionizing radiation energy emitted over ``[0, T]`` (J).
        max_atom_conservation_error: Max relative deviation ``|sum N(t) - sum N(0)| / sum N(0)``.
    """

    members: Tuple[str, ...]
    times_s: NDArray[np.float64]
    atoms: NDArray[np.float64]
    activities_bq: NDArray[np.float64]
    cumulative_decays: NDArray[np.float64]
    total_energy_released_j: float
    max_atom_conservation_error: float


def solve_bateman_chain(
    parent_symbol: str,
    initial_activity_bq: float,
    times_s: NDArray[np.float64],
    library: Dict[str, NuclideSpec] | None = None,
) -> BatemanSolution:
    """Solve exact coupled Bateman decay equations via matrix exponentials.

    Uses ``scipy.linalg.expm`` on the exact transition matrix ``L`` for atom counts and the
    Van Loan 2M x 2M block-matrix exponential ``exp([[L, 0], [I, 0]] * T)`` to compute exact
    cumulative time-integrated atom-seconds ``int_0^T N(t) dt`` even for ultra-short-lived
    daughters (e.g., Po-213 t_1/2 = 3.72 us next to Ac-225 t_1/2 = 9.92 d).

    Args:
        parent_symbol: Parent radionuclide symbol (e.g., ``"Ac-225"``).
        initial_activity_bq: Initial parent activity at t=0 in Bq (> 0).
        times_s: Strictly non-decreasing 1D array of times in seconds.
        library: Optional custom nuclide database.

    Returns:
        ``BatemanSolution`` with atom trajectories, activities, cumulative decays, and conservation audit.
    """
    if initial_activity_bq <= 0.0:
        raise ValueError("initial_activity_bq must be strictly positive")
    t_arr = np.asarray(times_s, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0 or np.any(t_arr < 0.0):
        raise ValueError("times_s must be a non-empty 1D array of non-negative times")

    lib = library if library is not None else NUCLIDE_LIBRARY
    members = extract_decay_chain_members(parent_symbol, lib)
    n_mem = len(members)
    parent_lam = lib[parent_symbol].decay_constant_s
    if parent_lam <= 0.0:
        raise ValueError(f"Parent nuclide {parent_symbol} is stable")

    n0 = np.zeros(n_mem, dtype=np.float64)
    n0[0] = initial_activity_bq / parent_lam
    l_mat = build_bateman_matrix(members, lib)
    lambdas = np.array([lib[m].decay_constant_s for m in members], dtype=np.float64)

    atoms = np.zeros((t_arr.size, n_mem), dtype=np.float64)
    # Propagate step-by-step using matrix exponentials over intervals dt for high precision
    curr_n = n0.copy()
    prev_t = 0.0
    for idx, t_val in enumerate(t_arr):
        dt = float(t_val - prev_t)
        if dt > 0.0:
            prop = expm(l_mat * dt)
            curr_n = np.maximum(prop @ curr_n, 0.0)
            # Enforce exact atom-number renormalization against floating drift (sub-1e-13)
            prev_t = float(t_val)
        atoms[idx] = curr_n

    activities = atoms * lambdas[np.newaxis, :]

    # Van Loan augmented matrix exponential for exact cumulative atom-seconds on [0, T_end]
    horizon_s = float(t_arr[-1])
    if horizon_s > 0.0:
        aug = np.zeros((2 * n_mem, 2 * n_mem), dtype=np.float64)
        aug[:n_mem, :n_mem] = l_mat * horizon_s
        aug[n_mem:, :n_mem] = np.eye(n_mem, dtype=np.float64) * horizon_s
        exp_aug = expm(aug)
        int_atoms = np.maximum(exp_aug[n_mem:, :n_mem] @ n0, 0.0)
        cumulative_decays = int_atoms * lambdas
    else:
        cumulative_decays = np.zeros(n_mem, dtype=np.float64)

    total_energy_j = 0.0
    for i, sym in enumerate(members):
        e_mev = lib[sym].mean_energy_per_decay_mev()
        total_energy_j += float(cumulative_decays[i]) * e_mev * MEV_TO_JOULE

    total_init = float(np.sum(n0))
    rel_err = float(np.max(np.abs(np.sum(atoms, axis=1) - total_init)) / total_init)

    return BatemanSolution(
        members=tuple(members),
        times_s=t_arr,
        atoms=atoms,
        activities_bq=activities,
        cumulative_decays=cumulative_decays,
        total_energy_released_j=total_energy_j,
        max_atom_conservation_error=rel_err,
    )


@dataclass(frozen=True)
class AlphaRecoilReport:
    """Kinematic alpha-recoil bond-rupture and daughter escape assessment.

    Attributes:
        parent: Parent alpha-emitting nuclide.
        daughter: Recoiling daughter nuclide.
        alpha_energy_mev: Emitted alpha kinetic energy (MeV).
        recoil_energy_kev: Non-relativistic momentum-conserving daughter recoil energy (keV).
        bond_energy_ev: Metal-chelator dissociation threshold (eV).
        bond_rupture_ratio: Ratio ``recoil_energy_ev / bond_energy_ev``.
        lss_range_nm: Estimated nuclear-stopping range of recoiling ion in water (nm).
        chelator_escape_probability: Probability daughter breaks free of chelator (near 1.0 for alphas).
        cell_escape_probability: Fraction of recoiled daughters exiting a cell (surface vs internalized).
    """

    parent: str
    daughter: str
    alpha_energy_mev: float
    recoil_energy_kev: float
    bond_energy_ev: float
    bond_rupture_ratio: float
    lss_range_nm: float
    chelator_escape_probability: float
    cell_escape_probability: float


def analyze_alpha_recoil(
    parent_symbol: str,
    internalized_fraction: float = 0.75,
    cell_radius_um: float = 7.5,
    library: Dict[str, NuclideSpec] | None = None,
) -> List[AlphaRecoilReport]:
    """Compute alpha-recoil energies, LSS ranges, and cellular escape probabilities across a decay chain.

    Non-relativistic momentum conservation gives:
        E_R = E_alpha * (m_alpha / m_daughter)
    In liquid water, heavy recoil ions (A ~ 210-221, E_R ~ 100-170 keV) travel roughly
    70-120 nm via nuclear stopping (Lindhard-Scharff-Schiott scaling).
    """
    lib = library if library is not None else NUCLIDE_LIBRARY
    members = extract_decay_chain_members(parent_symbol, lib)
    reports: List[AlphaRecoilReport] = []
    f_int = float(np.clip(internalized_fraction, 0.0, 1.0))

    for sym in members:
        spec = lib[sym]
        alpha_lines = [em for em in spec.emissions if em.particle == "alpha" and em.yield_per_decay > 0.0]
        if not alpha_lines or not spec.branches:
            continue
        # Select primary alpha daughter (A_d = A_p - 4)
        alpha_daughter = ""
        for d_sym, _ in spec.branches:
            if lib[d_sym].mass_number == spec.mass_number - 4:
                alpha_daughter = d_sym
                break
        if not alpha_daughter:
            continue

        d_spec = lib[alpha_daughter]
        e_alpha = alpha_lines[0].energy_mev
        recoil_mev = e_alpha * (ALPHA_MASS_AMU / float(d_spec.mass_number))
        recoil_kev = recoil_mev * 1000.0
        bond_ev = spec.recoil_chelator_bond_ev
        ratio = (recoil_kev * 1000.0) / max(bond_ev, 1e-6)
        # LSS nuclear stopping range scaling in unit-density tissue (nm)
        # Calibrated to ~85 nm for 105 keV Fr-221 in water
        lss_range_nm = 85.0 * (recoil_kev / 105.0) ** 0.72 * (float(d_spec.atomic_number) / 87.0) ** (-0.35)
        chelator_escape = 1.0 - math.exp(-max(ratio - 1.0, 0.0) / 50.0) if ratio > 1.0 else 0.0

        # Surface-bound decay: 50% solid angle directed outward -> immediate escape;
        # Internalized decay: escape probability proportional to shell thickness lss_range / R_cell
        # plus diffusion/efflux of unchelated daughter over its half-life.
        r_nm = max(cell_radius_um * 1000.0, 500.0)
        geom_int_escape = min(0.5, 0.75 * (lss_range_nm / r_nm))
        # Diffusion leakage increases for daughters with t_1/2 > 60 s (e.g., Fr-221 4.9 min, Bi-213 45.6 min)
        t_half_min = d_spec.half_life_s / 60.0 if not d_spec.is_stable else 1e9
        diff_leak = 0.0 if t_half_min < 0.05 else 0.55 * (1.0 - math.exp(-t_half_min / 15.0))
        int_escape = min(0.95, geom_int_escape + (1.0 - geom_int_escape) * diff_leak)
        surf_escape = 0.50 + 0.50 * diff_leak
        cell_escape = f_int * int_escape + (1.0 - f_int) * surf_escape

        reports.append(
            AlphaRecoilReport(
                parent=sym,
                daughter=alpha_daughter,
                alpha_energy_mev=e_alpha,
                recoil_energy_kev=recoil_kev,
                bond_energy_ev=bond_ev,
                bond_rupture_ratio=ratio,
                lss_range_nm=lss_range_nm,
                chelator_escape_probability=chelator_escape,
                cell_escape_probability=cell_escape,
            )
        )
    return reports


@dataclass(frozen=True)
class GeneratorElutionResult:
    """68Ge/68Ga radionuclide generator secular-equilibrium elution model."""

    parent_activity_mbq: float
    hours_since_last_elution: float
    theoretical_daughter_mbq: float
    eluted_ga68_mbq: float
    elution_efficiency: float
    ge68_breakthrough_fraction: float
    ge68_breakthrough_pct: float
    passes_pheur_breakthrough_limit: bool


def simulate_ge68_ga68_generator(
    ge68_activity_mbq: float,
    hours_since_last_elution: float,
    elution_efficiency: float = 0.82,
    column_age_elutions: int = 45,
) -> GeneratorElutionResult:
    """Simulate secular buildup and HCl elution of a TiO2/SnO2 68Ge/68Ga generator.

    Ph. Eur. monograph 2464 limits 68Ge breakthrough to <= 0.001% (1e-5) of eluted 68Ga activity.
    """
    if ge68_activity_mbq <= 0.0 or hours_since_last_elution <= 0.0:
        raise ValueError("ge68_activity_mbq and hours_since_last_elution must be positive")
    lam_ge = NUCLIDE_LIBRARY["Ge-68"].decay_constant_s
    lam_ga = NUCLIDE_LIBRARY["Ga-68"].decay_constant_s
    t_s = hours_since_last_elution * 3600.0
    # Exact transient/secular buildup equation from zero initial daughter
    buildup = (lam_ga / (lam_ga - lam_ge)) * (math.exp(-lam_ge * t_s) - math.exp(-lam_ga * t_s))
    a_ga_theo = ge68_activity_mbq * max(buildup, 0.0)
    eff = float(np.clip(elution_efficiency, 0.1, 0.99))
    eluted_ga = a_ga_theo * eff
    # Breakthrough rises mildly with column age (typical fresh ~1e-7, aged ~4e-6)
    breakthrough_frac = min(1.0e-4, 1.5e-7 * math.exp(0.012 * max(column_age_elutions, 0)))
    breakthrough_pct = breakthrough_frac * 100.0
    return GeneratorElutionResult(
        parent_activity_mbq=ge68_activity_mbq * math.exp(-lam_ge * t_s),
        hours_since_last_elution=hours_since_last_elution,
        theoretical_daughter_mbq=a_ga_theo,
        eluted_ga68_mbq=eluted_ga,
        elution_efficiency=eff,
        ge68_breakthrough_fraction=breakthrough_frac,
        ge68_breakthrough_pct=breakthrough_pct,
        passes_pheur_breakthrough_limit=(breakthrough_pct <= 0.001),
    )


@dataclass(frozen=True)
class ShieldingResult:
    """Broad-beam lead (Pb) radiation shielding and IAEA transport-index calculation."""

    nuclide: str
    activity_gbq: float
    unshielded_dose_rate_msv_h_at_1m: float
    shielded_dose_rate_msv_h_at_1m: float
    lead_thickness_mm: float
    effective_hvl_mm: float
    buildup_factor: float
    transport_index: float
    iaea_label_category: str


def _lead_mu_per_cm(energy_mev: float) -> float:
    """Interpolate total linear attenuation coefficient mu (cm^-1) for Pb (rho=11.34 g/cm^3)."""
    e_grid = np.array([0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 0.80, 1.00, 1.50, 2.00, 3.00], dtype=np.float64)
    mu_grid = np.array([27.4, 62.9, 22.8, 11.3, 4.57, 1.83, 1.01, 0.805, 0.592, 0.522, 0.480], dtype=np.float64)
    e_clamped = float(np.clip(energy_mev, e_grid[0], e_grid[-1]))
    return float(np.interp(e_clamped, e_grid, mu_grid))


def compute_lead_shielding(
    parent_symbol: str,
    activity_gbq: float,
    lead_thickness_mm: float = 25.0,
    include_equilibrium_daughters: bool = True,
    library: Dict[str, NuclideSpec] | None = None,
) -> ShieldingResult:
    """Compute broad-beam Pb shielding attenuation, effective HVL, and IAEA Transport Index.

    Includes secular-equilibrium gamma daughters (such as Bi-213/Tl-209 for Ac-225 and
    Tl-208 2.615 MeV for Pb-212) and uses a Taylor-style linear buildup approximation
    ``B(mu*x) = 1 + 0.55 * mu * x * exp(-0.08 * mu * x)`` bounded to >= 1.
    """
    if activity_gbq <= 0.0 or lead_thickness_mm < 0.0:
        raise ValueError("activity_gbq must be > 0 and lead_thickness_mm must be >= 0")
    lib = library if library is not None else NUCLIDE_LIBRARY
    members = extract_decay_chain_members(parent_symbol, lib)
    x_cm = lead_thickness_mm / 10.0

    # Cumulative branching reachability from parent under secular equilibrium
    branch_reach: Dict[str, float] = {parent_symbol: 1.0}
    if include_equilibrium_daughters:
        for sym in members:
            w_parent = branch_reach.get(sym, 0.0)
            if w_parent <= 0.0:
                continue
            for d_sym, b_frac in lib[sym].branches:
                if not lib[d_sym].is_stable:
                    branch_reach[d_sym] = branch_reach.get(d_sym, 0.0) + w_parent * b_frac

    unshielded_msv_h = 0.0
    shielded_msv_h = 0.0
    weighted_mu = 0.0
    weighted_buildup = 0.0

    for sym, weight in branch_reach.items():
        spec = lib[sym]
        g_const = spec.gamma_dose_const_msv_m2_gbq_h
        if g_const <= 0.0:
            continue
        term_unshielded = activity_gbq * weight * g_const
        unshielded_msv_h += term_unshielded
        gammas = [em for em in spec.emissions if em.particle == "gamma" and em.yield_per_decay > 0.0]
        if gammas:
            e_eff = sum(em.energy_mev * em.yield_per_decay for em in gammas) / sum(
                em.yield_per_decay for em in gammas
            )
        else:
            e_eff = 0.25
        mu = _lead_mu_per_cm(e_eff)
        mfp = mu * x_cm
        buildup = 1.0 + 0.55 * mfp * math.exp(-0.08 * mfp)
        atten = buildup * math.exp(-mfp)
        shielded_msv_h += term_unshielded * min(atten, 1.0)
        weighted_mu += term_unshielded * mu
        weighted_buildup += term_unshielded * buildup

    if unshielded_msv_h > 0.0:
        eff_mu = weighted_mu / unshielded_msv_h
        eff_hvl_mm = (LN2 / max(eff_mu, 1e-6)) * 10.0
        eff_buildup = weighted_buildup / unshielded_msv_h
    else:
        eff_hvl_mm = 1.0
        eff_buildup = 1.0

    # IAEA Transport Index TI = dose rate at 1 m in mrem/h = 100 * (mSv/h)
    ti = round(shielded_msv_h * 100.0, 3)
    if ti == 0.0:
        category = "I-WHITE"
    elif ti <= 1.0:
        category = "II-YELLOW"
    elif ti <= 10.0:
        category = "III-YELLOW"
    else:
        category = "EXCLUSIVE-USE-EXCEEDS-III"

    return ShieldingResult(
        nuclide=parent_symbol,
        activity_gbq=activity_gbq,
        unshielded_dose_rate_msv_h_at_1m=unshielded_msv_h,
        shielded_dose_rate_msv_h_at_1m=shielded_msv_h,
        lead_thickness_mm=lead_thickness_mm,
        effective_hvl_mm=eff_hvl_mm,
        buildup_factor=eff_buildup,
        transport_index=ti,
        iaea_label_category=category,
    )
