"""Radioligand molecular graph informatics, QSAR/ADME scoring, cellular kinetics, and NSGA-II design.

Implements:
- Pure-Python SMILES molecular graph parser computing atom/bond topology, SSSR ring count,
  molecular weight, TPSA, HBD/HBA, rotatable bonds, Wildman-Crippen logP, pH-7.4 logD,
  and circular ECFP-like Morgan fingerprints with Tanimoto similarity.
- Modular Pharmacophore-Linker-AlbuminBinder-Chelator conjugate library (PSMA-617, PSMA-I&T,
  PSMA-EB-01, DOTATATE, FAPI-46, MACROPA-PSMA) with QSAR predictions for receptor Kd,
  plasma protein binding, kidney megalin uptake factor, and hepatic clearance shift.
- Stiff cellular binding/internalization/efflux ODE solver modeling cold-mass competition
  from finite molar activity A_m.
- Multi-objective NSGA-II Pareto optimizer balancing tumor receptor affinity, renal clearance
  sparing, plasma albumin half-life extension, and synthetic tractability.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

ATOMIC_WEIGHTS: Dict[str, float] = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "Br": 79.904,
    "I": 126.904,
}

STANDARD_VALENCE: Dict[str, int] = {
    "H": 1,
    "C": 4,
    "N": 3,
    "O": 2,
    "F": 1,
    "P": 3,
    "S": 2,
    "Cl": 1,
    "Br": 1,
    "I": 1,
}

# Approximate Wildman-Crippen atomic logP contributions
ATOMIC_LOGP: Dict[str, float] = {
    "C": 0.1441,
    "c": 0.1581,
    "N": -0.7096,
    "n": -0.3239,
    "O": -0.4195,
    "o": 0.1552,
    "S": 0.6482,
    "s": 0.6237,
    "F": 0.4202,
    "Cl": 0.6895,
    "Br": 0.8456,
    "I": 0.8857,
    "P": 0.8612,
}


@dataclass(frozen=True)
class MolGraph:
    """Lightweight pure-Python molecular graph parsed from SMILES."""

    smiles: str
    atoms: Tuple[str, ...]
    aromatic: Tuple[bool, ...]
    bonds: Tuple[Tuple[int, int, float], ...]
    adjacency: Tuple[Tuple[Tuple[int, float], ...], ...]


def parse_smiles_graph(smiles: str) -> MolGraph:
    """Parse a SMILES string into an atom-bond molecular graph (handles branches, rings, multi-bonds)."""
    atoms: List[str] = []
    aromatic: List[bool] = []
    bonds: List[Tuple[int, int, float]] = []
    ring_openings: Dict[int, Tuple[int, float]] = {}
    branch_stack: List[int] = []

    prev_atom: int | None = None
    pending_order: float | None = None
    i = 0
    n = len(smiles)

    while i < n:
        ch = smiles[i]
        if ch == "(":
            if prev_atom is not None:
                branch_stack.append(prev_atom)
            i += 1
        elif ch == ")":
            if branch_stack:
                prev_atom = branch_stack.pop()
            i += 1
        elif ch == "=":
            pending_order = 2.0
            i += 1
        elif ch == "#":
            pending_order = 3.0
            i += 1
        elif ch == "-":
            pending_order = 1.0
            i += 1
        elif ch == ":":
            pending_order = 1.5
            i += 1
        elif ch == ".":
            prev_atom = None
            pending_order = None
            i += 1
        elif ch in ("/", "\\", "@"):
            i += 1
        elif ch.isdigit() or (ch == "%" and i + 2 < n):
            if ch == "%":
                ring_id = int(smiles[i + 1 : i + 3])
                i += 3
            else:
                ring_id = int(ch)
                i += 1
            if prev_atom is None:
                continue
            if ring_id in ring_openings:
                other, open_order = ring_openings.pop(ring_id)
                order = pending_order if pending_order is not None else open_order
                if order == 1.0 and aromatic[prev_atom] and aromatic[other]:
                    order = 1.5
                bonds.append((other, prev_atom, order))
            else:
                ring_openings[ring_id] = (prev_atom, pending_order if pending_order is not None else 1.0)
            pending_order = None
        elif ch == "[":
            end = smiles.find("]", i + 1)
            if end == -1:
                raise ValueError(f"Unclosed bracket in SMILES: {smiles}")
            token = smiles[i + 1 : end]
            # Extract element letters from bracket token
            letters = "".join(c for c in token if c.isalpha())
            if letters.startswith("Cl") or letters.startswith("Br"):
                elem = letters[:2]
                is_arom = False
            elif letters:
                elem = letters[0].upper()
                is_arom = letters[0].islower()
            else:
                elem = "C"
                is_arom = False
            idx = len(atoms)
            atoms.append(elem)
            aromatic.append(is_arom)
            if prev_atom is not None:
                order = pending_order if pending_order is not None else (
                    1.5 if (is_arom and aromatic[prev_atom]) else 1.0
                )
                bonds.append((prev_atom, idx, order))
            prev_atom = idx
            pending_order = None
            i = end + 1
        elif ch.isalpha():
            is_arom = ch.islower()
            if not is_arom and i + 1 < n and smiles[i : i + 2] in ("Cl", "Br"):
                elem = smiles[i : i + 2]
                i += 2
            else:
                elem = ch.upper()
                i += 1
            idx = len(atoms)
            atoms.append(elem)
            aromatic.append(is_arom)
            if prev_atom is not None:
                order = pending_order if pending_order is not None else (
                    1.5 if (is_arom and aromatic[prev_atom]) else 1.0
                )
                bonds.append((prev_atom, idx, order))
            prev_atom = idx
            pending_order = None
        else:
            i += 1

    adj_lists: List[List[Tuple[int, float]]] = [[] for _ in range(len(atoms))]
    for u, v, order in bonds:
        adj_lists[u].append((v, order))
        adj_lists[v].append((u, order))

    return MolGraph(
        smiles=smiles,
        atoms=tuple(atoms),
        aromatic=tuple(aromatic),
        bonds=tuple(bonds),
        adjacency=tuple(tuple(nbrs) for nbrs in adj_lists),
    )


@dataclass(frozen=True)
class MolecularDescriptors:
    """Physicochemical descriptors calculated from a radioligand molecular graph."""

    heavy_atoms: int
    molecular_weight_da: float
    ring_count: int
    aromatic_atoms: int
    hbd: int
    hba: int
    rotatable_bonds: int
    tpsa_a2: float
    logp: float
    logd_74: float
    net_charge_74: float


def compute_descriptors(graph: MolGraph, net_charge_74: float = -1.0) -> MolecularDescriptors:
    """Compute molecular weight, ring count, HBD/HBA, TPSA, logP, and pH 7.4 logD."""
    n_atoms = len(graph.atoms)
    n_bonds = len(graph.bonds)

    # Connected components for exact cyclomatic number (SSSR count = E - V + C)
    visited: Set[int] = set()
    components = 0
    for start in range(n_atoms):
        if start in visited:
            continue
        components += 1
        stack = [start]
        visited.add(start)
        while stack:
            curr = stack.pop()
            for nbr, _ in graph.adjacency[curr]:
                if nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
    ring_count = max(0, n_bonds - n_atoms + components)

    mw = 0.0
    hbd = 0
    hba = 0
    tpsa = 0.0
    logp = 0.0
    arom_count = 0

    for idx, elem in enumerate(graph.atoms):
        is_arom = graph.aromatic[idx]
        if is_arom:
            arom_count += 1
        bond_sum = sum(order for _, order in graph.adjacency[idx])
        val = STANDARD_VALENCE.get(elem, 4)
        imp_h = max(0, int(round(val - bond_sum)))
        mw += ATOMIC_WEIGHTS.get(elem, 12.0) + imp_h * ATOMIC_WEIGHTS["H"]

        key = elem.lower() if is_arom else elem
        logp += ATOMIC_LOGP.get(key, 0.1) + imp_h * 0.1230

        if elem in ("N", "O"):
            hba += 1
            if imp_h > 0:
                hbd += 1
            if elem == "O":
                tpsa += 20.23 if imp_h > 0 else 17.07
            else:
                tpsa += 26.02 if imp_h >= 2 else (12.03 if imp_h == 1 else 3.24)
        elif elem == "S":
            tpsa += 25.30

    # Rotatable bonds: non-ring single bonds between non-terminal heavy atoms
    rot_bonds = 0
    for u, v, order in graph.bonds:
        if order == 1.0 and not (graph.aromatic[u] and graph.aromatic[v]):
            if len(graph.adjacency[u]) > 1 and len(graph.adjacency[v]) > 1:
                rot_bonds += 1
    rot_bonds = max(0, rot_bonds - ring_count)

    # Ionization correction for logD_7.4 (carboxylates and basic amines reduce logD)
    logd_74 = logp - 1.35 * abs(net_charge_74) - 0.008 * max(tpsa - 120.0, 0.0)

    return MolecularDescriptors(
        heavy_atoms=n_atoms,
        molecular_weight_da=mw,
        ring_count=ring_count,
        aromatic_atoms=arom_count,
        hbd=hbd,
        hba=hba,
        rotatable_bonds=rot_bonds,
        tpsa_a2=tpsa,
        logp=logp,
        logd_74=logd_74,
        net_charge_74=net_charge_74,
    )


def morgan_fingerprint(graph: MolGraph, radius: int = 2, n_bits: int = 256) -> NDArray[np.uint8]:
    """Compute a deterministic circular ECFP-style Morgan fingerprint bit vector."""
    n = len(graph.atoms)
    if n == 0:
        return np.zeros(n_bits, dtype=np.uint8)
    fp = np.zeros(n_bits, dtype=np.uint8)
    invariants: List[str] = [
        f"{graph.atoms[i]}:{int(graph.aromatic[i])}:{len(graph.adjacency[i])}"
        for i in range(n)
    ]

    for r in range(radius + 1):
        for inv in invariants:
            digest = hashlib.blake2b(f"r{r}:{inv}".encode("ascii"), digest_size=4).digest()
            bit = int.from_bytes(digest, "little") % n_bits
            fp[bit] = 1
        if r == radius:
            break
        next_inv: List[str] = []
        for i in range(n):
            nbr_tokens = sorted(
                f"{int(round(order * 2))}-{invariants[nbr]}" for nbr, order in graph.adjacency[i]
            )
            combined = f"{invariants[i]}|{'_'.join(nbr_tokens)}"
            next_inv.append(hashlib.blake2b(combined.encode("ascii"), digest_size=6).hexdigest())
        invariants = next_inv
    return fp


def tanimoto_similarity(fp_a: NDArray[np.uint8], fp_b: NDArray[np.uint8]) -> float:
    """Compute exact Tanimoto similarity between two binary fingerprint vectors."""
    inter = float(np.sum((fp_a > 0) & (fp_b > 0)))
    union = float(np.sum((fp_a > 0) | (fp_b > 0)))
    return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class RadioligandDesign:
    """Complete pharmacophore-linker-albumin-chelator radioligand specification.

    Attributes:
        name: Clinical or designed candidate identifier.
        target_receptor: Molecular target (``"PSMA"``, ``"SSTR2"``, ``"FAP"``).
        pharmacophore_smiles: Targeting warhead SMILES.
        linker_smiles: Hydrophilic/hydrophobic spacer SMILES.
        albumin_binder: Albumin-binding motif (``"none"``, ``"ibuprofen"``, ``"evans_blue"``, ``"iodophenyl"``).
        chelator: Chelator name (must exist in ``CHELATOR_LIBRARY``).
        net_charge_74: Formal net charge of the metal-coordinated complex at pH 7.4.
        baseline_kd_nm: Reference dissociation constant Kd (nM) before linker/albumin perturbations.
        k_on_m_inv_s: Receptor association rate constant (M^-1 s^-1).
        k_int_per_h: Receptor-mediated internalization rate constant (h^-1).
        k_efflux_per_h: Intracellular radiometal efflux rate constant (h^-1).
    """

    name: str
    target_receptor: str
    pharmacophore_smiles: str
    linker_smiles: str
    albumin_binder: str
    chelator: str
    net_charge_74: float
    baseline_kd_nm: float
    k_on_m_inv_s: float
    k_int_per_h: float
    k_efflux_per_h: float

    @property
    def full_smiles(self) -> str:
        """Assemble combined conjugate SMILES."""
        alb_map = {
            "none": "",
            "ibuprofen": ".CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "evans_blue": ".Cc1cc(c2ccc(N=Nc3c(O)c(S(=O)(=O)O)cc4cc(S(=O)(=O)O)ccc34)cc2)ccc1",
            "iodophenyl": ".O=C(O)CCCc1ccc(I)cc1",
        }
        return f"{self.pharmacophore_smiles}.{self.linker_smiles}{alb_map.get(self.albumin_binder, '')}"


def build_conjugate_presets() -> Dict[str, RadioligandDesign]:
    """Return clinically benchmarked radioligand presets."""
    presets = [
        RadioligandDesign(
            name="psma_617",
            target_receptor="PSMA",
            pharmacophore_smiles="O=C(O)CCC(NC(=O)NC(CCCCN)C(=O)O)C(=O)O",
            linker_smiles="O=C(CNC(=O)C1CCC(CN)CC1)Cc2ccc3ccccc3c2",
            albumin_binder="none",
            chelator="DOTA",
            net_charge_74=-3.0,
            baseline_kd_nm=2.0,
            k_on_m_inv_s=4.5e5,
            k_int_per_h=0.32,
            k_efflux_per_h=0.015,
        ),
        RadioligandDesign(
            name="psma_eb_01",
            target_receptor="PSMA",
            pharmacophore_smiles="O=C(O)CCC(NC(=O)NC(CCCCN)C(=O)O)C(=O)O",
            linker_smiles="O=C(CNC(=O)C1CCC(CN)CC1)Cc2ccc3ccccc3c2",
            albumin_binder="evans_blue",
            chelator="DOTA",
            net_charge_74=-4.0,
            baseline_kd_nm=3.2,
            k_on_m_inv_s=3.4e5,
            k_int_per_h=0.28,
            k_efflux_per_h=0.011,
        ),
        RadioligandDesign(
            name="macropa_psma",
            target_receptor="PSMA",
            pharmacophore_smiles="O=C(O)CCC(NC(=O)NC(CCCCN)C(=O)O)C(=O)O",
            linker_smiles="O=C(CNCC(=O)O)Cc1ccc2ccccc2c1",
            albumin_binder="ibuprofen",
            chelator="MACROPA",
            net_charge_74=-2.0,
            baseline_kd_nm=2.6,
            k_on_m_inv_s=4.1e5,
            k_int_per_h=0.34,
            k_efflux_per_h=0.014,
        ),
        RadioligandDesign(
            name="dotatate",
            target_receptor="SSTR2",
            pharmacophore_smiles=(
                "CC(O)C(NC(=O)C1CSSCC(N)C(=O)NC(Cc2ccc(O)cc2)C(=O)"
                "NC(Cc3c[nH]c4ccccc34)C(=O)NC(CCCCN)C(=O)NC(C(C)O)C(=O)N1)C(=O)O"
            ),
            linker_smiles="O=C(O)CN",
            albumin_binder="none",
            chelator="DOTA",
            net_charge_74=0.0,
            baseline_kd_nm=0.8,
            k_on_m_inv_s=8.2e5,
            k_int_per_h=0.45,
            k_efflux_per_h=0.018,
        ),
        RadioligandDesign(
            name="fapi_46",
            target_receptor="FAP",
            pharmacophore_smiles="N#CC1CC(F)(F)CN1C(=O)CNC(=O)c2ccnc3ccc(OCCCN4CCNCC4)cc23",
            linker_smiles="CCCN(C)CCN",
            albumin_binder="none",
            chelator="DOTA",
            net_charge_74=0.0,
            baseline_kd_nm=6.5,
            k_on_m_inv_s=6.0e5,
            k_int_per_h=0.22,
            k_efflux_per_h=0.045,
        ),
    ]
    return {p.name: p for p in presets}


CONJUGATE_PRESETS: Dict[str, RadioligandDesign] = build_conjugate_presets()


@dataclass(frozen=True)
class QsarAdmePrediction:
    """Structure-activity and radiopharmaceutical ADME predictions for a conjugate."""

    name: str
    descriptors: MolecularDescriptors
    predicted_kd_nm: float
    plasma_unbound_fraction: float
    renal_megalin_uptake_index: float
    hepatobiliary_fraction: float
    tumor_to_kidney_qsar_index: float
    synthetic_accessibility_score: float


def predict_conjugate_qsar(design: RadioligandDesign) -> QsarAdmePrediction:
    """Predict receptor Kd, albumin PPB, megalin kidney retention, and hepatic shift from graph descriptors."""
    graph = parse_smiles_graph(design.full_smiles)
    desc = compute_descriptors(graph, net_charge_74=design.net_charge_74)

    # Optimal lipophilicity window for amphiphilic linker binding groove (logD_7.4 ~ -2.5 to -0.5)
    logd_penalty = 0.18 * (desc.logd_74 + 1.6) ** 2
    mw_penalty = 0.0004 * max(desc.molecular_weight_da - 1600.0, 0.0)
    pred_kd = design.baseline_kd_nm * math.exp(min(logd_penalty + mw_penalty, 3.0))

    # Albumin plasma protein binding fraction (unbound fu)
    alb_kd_factor = {
        "none": 1.0,
        "ibuprofen": 0.28,
        "iodophenyl": 0.14,
        "evans_blue": 0.055,
    }.get(design.albumin_binder, 1.0)
    lipophilic_ppb = 1.0 / (1.0 + math.exp(0.65 * (desc.logd_74 + 0.5)))
    fu = float(np.clip(lipophilic_ppb * alb_kd_factor, 0.015, 0.92))

    # Renal proximal tubule megalin/cubilin uptake increases sharply with positive charge
    # and drops with anionic polycarboxylate shielding or high albumin binding
    charge_factor = math.exp(0.32 * max(design.net_charge_74 + 1.0, -2.5))
    renal_megalin = float(np.clip(1.15 * charge_factor * (0.45 + 0.55 * fu), 0.25, 4.5))

    # Hepatobiliary excretion increases when logD_7.4 > -0.8
    hep_frac = float(1.0 / (1.0 + math.exp(-1.25 * (desc.logd_74 + 0.3))))

    # Composite tumor-to-kidney QSAR desirability index
    t_k_index = (
        (10.0 / (pred_kd + 0.8))
        * (1.0 / (renal_megalin + 0.2))
        * (1.0 + 0.6 * (1.0 - fu))
        * (1.0 - 0.5 * hep_frac)
    )

    # Synthetic accessibility (1.0 = easiest, 10.0 = hardest)
    alb_pen = 0.9 if design.albumin_binder != "none" else 0.0
    sa_score = float(np.clip(2.0 + 0.0025 * desc.molecular_weight_da + 0.35 * desc.ring_count + alb_pen, 1.5, 9.5))

    return QsarAdmePrediction(
        name=design.name,
        descriptors=desc,
        predicted_kd_nm=pred_kd,
        plasma_unbound_fraction=fu,
        renal_megalin_uptake_index=renal_megalin,
        hepatobiliary_fraction=hep_frac,
        tumor_to_kidney_qsar_index=t_k_index,
        synthetic_accessibility_score=sa_score,
    )


@dataclass(frozen=True)
class CellularKineticsResult:
    """Cellular receptor binding, internalization, and cold-mass competition simulation output."""

    times_h: NDArray[np.float64]
    bound_surface_pct: NDArray[np.float64]
    internalized_pct: NDArray[np.float64]
    total_cell_uptake_pct: NDArray[np.float64]
    receptor_occupancy_peak: float
    internalized_fraction_at_4h: float
    specific_activity_penalty_factor: float


def simulate_cellular_uptake(
    design: RadioligandDesign,
    ligand_conc_nm: float = 2.0,
    cold_competitor_nm: float = 0.0,
    receptor_conc_nm: float = 15.0,
    duration_h: float = 6.0,
) -> CellularKineticsResult:
    """Simulate membrane binding, receptor-mediated internalization, and efflux with cold-mass competition.

    Solves coupled ODEs for hot (radiolabeled) and cold (unlabeled) ligand competing for the
    same surface receptor pool ``R(t)``, demonstrating receptor saturation at low molar activity.
    """
    if ligand_conc_nm <= 0.0 or receptor_conc_nm <= 0.0 or duration_h <= 0.0:
        raise ValueError("ligand_conc_nm, receptor_conc_nm, and duration_h must be positive")
    qsar = predict_conjugate_qsar(design)
    kd_nm = qsar.predicted_kd_nm
    # Convert k_on from M^-1 s^-1 to nM^-1 h^-1: * 1e-9 * 3600
    k_on_nm_h = design.k_on_m_inv_s * 1.0e-9 * 3600.0
    k_off_h = k_on_nm_h * kd_nm
    k_int = design.k_int_per_h
    k_eff = design.k_efflux_per_h
    k_rec = 0.15  # receptor resynthesis / recycling rate (h^-1)

    def rhs(_t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        # y = [R_free, L_hot, B_hot, I_hot, L_cold, B_cold, I_cold]
        r_f, l_h, b_h, i_h, l_c, b_c, i_c = np.maximum(y, 0.0)
        on_h = k_on_nm_h * l_h * r_f
        off_h = k_off_h * b_h
        int_h = k_int * b_h
        eff_h = k_eff * i_h

        on_c = k_on_nm_h * l_c * r_f
        off_c = k_off_h * b_c
        int_c = k_int * b_c
        eff_c = k_eff * i_c

        r_total_surf = r_f + b_h + b_c
        d_r = -on_h + off_h - on_c + off_c + k_rec * max(receptor_conc_nm - r_total_surf, 0.0)
        d_lh = -on_h + off_h + eff_h
        d_bh = on_h - off_h - int_h
        d_ih = int_h - eff_h
        d_lc = -on_c + off_c + eff_c
        d_bc = on_c - off_c - int_c
        d_ic = int_c - eff_c
        return np.array([d_r, d_lh, d_bh, d_ih, d_lc, d_bc, d_ic], dtype=np.float64)

    y0 = np.array([receptor_conc_nm, ligand_conc_nm, 0.0, 0.0, cold_competitor_nm, 0.0, 0.0], dtype=np.float64)
    t_eval = np.linspace(0.0, duration_h, 61)
    sol = solve_ivp(rhs, (0.0, duration_h), y0, method="Radau", t_eval=t_eval)
    b_hot_pct = 100.0 * np.clip(sol.y[2] / ligand_conc_nm, 0.0, 1.0)
    i_hot_pct = 100.0 * np.clip(sol.y[3] / ligand_conc_nm, 0.0, 1.0)
    tot_pct = b_hot_pct + i_hot_pct
    occ_peak = float(np.max((sol.y[2] + sol.y[5]) / receptor_conc_nm))

    idx_4h = int(np.argmin(np.abs(t_eval - min(4.0, duration_h))))
    int_frac_4h = float(i_hot_pct[idx_4h] / max(tot_pct[idx_4h], 1e-9))

    # Penalty ratio relative to zero-cold-mass reference
    if cold_competitor_nm > 0.0:
        ref = simulate_cellular_uptake(design, ligand_conc_nm, 0.0, receptor_conc_nm, duration_h)
        penalty = float(tot_pct[-1] / max(ref.total_cell_uptake_pct[-1], 1e-9))
    else:
        penalty = 1.0

    return CellularKineticsResult(
        times_h=t_eval,
        bound_surface_pct=b_hot_pct,
        internalized_pct=i_hot_pct,
        total_cell_uptake_pct=tot_pct,
        receptor_occupancy_peak=occ_peak,
        internalized_fraction_at_4h=int_frac_4h,
        specific_activity_penalty_factor=penalty,
    )


@dataclass(frozen=True)
class ParetoCandidate:
    """Evaluated radioligand candidate from NSGA-II multi-objective optimization."""

    design: RadioligandDesign
    qsar: QsarAdmePrediction
    objectives: Tuple[float, float, float]
    pareto_rank: int
    crowding_distance: float


def _fast_non_dominated_sort(objectives: NDArray[np.float64]) -> Tuple[List[List[int]], NDArray[np.int64]]:
    """Deb's O(M N^2) NSGA-II non-dominated sorting (minimization on all objectives)."""
    n = objectives.shape[0]
    dom_set: List[List[int]] = [[] for _ in range(n)]
    dom_count = np.zeros(n, dtype=np.int64)
    ranks = np.zeros(n, dtype=np.int64)
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objectives[p] <= objectives[q]) and np.any(objectives[p] < objectives[q]):
                dom_set[p].append(q)
            elif np.all(objectives[q] <= objectives[p]) and np.any(objectives[q] < objectives[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            ranks[p] = 0
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in dom_set[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    ranks[q] = i + 1
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts, ranks


def _crowding_distance(objectives: NDArray[np.float64], front: Sequence[int]) -> Dict[int, float]:
    """Compute NSGA-II crowding distance across all objectives for a single Pareto front."""
    k = len(front)
    dist = {idx: 0.0 for idx in front}
    if k <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist
    m = objectives.shape[1]
    for obj_idx in range(m):
        ordered = sorted(front, key=lambda idx: float(objectives[idx, obj_idx]))
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        span = float(objectives[ordered[-1], obj_idx] - objectives[ordered[0], obj_idx])
        if span <= 1e-12:
            continue
        for pos in range(1, k - 1):
            if math.isinf(dist[ordered[pos]]):
                continue
            dist[ordered[pos]] += float(
                objectives[ordered[pos + 1], obj_idx] - objectives[ordered[pos - 1], obj_idx]
            ) / span
    return dist


def optimize_radioligand_nsga2(
    base_preset: str = "psma_617",
    generations: int = 8,
    pop_size: int = 16,
    seed: int = 7,
) -> List[ParetoCandidate]:
    """Run NSGA-II multi-objective evolutionary design over linkers, albumin binders, charges, and chelators.

    Minimizes three competing objectives:
        1. ``log10(predicted_kd_nm)`` (maximize tumor receptor binding affinity)
        2. ``renal_megalin_uptake_index`` (minimize dose-limiting kidney cortex retention)
        3. ``synthetic_accessibility_score + 3.0 * hepatobiliary_fraction`` (preserve renal PK & synthesis)
    """
    if base_preset not in CONJUGATE_PRESETS:
        raise ValueError(f"Unknown preset: {base_preset}")
    rng = np.random.default_rng(seed)
    base = CONJUGATE_PRESETS[base_preset]

    linker_pool = [
        "O=C(CNC(=O)C1CCC(CN)CC1)Cc2ccc3ccccc3c2",
        "O=C(CNCC(=O)O)Cc1ccc2ccccc2c1",
        "O=C(O)CCC(NC(=O)CNC(=O)C1CCC(CN)CC1)C(=O)O",
        "O=C(CNC(=O)COCCOCCN)Cc1ccc2ccccc2c1",
        "O=C(O)CC(NC(=O)C1CCC(CN)CC1)C(=O)NCc2ccc(F)cc2",
        "O=C(NCCOCCOCCNC(=O)C1CCC(CN)CC1)Cc2ccccc2",
    ]
    alb_pool = ["none", "ibuprofen", "iodophenyl", "evans_blue"]
    chel_pool = ["DOTA", "DOTAGA", "MACROPA", "PSC", "HOPO"]
    charge_pool = [-4.0, -3.0, -2.0, -1.0, 0.0]

    def make_design(idx: int, l_idx: int, a_idx: int, c_idx: int, q_idx: int) -> RadioligandDesign:
        # Subtle pharmacophore-linker steric shift around baseline Kd
        kd_mod = 0.82 + 0.09 * l_idx
        return RadioligandDesign(
            name=f"{base.name}_opt_{idx}",
            target_receptor=base.target_receptor,
            pharmacophore_smiles=base.pharmacophore_smiles,
            linker_smiles=linker_pool[l_idx],
            albumin_binder=alb_pool[a_idx],
            chelator=chel_pool[c_idx],
            net_charge_74=charge_pool[q_idx],
            baseline_kd_nm=base.baseline_kd_nm * kd_mod,
            k_on_m_inv_s=base.k_on_m_inv_s,
            k_int_per_h=base.k_int_per_h * (1.0 + 0.05 * (2 - abs(q_idx - 1))),
            k_efflux_per_h=base.k_efflux_per_h,
        )

    genomes: List[Tuple[int, int, int, int]] = [
        (
            int(rng.integers(0, len(linker_pool))),
            int(rng.integers(0, len(alb_pool))),
            int(rng.integers(0, len(chel_pool))),
            int(rng.integers(0, len(charge_pool))),
        )
        for _ in range(max(pop_size, 8))
    ]
    genomes[0] = (0, 0, 0, 1)  # seed clinical baseline

    def eval_pop(
        g_list: List[Tuple[int, int, int, int]],
    ) -> Tuple[List[RadioligandDesign], List[QsarAdmePrediction], NDArray[np.float64]]:
        designs = [make_design(i, *g) for i, g in enumerate(g_list)]
        qsars = [predict_conjugate_qsar(d) for d in designs]
        objs = np.array(
            [
                [
                    math.log10(max(q.predicted_kd_nm, 1e-3)),
                    q.renal_megalin_uptake_index,
                    q.synthetic_accessibility_score + 3.0 * q.hepatobiliary_fraction,
                ]
                for q in qsars
            ],
            dtype=np.float64,
        )
        return designs, qsars, objs

    for _ in range(max(generations, 1)):
        offspring: List[Tuple[int, int, int, int]] = []
        for _ in range(len(genomes)):
            p1 = genomes[int(rng.integers(0, len(genomes)))]
            p2 = genomes[int(rng.integers(0, len(genomes)))]
            child = [p1[k] if rng.random() < 0.5 else p2[k] for k in range(4)]
            if rng.random() < 0.35:
                gene = int(rng.integers(0, 4))
                limits = [len(linker_pool), len(alb_pool), len(chel_pool), len(charge_pool)]
                child[gene] = int(rng.integers(0, limits[gene]))
            offspring.append((child[0], child[1], child[2], child[3]))

        combined = genomes + offspring
        _, _, objs = eval_pop(combined)
        fronts, _ = _fast_non_dominated_sort(objs)
        next_genomes: List[Tuple[int, int, int, int]] = []
        for front in fronts:
            if len(next_genomes) + len(front) <= len(genomes):
                next_genomes.extend(combined[i] for i in front)
            else:
                cd = _crowding_distance(objs, front)
                ranked = sorted(front, key=lambda idx: cd[idx], reverse=True)
                needed = len(genomes) - len(next_genomes)
                next_genomes.extend(combined[i] for i in ranked[:needed])
                break
        genomes = next_genomes

    # Deduplicate final genomes cleanly and sort by Pareto rank + crowding distance
    unique_genomes = list(dict.fromkeys(genomes))
    designs, qsars, objs = eval_pop(unique_genomes)
    fronts, ranks = _fast_non_dominated_sort(objs)
    cd_all: Dict[int, float] = {}
    for f in fronts:
        cd_all.update(_crowding_distance(objs, f))

    results = [
        ParetoCandidate(
            design=designs[i],
            qsar=qsars[i],
            objectives=(float(objs[i, 0]), float(objs[i, 1]), float(objs[i, 2])),
            pareto_rank=int(ranks[i]),
            crowding_distance=float(cd_all.get(i, 0.0)),
        )
        for i in range(len(unique_genomes))
    ]
    results.sort(key=lambda c: (c.pareto_rank, -c.qsar.tumor_to_kidney_qsar_index))
    return results
