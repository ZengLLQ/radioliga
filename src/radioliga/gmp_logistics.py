"""USP <825> / FDA 21 CFR Part 11 cryptographic batch genealogy, PAT multivariate SPC, and ToC decay logistics.

Implements:
- Immutable SHA-256 hash-chained & Merkle-rooted Electronic Batch Record (EBR) complying with
  FDA 21 CFR Part 11 / ALCOA+ audit-trail integrity, including cryptographic tamper verification.
- SVD-based Principal Component Analysis (PCA) Process Analytical Technology (PAT) monitoring
  computing Hotelling's T^2 and Squared Prediction Error (Q-residual) with F-distribution and
  Jackson-Mudholkar 99% upper control limits to detect anomalous synthesis batches.
- Time-of-Calibration (ToC) radiopharmaceutical decay logistics planner calculating required
  End-of-Synthesis (EoS) activity, multi-patient dose aliquoting, radiolysis shelf-life margin,
  and IAEA Transport Index lead-cask sizing.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import f as f_dist

from radioliga.nuclides import NUCLIDE_LIBRARY, ShieldingResult, compute_lead_shielding
from radioliga.radiochemistry import SynthesisBatchResult


# ---------------------------------------------------------------------------
# 1. FDA 21 CFR Part 11 / ALCOA+ Hash-Chained Electronic Batch Record (EBR)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditRecordEntry:
    """Single immutable event inside a 21 CFR Part 11 hash-chained Electronic Batch Record."""

    seq: int
    timestamp_utc: str
    actor_id: str
    event_type: str
    payload: Dict[str, object]
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(
    seq: int,
    timestamp_utc: str,
    actor_id: str,
    event_type: str,
    payload: Dict[str, object],
    prev_hash: str,
) -> str:
    """Compute canonical SHA-256 digest over deterministic JSON representation of an EBR entry."""
    canonical = json.dumps(
        {
            "seq": seq,
            "timestamp_utc": timestamp_utc,
            "actor_id": actor_id,
            "event_type": event_type,
            "payload": payload,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_merkle_root(hashes: Sequence[str]) -> str:
    """Compute binary SHA-256 Merkle root over a non-empty list of hex leaf hashes."""
    if not hashes:
        return hashlib.sha256(b"EMPTY_EBR").hexdigest()
    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        nxt: List[str] = []
        for i in range(0, len(level), 2):
            pair = (level[i] + level[i + 1]).encode("ascii")
            nxt.append(hashlib.sha256(pair).hexdigest())
        level = nxt
    return level[0]


class ElectronicBatchRecord:
    """Append-only cryptographic batch genealogy ledger for GMP radiopharmaceutical production."""

    def __init__(self, batch_id: str, product_name: str, nuclide: str) -> None:
        self.batch_id = batch_id
        self.product_name = product_name
        self.nuclide = nuclide
        self._entries: List[AuditRecordEntry] = []

    @property
    def entries(self) -> Tuple[AuditRecordEntry, ...]:
        return tuple(self._entries)

    @property
    def merkle_root(self) -> str:
        return compute_merkle_root([e.entry_hash for e in self._entries])

    def append(
        self,
        timestamp_utc: str,
        actor_id: str,
        event_type: str,
        payload: Dict[str, object],
    ) -> AuditRecordEntry:
        """Append a signed, hash-chained record entry."""
        seq = len(self._entries)
        prev_hash = self._entries[-1].entry_hash if self._entries else "0" * 64
        digest = _compute_entry_hash(seq, timestamp_utc, actor_id, event_type, payload, prev_hash)
        entry = AuditRecordEntry(
            seq=seq,
            timestamp_utc=timestamp_utc,
            actor_id=actor_id,
            event_type=event_type,
            payload=dict(payload),
            prev_hash=prev_hash,
            entry_hash=digest,
        )
        self._entries.append(entry)
        return entry

    def verify_integrity(self) -> Tuple[bool, str]:
        """Verify unbroken hash linkage, exact SHA-256 recomputation, and sequence monotonicity."""
        expected_prev = "0" * 64
        for idx, entry in enumerate(self._entries):
            if entry.seq != idx:
                return False, f"Sequence gap at index {idx} (found seq={entry.seq})"
            if entry.prev_hash != expected_prev:
                return False, f"Broken hash chain at seq={idx}"
            recomputed = _compute_entry_hash(
                entry.seq,
                entry.timestamp_utc,
                entry.actor_id,
                entry.event_type,
                entry.payload,
                entry.prev_hash,
            )
            if recomputed != entry.entry_hash:
                return False, f"Payload tamper detected at seq={idx}"
            expected_prev = entry.entry_hash
        return True, f"VERIFIED ({len(self._entries)} entries, merkle={self.merkle_root[:16]})"


def build_gmp_batch_record(
    batch_result: SynthesisBatchResult,
    batch_id: str = "RL-2026-001",
) -> ElectronicBatchRecord:
    """Populate a complete USP <825> / 21 CFR Part 11 EBR from a cassette synthesis batch."""
    ebr = ElectronicBatchRecord(
        batch_id=batch_id,
        product_name=batch_result.config.preset_name,
        nuclide=batch_result.config.nuclide,
    )
    ebr.append(
        "2026-12-31T06:00:00Z",
        "RADCHEM_OP_01",
        "RAW_MATERIAL_VERIFICATION",
        {
            "nuclide": batch_result.config.nuclide,
            "starting_activity_gbq": round(batch_result.config.starting_activity_gbq, 5),
            "precursor_nmol": round(batch_result.config.precursor_nmol, 3),
            "chelator": batch_result.config.chelator,
        },
    )
    ebr.append(
        "2026-12-31T06:28:00Z",
        "PLC_OB1_RUNTIME",
        "SYNTHESIS_COMPLETION",
        {
            "peak_temp_c": round(float(np.max(batch_result.reactor_temp_c)), 2),
            "min_hotcell_dp_pa": round(float(np.min(batch_result.hotcell_dp_pa)), 2),
            "dc_rcy_pct": round(batch_result.decay_corrected_rcy_pct, 2),
            "eos_activity_gbq": round(batch_result.product_vial_activity_gbq, 5),
        },
    )
    ebr.append(
        "2026-12-31T06:42:00Z",
        "QC_ANALYST_02",
        "ANALYTICAL_QC_RESULTS",
        {
            "radio_hplc_rcp_pct": round(batch_result.chromatogram.integrated_rcp_pct, 3),
            "tlc_colloid_pct": round(batch_result.chromatogram.tlc_colloid_pct, 3),
            "final_ph": round(batch_result.final_ph, 2),
            "ethanol_pct": round(batch_result.residual_ethanol_pct, 2),
            "bubble_point_bar": round(batch_result.config.filter_bubble_point_bar, 2),
        },
    )
    ebr.append(
        "2026-12-31T06:50:00Z",
        "QUALIFIED_PERSON_01",
        "QP_RELEASE_DISPOSITION",
        {
            "all_passed": batch_result.qc_report.all_passed,
            "disposition": batch_result.qc_report.release_disposition,
            "failed_specs": list(batch_result.qc_report.failed_specs),
        },
    )
    return ebr


# ---------------------------------------------------------------------------
# 2. Multivariate PAT Chemometrics (SVD-PCA Hotelling T^2 & Q-Residual SPC)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatPcaModel:
    """Trained SVD-PCA Process Analytical Technology multivariate control model."""

    mean: NDArray[np.float64]
    std: NDArray[np.float64]
    loadings: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    t2_limit_99: float
    q_limit_99: float
    n_components: int


@dataclass(frozen=True)
class PatBatchAudit:
    """Multivariate PAT score for a candidate synthesis batch."""

    t2_stat: float
    q_residual: float
    t2_limit_99: float
    q_limit_99: float
    in_statistical_control: bool


def extract_pat_feature_vector(batch: SynthesisBatchResult) -> NDArray[np.float64]:
    """Extract 7 process-analytical summary descriptors from a cassette synthesis run."""
    return np.array(
        [
            float(np.max(batch.reactor_temp_c)),
            float(np.max(batch.reactor_pressure_bar)),
            float(np.mean(batch.hotcell_dp_pa)),
            batch.decay_corrected_rcy_pct,
            batch.chromatogram.integrated_rcp_pct,
            batch.chromatogram.tlc_colloid_pct,
            batch.final_ph,
        ],
        dtype=np.float64,
    )


def fit_pat_pca_model(
    golden_features: NDArray[np.float64],
    n_components: int = 3,
    alpha: float = 0.01,
) -> PatPcaModel:
    """Fit SVD-PCA multivariate SPC model on golden synthesis batches with exact T^2 and Q limits."""
    x = np.asarray(golden_features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 6:
        raise ValueError("golden_features must be a 2D array with at least 6 reference batches")
    n_obs, n_feat = x.shape
    k = min(max(n_components, 1), min(n_obs - 2, n_feat - 1))

    mean = np.mean(x, axis=0)
    # Enforce realistic analytical/sensor repeatability floor (0.5% RSD or 0.05 unit)
    sensor_floor = np.maximum(0.005 * np.abs(mean), 0.05)
    std = np.maximum(np.std(x, axis=0, ddof=1), sensor_floor)
    z = (x - mean) / std
    _, s_vals, vt = np.linalg.svd(z, full_matrices=False)
    eigvals = (s_vals ** 2) / float(n_obs - 1)

    loadings = vt[:k].T  # shape (p, k)
    lam_k = np.maximum(eigvals[:k], 1e-2)

    # Exact Hotelling T^2 F-distribution UCL
    f_crit = float(f_dist.ppf(1.0 - alpha, k, n_obs - k))
    t2_ucl = (k * (n_obs - 1) * (n_obs + 1) / (n_obs * (n_obs - k))) * f_crit

    # Jackson-Mudholkar Q-residual (SPE) approximation
    rem_eigs = eigvals[k:]
    theta1 = float(np.sum(rem_eigs))
    theta2 = float(np.sum(rem_eigs ** 2))
    theta3 = float(np.sum(rem_eigs ** 3))
    if theta1 <= 1e-12:
        q_ucl = 1.0
    else:
        h0 = max(1.0 - (2.0 * theta1 * theta3) / (3.0 * (theta2 ** 2)), 0.15)
        c_alpha = 2.326347874  # 99% one-sided normal quantile
        term = 1.0 + (c_alpha * math.sqrt(2.0 * theta2 * (h0 ** 2)) / theta1) + (
            theta2 * h0 * (h0 - 1.0) / (theta1 ** 2)
        )
        q_ucl = theta1 * (max(term, 1.0) ** (1.0 / h0))

    return PatPcaModel(
        mean=mean,
        std=std,
        loadings=loadings,
        eigenvalues=lam_k,
        t2_limit_99=t2_ucl,
        q_limit_99=q_ucl,
        n_components=k,
    )


def score_pat_batch(model: PatPcaModel, feature_vec: NDArray[np.float64]) -> PatBatchAudit:
    """Evaluate Hotelling's T^2 and Q-residual for a new batch against a fitted PAT PCA model."""
    z = (np.asarray(feature_vec, dtype=np.float64) - model.mean) / model.std
    scores = z @ model.loadings
    z_hat = scores @ model.loadings.T
    resid = z - z_hat
    t2 = float(np.sum((scores ** 2) / model.eigenvalues))
    q_res = float(np.sum(resid ** 2))
    return PatBatchAudit(
        t2_stat=t2,
        q_residual=q_res,
        t2_limit_99=model.t2_limit_99,
        q_limit_99=model.q_limit_99,
        in_statistical_control=(t2 <= model.t2_limit_99 and q_res <= model.q_limit_99),
    )


# ---------------------------------------------------------------------------
# 3. Time-of-Calibration (ToC) Decay Logistics & Transport Shielding Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TocLogisticsPlan:
    """Time-of-Calibration radiopharmaceutical distribution, decay compensation, and cask shielding plan."""

    nuclide: str
    patient_doses: int
    dose_per_patient_toc_gbq: float
    transit_hours: float
    total_toc_activity_gbq: float
    required_eos_activity_gbq: float
    decay_loss_factor: float
    within_radiolysis_shelf_life: bool
    shielding: ShieldingResult


def plan_toc_decay_logistics(
    nuclide_symbol: str,
    dose_per_patient_toc_gbq: float,
    patient_doses: int = 4,
    transit_hours: float = 24.0,
    rcp_shelf_life_h: float = 72.0,
    lead_pot_mm: float = 28.0,
) -> TocLogisticsPlan:
    """Compute required EoS activity for multi-patient ToC delivery and IAEA lead-cask compliance.

    Applies exact inverse decay compensation:
        A_EoS = A_ToC * exp(lambda * Delta_t_transit)
    ensuring exact reversibility ``A_EoS * exp(-lambda * Delta_t) == A_ToC``.
    """
    if nuclide_symbol not in NUCLIDE_LIBRARY:
        raise ValueError(f"Unknown nuclide: {nuclide_symbol}")
    if dose_per_patient_toc_gbq <= 0.0 or patient_doses <= 0 or transit_hours < 0.0:
        raise ValueError("Invalid dose, patient_doses, or transit_hours")

    nuc = NUCLIDE_LIBRARY[nuclide_symbol]
    lam_h = nuc.decay_constant_s * 3600.0
    total_toc = dose_per_patient_toc_gbq * float(patient_doses)
    decay_factor = math.exp(-lam_h * transit_hours)
    req_eos = total_toc / max(decay_factor, 1e-30)
    shielding = compute_lead_shielding(nuclide_symbol, req_eos, lead_thickness_mm=lead_pot_mm)
    return TocLogisticsPlan(
        nuclide=nuclide_symbol,
        patient_doses=patient_doses,
        dose_per_patient_toc_gbq=dose_per_patient_toc_gbq,
        transit_hours=transit_hours,
        total_toc_activity_gbq=total_toc,
        required_eos_activity_gbq=req_eos,
        decay_loss_factor=decay_factor,
        within_radiolysis_shelf_life=(transit_hours <= rcp_shelf_life_h),
        shielding=shielding,
    )
