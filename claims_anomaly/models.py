"""Core data models. All identifiers are synthetic; no real PHI anywhere."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

# Planted anomaly types (ground-truth labels in synthetic data) and the
# investigator reason codes detectors emit for them.
ANOMALY_TYPES = ("upcoding", "duplicate", "impossible_day", "unbundling", "amount_outlier")


@dataclass(frozen=True)
class Claim:
    claim_id: str
    patient_id: str          # synthetic, e.g. "PAT-000123"
    provider_id: str         # synthetic, e.g. "PRV-007"
    specialty: str
    procedure_code: str      # CPT-like code
    diagnosis_code: str      # ICD-10-like code
    service_date: date
    units: int
    billed_amount: float
    allowed_amount: float
    # Ground-truth label for synthetic evaluation only. Detectors must never
    # read this field; it exists so precision/recall can be measured.
    planted_anomaly: str | None = None

    def __post_init__(self) -> None:
        if self.units < 1:
            raise ValueError("units must be >= 1")
        if self.billed_amount < 0 or self.allowed_amount < 0:
            raise ValueError("amounts must be non-negative")
        if self.planted_anomaly is not None and self.planted_anomaly not in ANOMALY_TYPES:
            raise ValueError(f"unknown anomaly type: {self.planted_anomaly}")


@dataclass(frozen=True)
class Provider:
    provider_id: str
    specialty: str


@dataclass
class Finding:
    """One detector hit on one claim, with an investigator-ready reason code."""
    claim_id: str
    provider_id: str
    anomaly_type: str        # detector family, aligns with ANOMALY_TYPES
    reason_code: str         # e.g. "DUPLICATE_CLAIM"
    detail: str              # human-readable evidence
    weight: float            # contribution to case score, 0..1-ish
    exposure: float = 0.0    # estimated dollars at issue for this hit


@dataclass
class ProviderFinding:
    """Provider-level signal (peer-group deviation), feeds case scoring."""
    provider_id: str
    specialty: str
    reason_code: str
    detail: str
    z_score: float
    weight: float


@dataclass
class Case:
    """Investigator-ready case: one provider, ranked, with reason codes."""
    provider_id: str
    specialty: str
    score: float
    severity: str            # low / medium / high / critical
    flagged_claims: int
    total_claims: int
    estimated_exposure: float
    reason_codes: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    provider_findings: list[ProviderFinding] = field(default_factory=list)
