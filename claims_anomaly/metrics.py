"""Precision/recall per planted anomaly type on the labelled synthetic set."""
from __future__ import annotations

from dataclasses import dataclass

from .models import ANOMALY_TYPES, Claim, Finding


@dataclass
class TypeMetrics:
    anomaly_type: str
    planted: int
    flagged: int
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        return self.true_positives / self.flagged if self.flagged else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / self.planted if self.planted else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def evaluate(claims: list[Claim], findings: list[Finding]) -> dict[str, TypeMetrics]:
    """A claim flagged by the detector family matching its planted label is a
    true positive for that type; flagged by that family without the label is
    a false positive (even if it carries a different planted label)."""
    labels = {c.claim_id: c.planted_anomaly for c in claims}
    flagged_by_type: dict[str, set[str]] = {t: set() for t in ANOMALY_TYPES}
    for f in findings:
        if f.anomaly_type in flagged_by_type:
            flagged_by_type[f.anomaly_type].add(f.claim_id)

    results = {}
    for anomaly_type in ANOMALY_TYPES:
        planted_ids = {cid for cid, label in labels.items() if label == anomaly_type}
        flagged_ids = flagged_by_type[anomaly_type]
        tp = len(planted_ids & flagged_ids)
        results[anomaly_type] = TypeMetrics(
            anomaly_type=anomaly_type, planted=len(planted_ids),
            flagged=len(flagged_ids), true_positives=tp,
            false_positives=len(flagged_ids - planted_ids),
            false_negatives=len(planted_ids - flagged_ids),
        )
    return results


def overall(metrics: dict[str, TypeMetrics]) -> TypeMetrics:
    return TypeMetrics(
        anomaly_type="overall",
        planted=sum(m.planted for m in metrics.values()),
        flagged=sum(m.flagged for m in metrics.values()),
        true_positives=sum(m.true_positives for m in metrics.values()),
        false_positives=sum(m.false_positives for m in metrics.values()),
        false_negatives=sum(m.false_negatives for m in metrics.values()),
    )
