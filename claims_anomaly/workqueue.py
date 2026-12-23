"""Investigator work queue: SLA triage + assignment-ready CSV export.

Ranked cases answer "who looks worst?"; an investigations team also
needs "who do we work first this week, by when, and what is each case
worth if it holds up?". This module turns scored
:class:`~claims_anomaly.models.Case` objects into an operational queue:

* **SLA buckets by severity** -- critical cases are due first, low cases
  last (configurable business-day targets). Due dates skip weekends, so
  a critical case opened on a Friday is due Monday, not Saturday.
* **Expected recoverable exposure** -- raw estimated exposure discounted
  by a per-severity substantiation rate, so queue value is not inflated
  by treating every flagged dollar as recoverable. The default rates are
  explicit, documented assumptions for synthetic data -- calibrate them
  on adjudicated outcomes before any real use.
* **Capacity cut** -- ``assign(cases, capacity_per_analyst, analysts)``
  round-robins the priority-ordered queue across analysts and reports
  what falls below the cut (deferred exposure), instead of silently
  dropping it.
* **CSV export** -- one row per case with rank, assignee, due date,
  severity, score, exposure, expected recovery, and reason codes: the
  file an investigator actually opens.

Priority order is severity band first, then expected recovery, then
score -- a critical case with modest dollars still outranks a medium
case with large ones, because SLA clocks run on severity.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, timedelta

from .models import Case

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Business days from opening to first investigator action, by severity.
DEFAULT_SLA_BUSINESS_DAYS = {"critical": 1, "high": 3, "medium": 7, "low": 15}

# Assumed share of estimated exposure substantiated on review, by
# severity. Synthetic-data planning assumptions, not measured recovery.
DEFAULT_SUBSTANTIATION_RATES = {
    "critical": 0.70, "high": 0.55, "medium": 0.40, "low": 0.25,
}


def add_business_days(start: date, days: int) -> date:
    """``start`` + ``days`` business days (Mon-Fri; no holiday calendar)."""
    if days < 0:
        raise ValueError("days must be >= 0")
    current, remaining = start, days
    while remaining:
        current += timedelta(days=1)
        if current.weekday() < 5:
            remaining -= 1
    return current


@dataclass(frozen=True)
class QueueItem:
    rank: int
    provider_id: str
    specialty: str
    severity: str
    score: float
    flagged_claims: int
    estimated_exposure: float
    expected_recovery: float
    reason_codes: tuple[str, ...]
    due_date: date
    assignee: str | None = None


@dataclass(frozen=True)
class WorkQueue:
    opened_on: date
    items: tuple[QueueItem, ...]        # assigned / in-capacity, priority order
    deferred: tuple[QueueItem, ...]     # below the capacity cut

    @property
    def total_expected_recovery(self) -> float:
        return round(sum(i.expected_recovery for i in self.items), 2)

    @property
    def deferred_expected_recovery(self) -> float:
        return round(sum(i.expected_recovery for i in self.deferred), 2)

    def by_assignee(self) -> dict[str, list[QueueItem]]:
        grouped: dict[str, list[QueueItem]] = {}
        for item in self.items:
            grouped.setdefault(item.assignee or "unassigned", []).append(item)
        return grouped

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["rank", "provider_id", "specialty", "severity",
                         "score", "flagged_claims", "estimated_exposure",
                         "expected_recovery", "due_date", "assignee",
                         "reason_codes"])
        for item in (*self.items, *self.deferred):
            writer.writerow([
                item.rank, item.provider_id, item.specialty, item.severity,
                f"{item.score:.1f}", item.flagged_claims,
                f"{item.estimated_exposure:.2f}",
                f"{item.expected_recovery:.2f}",
                item.due_date.isoformat(), item.assignee or "",
                ";".join(item.reason_codes),
            ])
        return buffer.getvalue()


def build_work_queue(
    cases: list[Case],
    opened_on: date,
    analysts: list[str] | None = None,
    capacity_per_analyst: int | None = None,
    sla_business_days: dict[str, int] | None = None,
    substantiation_rates: dict[str, float] | None = None,
) -> WorkQueue:
    """Priority-order cases, stamp SLA due dates, optionally assign + cut.

    Without ``analysts`` every case is queued unassigned. With analysts,
    cases round-robin in priority order; ``capacity_per_analyst`` caps
    each analyst's load and the overflow lands in ``deferred``.
    """
    sla = {**DEFAULT_SLA_BUSINESS_DAYS, **(sla_business_days or {})}
    rates = {**DEFAULT_SUBSTANTIATION_RATES, **(substantiation_rates or {})}
    for severity, rate in rates.items():
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"substantiation rate for {severity} outside [0, 1]")
    if analysts is not None:
        if not analysts or any(not str(a).strip() for a in analysts):
            raise ValueError("analysts must be a non-empty list of names")
        if len(set(analysts)) != len(analysts):
            raise ValueError("analyst names must be unique")
    if capacity_per_analyst is not None:
        if analysts is None:
            raise ValueError("capacity_per_analyst requires analysts")
        if capacity_per_analyst < 1:
            raise ValueError("capacity_per_analyst must be >= 1")
    for case in cases:
        if case.severity not in SEVERITY_ORDER:
            raise ValueError(f"unknown severity: {case.severity!r}")

    def expected(case: Case) -> float:
        return round(case.estimated_exposure * rates[case.severity], 2)

    ordered = sorted(cases, key=lambda c: (SEVERITY_ORDER[c.severity],
                                           -expected(c), -c.score,
                                           c.provider_id))
    items: list[QueueItem] = []
    deferred: list[QueueItem] = []
    capacity = (len(analysts) * capacity_per_analyst
                if analysts and capacity_per_analyst else None)
    for index, case in enumerate(ordered):
        assignee = analysts[index % len(analysts)] if analysts else None
        item = QueueItem(
            rank=index + 1,
            provider_id=case.provider_id,
            specialty=case.specialty,
            severity=case.severity,
            score=case.score,
            flagged_claims=case.flagged_claims,
            estimated_exposure=case.estimated_exposure,
            expected_recovery=expected(case),
            reason_codes=tuple(case.reason_codes),
            due_date=add_business_days(opened_on, sla[case.severity]),
            assignee=assignee if capacity is None or index < capacity else None,
        )
        if capacity is not None and index >= capacity:
            deferred.append(item)
        else:
            items.append(item)
    return WorkQueue(opened_on=opened_on, items=tuple(items),
                     deferred=tuple(deferred))
