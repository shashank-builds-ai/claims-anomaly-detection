"""Investigator work-queue triage / assignment / CSV behaviour."""

import csv
import io
from datetime import date

import pytest

from claims_anomaly.models import Case
from claims_anomaly.workqueue import add_business_days, build_work_queue

MONDAY = date(2026, 12, 21)   # a Monday
FRIDAY = date(2026, 12, 25)   # a Friday


def case(provider="PRV-001", severity="high", score=60.0, exposure=10_000.0):
    return Case(provider_id=provider, specialty="cardiology", score=score,
                severity=severity, flagged_claims=5, total_claims=100,
                estimated_exposure=exposure,
                reason_codes=["DUPLICATE_CLAIM"])


def test_add_business_days_skips_weekends():
    assert add_business_days(MONDAY, 1) == date(2026, 12, 22)
    assert add_business_days(FRIDAY, 1) == date(2026, 12, 28)  # Monday
    assert add_business_days(FRIDAY, 0) == FRIDAY
    with pytest.raises(ValueError):
        add_business_days(FRIDAY, -1)


def test_severity_outranks_dollars_and_sla_dates_follow():
    queue = build_work_queue(
        [case("PRV-MED", severity="medium", score=40.0, exposure=500_000.0),
         case("PRV-CRIT", severity="critical", score=90.0, exposure=1_000.0),
         case("PRV-HIGH", severity="high", score=70.0, exposure=50_000.0)],
        opened_on=FRIDAY)
    assert [i.provider_id for i in queue.items] == [
        "PRV-CRIT", "PRV-HIGH", "PRV-MED"]
    assert [i.rank for i in queue.items] == [1, 2, 3]
    # Critical SLA = 1 business day: Friday -> Monday.
    assert queue.items[0].due_date == date(2026, 12, 28)
    assert queue.items[0].due_date < queue.items[2].due_date
    assert queue.deferred == ()


def test_expected_recovery_discounts_by_severity():
    queue = build_work_queue(
        [case(severity="critical", exposure=10_000.0)], opened_on=MONDAY)
    assert queue.items[0].expected_recovery == pytest.approx(7_000.0)
    assert queue.total_expected_recovery == pytest.approx(7_000.0)
    custom = build_work_queue(
        [case(severity="critical", exposure=10_000.0)], opened_on=MONDAY,
        substantiation_rates={"critical": 0.5})
    assert custom.items[0].expected_recovery == pytest.approx(5_000.0)


def test_round_robin_assignment_with_capacity_cut():
    cases = [case(f"PRV-{i:03d}", severity="high", score=90.0 - i,
                  exposure=1_000.0 * (10 - i)) for i in range(6)]
    queue = build_work_queue(cases, opened_on=MONDAY,
                             analysts=["ana", "ben"],
                             capacity_per_analyst=2)
    assert len(queue.items) == 4 and len(queue.deferred) == 2
    assert [i.assignee for i in queue.items] == ["ana", "ben", "ana", "ben"]
    assert all(i.assignee is None for i in queue.deferred)
    grouped = queue.by_assignee()
    assert len(grouped["ana"]) == len(grouped["ben"]) == 2
    # Deferred value is reported, not silently dropped.
    assert queue.deferred_expected_recovery > 0


def test_unassigned_queue_and_csv_export():
    queue = build_work_queue(
        [case("PRV-A", severity="critical"), case("PRV-B", severity="low")],
        opened_on=MONDAY)
    assert all(i.assignee is None for i in queue.items)
    rows = list(csv.DictReader(io.StringIO(queue.to_csv())))
    assert [r["provider_id"] for r in rows] == ["PRV-A", "PRV-B"]
    assert rows[0]["severity"] == "critical"
    assert rows[0]["due_date"] == "2026-12-22"
    assert rows[0]["reason_codes"] == "DUPLICATE_CLAIM"
    assert float(rows[0]["expected_recovery"]) == pytest.approx(7_000.0)


def test_empty_case_list_is_an_empty_queue():
    queue = build_work_queue([], opened_on=MONDAY, analysts=["ana"],
                             capacity_per_analyst=3)
    assert queue.items == () and queue.deferred == ()
    assert queue.total_expected_recovery == 0.0
    assert queue.to_csv().startswith("rank,provider_id")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        build_work_queue([case()], opened_on=MONDAY, analysts=[])
    with pytest.raises(ValueError):
        build_work_queue([case()], opened_on=MONDAY,
                         analysts=["ana", "ana"])
    with pytest.raises(ValueError):
        build_work_queue([case()], opened_on=MONDAY, capacity_per_analyst=2)
    with pytest.raises(ValueError):
        build_work_queue([case()], opened_on=MONDAY, analysts=["ana"],
                         capacity_per_analyst=0)
    with pytest.raises(ValueError):
        build_work_queue([case(severity="urgent")], opened_on=MONDAY)
    with pytest.raises(ValueError):
        build_work_queue([case()], opened_on=MONDAY,
                         substantiation_rates={"high": 1.5})
