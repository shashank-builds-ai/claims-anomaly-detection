from datetime import date, timedelta

from claims_anomaly.detectors import (
    DetectorConfig, detect_amount_outliers, detect_duplicates,
    detect_impossible_days, detect_unbundling, detect_upcoding,
    provider_peer_findings,
)
from tests.conftest import make_claim

CFG = DetectorConfig()


def test_duplicate_flagged_copy_not_original():
    original = make_claim()
    copy = make_claim()  # identical except claim_id
    findings = detect_duplicates([copy, original])
    assert len(findings) == 1
    assert findings[0].reason_code == "DUPLICATE_CLAIM"
    assert findings[0].exposure == copy.allowed_amount


def test_near_duplicate_different_amount_not_flagged():
    a = make_claim()
    b = make_claim(allowed_amount=91.0, billed_amount=182.0)
    assert detect_duplicates([a, b]) == []


def test_triple_submission_flags_two():
    claims = [make_claim() for _ in range(3)]
    assert len(detect_duplicates(claims)) == 2


def test_impossible_day_flagged():
    claims = [make_claim(procedure_code="90837", specialty="behavioral_health",
                         patient_id=f"PAT-{i:06d}", allowed_amount=150.0,
                         billed_amount=300.0) for i in range(20)]
    findings = detect_impossible_days(claims, CFG)
    assert len(findings) == 20
    assert all(f.reason_code == "IMPOSSIBLE_DAY" for f in findings)
    assert "20.0 hours" in findings[0].detail


def test_plausible_day_not_flagged():
    claims = [make_claim(procedure_code="90837", specialty="behavioral_health",
                         patient_id=f"PAT-{i:06d}") for i in range(8)]  # 8 hours
    assert detect_impossible_days(claims, CFG) == []


def test_impossible_day_counts_units():
    # 97110 is 15 min/unit: 70 units = 17.5 hours in one day.
    claims = [make_claim(procedure_code="97110", specialty="physical_therapy",
                         patient_id=f"PAT-{i:06d}", units=7) for i in range(10)]
    assert len(detect_impossible_days(claims, CFG)) == 10


def test_impossible_day_is_per_provider():
    claims = []
    for provider in ("PRV-001", "PRV-002"):
        claims += [make_claim(provider_id=provider, procedure_code="90837",
                              specialty="behavioral_health",
                              patient_id=f"PAT-{provider}-{i}") for i in range(10)]
    assert detect_impossible_days(claims, CFG) == []  # 10h each, plausible


def test_unbundling_components_flagged():
    claims = [make_claim(procedure_code=code, specialty="laboratory",
                         allowed_amount=amt, billed_amount=amt * 2)
              for code, amt in (("82947", 12.0), ("82565", 11.0), ("84132", 10.0))]
    findings = detect_unbundling(claims)
    assert len(findings) == 3
    assert all(f.reason_code == "UNBUNDLING_COMPONENT_CODES" for f in findings)
    assert "80053" in findings[0].detail


def test_single_component_is_legitimate():
    claims = [make_claim(procedure_code="82947", specialty="laboratory")]
    assert detect_unbundling(claims) == []


def test_components_with_comprehensive_not_flagged():
    claims = [make_claim(procedure_code=code, specialty="laboratory")
              for code in ("82947", "82565", "80053")]
    assert detect_unbundling(claims) == []


def test_components_different_patients_not_flagged():
    claims = [make_claim(procedure_code="82947", specialty="laboratory", patient_id="PAT-1"),
              make_claim(procedure_code="82565", specialty="laboratory", patient_id="PAT-2")]
    assert detect_unbundling(claims) == []


def _em_history(provider_id, levels, specialty="family_medicine"):
    claims = []
    for i, level in enumerate(levels):
        claims.append(make_claim(
            provider_id=provider_id, specialty=specialty,
            procedure_code=f"9921{level}", patient_id=f"PAT-{provider_id}-{i}",
            service_date=date(2026, 1, 5) + timedelta(days=i % 60),
            allowed_amount=25.0 * level, billed_amount=50.0 * level))
    return claims


def test_upcoding_provider_flagged():
    honest_levels = [3] * 60 + [2] * 20 + [4] * 15 + [5] * 5
    claims = []
    for i in range(6):
        claims += _em_history(f"PRV-H{i}", honest_levels)
    claims += _em_history("PRV-UP", [5] * 70 + [3] * 30)
    findings = detect_upcoding(claims, CFG)
    assert findings
    assert {f.provider_id for f in findings} == {"PRV-UP"}
    assert len(findings) == 70
    assert all(f.reason_code == "UPCODING_PEER_DEVIATION" for f in findings)


def test_honest_providers_not_flagged_for_upcoding():
    honest_levels = [3] * 60 + [2] * 20 + [4] * 15 + [5] * 5
    claims = []
    for i in range(8):
        claims += _em_history(f"PRV-H{i}", honest_levels)
    assert detect_upcoding(claims, CFG) == []


def test_upcoding_needs_minimum_volume():
    claims = _em_history("PRV-SMALL", [5] * 10)
    for i in range(4):
        claims += _em_history(f"PRV-H{i}", [3] * 90 + [5] * 10)
    assert detect_upcoding(claims, CFG) == []


def test_amount_outlier_flagged():
    claims = [make_claim(patient_id=f"PAT-{i}", allowed_amount=90.0 + (i % 5),
                         billed_amount=180.0) for i in range(60)]
    claims.append(make_claim(patient_id="PAT-X", allowed_amount=540.0, billed_amount=1080.0))
    findings = detect_amount_outliers(claims, CFG)
    assert len(findings) == 1
    assert findings[0].reason_code == "AMOUNT_OUTLIER_PEER_Z"
    assert findings[0].exposure > 400


def test_amount_outlier_uses_per_unit():
    # Honest 4-unit timed claims must not flag; a 1-unit claim at 5x must.
    claims = [make_claim(procedure_code="97110", specialty="physical_therapy",
                         patient_id=f"PAT-{i}", units=1 + i % 4,
                         allowed_amount=32.0 * (1 + i % 4), billed_amount=64.0 * (1 + i % 4))
              for i in range(80)]
    claims.append(make_claim(procedure_code="97110", specialty="physical_therapy",
                             patient_id="PAT-X", units=1, allowed_amount=160.0,
                             billed_amount=320.0))
    findings = detect_amount_outliers(claims, CFG)
    assert len(findings) == 1
    assert findings[0].claim_id == claims[-1].claim_id


def test_amount_outlier_needs_enough_peers():
    claims = [make_claim(patient_id=f"PAT-{i}") for i in range(10)]
    claims.append(make_claim(patient_id="PAT-X", allowed_amount=900.0, billed_amount=1800.0))
    assert detect_amount_outliers(claims, CFG) == []


def test_provider_peer_amount_zscore():
    claims = []
    for p in range(8):
        for i in range(20):
            claims.append(make_claim(provider_id=f"PRV-{p}", patient_id=f"PAT-{p}-{i}",
                                     allowed_amount=90.0 + (i % 3), billed_amount=180.0))
    for i in range(20):  # one provider consistently 2x peers for same code
        claims.append(make_claim(provider_id="PRV-HIGH", patient_id=f"PAT-H-{i}",
                                 allowed_amount=185.0, billed_amount=370.0))
    findings = provider_peer_findings(claims, CFG)
    assert any(f.provider_id == "PRV-HIGH"
               and f.reason_code == "PROVIDER_PEER_AMOUNT_ZSCORE" for f in findings)


def test_provider_peer_units_zscore():
    claims = []
    for p in range(8):
        for i in range(20):
            claims.append(make_claim(provider_id=f"PRV-{p}", specialty="physical_therapy",
                                     procedure_code="97110", patient_id=f"PAT-{p}-{i}",
                                     units=2, allowed_amount=64.0, billed_amount=128.0))
    for i in range(20):
        claims.append(make_claim(provider_id="PRV-UNITS", specialty="physical_therapy",
                                 procedure_code="97110", patient_id=f"PAT-U-{i}",
                                 units=4, allowed_amount=128.0, billed_amount=256.0))
    findings = provider_peer_findings(claims, CFG)
    assert any(f.provider_id == "PRV-UNITS"
               and f.reason_code == "PROVIDER_PEER_UNITS_ZSCORE" for f in findings)


def test_detectors_ignore_ground_truth_label():
    # A labelled claim with no anomalous pattern must not be flagged, and an
    # unlabelled duplicate must be: detectors read payer-visible fields only.
    labelled = make_claim(planted_anomaly="duplicate")
    assert detect_duplicates([labelled]) == []
    a, b = make_claim(), make_claim()
    assert len(detect_duplicates([a, b])) == 1
