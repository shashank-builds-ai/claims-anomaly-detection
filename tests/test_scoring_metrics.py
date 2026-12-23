import json

from claims_anomaly.cli import run_demo
from claims_anomaly.detectors import run_all_detectors
from claims_anomaly.metrics import evaluate, overall
from claims_anomaly.models import Finding, ProviderFinding
from claims_anomaly.report import cases_markdown, metrics_markdown, report_json
from claims_anomaly.scoring import build_cases, claim_score, severity_for
from claims_anomaly.stats import mad, median, proportion_z, robust_z, z_score
from tests.conftest import make_claim


def _finding(claim_id="CLM-1", provider_id="PRV-001", weight=0.8,
             reason="DUPLICATE_CLAIM", anomaly="duplicate", exposure=100.0):
    return Finding(claim_id=claim_id, provider_id=provider_id, anomaly_type=anomaly,
                   reason_code=reason, detail="evidence", weight=weight, exposure=exposure)


# --- stats ---------------------------------------------------------------
def test_median_and_mad():
    assert median([1, 3, 2]) == 2
    assert median([1, 2, 3, 4]) == 2.5
    assert mad([1, 1, 2, 2, 4]) == 1


def test_robust_z_resists_outliers():
    xs = [90.0] * 50 + [900.0]
    # MAD is 0 when >half the values tie (fixed fee schedule): a deviation
    # is extreme, not zero.
    assert robust_z(900.0, xs) > 50
    assert robust_z(90.0, xs) == 0.0
    xs = [88.0, 90.0, 92.0, 89.0, 91.0] * 10
    assert robust_z(540.0, xs) > 50
    assert abs(robust_z(90.0, xs)) < 1


def test_z_and_proportion_z():
    assert z_score(10.0, [10.0, 10.0]) == 0.0
    assert z_score(20.0, [10.0, 10.0]) > 50  # zero peer spread, real deviation
    assert proportion_z(70, 100, 0.08) > 10
    assert proportion_z(8, 100, 0.08) == 0.0


# --- scoring -------------------------------------------------------------
def test_claim_score_noisy_or():
    assert claim_score([]) == 0.0
    assert claim_score([_finding(weight=0.8)]) == 80.0
    assert claim_score([_finding(weight=0.8), _finding(weight=0.8)]) == 96.0


def test_severity_bands():
    assert severity_for(90) == "critical"
    assert severity_for(50) == "high"
    assert severity_for(25) == "medium"
    assert severity_for(5) == "low"


def test_cases_rank_heavy_provider_first():
    claims = [make_claim(claim_id=f"C{i}", provider_id="PRV-BIG") for i in range(50)]
    claims += [make_claim(claim_id=f"D{i}", provider_id="PRV-SMALL") for i in range(50)]
    findings = [_finding(claim_id=f"C{i}", provider_id="PRV-BIG") for i in range(40)]
    findings += [_finding(claim_id="D0", provider_id="PRV-SMALL")]
    cases = build_cases(claims, findings)
    assert cases[0].provider_id == "PRV-BIG"
    assert cases[0].flagged_claims == 40
    assert cases[0].estimated_exposure == 4000.0
    assert cases[0].reason_codes == ["DUPLICATE_CLAIM"]


def test_case_includes_peer_findings_and_breadth():
    claims = [make_claim(claim_id="C1")]
    peer = [ProviderFinding("PRV-001", "family_medicine",
                            "PROVIDER_PEER_AMOUNT_ZSCORE", "z=4", 4.0, 0.9)]
    cases = build_cases(claims, [_finding()], peer)
    assert "PROVIDER_PEER_AMOUNT_ZSCORE" in cases[0].reason_codes
    assert cases[0].provider_findings


def test_peer_only_provider_still_gets_case():
    claims = [make_claim(claim_id="C1")]
    peer = [ProviderFinding("PRV-001", "family_medicine",
                            "PROVIDER_PEER_UNITS_ZSCORE", "z=3.5", 3.5, 0.8)]
    cases = build_cases(claims, [], peer)
    assert len(cases) == 1
    assert cases[0].flagged_claims == 0


# --- metrics on the labelled synthetic set --------------------------------
def test_end_to_end_metrics(dataset):
    findings, _ = run_all_detectors(dataset.claims)
    metrics = evaluate(dataset.claims, findings)
    total = overall(metrics)
    assert total.planted == sum(dataset.label_counts().values())
    # Measured on seed 42; bounds leave headroom for threshold tuning.
    assert total.precision > 0.90
    assert total.recall > 0.95
    for m in metrics.values():
        assert m.recall > 0.90, m.anomaly_type
        assert m.precision > 0.85, m.anomaly_type


def test_upcoders_surface_in_top_cases(dataset):
    findings, peer = run_all_detectors(dataset.claims)
    cases = build_cases(dataset.claims, findings, peer)
    top_ids = {c.provider_id for c in cases[:10]}
    assert set(dataset.upcoding_providers) <= top_ids
    for case in cases:
        if case.provider_id in dataset.upcoding_providers:
            assert "UPCODING_PEER_DEVIATION" in case.reason_codes


def test_metrics_type_mismatch_counts_as_fp_and_fn():
    claims = [make_claim(claim_id="C1", planted_anomaly="upcoding")]
    metrics = evaluate(claims, [_finding(claim_id="C1")])  # duplicate finding
    assert metrics["duplicate"].false_positives == 1
    assert metrics["upcoding"].false_negatives == 1


# --- reporting / CLI -------------------------------------------------------
def test_report_renderers(dataset):
    findings, peer = run_all_detectors(dataset.claims)
    cases = build_cases(dataset.claims, findings, peer)
    metrics = evaluate(dataset.claims, findings)
    assert "| overall |" in metrics_markdown(metrics).replace("**", "")
    md = cases_markdown(cases, top=3)
    assert cases[0].provider_id in md
    payload = json.loads(report_json(cases, metrics, len(dataset.claims), 56))
    assert payload["synthetic_data"] is True
    assert payload["metrics"]["overall"]["precision"] > 0.9
    assert payload["cases"][0]["provider_id"] == cases[0].provider_id


def test_cli_demo_markdown_and_json():
    md = run_demo(seed=42, top=3)
    assert "Synthetic data only" in md
    assert "UPCODING_PEER_DEVIATION" in md
    payload = json.loads(run_demo(seed=42, fmt="json"))
    assert payload["claims"] > 5000
