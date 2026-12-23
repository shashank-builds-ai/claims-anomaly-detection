"""Case scoring: roll claim findings + provider peer signals into ranked,
investigator-ready cases (one per provider) with reason codes."""
from __future__ import annotations

import math
from collections import defaultdict

from .models import Case, Claim, Finding, ProviderFinding

SEVERITY_BANDS = ((75.0, "critical"), (50.0, "high"), (25.0, "medium"), (0.0, "low"))


def severity_for(score: float) -> str:
    for floor, label in SEVERITY_BANDS:
        if score >= floor:
            return label
    return "low"


def claim_score(findings: list[Finding]) -> float:
    """Combine detector hits on one claim: noisy-or of weights, 0..100.

    Independent signals corroborate: two 0.8 hits score 96, not 80.
    """
    survival = 1.0
    for f in findings:
        survival *= 1.0 - max(0.0, min(1.0, f.weight))
    return round(100.0 * (1.0 - survival), 1)


def build_cases(
    claims: list[Claim],
    findings: list[Finding],
    provider_findings: list[ProviderFinding] | None = None,
) -> list[Case]:
    """Rank providers by case score.

    Score blends the strongest claim evidence, breadth (how many distinct
    reason codes), flagged volume (log-scaled so one huge provider doesn't
    drown out a small egregious one), and provider peer-group deviation.
    """
    provider_findings = provider_findings or []
    specialty_of = {c.provider_id: c.specialty for c in claims}
    total_by_provider: dict[str, int] = defaultdict(int)
    for c in claims:
        total_by_provider[c.provider_id] += 1

    findings_by_provider: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        findings_by_provider[f.provider_id].append(f)
    peer_by_provider: dict[str, list[ProviderFinding]] = defaultdict(list)
    for pf in provider_findings:
        peer_by_provider[pf.provider_id].append(pf)

    cases = []
    for provider_id in set(findings_by_provider) | set(peer_by_provider):
        own = findings_by_provider.get(provider_id, [])
        peer = peer_by_provider.get(provider_id, [])
        by_claim: dict[str, list[Finding]] = defaultdict(list)
        for f in own:
            by_claim[f.claim_id].append(f)
        flagged = len(by_claim)
        reason_codes = sorted({f.reason_code for f in own} | {pf.reason_code for pf in peer})
        exposure = sum(f.exposure for f in own)

        strongest_claim = max((claim_score(fs) for fs in by_claim.values()), default=0.0)
        breadth = min(15.0, 4.0 * len(reason_codes))
        volume = min(28.0, 13.0 * math.log10(1 + flagged))
        exposure_signal = min(14.0, 3.5 * math.log10(1 + exposure))
        peer_signal = min(13.0, 13.0 * max((pf.weight for pf in peer), default=0.0))
        score = round(min(100.0, 0.32 * strongest_claim + breadth + volume
                          + exposure_signal + peer_signal), 1)

        cases.append(Case(
            provider_id=provider_id, specialty=specialty_of.get(provider_id, "unknown"),
            score=score, severity=severity_for(score),
            flagged_claims=flagged, total_claims=total_by_provider.get(provider_id, 0),
            estimated_exposure=round(exposure, 2), reason_codes=reason_codes,
            findings=sorted(own, key=lambda f: -f.weight),
            provider_findings=sorted(peer, key=lambda pf: -pf.z_score),
        ))
    return sorted(cases, key=lambda c: (-c.score, -c.estimated_exposure))
