"""Five detector families for claims fraud/waste/abuse patterns.

Each detector emits claim-level Findings with investigator reason codes and
an estimated dollar exposure. Detectors read only claim fields a payer
would actually see — never the synthetic ground-truth label.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .codes import COMPONENT_TO_COMPREHENSIVE, EM_CODES, em_level, minutes_for, procedure
from .models import Claim, Finding, ProviderFinding
from .stats import mean, median, proportion_z, robust_z, z_score


@dataclass
class DetectorConfig:
    # Upcoding: provider's level-5 share vs same-specialty peers.
    upcoding_min_em_claims: int = 30
    upcoding_z_threshold: float = 4.0
    upcoding_min_share_gap: float = 0.15  # at least 15 pts above peer rate
    # Impossible day: timed minutes in one provider-day.
    max_plausible_minutes_per_day: int = 16 * 60
    # Amount outliers: robust z of allowed amount within procedure code.
    amount_robust_z_threshold: float = 8.0
    amount_min_claims_per_code: int = 30
    # Provider peer-group z-scores (amount and units per code).
    peer_z_threshold: float = 3.0
    peer_min_claims: int = 10


def detect_duplicates(claims: list[Claim]) -> list[Finding]:
    """Exact resubmissions: same patient/provider/code/date/units/amounts.

    The first occurrence is treated as the original; later copies are
    flagged with the full allowed amount as exposure.
    """
    seen: dict[tuple, Claim] = {}
    findings = []
    for claim in sorted(claims, key=lambda c: c.claim_id):
        key = (claim.patient_id, claim.provider_id, claim.procedure_code,
               claim.service_date, claim.units, claim.billed_amount, claim.allowed_amount)
        original = seen.get(key)
        if original is None:
            seen[key] = claim
        else:
            findings.append(Finding(
                claim_id=claim.claim_id, provider_id=claim.provider_id,
                anomaly_type="duplicate", reason_code="DUPLICATE_CLAIM",
                detail=(f"Exact duplicate of {original.claim_id}: same patient, "
                        f"provider, {claim.procedure_code}, {claim.service_date}, "
                        f"${claim.allowed_amount:,.2f} allowed."),
                weight=0.95, exposure=claim.allowed_amount,
            ))
    return findings


def detect_impossible_days(claims: list[Claim], cfg: DetectorConfig) -> list[Finding]:
    """Provider-days whose timed services exceed plausible working hours."""
    by_day: dict[tuple[str, object], list[Claim]] = defaultdict(list)
    for claim in claims:
        by_day[(claim.provider_id, claim.service_date)].append(claim)

    findings = []
    for (provider_id, day), day_claims in by_day.items():
        total_minutes = sum(minutes_for(c.procedure_code, c.units) for c in day_claims)
        if total_minutes <= cfg.max_plausible_minutes_per_day:
            continue
        excess_ratio = total_minutes / cfg.max_plausible_minutes_per_day
        for claim in day_claims:
            findings.append(Finding(
                claim_id=claim.claim_id, provider_id=provider_id,
                anomaly_type="impossible_day", reason_code="IMPOSSIBLE_DAY",
                detail=(f"Provider billed {total_minutes / 60:.1f} hours of timed "
                        f"services on {day} ({len(day_claims)} claims), above the "
                        f"{cfg.max_plausible_minutes_per_day / 60:.0f}-hour plausible cap."),
                weight=min(1.0, 0.7 + 0.15 * excess_ratio),
                exposure=claim.allowed_amount,
            ))
    return findings


def detect_unbundling(claims: list[Claim]) -> list[Finding]:
    """Component codes billed together for one encounter instead of the
    comprehensive code that already includes them."""
    encounters: dict[tuple, list[Claim]] = defaultdict(list)
    for claim in claims:
        encounters[(claim.patient_id, claim.provider_id, claim.service_date)].append(claim)

    findings = []
    for encounter_claims in encounters.values():
        by_group: dict[str, list[Claim]] = defaultdict(list)
        billed_codes = {c.procedure_code for c in encounter_claims}
        for claim in encounter_claims:
            comprehensive = COMPONENT_TO_COMPREHENSIVE.get(claim.procedure_code)
            if comprehensive:
                by_group[comprehensive].append(claim)
        for comprehensive, components in by_group.items():
            if len(components) < 2 or comprehensive in billed_codes:
                continue
            component_total = sum(c.allowed_amount for c in components)
            excess = max(0.0, component_total - procedure(comprehensive).base_allowed)
            codes = ", ".join(sorted(c.procedure_code for c in components))
            for claim in components:
                findings.append(Finding(
                    claim_id=claim.claim_id, provider_id=claim.provider_id,
                    anomaly_type="unbundling", reason_code="UNBUNDLING_COMPONENT_CODES",
                    detail=(f"Components {codes} billed for one encounter instead of "
                            f"comprehensive {comprehensive} "
                            f"({procedure(comprehensive).description}); "
                            f"components total ${component_total:,.2f} vs "
                            f"${procedure(comprehensive).base_allowed:,.2f} comprehensive."),
                    weight=0.85, exposure=excess / len(components),
                ))
    return findings


def _em_claims_by_provider(claims: list[Claim]) -> dict[str, list[Claim]]:
    by_provider: dict[str, list[Claim]] = defaultdict(list)
    for claim in claims:
        if em_level(claim.procedure_code) is not None:
            by_provider[claim.provider_id].append(claim)
    return by_provider


def detect_upcoding(claims: list[Claim], cfg: DetectorConfig) -> list[Finding]:
    """Providers whose level-5 E/M share is far above same-specialty peers.

    Flags the provider's level-5 claims; exposure is the level-5 allowed
    amount minus the peer-typical (level-3) allowed amount.
    """
    by_provider = _em_claims_by_provider(claims)
    specialty_of = {c.provider_id: c.specialty for c in claims}

    peer_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # specialty -> [level5, total]
    for provider_id, em_claims in by_provider.items():
        totals = peer_totals[specialty_of[provider_id]]
        totals[0] += sum(1 for c in em_claims if em_level(c.procedure_code) == 5)
        totals[1] += len(em_claims)

    findings = []
    level3_allowed = EM_CODES[3].base_allowed
    for provider_id, em_claims in by_provider.items():
        n = len(em_claims)
        if n < cfg.upcoding_min_em_claims:
            continue
        level5 = [c for c in em_claims if em_level(c.procedure_code) == 5]
        peer_level5, peer_total = peer_totals[specialty_of[provider_id]]
        # Leave-one-out peer rate so a heavy upcoder doesn't raise its own bar.
        peer_rate = (peer_level5 - len(level5)) / max(1, peer_total - n)
        share = len(level5) / n
        z = proportion_z(len(level5), n, peer_rate)
        if z < cfg.upcoding_z_threshold or share - peer_rate < cfg.upcoding_min_share_gap:
            continue
        for claim in level5:
            findings.append(Finding(
                claim_id=claim.claim_id, provider_id=provider_id,
                anomaly_type="upcoding", reason_code="UPCODING_PEER_DEVIATION",
                detail=(f"Provider bills level-5 E/M on {share:.0%} of {n} visits vs "
                        f"{peer_rate:.0%} for {specialty_of[provider_id]} peers "
                        f"(z={z:.1f})."),
                weight=min(1.0, 0.55 + 0.05 * z),
                exposure=max(0.0, claim.allowed_amount - level3_allowed),
            ))
    return findings


def detect_amount_outliers(claims: list[Claim], cfg: DetectorConfig) -> list[Finding]:
    """Allowed amounts that are extreme for their procedure code, by robust
    (median/MAD) z-score so the outliers themselves don't inflate the spread."""
    by_code: dict[str, list[Claim]] = defaultdict(list)
    for claim in claims:
        by_code[claim.procedure_code].append(claim)

    findings = []
    for code, code_claims in by_code.items():
        if len(code_claims) < cfg.amount_min_claims_per_code:
            continue
        # Per-unit amounts: timed codes (97110 etc.) legitimately vary with
        # units, so comparing raw allowed amounts would hide outliers and
        # flag honest multi-unit claims.
        per_unit = [c.allowed_amount / c.units for c in code_claims]
        med = median(per_unit)
        for claim in code_claims:
            claim_per_unit = claim.allowed_amount / claim.units
            z = robust_z(claim_per_unit, per_unit)
            if z >= cfg.amount_robust_z_threshold and claim_per_unit > 2 * med:
                findings.append(Finding(
                    claim_id=claim.claim_id, provider_id=claim.provider_id,
                    anomaly_type="amount_outlier", reason_code="AMOUNT_OUTLIER_PEER_Z",
                    detail=(f"Allowed ${claim.allowed_amount:,.2f} for {code} "
                            f"(${claim_per_unit:,.2f}/unit) vs peer median "
                            f"${med:,.2f}/unit (robust z={z:.1f})."),
                    weight=min(1.0, 0.6 + 0.03 * z),
                    exposure=claim.allowed_amount - med * claim.units,
                ))
    return findings


def provider_peer_findings(claims: list[Claim], cfg: DetectorConfig) -> list[ProviderFinding]:
    """Provider peer-group z-scores: a provider's mean allowed amount and
    mean units per procedure code vs other providers billing that code."""
    by_provider_code: dict[tuple[str, str], list[Claim]] = defaultdict(list)
    specialty_of = {}
    for claim in claims:
        by_provider_code[(claim.provider_id, claim.procedure_code)].append(claim)
        specialty_of[claim.provider_id] = claim.specialty

    # Peer distributions: per code, the list of provider means.
    amount_means: dict[str, dict[str, float]] = defaultdict(dict)
    unit_means: dict[str, dict[str, float]] = defaultdict(dict)
    for (provider_id, code), group in by_provider_code.items():
        if len(group) < cfg.peer_min_claims:
            continue
        amount_means[code][provider_id] = mean([c.allowed_amount for c in group])
        unit_means[code][provider_id] = mean([float(c.units) for c in group])

    findings = []
    for code, per_provider in amount_means.items():
        if len(per_provider) < 4:
            continue
        for provider_id, provider_mean in per_provider.items():
            peers = [v for pid, v in per_provider.items() if pid != provider_id]
            z = z_score(provider_mean, peers)
            if z >= cfg.peer_z_threshold:
                findings.append(ProviderFinding(
                    provider_id=provider_id, specialty=specialty_of[provider_id],
                    reason_code="PROVIDER_PEER_AMOUNT_ZSCORE",
                    detail=(f"Mean allowed ${provider_mean:,.2f} for {code} vs peer "
                            f"mean ${mean(peers):,.2f} (z={z:.1f}, "
                            f"{len(by_provider_code[(provider_id, code)])} claims)."),
                    z_score=z, weight=min(1.0, 0.4 + 0.12 * z),
                ))
    for code, per_provider in unit_means.items():
        if len(per_provider) < 4:
            continue
        for provider_id, provider_mean in per_provider.items():
            peers = [v for pid, v in per_provider.items() if pid != provider_id]
            if mean(peers) <= 1.0:  # units don't vary for this code; skip noise
                continue
            z = z_score(provider_mean, peers)
            if z >= cfg.peer_z_threshold:
                findings.append(ProviderFinding(
                    provider_id=provider_id, specialty=specialty_of[provider_id],
                    reason_code="PROVIDER_PEER_UNITS_ZSCORE",
                    detail=(f"Mean {provider_mean:.2f} units for {code} vs peer mean "
                            f"{mean(peers):.2f} (z={z:.1f})."),
                    z_score=z, weight=min(1.0, 0.4 + 0.12 * z),
                ))
    return findings


def run_all_detectors(
    claims: list[Claim], cfg: DetectorConfig | None = None,
) -> tuple[list[Finding], list[ProviderFinding]]:
    cfg = cfg or DetectorConfig()
    findings = (
        detect_duplicates(claims)
        + detect_impossible_days(claims, cfg)
        + detect_unbundling(claims)
        + detect_upcoding(claims, cfg)
        + detect_amount_outliers(claims, cfg)
    )
    return findings, provider_peer_findings(claims, cfg)
