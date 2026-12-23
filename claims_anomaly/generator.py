"""Seeded synthetic claims generator with planted, labelled anomalies.

Every patient/provider is fictional. Normal claims follow plausible
distributions (E/M level mix, per-code allowed amounts, timed units);
anomalies of five known types are planted on top and labelled via
``Claim.planted_anomaly`` so detector precision/recall can be measured.
Detectors never read the label.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

from .codes import DIAGNOSES, EM_CODES, OTHER_PROCEDURES, SPECIALTIES, UNBUNDLING_GROUPS, procedure
from .models import Claim, Provider

# Typical E/M level mix for an honest peer group (levels 1..5).
EM_LEVEL_WEIGHTS = (0.05, 0.20, 0.45, 0.22, 0.08)
EM_SPECIALTIES = ("family_medicine", "internal_medicine")
TIMED_UNIT_CODES = ("97110", "97140")  # billed per 15-minute unit


@dataclass
class GeneratorConfig:
    seed: int = 42
    n_providers: int = 56
    days: int = 90
    start: date = date(2026, 1, 5)
    n_patients: int = 4000
    # Planted anomaly volumes
    n_upcoding_providers: int = 4
    upcode_probability: float = 0.65   # share of their E/M claims pushed to level 5
    n_duplicates: int = 120
    n_impossible_days: int = 10
    n_unbundling_encounters: int = 90
    n_amount_outliers: int = 110
    outlier_multiplier: tuple[float, float] = (4.0, 7.0)


@dataclass
class SyntheticDataset:
    claims: list[Claim]
    providers: list[Provider]
    upcoding_providers: list[str] = field(default_factory=list)

    def label_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.claims:
            if c.planted_anomaly:
                counts[c.planted_anomaly] = counts.get(c.planted_anomaly, 0) + 1
        return counts


def _amounts(rng: random.Random, base_allowed: float, units: int) -> tuple[float, float]:
    factor = min(1.35, max(0.65, rng.gauss(1.0, 0.09)))
    allowed = round(base_allowed * units * factor, 2)
    billed = round(allowed * rng.uniform(1.6, 2.3), 2)
    return billed, allowed


def generate(config: GeneratorConfig | None = None) -> SyntheticDataset:
    cfg = config or GeneratorConfig()
    rng = random.Random(cfg.seed)

    providers = [
        Provider(f"PRV-{i + 1:03d}", SPECIALTIES[i % len(SPECIALTIES)])
        for i in range(cfg.n_providers)
    ]
    em_providers = [p for p in providers if p.specialty in EM_SPECIALTIES]
    upcoders = {p.provider_id for p in rng.sample(em_providers, min(cfg.n_upcoding_providers, len(em_providers)))}

    claims: list[Claim] = []
    counter = 0

    def next_id() -> str:
        nonlocal counter
        counter += 1
        return f"CLM-{counter:06d}"

    def patient() -> str:
        return f"PAT-{rng.randrange(cfg.n_patients) + 1:06d}"

    def make(provider: Provider, code: str, day: date, units: int = 1,
             label: str | None = None, pat: str | None = None,
             multiplier: float = 1.0) -> Claim:
        billed, allowed = _amounts(rng, procedure(code).base_allowed, units)
        if multiplier != 1.0:
            billed, allowed = round(billed * multiplier, 2), round(allowed * multiplier, 2)
        return Claim(
            claim_id=next_id(), patient_id=pat or patient(),
            provider_id=provider.provider_id, specialty=provider.specialty,
            procedure_code=code, diagnosis_code=rng.choice(DIAGNOSES[provider.specialty]),
            service_date=day, units=units, billed_amount=billed,
            allowed_amount=allowed, planted_anomaly=label,
        )

    # ---- normal claims -------------------------------------------------
    # Track encounters that already carry a component code so honest billing
    # never accidentally creates an unbundling pattern (single component
    # codes are legitimate; several for one encounter are the pattern).
    component_encounters: set[tuple[str, str, date]] = set()
    components = [c for comps in UNBUNDLING_GROUPS.values() for c in comps]

    for provider in providers:
        own = [p for p in OTHER_PROCEDURES if provider.specialty in p.specialties]
        own_components = [c for c in components if provider.specialty in c.specialties]
        for offset in range(cfg.days):
            day = cfg.start + timedelta(days=offset)
            if day.weekday() >= 5:  # clinics mostly closed weekends
                continue
            for _ in range(rng.choices((1, 2, 3, 4), weights=(0.25, 0.35, 0.25, 0.15))[0]):
                roll = rng.random()
                if provider.specialty in EM_SPECIALTIES and roll < 0.62:
                    level = rng.choices((1, 2, 3, 4, 5), weights=EM_LEVEL_WEIGHTS)[0]
                    label = None
                    if provider.provider_id in upcoders and level < 5 and rng.random() < cfg.upcode_probability:
                        level, label = 5, "upcoding"
                    claims.append(make(provider, EM_CODES[level].code, day, label=label))
                elif own_components and roll > 0.94:
                    comp = rng.choice(own_components)
                    pat = patient()
                    key = (pat, provider.provider_id, day)
                    if key in component_encounters:
                        continue
                    component_encounters.add(key)
                    claims.append(make(provider, comp.code, day, pat=pat))
                elif own:
                    proc = rng.choice(own)
                    units = rng.choices((1, 2, 3, 4), weights=(0.4, 0.3, 0.2, 0.1))[0] \
                        if proc.code in TIMED_UNIT_CODES else 1
                    claims.append(make(provider, proc.code, day, units=units))

    normal_claims = list(claims)

    # ---- planted: duplicate claims (exact resubmission, new claim id) --
    for original in rng.sample(normal_claims, min(cfg.n_duplicates, len(normal_claims))):
        claims.append(replace(original, claim_id=next_id(), planted_anomaly="duplicate"))

    # ---- planted: impossible days --------------------------------------
    # A provider billing twenty 60-minute psychotherapy sessions in one day
    # = 20 hours of timed services. Distinct patients, same provider/date.
    for _ in range(cfg.n_impossible_days):
        provider = rng.choice(providers)
        day = cfg.start + timedelta(days=rng.randrange(cfg.days))
        for _ in range(20):
            claims.append(make(provider, "90837", day, label="impossible_day"))

    # ---- planted: unbundling -------------------------------------------
    groups = list(UNBUNDLING_GROUPS.items())
    for _ in range(cfg.n_unbundling_encounters):
        comprehensive, comps = rng.choice(groups)
        specialty = comps[0].specialties[0]
        candidates = [p for p in providers if p.specialty == specialty] or providers
        provider = rng.choice(candidates)
        day = cfg.start + timedelta(days=rng.randrange(cfg.days))
        pat = patient()
        for comp in rng.sample(comps, k=min(len(comps), rng.choice((2, 3, 3, 4)))):
            claims.append(Claim(
                claim_id=next_id(), patient_id=pat, provider_id=provider.provider_id,
                specialty=provider.specialty, procedure_code=comp.code,
                diagnosis_code=rng.choice(DIAGNOSES[provider.specialty]),
                service_date=day, units=1,
                billed_amount=round(comp.base_allowed * rng.uniform(1.6, 2.3), 2),
                allowed_amount=round(comp.base_allowed * rng.uniform(0.95, 1.15), 2),
                planted_anomaly="unbundling",
            ))

    # ---- planted: amount outliers --------------------------------------
    for _ in range(cfg.n_amount_outliers):
        provider = rng.choice(providers)
        own = [p for p in OTHER_PROCEDURES if provider.specialty in p.specialties]
        if provider.specialty in EM_SPECIALTIES and rng.random() < 0.5:
            code = EM_CODES[rng.choice((3, 4))].code
        elif own:
            code = rng.choice(own).code
        else:
            continue
        day = cfg.start + timedelta(days=rng.randrange(cfg.days))
        claims.append(make(provider, code, day, label="amount_outlier",
                           multiplier=rng.uniform(*cfg.outlier_multiplier)))

    rng.shuffle(claims)
    return SyntheticDataset(claims=claims, providers=providers,
                            upcoding_providers=sorted(upcoders))
