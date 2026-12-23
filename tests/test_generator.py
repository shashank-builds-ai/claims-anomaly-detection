import pytest

from claims_anomaly.codes import ALL_PROCEDURES, em_level
from claims_anomaly.generator import GeneratorConfig, generate
from claims_anomaly.models import ANOMALY_TYPES, Claim


def test_deterministic_for_seed():
    a = generate(GeneratorConfig(seed=7, n_providers=14, days=30))
    b = generate(GeneratorConfig(seed=7, n_providers=14, days=30))
    assert [c.claim_id for c in a.claims] == [c.claim_id for c in b.claims]
    assert [c.allowed_amount for c in a.claims] == [c.allowed_amount for c in b.claims]


def test_different_seed_differs():
    a = generate(GeneratorConfig(seed=1, n_providers=14, days=30))
    b = generate(GeneratorConfig(seed=2, n_providers=14, days=30))
    assert [c.allowed_amount for c in a.claims] != [c.allowed_amount for c in b.claims]


def test_all_anomaly_types_planted(dataset):
    counts = dataset.label_counts()
    assert set(counts) == set(ANOMALY_TYPES)
    assert all(v > 50 for v in counts.values())


def test_claim_ids_unique(dataset):
    ids = [c.claim_id for c in dataset.claims]
    assert len(ids) == len(set(ids))


def test_synthetic_identifiers_only(dataset):
    assert all(c.patient_id.startswith("PAT-") for c in dataset.claims)
    assert all(c.provider_id.startswith("PRV-") for c in dataset.claims)


def test_codes_known_and_amounts_sane(dataset):
    for c in dataset.claims:
        assert c.procedure_code in ALL_PROCEDURES
        assert c.allowed_amount > 0
        assert c.billed_amount >= c.allowed_amount
        assert c.units >= 1


def test_upcoding_providers_bill_more_level5(dataset):
    def level5_share(provider_id):
        em = [c for c in dataset.claims
              if c.provider_id == provider_id and em_level(c.procedure_code)]
        return sum(1 for c in em if em_level(c.procedure_code) == 5) / len(em)

    honest = [p.provider_id for p in dataset.providers
              if p.specialty in ("family_medicine", "internal_medicine")
              and p.provider_id not in dataset.upcoding_providers]
    assert min(level5_share(p) for p in dataset.upcoding_providers) > 0.4
    assert max(level5_share(p) for p in honest) < 0.3


def test_planted_duplicates_match_an_original(dataset):
    by_key = {}
    for c in dataset.claims:
        key = (c.patient_id, c.provider_id, c.procedure_code, c.service_date,
               c.units, c.billed_amount, c.allowed_amount)
        by_key.setdefault(key, []).append(c)
    dupes = [c for c in dataset.claims if c.planted_anomaly == "duplicate"]
    assert dupes
    for d in dupes:
        key = (d.patient_id, d.provider_id, d.procedure_code, d.service_date,
               d.units, d.billed_amount, d.allowed_amount)
        assert len(by_key[key]) >= 2


def test_zero_anomaly_config_plants_nothing():
    cfg = GeneratorConfig(seed=3, n_providers=14, days=30, n_upcoding_providers=0,
                          n_duplicates=0, n_impossible_days=0,
                          n_unbundling_encounters=0, n_amount_outliers=0)
    assert generate(cfg).label_counts() == {}


def test_claim_validation():
    with pytest.raises(ValueError):
        Claim("C1", "PAT-1", "PRV-1", "family_medicine", "99213", "I10",
              __import__("datetime").date(2026, 1, 1), 0, 100.0, 50.0)
    with pytest.raises(ValueError):
        Claim("C1", "PAT-1", "PRV-1", "family_medicine", "99213", "I10",
              __import__("datetime").date(2026, 1, 1), 1, 100.0, 50.0,
              planted_anomaly="bogus")
