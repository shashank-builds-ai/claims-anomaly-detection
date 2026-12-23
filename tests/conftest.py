from datetime import date

import pytest

from claims_anomaly.generator import GeneratorConfig, generate
from claims_anomaly.models import Claim

_counter = [0]


def make_claim(**overrides) -> Claim:
    _counter[0] += 1
    fields = dict(
        claim_id=f"CLM-T{_counter[0]:05d}",
        patient_id="PAT-000001",
        provider_id="PRV-001",
        specialty="family_medicine",
        procedure_code="99213",
        diagnosis_code="I10",
        service_date=date(2026, 2, 2),
        units=1,
        billed_amount=180.0,
        allowed_amount=90.0,
    )
    fields.update(overrides)
    return Claim(**fields)


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig(seed=42))
