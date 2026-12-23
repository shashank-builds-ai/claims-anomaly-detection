"""Procedure/diagnosis catalogue (CPT-like and ICD-10-like codes).

Amounts and minutes are plausible synthetic values chosen for the demo,
not a real fee schedule.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Procedure:
    code: str
    description: str
    specialties: tuple[str, ...]
    base_allowed: float      # typical allowed amount per unit, USD
    minutes_per_unit: int    # typical clinician time, for impossible-day math
    em_level: int | None = None  # 1..5 for evaluation & management codes


# E/M office-visit levels: the upcoding detector compares a provider's
# level mix against same-specialty peers.
EM_CODES = {
    1: Procedure("99211", "Office visit, level 1", ("family_medicine", "internal_medicine"), 25.0, 10, 1),
    2: Procedure("99212", "Office visit, level 2", ("family_medicine", "internal_medicine"), 55.0, 20, 2),
    3: Procedure("99213", "Office visit, level 3", ("family_medicine", "internal_medicine"), 90.0, 30, 3),
    4: Procedure("99214", "Office visit, level 4", ("family_medicine", "internal_medicine"), 135.0, 40, 4),
    5: Procedure("99215", "Office visit, level 5", ("family_medicine", "internal_medicine"), 185.0, 55, 5),
}

OTHER_PROCEDURES = [
    Procedure("93000", "ECG, complete with interpretation", ("cardiology", "internal_medicine"), 45.0, 15),
    Procedure("93306", "Echocardiogram, complete", ("cardiology",), 220.0, 45),
    Procedure("93015", "Cardiovascular stress test", ("cardiology",), 180.0, 40),
    Procedure("80053", "Comprehensive metabolic panel", ("laboratory", "internal_medicine", "family_medicine"), 35.0, 5),
    Procedure("85025", "Complete blood count with differential", ("laboratory",), 28.0, 5),
    Procedure("83036", "Hemoglobin A1c", ("laboratory", "family_medicine", "internal_medicine"), 22.0, 5),
    Procedure("36415", "Venipuncture", ("laboratory", "family_medicine", "internal_medicine"), 8.0, 5),
    Procedure("71046", "Chest X-ray, 2 views", ("radiology",), 65.0, 15),
    Procedure("73721", "MRI joint, lower extremity", ("radiology",), 420.0, 45),
    Procedure("90837", "Psychotherapy, 60 minutes", ("behavioral_health",), 150.0, 60),
    Procedure("90834", "Psychotherapy, 45 minutes", ("behavioral_health",), 110.0, 45),
    Procedure("97110", "Therapeutic exercises, per 15 min", ("physical_therapy",), 32.0, 15),
    Procedure("97140", "Manual therapy, per 15 min", ("physical_therapy",), 30.0, 15),
    Procedure("90471", "Immunization administration", ("family_medicine", "internal_medicine"), 25.0, 10),
]

# Component codes that are legitimately billed alone sometimes, but billing
# several of them for one encounter instead of the comprehensive code is the
# classic unbundling pattern.
UNBUNDLING_GROUPS: dict[str, list[Procedure]] = {
    "80053": [  # comprehensive metabolic panel
        Procedure("82947", "Glucose, quantitative", ("laboratory",), 12.0, 5),
        Procedure("82565", "Creatinine", ("laboratory",), 11.0, 5),
        Procedure("84132", "Potassium", ("laboratory",), 10.0, 5),
        Procedure("84295", "Sodium", ("laboratory",), 10.0, 5),
        Procedure("84520", "Urea nitrogen (BUN)", ("laboratory",), 11.0, 5),
    ],
    "85025": [  # CBC with differential
        Procedure("85027", "Complete blood count, automated", ("laboratory",), 16.0, 5),
        Procedure("85004", "Automated differential WBC count", ("laboratory",), 9.0, 5),
        Procedure("85018", "Hemoglobin", ("laboratory",), 8.0, 5),
    ],
    "93000": [  # ECG complete
        Procedure("93005", "ECG tracing only", ("cardiology",), 28.0, 10),
        Procedure("93010", "ECG interpretation only", ("cardiology",), 24.0, 10),
    ],
}

ALL_PROCEDURES: dict[str, Procedure] = {p.code: p for p in [*EM_CODES.values(), *OTHER_PROCEDURES]}
for _components in UNBUNDLING_GROUPS.values():
    for _p in _components:
        ALL_PROCEDURES[_p.code] = _p

COMPONENT_TO_COMPREHENSIVE: dict[str, str] = {
    comp.code: comprehensive
    for comprehensive, comps in UNBUNDLING_GROUPS.items()
    for comp in comps
}

SPECIALTIES = (
    "family_medicine", "internal_medicine", "cardiology", "laboratory",
    "radiology", "behavioral_health", "physical_therapy",
)

# ICD-10-like diagnosis codes by specialty (synthetic pairing only).
DIAGNOSES: dict[str, tuple[str, ...]] = {
    "family_medicine": ("Z00.00", "J06.9", "I10", "E11.9", "M54.50"),
    "internal_medicine": ("I10", "E11.9", "E78.5", "J44.9", "N18.3"),
    "cardiology": ("I25.10", "I48.91", "I50.9", "R07.9", "I10"),
    "laboratory": ("E11.9", "E78.5", "D64.9", "N18.3", "Z13.1"),
    "radiology": ("R07.9", "M25.561", "J18.9", "R91.1"),
    "behavioral_health": ("F32.1", "F41.1", "F43.10", "F90.0"),
    "physical_therapy": ("M54.50", "M25.561", "S83.511A", "M75.41"),
}


def procedure(code: str) -> Procedure:
    return ALL_PROCEDURES[code]


def em_level(code: str) -> int | None:
    p = ALL_PROCEDURES.get(code)
    return p.em_level if p else None


def minutes_for(code: str, units: int) -> int:
    p = ALL_PROCEDURES.get(code)
    return (p.minutes_per_unit if p else 15) * units
