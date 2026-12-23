"""Healthcare claims fraud/waste/abuse anomaly detection on synthetic data.

Pure standard library. Detectors: upcoding vs peer E/M mix, duplicate
claims, impossible days, unbundling, amount outliers (robust z), and
provider peer-group z-scores — rolled into ranked investigator cases with
reason codes and estimated exposure.
"""
from .detectors import DetectorConfig, run_all_detectors
from .generator import GeneratorConfig, SyntheticDataset, generate
from .metrics import evaluate, overall
from .models import ANOMALY_TYPES, Case, Claim, Finding, Provider, ProviderFinding
from .scoring import build_cases, claim_score
from .workqueue import QueueItem, WorkQueue, add_business_days, build_work_queue

__all__ = [
    "QueueItem", "WorkQueue", "add_business_days", "build_work_queue", 
    "ANOMALY_TYPES", "Case", "Claim", "DetectorConfig", "Finding",
    "GeneratorConfig", "Provider", "ProviderFinding", "SyntheticDataset",
    "build_cases", "claim_score", "evaluate", "generate", "overall",
    "run_all_detectors",
]

__version__ = "0.1.0"
