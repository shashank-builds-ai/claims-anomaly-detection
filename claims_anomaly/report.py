"""Markdown / JSON rendering of cases and evaluation metrics."""
from __future__ import annotations

import json

from .metrics import TypeMetrics, overall
from .models import Case


def metrics_markdown(metrics: dict[str, TypeMetrics]) -> str:
    lines = [
        "| Anomaly type | Planted | Flagged | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in [*metrics.values(), overall(metrics)]:
        name = f"**{m.anomaly_type}**" if m.anomaly_type == "overall" else m.anomaly_type
        lines.append(
            f"| {name} | {m.planted} | {m.flagged} | {m.true_positives} | "
            f"{m.false_positives} | {m.false_negatives} | {m.precision:.3f} | "
            f"{m.recall:.3f} | {m.f1:.3f} |"
        )
    return "\n".join(lines)


def cases_markdown(cases: list[Case], top: int = 10, examples_per_case: int = 2) -> str:
    lines = [
        "| Rank | Provider | Specialty | Score | Severity | Flagged / total | Est. exposure | Reason codes |",
        "| ---: | --- | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for rank, case in enumerate(cases[:top], 1):
        lines.append(
            f"| {rank} | {case.provider_id} | {case.specialty} | {case.score:.1f} | "
            f"{case.severity} | {case.flagged_claims} / {case.total_claims} | "
            f"${case.estimated_exposure:,.2f} | {', '.join(case.reason_codes)} |"
        )
    lines.append("")
    lines.append("### Example evidence (top cases)")
    for case in cases[:top]:
        lines.append(f"\n**{case.provider_id}** ({case.specialty}, score {case.score:.1f})")
        for pf in case.provider_findings[:1]:
            lines.append(f"- `{pf.reason_code}` — {pf.detail}")
        seen_codes: set[str] = set()
        shown = 0
        for f in case.findings:
            if f.reason_code in seen_codes or shown >= examples_per_case:
                continue
            seen_codes.add(f.reason_code)
            shown += 1
            lines.append(f"- `{f.reason_code}` claim {f.claim_id} — {f.detail}")
    return "\n".join(lines)


def report_json(cases: list[Case], metrics: dict[str, TypeMetrics],
                n_claims: int, n_providers: int) -> str:
    payload = {
        "synthetic_data": True,
        "claims": n_claims,
        "providers": n_providers,
        "metrics": {
            name: {
                "planted": m.planted, "flagged": m.flagged,
                "true_positives": m.true_positives,
                "false_positives": m.false_positives,
                "false_negatives": m.false_negatives,
                "precision": round(m.precision, 4), "recall": round(m.recall, 4),
                "f1": round(m.f1, 4),
            }
            for name, m in {**metrics, "overall": overall(metrics)}.items()
        },
        "cases": [
            {
                "provider_id": c.provider_id, "specialty": c.specialty,
                "score": c.score, "severity": c.severity,
                "flagged_claims": c.flagged_claims, "total_claims": c.total_claims,
                "estimated_exposure": c.estimated_exposure,
                "reason_codes": c.reason_codes,
            }
            for c in cases
        ],
    }
    return json.dumps(payload, indent=2)
