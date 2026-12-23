"""CLI: `demo` runs the full pipeline on seeded synthetic claims."""
from __future__ import annotations

import argparse
import sys

from .detectors import run_all_detectors
from .generator import GeneratorConfig, generate
from .metrics import evaluate
from .report import cases_markdown, metrics_markdown, report_json
from .scoring import build_cases


def run_demo(seed: int = 42, top: int = 10, fmt: str = "markdown") -> str:
    dataset = generate(GeneratorConfig(seed=seed))
    findings, provider_findings = run_all_detectors(dataset.claims)
    cases = build_cases(dataset.claims, findings, provider_findings)
    metrics = evaluate(dataset.claims, findings)

    if fmt == "json":
        return report_json(cases, metrics, len(dataset.claims), len(dataset.providers))

    flagged_claims = len({f.claim_id for f in findings})
    total_exposure = sum(c.estimated_exposure for c in cases)
    return "\n".join([
        "# Claims Anomaly Detection — synthetic demo",
        "",
        "> Synthetic data only: fictional patients/providers, planted anomalies. "
        "No real PHI or claims.",
        "",
        f"- Claims analysed: **{len(dataset.claims):,}** across "
        f"**{len(dataset.providers)}** providers",
        f"- Claims flagged: **{flagged_claims:,}**; provider cases opened: **{len(cases)}**",
        f"- Total estimated exposure: **${total_exposure:,.2f}**",
        "",
        "## Detector performance vs planted labels (synthetic)",
        "",
        metrics_markdown(metrics),
        "",
        "## Top investigator cases",
        "",
        cases_markdown(cases, top=top),
        "",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="claims-anomaly",
                                     description="Healthcare claims anomaly detection (synthetic demo).")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate synthetic claims, run detectors, print report.")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--top", type=int, default=10, help="Cases to show.")
    demo.add_argument("--format", choices=("markdown", "json"), default="markdown")
    demo.add_argument("--out", help="Write report to this file instead of stdout.")
    args = parser.parse_args(argv)

    if args.command == "demo":
        output = run_demo(seed=args.seed, top=args.top, fmt=args.format)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(output + "\n")
            print(f"Wrote {args.out}", file=sys.stderr)
        else:
            print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
