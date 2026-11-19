#!/usr/bin/env python3
# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Benchmark System One decision models on synthetic, labeled fixtures.

Usage::

    export OPENVIKING_DECISION_BASE=http://127.0.0.1:<port>
    export OPENVIKING_DECISION_KEY=<systemone-api-key>
    python benchmark/decision/run_decision_bench.py \
        --models d3-lite-oQ8e,d3-mini-oQ8e,d3-flash-oQ8e

Fixtures are synthetic only. Real-traffic cases belong in an untracked copy.
The harness reports accuracy, confidence-gated coverage/accuracy, latency
p50/p95, and — for gate suites that carry ``action_label`` — precision on the
risky action (skip retrieval / skip rewrite / drop), the metric that matters
because a wrong skip silently drops context.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from openviking.models.jev import normalize_systemone_url

DEFAULT_MODELS = os.environ.get(
    "OPENVIKING_DECISION_MODELS", "d3-lite-oQ8e,d3-mini-oQ8e,d3-flash-oQ8e"
)
GATE = 0.9  # confidence gate for gated coverage/accuracy
FIXTURES = Path(__file__).parent / "fixtures" / "decisions.jsonl"


def load_fixtures(path: Path) -> list[dict[str, Any]]:
    cases = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def call(client: httpx.Client, url: str, model: str, state: Any, question: dict, timeout: float):
    body = {"model": model, "state": state, "questions": {"q": question}}
    started = time.monotonic()
    resp = client.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["answers"]["q"], time.monotonic() - started


def predict(answer: dict) -> tuple[Any, float]:
    """Return (prediction, confidence) for one System One answer."""
    kind = answer.get("type")
    if kind == "noul":
        probability = float(answer["noul"])
        return int(probability >= 0.5), max(probability, 1.0 - probability)
    if kind == "choice":
        probabilities = answer.get("probabilities", {})
        winner = max(probabilities, key=probabilities.get) if probabilities else None
        return winner, float(answer.get("confidence", max(probabilities.values(), default=0.0)))
    if kind == "score":
        return int(answer["score"]), float(answer.get("confidence", 0.0))
    raise ValueError(f"unknown answer type {kind!r}")


def evaluate_suite(cases, client, url, model, timeout):
    results = []
    for case in cases:
        try:
            answer, elapsed = call(client, url, model, case["state"], case["question"], timeout)
            prediction, confidence = predict(answer)
        except Exception:  # noqa: BLE001 - one bad case must not abort the suite
            results.append(
                {"correct": False, "confidence": 0.0, "elapsed": None, "action_hit": None}
            )
            continue
        leaf = prediction.split(".")[-1] if isinstance(prediction, str) else prediction
        correct = leaf == case["label"]
        action_hit = None
        if "action_label" in case:
            # Risky action = the label the gate acts on (e.g. 0 = skip/drop).
            acted = leaf == case["action_label"]
            honest = case["label"] == case["action_label"]
            action_hit = (acted, honest)
        results.append(
            {
                "correct": correct,
                "confidence": confidence,
                "elapsed": elapsed,
                "action_hit": action_hit,
            }
        )
    return results


def summarize(results):
    total = len(results)
    accuracy = sum(r["correct"] for r in results) / total
    confident = [r for r in results if r["confidence"] >= GATE]
    gated_acc = sum(r["correct"] for r in confident) / len(confident) if confident else 0.0
    # Failed cases have no latency; exclude them so they cannot skew percentiles.
    latencies = sorted(r["elapsed"] for r in results if r["elapsed"] is not None)
    if latencies:
        p50 = statistics.median(latencies)
        p95 = latencies[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)]
    else:
        p50 = p95 = None
    acted = [r["action_hit"] for r in results if r["action_hit"] is not None]
    action_precision = None
    if acted:
        true_positive = sum(1 for hit, honest in acted if hit and honest)
        predicted_positive = sum(1 for hit, _ in acted if hit)
        if predicted_positive:
            action_precision = true_positive / predicted_positive
    return {
        "accuracy": accuracy,
        "coverage": len(confident) / total,
        "gated_accuracy": gated_acc,
        "p50_ms": p50 * 1000 if p50 is not None else None,
        "p95_ms": p95 * 1000 if p95 is not None else None,
        "action_precision": action_precision,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=os.environ.get("OPENVIKING_DECISION_BASE"))
    parser.add_argument("--key", default=os.environ.get("OPENVIKING_DECISION_KEY"))
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--fixtures", default=str(FIXTURES))
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = parser.parse_args()

    if not args.base or not args.key:
        print("Set OPENVIKING_DECISION_BASE and OPENVIKING_DECISION_KEY.", file=sys.stderr)
        return 2

    # Reuse the production normalizer so a /v1 or full-endpoint base works too.
    url = normalize_systemone_url(args.base)
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}" if parts.netloc else args.base.rstrip("/")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cases = load_fixtures(Path(args.fixtures))
    suites = sorted({case["suite"] for case in cases})

    with httpx.Client(headers={"Authorization": f"Bearer {args.key}"}) as client:
        try:
            client.get(f"{root}/v1/models", timeout=5.0).raise_for_status()
        except Exception as exc:  # noqa: BLE001 - benchmark should skip cleanly
            print(f"Endpoint unavailable ({exc}); skipping benchmark.", file=sys.stderr)
            if args.json:
                print("{}")
            return 0

        report: dict[str, dict[str, dict[str, Any]]] = {}
        for model in models:
            report[model] = {}
            for suite in suites:
                suite_cases = [c for c in cases if c["suite"] == suite]
                results = evaluate_suite(suite_cases, client, url, model, args.timeout)
                report[model][suite] = summarize(results)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"{'model':22s} {'suite':16s} {'acc':>5s} {'gate':>5s} {'gAcc':>5s} "
        f"{'actP':>5s} {'p50':>7s} {'p95':>7s}"
    )
    for model, suites_report in report.items():
        for suite, metrics in suites_report.items():
            action = (
                "-" if metrics["action_precision"] is None else f"{metrics['action_precision']:.2f}"
            )
            p50 = "-" if metrics["p50_ms"] is None else f"{metrics['p50_ms']:.0f}ms"
            p95 = "-" if metrics["p95_ms"] is None else f"{metrics['p95_ms']:.0f}ms"
            print(
                f"{model:22s} {suite:16s} {metrics['accuracy']:5.2f} "
                f"{metrics['coverage']:5.2f} {metrics['gated_accuracy']:5.2f} "
                f"{action:>5s} {p50:>7s} {p95:>7s}"
            )
    print(
        "\nacc=accuracy, gate=confidence-gated coverage, gAcc=gated accuracy, "
        "actP=precision on the risky skip/drop action (higher is safer)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
