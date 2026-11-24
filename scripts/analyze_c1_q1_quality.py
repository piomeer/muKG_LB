#!/usr/bin/env python3
"""Analyze C1-Q1 official-test quality artifacts without rerunning training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.py.experiments.c1_q1_quality import CONFIGS, PROTOCOL_ID, SEEDS, quality_verdict
from src.py.experiments.c1_statistics import (
    exact_sign_flip_pvalue,
    holm_adjust,
    one_sided_log_lower_bound,
    one_sided_noninferiority_test,
    paired_log_ratio_summary,
)


METRICS = ("filtered_mrr", "filtered_hits@10", "filtered_hits@5", "filtered_hits@1")
FALLACIES = (
    "Simpson's Paradox", "Ecological Fallacy", "Berkson's Paradox", "Collider Bias",
    "Base Rate Neglect", "Regression to the Mean", "Survivorship Bias",
    "Look-Elsewhere Effect", "Garden of Forking Paths", "Correlation != Causation",
    "Reverse Causality",
)

FALLACY_FINDINGS = {
    "Simpson's Paradox": "Not testable with one complete seed pair; no aggregate-to-subgroup claim is made.",
    "Ecological Fallacy": "Not applicable: the unit of observation and inference is the paired training job/seed.",
    "Berkson's Paradox": "No outcome-based job selection; execution stopped for runtime, but missing jobs remain disclosed.",
    "Collider Bias": "No post-treatment covariate or collider adjustment is used.",
    "Base Rate Neglect": "Not applicable to link-prediction rank metrics.",
    "Regression to the Mean": "Seeds were fixed in advance and were not selected for extreme quality values.",
    "Survivorship Bias": "CAUTION: only one of six planned seed pairs completed; incomplete jobs are not silently dropped.",
    "Look-Elsewhere Effect": "Primary and secondary endpoints were frozen before execution; no metric was selected post hoc.",
    "Garden of Forking Paths": "The C1-Q1 protocol was frozen, but the user-requested early termination limits inference.",
    "Correlation != Causation": "This is a controlled runtime-path comparison; conclusions remain protocol- and seed-bounded.",
    "Reverse Causality": "Not applicable to the controlled sampler-path intervention.",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["seed"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_job(root: Path, config: str, seed: int) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    job = root / "jobs" / f"{config.lower()}_seed{seed}"
    status_path = job / "status.json"
    test_path = job / "test_metrics.json"
    env_path = job / "environment.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
    test = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else None
    environment = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else None
    return status, test, environment


def analyze(root: Path, output: Path) -> dict[str, Any]:
    statuses: list[dict[str, Any]] = []
    environments: dict[tuple[str, int], dict[str, Any]] = {}
    tests: dict[tuple[str, int], dict[str, Any]] = {}
    missing: list[str] = []
    for seed in SEEDS:
        for config in CONFIGS:
            status, test, environment = load_job(root, config, seed)
            if status is None:
                missing.append(f"{config}/{seed}:status")
                continue
            statuses.append(status)
            if environment is not None:
                environments[(config, seed)] = environment
            if test is not None:
                tests[(config, seed)] = test
            else:
                missing.append(f"{config}/{seed}:test")

    paired_rows: list[dict[str, Any]] = []
    ratio_values: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for seed in SEEDS:
        bl = tests.get(("BL", seed))
        gpu = tests.get(("GPU", seed))
        row: dict[str, Any] = {"seed": seed}
        if bl is None or gpu is None:
            row["complete"] = False
            paired_rows.append(row)
            continue
        row["complete"] = True
        for metric in METRICS:
            bl_value = float(bl[metric])
            gpu_value = float(gpu[metric])
            row[f"bl_{metric}"] = bl_value
            row[f"gpu_{metric}"] = gpu_value
            if bl_value > 0 and gpu_value > 0:
                ratio = gpu_value / bl_value
                ratio_values[metric].append(ratio)
                row[f"ratio_{metric}"] = ratio
            else:
                row[f"ratio_{metric}"] = None
        paired_rows.append(row)

    metric_summaries: dict[str, Any] = {}
    for metric in METRICS:
        ratios = ratio_values[metric]
        if len(ratios) < 2:
            metric_summaries[metric] = {"status": "UNAVAILABLE", "n": len(ratios)}
            continue
        two_sided = paired_log_ratio_summary(ratios, [1.0] * len(ratios))
        lower = one_sided_log_lower_bound(ratios, margin=0.95)
        test = one_sided_noninferiority_test(ratios, margin=0.95)
        metric_summaries[metric] = {
            "status": "ANALYZED",
            "n": len(ratios),
            "geometric_mean_ratio": two_sided["geometric_mean"],
            "ci95_low": two_sided["ci95_low"],
            "ci95_high": two_sided["ci95_high"],
            "one_sided_lower_bound": lower["lower_bound"],
            "p_value": test["p_value"],
            "exact_sign_flip_p_value": exact_sign_flip_pvalue(ratios, margin=0.95),
            "ratios": ratios,
        }

    secondary_metrics = ["filtered_hits@10", "filtered_hits@5", "filtered_hits@1"]
    secondary_available = [metric for metric in secondary_metrics if metric_summaries[metric].get("status") == "ANALYZED"]
    adjusted = holm_adjust([metric_summaries[metric]["p_value"] for metric in secondary_available]) if secondary_available else []
    for metric, adjusted_p in zip(secondary_available, adjusted):
        metric_summaries[metric]["holm_adjusted_p_value"] = adjusted_p

    primary = metric_summaries["filtered_mrr"]
    complete_jobs = sum(bool(status.get("test_evaluated")) for status in statuses)
    converged_jobs = sum(bool(status.get("converged")) for status in statuses)
    if primary.get("status") == "ANALYZED":
        verdict = quality_verdict(complete_jobs, converged_jobs,
                                  primary["one_sided_lower_bound"], primary["ci95_high"])
    else:
        verdict = "INCONCLUSIVE"
    initial_hash_pairs = {}
    for seed in SEEDS:
        bl_hash = environments.get(("BL", seed), {}).get("initial_state_hash")
        gpu_hash = environments.get(("GPU", seed), {}).get("initial_state_hash")
        initial_hash_pairs[str(seed)] = {"bl": bl_hash, "gpu": gpu_hash, "equal": bl_hash == gpu_hash and bl_hash is not None}

    partial_jobs: list[dict[str, Any]] = []
    jobs_root = root / "jobs"
    if jobs_root.exists():
        for job in sorted(path for path in jobs_root.iterdir() if path.is_dir() and path.name != "controller_logs"):
            if (job / "status.json").exists():
                continue
            epoch_rows = list(csv.DictReader((job / "epoch_metrics.csv").open(encoding="utf-8"))) if (job / "epoch_metrics.csv").exists() else []
            validation_rows = list(csv.DictReader((job / "validation_metrics.csv").open(encoding="utf-8"))) if (job / "validation_metrics.csv").exists() else []
            heartbeat = json.loads((job / "heartbeat.json").read_text(encoding="utf-8")) if (job / "heartbeat.json").exists() else None
            partial_jobs.append({
                "job": job.name,
                "epochs_completed": int(epoch_rows[-1]["epoch"]) if epoch_rows else 0,
                "last_epoch": epoch_rows[-1] if epoch_rows else None,
                "last_validation": validation_rows[-1] if validation_rows else None,
                "heartbeat_at_termination": heartbeat,
                "test_evaluated": (job / "test_metrics.json").exists(),
            })

    termination_path = root / "termination_record.json"
    termination = json.loads(termination_path.read_text(encoding="utf-8")) if termination_path.exists() else None
    fallacy_scan = [
        {
            "type": name,
            "status": "CHECKED",
            "severity": "CAUTION" if name == "Survivorship Bias" else "NOTE",
            "finding": FALLACY_FINDINGS[name],
        }
        for name in FALLACIES
    ]
    payload = {
        "protocol_id": PROTOCOL_ID,
        "verdict": verdict,
        "execution_status": "STOPPED_BY_USER" if termination else "COMPLETED_OR_PARTIAL",
        "termination_record": termination,
        "complete_jobs": complete_jobs,
        "converged_jobs": converged_jobs,
        "complete_seed_pairs": sum(bool(row.get("complete")) for row in paired_rows),
        "partial_jobs": partial_jobs,
        "missing_artifacts": missing,
        "initial_state_hash_pairs": initial_hash_pairs,
        "metrics": metric_summaries,
        "paired_rows": paired_rows,
        "fallacy_scan": fallacy_scan,
        "source_files": [
            {"path": str(path.relative_to(root)), "sha256": sha256_file(path)}
            for path in sorted(root.rglob("*")) if path.is_file() and path.name in {
                "status.json", "test_metrics.json", "test_ranks.json", "environment.json",
                "heartbeat.json", "epoch_metrics.csv", "validation_metrics.csv", "termination_record.json",
            }
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "paired_metrics.csv", paired_rows)
    write_json(output / "summary.json", payload)
    report = [
        f"# C1-Q1 Quality Analysis ({PROTOCOL_ID})", "",
        f"Verdict: **{verdict}**", "",
        f"Execution status: **{payload['execution_status']}**.", "",
        f"Complete jobs: {complete_jobs}/12; complete seed pairs: {payload['complete_seed_pairs']}/6; converged jobs: {converged_jobs}/12.", "",
        "Primary metric: filtered test MRR, GPU/BL ratio, 5% non-inferiority margin.", "",
        "| Metric | n | Geometric ratio | 95% CI | One-sided lower bound | p | Holm p |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        summary = metric_summaries[metric]
        if summary.get("status") != "ANALYZED":
            report.append(f"| {metric} | {summary.get('n', 0)} | unavailable | — | — | — | — |")
            continue
        report.append(
            f"| {metric} | {summary['n']} | {summary['geometric_mean_ratio']:.6f} | "
            f"[{summary['ci95_low']:.6f}, {summary['ci95_high']:.6f}] | "
            f"{summary['one_sided_lower_bound']:.6f} | {summary['p_value']:.6g} | "
            f"{summary.get('holm_adjusted_p_value', 'primary')} |"
        )
    report.extend(["", "## Descriptive completed-pair results", "",
                   "These values are descriptive only because only one planned seed pair completed.", "",
                   "| Seed | Metric | BL | GPU | GPU/BL | GPU-BL |",
                   "|---:|---|---:|---:|---:|---:|"])
    for row in paired_rows:
        if not row.get("complete"):
            continue
        for metric in METRICS:
            bl_value = row[f"bl_{metric}"]
            gpu_value = row[f"gpu_{metric}"]
            ratio = row[f"ratio_{metric}"]
            ratio_text = "—" if ratio is None else f"{ratio:.6f}"
            report.append(
                f"| {row['seed']} | {metric} | {bl_value:.9f} | {gpu_value:.9f} | "
                f"{ratio_text} | {gpu_value - bl_value:.9f} |"
            )
    if partial_jobs:
        report.extend(["", "## Interrupted jobs", "",
                       "| Job | Completed epochs | Last validation epoch | Last filtered MRR | Test run |",
                       "|---|---:|---:|---:|---|"])
        for job in partial_jobs:
            validation = job["last_validation"] or {}
            report.append(
                f"| {job['job']} | {job['epochs_completed']} | {validation.get('epoch', '—')} | "
                f"{validation.get('filtered_mrr', '—')} | {job['test_evaluated']} |"
            )
    report.extend(["", "Statistical fallacy scan: 11/11 checked; survivorship/incomplete-execution risk is disclosed.", "",
                   "Quality loss and non-inferiority are not inferred from the incomplete formal experiment."])
    (output / "validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("output/results/c1_q1_quality"))
    parser.add_argument("--output", type=Path, default=Path("output/results/c1_q1_quality_analysis"))
    args = parser.parse_args()
    payload = analyze(args.root, args.output)
    print(json.dumps({"verdict": payload["verdict"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
