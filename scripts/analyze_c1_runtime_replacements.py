#!/usr/bin/env python3
"""Recompute replacement component/step estimates from frozen C1-R1 traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Iterable
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.py.experiments.c1_statistics import paired_log_ratio_summary


PROTOCOL = "C1-R1-v1.1"
SEEDS = tuple(range(42, 48))
CONFIGS = ("BL", "GPU")
FULL_BATCH_SIZE = 5000
EXPECTED_EPOCHS = 5
EXPECTED_FULL_BATCHES = 53


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_replacement(bl: Iterable[float], gpu: Iterable[float], *, unit: str) -> dict[str, object]:
    """Summarize paired BL/GPU observations using a log-scale CI."""
    bl_values = [float(value) for value in bl]
    gpu_values = [float(value) for value in gpu]
    summary = paired_log_ratio_summary(bl_values, gpu_values)
    summary.update({
        "unit": unit,
        "bl_mean": statistics.mean(bl_values),
        "gpu_mean": statistics.mean(gpu_values),
        "leave_one_out": [
            paired_log_ratio_summary(
                [value for i, value in enumerate(bl_values) if i != leave_out],
                [value for i, value in enumerate(gpu_values) if i != leave_out],
            )["geometric_mean"]
            for leave_out in range(len(bl_values))
        ],
    })
    summary["geometric_mean_ratio"] = summary.pop("geometric_mean")
    return summary


def _validate_epoch_rows(rows: list[dict[str, str]], config: str, seed: int) -> None:
    if len(rows) != EXPECTED_EPOCHS:
        raise AssertionError(f"throughput {config}/{seed}: expected 5 epochs")
    for row in rows:
        if row["protocol_id"] != PROTOCOL or row["pass_name"] != "throughput":
            raise AssertionError("throughput protocol/pass mismatch")
        if row["config"] != config or int(row["seed"]) != seed:
            raise AssertionError("throughput config/seed mismatch")
        if int(row["num_steps"]) != 54 or int(row["full_batch_count"]) != EXPECTED_FULL_BATCHES:
            raise AssertionError("throughput batch layout mismatch")
        if int(row["partial_batch_count"]) != 1 or int(row["partial_batch_size"]) != 2115:
            raise AssertionError("throughput partial batch mismatch")
        if row["loss_finite"].lower() != "true":
            raise AssertionError("throughput contains non-finite loss")


def _validate_trace_rows(rows: list[dict[str, str]], config: str, seed: int) -> list[dict[str, str]]:
    expected = EXPECTED_EPOCHS * 54
    if len(rows) != expected:
        raise AssertionError(f"trace {config}/{seed}: expected {expected} rows")
    selected = []
    for row in rows:
        if row["protocol_id"] != PROTOCOL or row["pass_name"] != "trace":
            raise AssertionError("trace protocol/pass mismatch")
        if row["config"] != config or int(row["seed"]) != seed:
            raise AssertionError("trace config/seed mismatch")
        fields = ["zero_grad_ns", "neg_time_ns", "positive_tensor_build_ns",
                  "forward_ns", "backward_ns", "optimizer_ns", "component_sum_ns",
                  "total_step_ns", "timing_residual_ns"]
        if any(int(row[field]) < 0 for field in fields):
            raise AssertionError("negative trace timing")
        component_sum = sum(int(row[field]) for field in fields[0:6])
        if component_sum != int(row["component_sum_ns"]):
            raise AssertionError("component sum mismatch")
        if int(row["batch_size_actual"]) == FULL_BATCH_SIZE and row["is_partial"].lower() == "false":
            selected.append(row)
    if len(selected) != EXPECTED_EPOCHS * EXPECTED_FULL_BATCHES:
        raise AssertionError("full-batch trace filter mismatch")
    return selected


def _throughput_path(root: Path, config: str, seed: int) -> Path:
    if seed == 45:
        retry = root / "reruns" / "throughput_seed45_attempt2" / "jobs" / f"throughput_{config}_seed45" / "per_epoch.csv"
        if not retry.exists():
            raise FileNotFoundError(retry)
        return retry
    return root / "jobs" / f"throughput_{config}_seed{seed}" / "per_epoch.csv"


def analyze(root: Path, output: Path) -> dict[str, object]:
    run_rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for config in CONFIGS:
            throughput_path = _throughput_path(root, config, seed)
            trace_path = root / "jobs" / f"trace_{config}_seed{seed}" / "per_step.csv"
            throughput = read_csv(throughput_path)
            trace = read_csv(trace_path)
            _validate_epoch_rows(throughput, config, seed)
            full_trace = _validate_trace_rows(trace, config, seed)
            epoch_mean_s = statistics.mean(int(row["epoch_time_ns"]) for row in throughput) / 1e9
            neg_mean_ms = statistics.mean(int(row["neg_time_ns"]) for row in full_trace) / 1e6
            step_mean_ms = statistics.mean(int(row["total_step_ns"]) for row in full_trace) / 1e6
            run_rows.append({
                "config": config, "seed": seed,
                "epoch_mean_s": epoch_mean_s,
                "full_neg_mean_ms": neg_mean_ms,
                "full_step_mean_ms": step_mean_ms,
            })
            for path in (throughput_path, trace_path):
                source_rows.append({
                    "path": str(path.relative_to(root)),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                })

    by_key = {(row["config"], row["seed"]): row for row in run_rows}
    paired_rows = []
    for seed in SEEDS:
        bl = by_key[("BL", seed)]
        gpu = by_key[("GPU", seed)]
        paired_rows.append({
            "seed": seed,
            "bl_epoch_s": bl["epoch_mean_s"], "gpu_epoch_s": gpu["epoch_mean_s"],
            "epoch_speedup": bl["epoch_mean_s"] / gpu["epoch_mean_s"],
            "bl_neg_ms": bl["full_neg_mean_ms"], "gpu_neg_ms": gpu["full_neg_mean_ms"],
            "neg_speedup": bl["full_neg_mean_ms"] / gpu["full_neg_mean_ms"],
            "bl_step_ms": bl["full_step_mean_ms"], "gpu_step_ms": gpu["full_step_mean_ms"],
            "step_speedup": bl["full_step_mean_ms"] / gpu["full_step_mean_ms"],
        })

    def column(name: str, config: str) -> list[float]:
        return [float(row[name]) for row in run_rows if row["config"] == config]

    summaries = {
        "negative_sampling": summarize_replacement(
            column("full_neg_mean_ms", "BL"), column("full_neg_mean_ms", "GPU"), unit="ms"
        ),
        "synchronized_step": summarize_replacement(
            column("full_step_mean_ms", "BL"), column("full_step_mean_ms", "GPU"), unit="ms"
        ),
        "epoch": summarize_replacement(
            column("epoch_mean_s", "BL"), column("epoch_mean_s", "GPU"), unit="s"
        ),
    }
    payload = {
        "protocol_id": PROTOCOL,
        "seeds": list(SEEDS),
        "estimands": {
            "negative_sampling": "mean synchronized neg_time_ns over 53 full batches x 5 epochs",
            "synchronized_step": "mean total_step_ns over 53 full batches x 5 epochs",
            "epoch": "mean epoch_time_ns over 5 epochs including final partial batch",
        },
        "run_rows": run_rows,
        "paired_rows": paired_rows,
        "summaries": summaries,
        "source_files": source_rows,
        "semantic_disclosure": "BL original CPU Bernoulli/global-collision; GPU tail-only batch-tail-filtered; no semantic equivalence claim",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "run_metrics.csv", ["config", "seed", "epoch_mean_s", "full_neg_mean_ms", "full_step_mean_ms"], run_rows)
    write_csv(output / "paired_metrics.csv", list(paired_rows[0]), paired_rows)
    write_json(output / "source_manifest.json", {"protocol_id": PROTOCOL, "source_files": source_rows})
    write_json(output / "summary.json", payload)
    report = [
        f"# C1 Runtime Replacement Audit ({PROTOCOL})", "",
        "The source artifacts are the frozen, unrounded C1-R1 throughput and trace passes.",
        "BL and GPU sampler semantics differ; these are declared runtime-path comparisons, not semantic equivalence tests.", "",
        "| Estimand | BL mean | GPU mean | Geometric paired ratio | 95% CI |", "|---|---:|---:|---:|---|",
    ]
    for label, summary in (("Negative Sampling (ms)", summaries["negative_sampling"]),
                           ("Synchronized full Step (ms)", summaries["synchronized_step"]),
                           ("End-to-end Epoch (s)", summaries["epoch"])):
        report.append(
            f"| {label} | {summary['bl_mean']:.9f} | {summary['gpu_mean']:.9f} | "
            f"{summary['geometric_mean_ratio']:.9f} | "
            f"[{summary['ci95_low']:.9f}, {summary['ci95_high']:.9f}] |"
        )
    report.extend(["", "The historical 198x and 8.5x figures are superseded because their CPU comparator was synthetic and non-equivalent.", ""])
    (output / "audit_report.md").write_text("\n".join(report), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("output/results/c1_r1_combined_rerun"))
    parser.add_argument("--output", type=Path, default=Path("output/results/c1_runtime_replacement_audit"))
    args = parser.parse_args()
    analyze(args.root, args.output)
    print(json.dumps({"status": "PASS", "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
