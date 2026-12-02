"""C1-Q1 quality protocol: paired BL/GPU training and official evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from src.py.evaluation.filtered_link_prediction import evaluate_filtered
from src.py.load.gpu_sampler import GPUNegativeSampler
from src.py.experiments.c1_r1_combined_rerun import (
    SimpleTransE,
    load_cost_table,
    make_provider,
    original_cpu_neg_sampling,
    seed_everything,
)


DATA_DIR = REPO / "src/py/data/FB15K237"
PROTOCOL_ID = "C1-Q1-v1.0"
CONFIGS = ("BL", "GPU")
SEEDS = tuple(range(42, 48))
SMOKE_SEEDS = (42, 43)
N_ENTITIES = 14541
N_RELATIONS = 237
BATCH_SIZE = 5000
NEG_NUM = 150
DIM = 400
LR = 0.001
MAX_EPOCHS = 100
VALIDATION_START = 10
VALIDATION_EVERY = 5
PATIENCE = 4
MIN_EPOCHS_FOR_EARLY_STOP = 30
MIN_DELTA = 1e-4


def quality_verdict(
    complete_jobs: int,
    converged_jobs: int,
    primary_lower_bound: float,
    primary_upper_bound: float,
) -> str:
    if complete_jobs != 12 or converged_jobs != 12:
        return "INCONCLUSIVE"
    if primary_lower_bound >= 0.95:
        return "NON_INFERIOR"
    if primary_upper_bound < 0.95:
        return "QUALITY_LOSS_DETECTED"
    return "INCONCLUSIVE"


def read_triples(path: Path) -> list[tuple[int, int, int]]:
    with path.open("r", encoding="utf-8") as handle:
        declared = int(handle.readline().strip())
        # OpenKE order is head, tail, relation; the runtime uses head, relation, tail.
        rows = [tuple(map(int, line.split())) for line in handle if line.strip()]
    if len(rows) != declared:
        raise RuntimeError(f"{path}: declared {declared}, found {len(rows)}")
    return [(head, relation, tail) for head, tail, relation in rows]


def load_dataset() -> dict[str, Any]:
    train = read_triples(DATA_DIR / "train2id.txt")
    valid = read_triples(DATA_DIR / "valid2id.txt")
    test = read_triples(DATA_DIR / "test2id.txt")
    if (len(train), len(valid), len(test)) != (272115, 17535, 20466):
        raise RuntimeError("official FB15k-237 split sizes do not match protocol")
    all_known = set(train) | set(valid) | set(test)
    return {
        "train": train,
        "valid": valid,
        "test": test,
        "all_known": all_known,
        "counts": {"train": len(train), "valid": len(valid), "test": len(test)},
        "paths": {
            name: str((DATA_DIR / f"{name}2id.txt").relative_to(REPO))
            for name in ("train", "valid", "test")
        },
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def append_csv(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})


def environment_manifest(dataset: dict[str, Any], config: str, seed: int) -> dict[str, Any]:
    source_files = [
        DATA_DIR / "train2id.txt", DATA_DIR / "valid2id.txt", DATA_DIR / "test2id.txt",
        REPO / "src/py/load/gpu_sampler.py", Path(__file__).resolve(),
    ]
    return {
        "protocol_id": PROTOCOL_ID,
        "config": config,
        "seed": seed,
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dataset": dataset["counts"],
        "source_hashes": {
            str(path.relative_to(REPO)): sha256_file(path) for path in source_files
        },
    }


def training_step(
    config: str,
    batch: list[tuple[int, int, int]],
    model: SimpleTransE,
    optimizer: torch.optim.Optimizer,
    sampler: GPUNegativeSampler | None,
    train_triples: set[tuple[int, int, int]],
) -> torch.Tensor:
    optimizer.zero_grad()
    if config == "GPU":
        if sampler is None:
            raise RuntimeError("GPU config requires a sampler")
        neg_h, neg_t = sampler.generate(batch)
    else:
        neg_h, neg_t = original_cpu_neg_sampling(batch, train_triples, N_ENTITIES)
        neg_h = neg_h.cuda()
        neg_t = neg_t.cuda()
    pos_h = torch.tensor([row[0] for row in batch], dtype=torch.long, device="cuda")
    pos_r = torch.tensor([row[1] for row in batch], dtype=torch.long, device="cuda")
    pos_t = torch.tensor([row[2] for row in batch], dtype=torch.long, device="cuda")
    pos_scores = model(pos_h, pos_r, pos_t)
    neg_scores = model(neg_h, pos_r.repeat_interleave(NEG_NUM), neg_t)
    loss = torch.mean(torch.clamp(
        pos_scores[:, None] - neg_scores.view(-1, NEG_NUM) + 1.0,
        min=0,
    ))
    loss.backward()
    optimizer.step()
    return loss.detach()


def _write_heartbeat(path: Path, **values: Any) -> None:
    payload = {"timestamp": time.time(), **values}
    write_json(path, payload)


def run_job(root: Path, config: str, seed: int, *, smoke: bool = False) -> dict[str, Any]:
    if config not in CONFIGS:
        raise ValueError(f"unknown config: {config}")
    job_root = root / ("smoke" if smoke else "jobs") / f"{config.lower()}_seed{seed}"
    if job_root.exists():
        raise FileExistsError(f"refusing to overwrite existing job: {job_root}")
    job_root.mkdir(parents=True)
    dataset = load_dataset()
    if not torch.cuda.is_available():
        raise RuntimeError("C1-Q1 requires CUDA")
    seed_everything(seed)
    model = SimpleTransE(N_ENTITIES, N_RELATIONS, dim=DIM).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    initial_hash = state_hash(model)
    sampler = GPUNegativeSampler(N_ENTITIES, NEG_NUM) if config == "GPU" else None
    cost_table = load_cost_table(N_ENTITIES)
    provider = make_provider(cost_table)
    train_set = set(dataset["train"])
    all_known = dataset["all_known"]
    environment = environment_manifest(dataset, config, seed)
    environment.update({"initial_state_hash": initial_hash, "smoke": smoke})
    write_json(job_root / "environment.json", environment)
    epoch_fields = ["epoch", "avg_loss", "loss_finite", "epoch_time_s", "n_batches"]
    validation_fields = ["epoch", "filtered_mrr", "filtered_hits@1", "filtered_hits@5", "filtered_hits@10"]
    best_mrr = float("-inf")
    best_epoch: int | None = None
    no_improvement = 0
    converged = False
    epochs = 5 if smoke else MAX_EPOCHS
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        start = time.perf_counter()
        for batch in provider.iterate(dataset["train"]):
            loss = training_step(config, batch, model, optimizer, sampler, train_set)
            value = float(loss.cpu())
            losses.append(value)
            if not np.isfinite(value):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        epoch_time = time.perf_counter() - start
        append_csv(job_root / "epoch_metrics.csv", epoch_fields, {
            "epoch": epoch, "avg_loss": float(np.mean(losses)),
            "loss_finite": True, "epoch_time_s": epoch_time,
            "n_batches": len(losses),
        })
        should_validate = (smoke and epoch == 5) or (
            not smoke and epoch >= VALIDATION_START and epoch % VALIDATION_EVERY == 0
        )
        if should_validate:
            validation = evaluate_filtered(
                model, dataset["valid"], all_known, N_ENTITIES,
                device="cuda", query_batch_size=16, entity_chunk_size=1024,
            )
            append_csv(job_root / "validation_metrics.csv", validation_fields, {
                "epoch": epoch,
                **{field: validation[field] for field in validation_fields[1:]},
            })
            current = float(validation["filtered_mrr"])
            if best_epoch is None or current - best_mrr >= MIN_DELTA:
                best_mrr = current
                best_epoch = epoch
                no_improvement = 0
                torch.save({"model": model.state_dict(), "epoch": epoch}, job_root / "best.pt")
            else:
                no_improvement += 1
            if not smoke and epoch >= MIN_EPOCHS_FOR_EARLY_STOP and no_improvement >= PATIENCE:
                converged = True
                _write_heartbeat(job_root / "heartbeat.json", status="early_stop", epoch=epoch)
                break
        _write_heartbeat(job_root / "heartbeat.json", status="running", epoch=epoch)

    if not smoke and best_epoch is None:
        # This is only reachable if the validation schedule is changed; keep
        # the artifact explicit rather than silently testing an arbitrary epoch.
        raise RuntimeError("formal job produced no validation checkpoint")
    if not smoke and not converged and epoch < MAX_EPOCHS:
        converged = True
    test_metrics: dict[str, Any] | None = None
    if not smoke and best_epoch is not None:
        checkpoint = torch.load(job_root / "best.pt", map_location="cuda")
        model.load_state_dict(checkpoint["model"])
        test_result = evaluate_filtered(
            model, dataset["test"], all_known, N_ENTITIES,
            device="cuda", query_batch_size=16, entity_chunk_size=1024,
            return_ranks=True,
        )
        test_metrics = {key: value for key, value in test_result.items() if not key.endswith("ranks_tail") and not key.endswith("ranks_head")}
        write_json(job_root / "test_metrics.json", test_metrics)
        write_json(job_root / "test_ranks.json", {
            key: value for key, value in test_result.items() if key.endswith("ranks_tail") or key.endswith("ranks_head")
        })
    status = {
        "protocol_id": PROTOCOL_ID,
        "config": config,
        "seed": seed,
        "smoke": smoke,
        "epochs_completed": epoch,
        "best_epoch": best_epoch,
        "best_validation_mrr": None if best_epoch is None else best_mrr,
        "converged": converged if not smoke else None,
        "test_evaluated": test_metrics is not None,
        "initial_state_hash": initial_hash,
    }
    write_json(job_root / "status.json", status)
    _write_heartbeat(job_root / "heartbeat.json", status="complete", epoch=epoch)
    del optimizer, model, sampler
    torch.cuda.empty_cache()
    return status


def preflight(root: Path) -> dict[str, Any]:
    if root.exists():
        raise FileExistsError(f"refusing to overwrite preflight root: {root}")
    root.mkdir(parents=True)
    dataset = load_dataset()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    batch = next(iter(make_provider(load_cost_table(N_ENTITIES)).iterate(dataset["train"])))
    total_vram = torch.cuda.get_device_properties(0).total_memory
    checks = []
    for config in CONFIGS:
        seed_everything(42)
        model = SimpleTransE(N_ENTITIES, N_RELATIONS, dim=DIM).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        sampler = GPUNegativeSampler(N_ENTITIES, NEG_NUM) if config == "GPU" else None
        torch.cuda.reset_peak_memory_stats()
        loss = training_step(config, batch, model, optimizer, sampler, set(dataset["train"]))
        torch.cuda.synchronize()
        reserved = torch.cuda.max_memory_reserved()
        checks.append({
            "config": config,
            "loss_finite": bool(torch.isfinite(loss).item()),
            "peak_reserved_bytes": reserved,
            "peak_reserved_fraction": reserved / total_vram,
            "passed": bool(torch.isfinite(loss).item() and reserved < 0.9 * total_vram),
        })
        del model, optimizer, sampler, loss
        torch.cuda.empty_cache()
    result = {
        "protocol_id": PROTOCOL_ID,
        "dataset_counts": dataset["counts"],
        "gpu": torch.cuda.get_device_name(0),
        "checks": checks,
        "all_passed": all(row["passed"] for row in checks),
    }
    write_json(root / "result.json", result)
    if not result["all_passed"]:
        raise RuntimeError("C1-Q1 preflight failed")
    return result


def run_suite(root: Path, *, smoke: bool, timeout_s: int) -> dict[str, Any]:
    if root.exists():
        raise FileExistsError(f"refusing to overwrite suite root: {root}")
    root.mkdir(parents=True)
    seeds = SMOKE_SEEDS if smoke else SEEDS
    order = []
    for seed in seeds:
        order.extend(("BL", "GPU") if seed % 2 == 0 else ("GPU", "BL"))
    statuses = []
    for index, config in enumerate(order):
        seed = seeds[index // 2]
        label = f"{config.lower()}_seed{seed}"
        logs = root / ("smoke" if smoke else "jobs") / "controller_logs"
        logs.mkdir(parents=True, exist_ok=True)
        stdout_path = logs / f"{label}.stdout.log"
        stderr_path = logs / f"{label}.stderr.log"
        command = [sys.executable, str(Path(__file__).resolve()), "job",
                   "--root", str(root), "--config", config, "--seed", str(seed)]
        if smoke:
            command.append("--smoke")
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(command, cwd=REPO, stdout=stdout, stderr=stderr,
                                       timeout=timeout_s)
        if completed.returncode != 0:
            raise RuntimeError(f"{label} failed; inspect {stderr_path}")
        status_path = root / "jobs" / label / "status.json"
        if smoke:
            status_path = root / "smoke" / label / "status.json"
        statuses.append(json.loads(status_path.read_text(encoding="utf-8")))
    result = {"protocol_id": PROTOCOL_ID, "smoke": smoke, "statuses": statuses}
    write_json(root / ("smoke_summary.json" if smoke else "suite_summary.json"), result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight")
    pre.add_argument("--root", type=Path, default=Path("output/results/c1_q1_quality/preflight"))
    job = sub.add_parser("job")
    job.add_argument("--root", type=Path, default=Path("output/results/c1_q1_quality"))
    job.add_argument("--config", choices=CONFIGS, required=True)
    job.add_argument("--seed", type=int, required=True)
    job.add_argument("--smoke", action="store_true")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--root", type=Path, default=Path("output/results/c1_q1_quality_smoke"))
    smoke.add_argument("--timeout-s", type=int, default=21600)
    run = sub.add_parser("run")
    run.add_argument("--root", type=Path, default=Path("output/results/c1_q1_quality"))
    run.add_argument("--timeout-s", type=int, default=21600)
    args = parser.parse_args()
    if args.command == "preflight":
        print(json.dumps(preflight(args.root), indent=2))
    elif args.command == "job":
        print(json.dumps(run_job(args.root, args.config, args.seed, smoke=args.smoke), indent=2))
    elif args.command == "smoke":
        print(json.dumps(run_suite(args.root, smoke=True, timeout_s=args.timeout_s), indent=2))
    else:
        print(json.dumps(run_suite(args.root, smoke=False, timeout_s=args.timeout_s), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
