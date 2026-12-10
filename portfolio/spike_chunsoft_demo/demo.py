#!/usr/bin/env python3
"""Self-contained runnable demo for muKG GPU-parallel negative sampling (formal_v1).

Runs on any PC with PyTorch + NumPy (auto-detects CUDA GPU; falls back to CPU).
No external dataset downloads, no TensorFlow/SciPy, and no custom CUDA kernels.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import random
import sys
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.py.experiments.formal_v1 import core, data  # noqa: E402
from src.py.experiments.formal_v1.mechanism_sampling import PolicySampler  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device option: {requested}")


def build_synthetic_kg(seed: int, n_entities: int = 300, n_relations: int = 12) -> dict:
    """Build a deterministic, translation-structured synthetic KG (train/valid disjoint)."""
    rng = random.Random(seed)
    # 15 groups x 20 entities = 300 entities; each relation shifts within the group.
    group_size = 20
    if n_entities % group_size != 0:
        raise ValueError("n_entities must be divisible by group_size=20")
    n_groups = n_entities // group_size

    all_triples: list[tuple[int, int, int]] = []
    for g in range(n_groups):
        base = g * group_size
        for local_h in range(group_size):
            h = base + local_h
            for r in range(n_relations):
                step = (r % (group_size - 1)) + 1
                t = base + ((local_h + step) % group_size)
                all_triples.append((h, r, t))

    rng.shuffle(all_triples)
    train_count = 1200
    valid_count = 120
    train = all_triples[:train_count]
    valid = all_triples[train_count : train_count + valid_count]

    assert len(train) == len(set(train)) == train_count
    assert len(valid) == len(set(valid)) == valid_count
    assert set(train).isdisjoint(set(valid))

    return {
        "entities": n_entities,
        "relations": n_relations,
        "train": train,
        "valid": valid,
    }


def verify_sampling_invariants(dataset: dict, device: torch.device, seed: int) -> dict:
    """Stage 1: Verify collision filtering, direction layout, and uniqueness."""
    known = set(dataset["train"])
    batch_list = dataset["train"][:32]
    batch = torch.tensor(batch_list, dtype=torch.long)
    neg_k = 32
    n_ent = dataset["entities"]
    n_rel = dataset["relations"]

    results: dict[str, dict] = {}

    # Baseline A: upstream CPU sampler
    seed_all(seed)
    cpu_sampler = core.CPUSampler(n_ent, neg_k, known)
    out_a = cpu_sampler.generate(batch)
    _check_common_invariants("A (CPUSampler)", out_a, batch, known, neg_k, n_ent)
    results["A"] = {
        "shape": list(out_a.shape),
        "known_collisions": 0,
        "original_pos_leaks": 0,
        "direction_rule": "upstream per-retry binomial(0.5)",
    }

    # Proposed / Ablation PolicySampler variants
    for group in ("M00", "M10", "M11"):
        sampler = PolicySampler(
            n_ent,
            n_rel,
            neg_k,
            known,
            group=group,
            seed=seed,
            device=device,
            max_rounds=64,
            observe=True,
        )
        out = sampler.generate(batch).cpu()
        _check_common_invariants(group, out, batch, known, neg_k, n_ent)

        head_counts = [
            sum(1 for row in negs if row[0] != pos[0])
            for pos, negs in zip(batch.tolist(), out.tolist())
        ]
        if group == "M00":
            assert all(c == neg_k // 2 for c in head_counts), "M00 must be 50/50 head/tail"
            dir_desc = f"50/50 split ({neg_k // 2} head + {neg_k // 2} tail)"
        else:
            assert all(c in (0, neg_k) for c in head_counts), f"{group} must be single-direction per row"
            n_head_rows = sum(1 for c in head_counts if c == neg_k)
            dir_desc = f"100% single-direction/row ({n_head_rows}/{len(batch)} head rows)"

        unique_counts = [len({tuple(r) for r in negs}) for negs in out.tolist()]
        if group == "M11":
            assert all(u == neg_k for u in unique_counts), "M11 must have K distinct negatives per row"

        obs = sampler.last_observation or {}
        rounds = len(obs.get("rounds", []))
        proposals = int(obs.get("proposals_drawn", 0))
        results[group] = {
            "shape": list(out.shape),
            "known_collisions": 0,
            "original_pos_leaks": 0,
            "direction_rule": dir_desc,
            "min_unique_per_row": min(unique_counts),
            "max_unique_per_row": max(unique_counts),
            "rejection_rounds": rounds,
            "proposals_drawn": proposals,
        }

    return results


def _check_common_invariants(
    name: str,
    out: torch.Tensor,
    batch: torch.Tensor,
    known: set[tuple[int, int, int]],
    neg_k: int,
    n_ent: int,
) -> None:
    assert out.shape == (len(batch), neg_k, 3), f"{name}: unexpected shape {out.shape}"
    for pos, negs in zip(batch.tolist(), out.tolist()):
        pos_t = tuple(pos)
        for row in negs:
            row_t = tuple(row)
            assert row_t != pos_t, f"{name}: leaked original positive {pos_t}"
            assert row_t not in known, f"{name}: leaked known triple {row_t}"
            assert row[1] == pos[1], f"{name}: relation changed"
            assert 0 <= row[0] < n_ent and 0 <= row[2] < n_ent, f"{name}: entity out of range"


def benchmark_sampling(
    dataset: dict,
    device: torch.device,
    seed: int,
    repeats: int,
) -> dict:
    """Stage 2: Measure median per-batch negative sampling latency."""
    known = set(dataset["train"])
    batch = torch.tensor(dataset["train"][:256], dtype=torch.long)
    neg_k = 64
    n_ent = dataset["entities"]
    n_rel = dataset["relations"]

    samplers = [
        ("A (CPUSampler, upstream)", core.CPUSampler(n_ent, neg_k, known), True),
        (
            f"M10 (PolicySampler, {device.type.upper()})",
            PolicySampler(n_ent, n_rel, neg_k, known, "M10", seed, device=device),
            False,
        ),
        (
            f"M11 (PolicySampler+Unique, {device.type.upper()})",
            PolicySampler(n_ent, n_rel, neg_k, known, "M11", seed, device=device),
            False,
        ),
    ]

    timings: list[dict] = []
    baseline_ms = None
    for label, sampler, is_cpu_loop in samplers:
        # Warmup
        _ = sampler.generate(batch)
        if not is_cpu_loop:
            sync_device(device)

        samples_ms: list[float] = []
        for _ in range(repeats):
            if not is_cpu_loop:
                sync_device(device)
            t0 = time.perf_counter()
            out = sampler.generate(batch)
            if is_cpu_loop and device.type == "cuda":
                _ = out.to(device)
            if not is_cpu_loop:
                sync_device(device)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

        med_ms = float(np.median(samples_ms))
        if baseline_ms is None:
            baseline_ms = med_ms
        speedup = baseline_ms / med_ms if med_ms > 0 else 0.0
        timings.append(
            {
                "label": label,
                "median_ms": med_ms,
                "min_ms": float(min(samples_ms)),
                "max_ms": float(max(samples_ms)),
                "speedup_vs_A": speedup,
            }
        )

    return {
        "batch_size": len(batch),
        "negatives_per_pos": neg_k,
        "repeats": repeats,
        "rows": timings,
    }


def timed_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler,
    batch: torch.Tensor,
    adv: float,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Single training step mirroring formal_v1/runtime.py::step without SciPy dependency."""
    sync_device(device)
    t_begin = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    t0 = time.perf_counter()
    negative = sampler.generate(batch)
    sync_device(device)
    t1 = time.perf_counter()

    negative = negative.to(device)
    positive = batch.to(device)
    sync_device(device)
    t2 = time.perf_counter()

    ph, pr, pt = positive.unbind(-1)
    nh, nr, nt = negative.unbind(-1)
    pos_score = model(ph, pr, pt)[:, None]
    neg_score = model(nh, nr, nt)
    loss = core.adversarial_loss(pos_score, neg_score, adv)
    sync_device(device)
    t3 = time.perf_counter()

    loss.backward()
    sync_device(device)
    t4 = time.perf_counter()

    optimizer.step()
    sync_device(device)
    t5 = time.perf_counter()

    return float(loss.detach().cpu()), {
        "sampling_ms": (t1 - t0) * 1000.0,
        "transfer_ms": (t2 - t1) * 1000.0,
        "forward_loss_ms": (t3 - t2) * 1000.0,
        "backward_ms": (t4 - t3) * 1000.0,
        "optimizer_ms": (t5 - t4) * 1000.0,
        "total_step_ms": (t5 - t_begin) * 1000.0,
    }


def train_and_evaluate(
    dataset: dict,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict:
    """Stage 3: Train TransE from identical initial weights with A vs M10."""
    dim = 64
    margin = 6.0
    adv = 2.0
    lr = 0.005
    batch_size = 256
    neg_k = 32
    known_train = set(dataset["train"])
    known_eval = set(dataset["train"]) | set(dataset["valid"])

    # Capture identical initial weights
    seed_all(seed)
    template_model = core.TransE(dataset["entities"], dataset["relations"], dim=dim, margin=margin)
    init_state = {k: v.detach().clone() for k, v in template_model.state_dict().items()}

    # Baseline untrained evaluation
    template_model.to(device)
    init_eval = core.evaluate(
        template_model,
        dataset["valid"],
        known_eval,
        dataset["entities"],
        device=device,
        query_chunk=64,
        entity_chunk=300,
    )
    del template_model

    runs: dict[str, dict] = {}
    for group_key, label in (("A", "A (CPUSampler baseline)"), ("M10", f"M10 (PolicySampler {device.type.upper()})")):
        seed_all(seed)
        model = core.TransE(dataset["entities"], dataset["relations"], dim=dim, margin=margin).to(device)
        model.load_state_dict({k: v.clone() for k, v in init_state.items()})
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        if group_key == "A":
            sampler = core.CPUSampler(dataset["entities"], neg_k, known_train)
        else:
            sampler = PolicySampler(
                dataset["entities"],
                dataset["relations"],
                neg_k,
                known_train,
                group="M10",
                seed=seed,
                device=device,
            )

        epoch_losses: list[float] = []
        step_timings: list[dict[str, float]] = []
        t_train_start = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            steps = 0
            for batch in data.batches(dataset["train"], batch_size, seed, epoch):
                loss_val, parts = timed_step(model, optimizer, sampler, batch, adv, device)
                loss_sum += loss_val
                steps += 1
                if epoch > 1:  # exclude epoch 1 warmup from step timing average
                    step_timings.append(parts)
            epoch_losses.append(loss_sum / max(1, steps))

        sync_device(device)
        train_seconds = time.perf_counter() - t_train_start

        final_eval = core.evaluate(
            model,
            dataset["valid"],
            known_eval,
            dataset["entities"],
            device=device,
            query_chunk=64,
            entity_chunk=300,
        )

        mean_parts = {}
        if step_timings:
            for key in step_timings[0]:
                mean_parts[key] = float(np.mean([row[key] for row in step_timings]))

        runs[group_key] = {
            "label": label,
            "epochs": epochs,
            "train_seconds": train_seconds,
            "initial_loss": epoch_losses[0],
            "final_loss": epoch_losses[-1],
            "final_eval": {
                "overall": final_eval["overall"],
                "head": final_eval["head"],
                "tail": final_eval["tail"],
            },
            "mean_step_ms": mean_parts,
        }

    return {
        "config": {
            "dim": dim,
            "margin": margin,
            "adv": adv,
            "lr": lr,
            "batch_size": batch_size,
            "negatives": neg_k,
            "epochs": epochs,
        },
        "untrained_eval": {
            "overall": init_eval["overall"],
            "head": init_eval["head"],
            "tail": init_eval["tail"],
        },
        "runs": runs,
    }


def run_unit_tests() -> dict:
    """Optionally execute the bundled formal_v1 sampling unit tests."""
    test_dir = ROOT / "tests"
    if not (test_dir / "test_mechanism_sampling.py").exists():
        return {"executed": False, "reason": "tests/test_mechanism_sampling.py not found"}
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(test_dir), pattern="test_mechanism_sampling.py")
    buf = io.StringIO()
    runner = unittest.TextTestRunner(stream=buf, verbosity=2)
    with redirect_stdout(buf):
        result = runner.run(suite)
    return {
        "executed": True,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
        "log": buf.getvalue(),
    }


def print_summary(
    device: torch.device,
    dataset: dict,
    stage1: dict,
    stage2: dict,
    stage3: dict,
    unit_res: dict | None,
    total_sec: float,
    summary_path: Path,
) -> None:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "N/A (CPU mode)"
    print("=" * 72)
    print("muKG GPU Negative Sampling Demo (formal_v1 / Research Portfolio)")
    print("Note: Research program (KGE training acceleration), NOT a game.")
    print("=" * 72)
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Device       : {device} ({gpu_name})")
    print(
        f"Synthetic KG : entities={dataset['entities']}, relations={dataset['relations']}, "
        f"train={len(dataset['train'])}, valid={len(dataset['valid'])}"
    )

    print("\n[Stage 1] Sampling Invariant & Correctness Verification (K=32, B=32)")
    for key in ("A", "M00", "M10", "M11"):
        row = stage1[key]
        extra = ""
        if "rejection_rounds" in row:
            extra = (
                f" | unique={row['min_unique_per_row']}-{row['max_unique_per_row']}/32"
                f" | rounds={row['rejection_rounds']}"
            )
        print(
            f"  PASS {key:<3} | shape={tuple(row['shape'])} | collisions=0 | pos_leak=0 | "
            f"{row['direction_rule']}{extra}"
        )

    print(
        f"\n[Stage 2] Sampling Latency Microbenchmark "
        f"(batch={stage2['batch_size']}, K={stage2['negatives_per_pos']}, repeats={stage2['repeats']})"
    )
    print(f"  {'Sampler':<44} {'Median (ms)':>12} {'Speedup vs A':>14}")
    print("  " + "-" * 70)
    for row in stage2["rows"]:
        print(f"  {row['label']:<44} {row['median_ms']:>12.3f} {row['speedup_vs_A']:>13.2f}x")
    if device.type == "cpu":
        print(
            "  * CPU mode note: Demonstrates vectorized tensor sampling vs Python per-triple loop.\n"
            "    Full thesis GPU speedup (8.44x full-epoch on RTX 3070 / FB15k-237) requires CUDA."
        )

    print(
        f"\n[Stage 3] End-to-End TransE Training & Filtered Evaluation "
        f"(dim={stage3['config']['dim']}, epochs={stage3['config']['epochs']})"
    )
    base_ov = stage3["untrained_eval"]["overall"]
    print(
        f"  Untrained Baseline (Epoch 0) : "
        f"MRR={base_ov['mrr']:.4f} | Hits@1={base_ov['hits@1']:.4f} | Hits@10={base_ov['hits@10']:.4f}"
    )
    print(
        f"  {'Path':<34} {'Time(s)':>8} {'Loss 1->N':>16} "
        f"{'MRR':>8} {'H@1':>8} {'H@10':>8}"
    )
    print("  " + "-" * 86)
    for key in ("A", "M10"):
        r = stage3["runs"][key]
        ov = r["final_eval"]["overall"]
        loss_str = f"{r['initial_loss']:.1f}->{r['final_loss']:.1f}"
        print(
            f"  {r['label']:<34} {r['train_seconds']:>8.2f} {loss_str:>16} "
            f"{ov['mrr']:>8.4f} {ov['hits@1']:>8.4f} {ov['hits@10']:>8.4f}"
        )

    print("\n  Mean Step Breakdown (ms, excluding Epoch 1 warmup):")
    for key in ("A", "M10"):
        p = stage3["runs"][key]["mean_step_ms"]
        if p:
            print(
                f"    {key:<3}: sampling={p['sampling_ms']:.3f} | transfer={p['transfer_ms']:.3f} | "
                f"fwd={p['forward_loss_ms']:.3f} | bwd={p['backward_ms']:.3f} | "
                f"opt={p['optimizer_ms']:.3f} | total={p['total_step_ms']:.3f}"
            )

    if unit_res is not None:
        print("\n[Optional] Unit Tests (tests/test_mechanism_sampling.py)")
        if unit_res.get("executed"):
            status = "PASS" if unit_res["passed"] else "FAIL"
            print(
                f"  {status}: ran {unit_res['tests_run']} tests "
                f"(failures={unit_res['failures']}, errors={unit_res['errors']})"
            )
        else:
            print(f"  SKIP: {unit_res.get('reason')}")

    print(f"\nTotal demo elapsed: {total_sec:.2f}s")
    print(f"Saved JSON summary: {summary_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Runnable demo for muKG formal_v1 negative sampling.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="demo_output")
    parser.add_argument("--quick", action="store_true", help="Shorter 10-epoch run for fast smoke check.")
    parser.add_argument("--run-tests", action="store_true", help="Also run test_mechanism_sampling.py.")
    parser.add_argument("--no-pause", action="store_true", help="Ignored helper flag for Windows launcher.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    epochs = 10 if args.quick else args.epochs
    repeats = 3 if args.quick else 5
    if epochs <= 0:
        raise ValueError("--epochs must be positive")

    device = resolve_device(args.device)
    dataset = build_synthetic_kg(args.seed)

    stage1 = verify_sampling_invariants(dataset, device, args.seed)
    stage2 = benchmark_sampling(dataset, device, args.seed, repeats=repeats)
    stage3 = train_and_evaluate(dataset, device, epochs=epochs, seed=args.seed)
    unit_res = run_unit_tests() if args.run_tests else None

    total_sec = time.perf_counter() - t_all
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "demo_summary.json"
    payload = {
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "synthetic_kg": {
            "entities": dataset["entities"],
            "relations": dataset["relations"],
            "train_triples": len(dataset["train"]),
            "valid_triples": len(dataset["valid"]),
        },
        "stage1_invariants": stage1,
        "stage2_benchmark": stage2,
        "stage3_training": stage3,
        "unit_tests": unit_res,
        "total_seconds": total_sec,
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print_summary(device, dataset, stage1, stage2, stage3, unit_res, total_sec, summary_path)

    if unit_res is not None and unit_res.get("executed") and not unit_res.get("passed"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
