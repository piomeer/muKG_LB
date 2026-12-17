"""Timing-only benchmark for muKG DataLoader multi-process prefetching & hardware spec capture.

Intended to be executed on the remote lab RTX 3070 machine (read-only w.r.t. formal_v1 results):
    python -m src.py.experiments.formal_v1.bench_dataloader_workers

Outputs:
    output/results/dataloader_bench_v1/summary.json
    (and prints a copy-pasteable Markdown summary to stdout)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Allow direct script execution in addition to `python -m ...`
if __package__ in (None, ""):
    REPO_ROOT = Path(__file__).resolve().parents[4]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.py.experiments.formal_v1.core import CPUSampler, TransE, adversarial_loss
    from src.py.experiments.formal_v1.data import batches as iter_batches, load as load_data
    from src.py.experiments.formal_v1.mechanism_sampling import PolicySampler
else:
    from .core import CPUSampler, TransE, adversarial_loss
    from .data import batches as iter_batches, load as load_data
    from .mechanism_sampling import PolicySampler


def collect_system_info() -> dict:
    cpu_model = platform.processor() or "unknown"
    physical_cores = None
    logical_cores = os.cpu_count()
    ram_total_gib = None

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(errors="ignore")
        phys_ids = set()
        cur_phys = None
        cur_core = None
        for line in text.splitlines():
            if line.startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("physical id") and ":" in line:
                cur_phys = line.split(":", 1)[1].strip()
            elif line.startswith("core id") and ":" in line:
                cur_core = line.split(":", 1)[1].strip()
                if cur_phys is not None:
                    phys_ids.add((cur_phys, cur_core))
        if phys_ids:
            physical_cores = len(phys_ids)

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_total_gib = round(kb / (1024 * 1024), 2)
                break

    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info["name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_info["vram_mib"] = round(props.total_memory / (1024 * 1024))
        gpu_info["sm_count"] = props.multi_processor_count
        gpu_info["l2_cache_bytes"] = getattr(props, "L2_cache_size", None)
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
            gpu_info["nvidia_smi"] = out
        except Exception as exc:
            gpu_info["nvidia_smi"] = f"unavailable ({exc})"

    return {
        "os_platform": platform.platform(),
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "ram_total_gib": ram_total_gib,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "gpu": gpu_info,
    }


def _generate_neg_triples_fast(pos_batch, known_set, entities_list, neg_num, max_try=10):
    """Exact muKG generate_neg_triples_fast logic (direction per retry, random.sample, set diff)."""
    neg_batch = []
    for head, relation, tail in pos_batch:
        neg_triples = []
        nums_to_sample = neg_num
        for i in range(max_try):
            corrupt_head = np.random.binomial(1, 0.5)
            sampled = random.sample(entities_list, nums_to_sample)
            if corrupt_head:
                cand = {(h2, relation, tail) for h2 in sampled}
            else:
                cand = {(head, relation, t2) for t2 in sampled}
            if i == max_try - 1:
                neg_triples += list(cand)
                break
            filtered = list(cand - known_set)
            neg_triples += filtered
            if len(neg_triples) == neg_num:
                break
            nums_to_sample = neg_num - len(neg_triples)
        neg_batch.append(neg_triples)
    return neg_batch


class MuKGTrainDataset(Dataset):
    """Dataset wrapping muKG's CPU negative sampling in DataLoader collate_fn."""

    def __init__(self, triples, entities, neg_num, rebuild_set_per_batch=False, max_try=10):
        self.triples = list(triples)
        self.entities_list = list(range(entities))
        self.neg_num = neg_num
        self.rebuild_set_per_batch = rebuild_set_per_batch
        self.max_try = max_try
        self.known_set = None if rebuild_set_per_batch else set(self.triples)

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        return self.triples[idx]

    def collate_fn(self, data):
        known = set(self.triples) if self.rebuild_set_per_batch else self.known_set
        negs = _generate_neg_triples_fast(
            data, known, self.entities_list, self.neg_num, max_try=self.max_try
        )
        pos_tensor = torch.tensor(data, dtype=torch.long)
        neg_tensor = torch.tensor(negs, dtype=torch.long)
        return pos_tensor, neg_tensor


def _seed_worker(worker_id: int):
    base_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(base_seed)
    np.random.seed(base_seed)


def _train_step(model, optimizer, pos, neg, device, adv=2.0):
    pos = pos.to(device, non_blocking=True)
    neg = neg.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    pos_score = model(pos[:, 0], pos[:, 1], pos[:, 2])
    neg_score = model(neg[:, :, 0], neg[:, :, 1], neg[:, :, 2])
    loss = adversarial_loss(pos_score, neg_score, adv=adv)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def benchmark_dataloader(
    dataset_dict: dict,
    num_workers: int,
    batch_size: int,
    neg_num: int,
    warmup_epochs: int,
    timed_epochs: int,
    seed: int,
    rebuild_set_per_batch: bool,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    ds = MuKGTrainDataset(
        dataset_dict["train"],
        dataset_dict["entities"],
        neg_num,
        rebuild_set_per_batch=rebuild_set_per_batch,
    )
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=ds.collate_fn,
        drop_last=False,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
        generator=gen,
    )

    model = TransE(dataset_dict["entities"], dataset_dict["relations"], dim=250, margin=7.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    epoch_totals = []
    data_waits = []
    gpu_steps = []

    total_epochs = warmup_epochs + timed_epochs
    for ep in range(total_epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_start = time.perf_counter()
        data_wait = 0.0
        step_time = 0.0

        it = iter(loader)
        while True:
            t0 = time.perf_counter()
            try:
                pos, neg = next(it)
            except StopIteration:
                break
            t1 = time.perf_counter()
            data_wait += t1 - t0

            _train_step(model, optimizer, pos, neg, device, adv=2.0)
            t2 = time.perf_counter()
            step_time += t2 - t1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_elapsed = time.perf_counter() - ep_start

        if ep >= warmup_epochs:
            epoch_totals.append(ep_elapsed)
            data_waits.append(data_wait)
            gpu_steps.append(step_time)

    # Explicitly drop persistent workers before next run
    del loader

    return {
        "mode": "mukg_raw_collate" if rebuild_set_per_batch else "mukg_clean_set",
        "num_workers": num_workers,
        "warmup_epochs": warmup_epochs,
        "timed_epochs": timed_epochs,
        "epoch_total_s": epoch_totals,
        "epoch_total_mean_s": statistics.mean(epoch_totals),
        "epoch_total_std_s": statistics.stdev(epoch_totals) if len(epoch_totals) > 1 else 0.0,
        "data_wait_s": data_waits,
        "data_wait_mean_s": statistics.mean(data_waits),
        "data_wait_share_pct": 100.0 * statistics.mean(data_waits) / statistics.mean(epoch_totals),
        "host_submit_step_mean_s": statistics.mean(gpu_steps),
    }


def benchmark_proposed_gpu(
    dataset_dict: dict,
    batch_size: int,
    neg_num: int,
    warmup_epochs: int,
    timed_epochs: int,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    model = TransE(dataset_dict["entities"], dataset_dict["relations"], dim=250, margin=7.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    sampler = PolicySampler(
        dataset_dict["entities"],
        dataset_dict["relations"],
        neg_num,
        dataset_dict["train"],
        group="M10",
        seed=seed,
        device=str(device),
    )

    epoch_totals = []
    for ep in range(warmup_epochs + timed_epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_start = time.perf_counter()
        for pos in iter_batches(dataset_dict["train"], batch_size, seed, ep):
            pos_gpu = pos.to(device, non_blocking=True)
            neg_gpu = sampler.generate(pos_gpu)
            optimizer.zero_grad(set_to_none=True)
            pos_score = model(pos_gpu[:, 0], pos_gpu[:, 1], pos_gpu[:, 2])
            neg_score = model(neg_gpu[:, :, 0], neg_gpu[:, :, 1], neg_gpu[:, :, 2])
            loss = adversarial_loss(pos_score, neg_score, adv=2.0)
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ep_elapsed = time.perf_counter() - ep_start
        if ep >= warmup_epochs:
            epoch_totals.append(ep_elapsed)

    return {
        "mode": "proposed_M10_gpu",
        "warmup_epochs": warmup_epochs,
        "timed_epochs": timed_epochs,
        "epoch_total_s": epoch_totals,
        "epoch_total_mean_s": statistics.mean(epoch_totals),
        "epoch_total_std_s": statistics.stdev(epoch_totals) if len(epoch_totals) > 1 else 0.0,
    }


def observe_cpu_sampler_positive_mixing(dataset_dict: dict, batch_size: int, neg_num: int, seed: int = 501) -> dict:
    """Measure exact 1-epoch positive-level and slot-level head/tail mixing in CPUSampler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    sampler = CPUSampler(dataset_dict["entities"], neg_num, dataset_dict["train"], max_try=10)
    total_pos = 0
    mixed_pos = 0
    total_slots = 0
    head_slots = 0
    tail_slots = 0
    minority_slots = 0

    for pos in iter_batches(dataset_dict["train"], batch_size, seed, 0):
        neg = sampler.generate(pos)  # [B, K, 3]
        # Head corrupted if h' != h (and t' == t); tail corrupted if t' != t (and h' == h)
        # Note: original positive is filtered out unless final fallback triggers (0 times on FB15k-237)
        h_changed = neg[:, :, 0] != pos[:, None, 0]
        t_changed = neg[:, :, 2] != pos[:, None, 2]
        n_head = h_changed.sum(dim=1)
        n_tail = t_changed.sum(dim=1)
        is_mixed = (n_head > 0) & (n_tail > 0)

        total_pos += int(pos.shape[0])
        mixed_pos += int(is_mixed.sum().item())
        total_slots += int(pos.shape[0] * neg_num)
        head_slots += int(n_head.sum().item())
        tail_slots += int(n_tail.sum().item())
        minority_slots += int(torch.minimum(n_head, n_tail).sum().item())

    return {
        "seed": seed,
        "total_positives": total_pos,
        "mixed_positives": mixed_pos,
        "mixed_positive_pct": 100.0 * mixed_pos / total_pos,
        "total_slots": total_slots,
        "head_slots": head_slots,
        "tail_slots": tail_slots,
        "minority_direction_slots": minority_slots,
        "minority_direction_slot_pct": 100.0 * minority_slots / total_slots,
    }


def parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="Benchmark muKG DataLoader prefetching on lab GPU.")
    parser.add_argument("--data-dir", default="src/py/data/FB15K237")
    parser.add_argument("--out", default="output/results/dataloader_bench_v1/summary.json")
    parser.add_argument("--workers", default="0,2,4,8,10", help="Worker counts for clean-set DataLoader")
    parser.add_argument("--raw-workers", default="0,4,10", help="Worker counts for raw per-batch set rebuild")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--negatives", type=int, default=150)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=501)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sys_info = collect_system_info()
    dataset = load_data(args.data_dir, include_test=False)

    results = {
        "timestamp_unix": time.time(),
        "config": {
            "data_dir": args.data_dir,
            "batch_size": args.batch_size,
            "negatives": args.negatives,
            "dim": 250,
            "margin": 7.0,
            "adv": 2.0,
            "lr": 0.0005,
            "warmup_epochs": args.warmup,
            "timed_epochs": args.epochs,
            "torch_threads": args.threads,
            "seed": args.seed,
            "device": str(device),
        },
        "system_info": sys_info,
        "dataloader_clean_set": [],
        "dataloader_raw_collate": [],
        "proposed_gpu": None,
        "cpu_sampler_positive_mixing": None,
    }

    print("=== System Info ===")
    print(json.dumps(sys_info, indent=2, ensure_ascii=False))

    for w in parse_int_list(args.workers):
        print(f"\n[clean-set] Benchmarking DataLoader num_workers={w} ...")
        res = benchmark_dataloader(
            dataset, w, args.batch_size, args.negatives, args.warmup, args.epochs, args.seed, False, device
        )
        results["dataloader_clean_set"].append(res)
        print(
            f"  epoch_mean={res['epoch_total_mean_s']:.3f}s, "
            f"data_wait={res['data_wait_mean_s']:.3f}s ({res['data_wait_share_pct']:.1f}%)"
        )

    for w in parse_int_list(args.raw_workers):
        print(f"\n[raw-collate] Benchmarking DataLoader num_workers={w} ...")
        res = benchmark_dataloader(
            dataset, w, args.batch_size, args.negatives, args.warmup, args.epochs, args.seed, True, device
        )
        results["dataloader_raw_collate"].append(res)
        print(
            f"  epoch_mean={res['epoch_total_mean_s']:.3f}s, "
            f"data_wait={res['data_wait_mean_s']:.3f}s ({res['data_wait_share_pct']:.1f}%)"
        )

    if device.type == "cuda":
        print("\n[proposed-M10-GPU] Benchmarking PolicySampler ...")
        res_gpu = benchmark_proposed_gpu(
            dataset, args.batch_size, args.negatives, args.warmup, args.epochs, args.seed, device
        )
        results["proposed_gpu"] = res_gpu
        print(f"  epoch_mean={res_gpu['epoch_total_mean_s']:.3f}s")

    print("\n[CPUSampler 1-epoch positive-level mixing diagnostic] ...")
    mix = observe_cpu_sampler_positive_mixing(dataset, args.batch_size, args.negatives, seed=args.seed)
    results["cpu_sampler_positive_mixing"] = mix
    print(
        f"  mixed_positives={mix['mixed_positives']}/{mix['total_positives']} "
        f"({mix['mixed_positive_pct']:.2f}%), "
        f"minority_slots={mix['minority_direction_slots']}/{mix['total_slots']} "
        f"({mix['minority_direction_slot_pct']:.3f}%)"
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Markdown Summary (copy back to thesis workspace) ===")
    print(f"- CPU: {sys_info['cpu_model']} ({sys_info['physical_cores']}C/{sys_info['logical_cores']}T)")
    print(f"- RAM: {sys_info['ram_total_gib']} GiB | OS: {sys_info['os_platform']}")
    print(f"- GPU: {sys_info['gpu']} | PyTorch {sys_info['torch']} | CUDA {sys_info['cuda_runtime']}")
    gpu_mean = results["proposed_gpu"]["epoch_total_mean_s"] if results["proposed_gpu"] else None
    print("\n| Mode | num_workers | Epoch Mean (s) | Data Wait Mean (s) | Wait Share (%) | Speedup vs Proposed GPU |")
    print("|---|---:|---:|---:|---:|---:|")
    for row in results["dataloader_clean_set"] + results["dataloader_raw_collate"]:
        sp = f"{row['epoch_total_mean_s'] / gpu_mean:.2f}x" if gpu_mean else "-"
        print(
            f"| {row['mode']} | {row['num_workers']} | {row['epoch_total_mean_s']:.3f} | "
            f"{row['data_wait_mean_s']:.3f} | {row['data_wait_share_pct']:.1f}% | {sp} |"
        )
    if gpu_mean is not None:
        print(f"| proposed_M10_gpu | - | {gpu_mean:.3f} | - | - | 1.00x |")
    print(f"\nSaved JSON to: {out_path}")


if __name__ == "__main__":
    main()
