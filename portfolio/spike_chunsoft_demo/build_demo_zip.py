#!/usr/bin/env python3
"""Reproducible builder for MAHE_spike_chunsoft_demo.zip."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
OUT_ZIP = REPO_ROOT / "MAHE_spike_chunsoft_demo.zip"
ARCHIVE_ROOT = "MAHE_spike_chunsoft_demo"
UPSTREAM_BASE = "fdfd880"

PATCH_TARGETS = [
    "src/py/experiments/args_kge/transe_fb15k237_args.json",
    "src/py/experiments/main_FB15K237.py",
    "src/py/load/kgs.py",
    "src/py/load/read.py",
    "src/py/model/general_models.py",
    "src/torch/kge_models/TransE.py",
    "src/torch/kge_models/kge_trainer.py",
    "src/torch/kge_models/pytorch_dataloader.py",
]

# (archive_relpath, source_path_on_disk, authorship, role, mode)
CURATED_FILES: list[tuple[str, Path, str, str, int]] = [
    ("README.md", DEMO_DIR / "README.md", "authored_demo", "Run instructions, non-game disclosure, PyInstaller rationale, verified outputs", 0o644),
    ("作品説明_担当箇所リスト.md", DEMO_DIR / "作品説明_担当箇所リスト.md", "authored_demo", "Portfolio overview and complete file-level attribution list", 0o644),
    ("requirements_demo.txt", DEMO_DIR / "requirements_demo.txt", "authored_demo", "Minimal Python dependencies (torch, numpy)", 0o644),
    ("run_demo.bat", DEMO_DIR / "run_demo.bat", "authored_demo", "Windows launcher script (CRLF)", 0o644),
    ("run_demo.sh", DEMO_DIR / "run_demo.sh", "authored_demo", "Linux/macOS/WSL launcher script", 0o755),
    ("demo.py", DEMO_DIR / "demo.py", "authored_demo", "Standalone runnable demo (synthetic KG + invariants + benchmark + TransE train/eval)", 0o644),
    ("src/__init__.py", REPO_ROOT / "src/__init__.py", "package_marker", "Python package marker", 0o644),
    ("src/py/__init__.py", REPO_ROOT / "src/py/__init__.py", "package_marker", "Python package marker", 0o644),
    ("src/py/evaluation/__init__.py", REPO_ROOT / "src/py/evaluation/__init__.py", "package_marker", "Python package marker", 0o644),
    ("src/py/experiments/__init__.py", REPO_ROOT / "src/py/experiments/__init__.py", "package_marker", "Python package marker", 0o644),
    ("src/py/experiments/formal_v1/__init__.py", REPO_ROOT / "src/py/experiments/formal_v1/__init__.py", "authored_research", "formal_v1 package initializer", 0o644),
    ("src/py/load/__init__.py", REPO_ROOT / "src/py/load/__init__.py", "package_marker", "Python package marker", 0o644),
    ("src/py/experiments/formal_v1/mechanism_sampling.py", REPO_ROOT / "src/py/experiments/formal_v1/mechanism_sampling.py", "authored_research", "Proposed PolicySampler (M00/M10/M01/M11) with GPU searchsorted filtering", 0o644),
    ("src/py/experiments/formal_v1/core.py", REPO_ROOT / "src/py/experiments/formal_v1/core.py", "authored_research", "TransE, adversarial_loss, CPUSampler, TensorSampler, chunked evaluate", 0o644),
    ("src/py/experiments/formal_v1/data.py", REPO_ROOT / "src/py/experiments/formal_v1/data.py", "authored_research", "Deterministic batch generator and triple reader", 0o644),
    ("src/py/experiments/formal_v1/runtime.py", REPO_ROOT / "src/py/experiments/formal_v1/runtime.py", "authored_research", "Production step profiler and job runner (reference)", 0o644),
    ("src/py/experiments/formal_v1/protocol.py", REPO_ROOT / "src/py/experiments/formal_v1/protocol.py", "authored_research", "Protocol config, provenance hashing, paired stats (reference)", 0o644),
    ("src/py/experiments/formal_v1/confirmation_jobs.py", REPO_ROOT / "src/py/experiments/formal_v1/confirmation_jobs.py", "authored_research", "Confirmation phase worker implementation (reference)", 0o644),
    ("src/py/evaluation/filtered_link_prediction.py", REPO_ROOT / "src/py/evaluation/filtered_link_prediction.py", "authored_research", "Chunked deterministic filtered link prediction evaluator", 0o644),
    ("src/py/load/gpu_sampler.py", REPO_ROOT / "src/py/load/gpu_sampler.py", "authored_research", "First-generation GPU negative sampler prototype", 0o644),
    ("src/py/experiments/gpu_cost_microbench.py", REPO_ROOT / "src/py/experiments/gpu_cost_microbench.py", "authored_research", "CUDA torch.randint + torch.isin vs CPU microbenchmark", 0o644),
    ("src/py/load/batch.py", REPO_ROOT / "src/py/load/batch.py", "upstream_original", "Upstream muKG CPU batch/negative sampling baseline", 0o644),
    ("src/py/experiments/formal_v1/reference/dataloader.py", REPO_ROOT / "src/py/experiments/formal_v1/reference/dataloader.py", "upstream_original", "Upstream muKG fdfd880 PyTorchTrainDataset snapshot", 0o644),
    ("src/py/experiments/formal_v1/reference/losses.py", REPO_ROOT / "src/py/experiments/formal_v1/reference/losses.py", "upstream_original", "Upstream muKG fdfd880 loss functions snapshot", 0o644),
    ("src/py/experiments/formal_v1/reference/transe.py", REPO_ROOT / "src/py/experiments/formal_v1/reference/transe.py", "upstream_original", "Upstream muKG fdfd880 TransE snapshot", 0o644),
    ("tests/test_mechanism_sampling.py", REPO_ROOT / "tests/test_mechanism_sampling.py", "authored_research", "Unit tests (7 cases) for PolicySampler", 0o644),
]


def git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def build_upstream_patch(head_sha: str) -> bytes:
    diff_bytes = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", f"{UPSTREAM_BASE}..HEAD", "--", *PATCH_TARGETS]
    )
    header = (
        f"# muKG upstream ({UPSTREAM_BASE}) -> HEAD ({head_sha[:12]}) modifications patch\n"
        f"# Targets: {', '.join(PATCH_TARGETS)}\n\n"
    ).encode("utf-8")
    return header + diff_bytes


def normalize_bytes(relpath: str, raw: bytes) -> bytes:
    if relpath == "run_demo.bat":
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
        return text.encode("utf-8")
    if relpath == "run_demo.sh":
        text = raw.decode("utf-8").replace("\r\n", "\n")
        return text.encode("utf-8")
    return raw


def write_zip_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    mode: int,
) -> None:
    info = zipfile.ZipInfo(arcname)
    info.date_time = (2026, 12, 10, 13, 50, 0)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix
    info.external_attr = ((0o100000 | mode) & 0xFFFF) << 16
    zf.writestr(info, data)


def main() -> int:
    head_sha = git_head()
    patch_bytes = build_upstream_patch(head_sha)

    staged: list[tuple[str, bytes, str, str, int]] = []
    for relpath, src_path, authorship, role, mode in CURATED_FILES:
        if not src_path.exists():
            raise FileNotFoundError(f"Missing curated source file: {src_path}")
        raw = normalize_bytes(relpath, src_path.read_bytes())
        staged.append((relpath, raw, authorship, role, mode))

    staged.append(
        (
            "patches/mukg_upstream_fdfd880_modifications.patch",
            patch_bytes,
            "generated_patch",
            "Unified git diff against upstream muKG commit fdfd880",
            0o644,
        )
    )

    manifest_files = []
    for relpath, raw, authorship, role, _ in staged:
        manifest_files.append(
            {
                "path": relpath,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "authorship": authorship,
                "role": role,
            }
        )

    manifest = {
        "package_name": ARCHIVE_ROOT,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "upstream_base_commit": UPSTREAM_BASE,
        "source_head_commit": head_sha,
        "file_count": len(manifest_files) + 1,
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    tmp_zip = OUT_ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for relpath, raw, _, _, mode in staged:
            write_zip_entry(zf, f"{ARCHIVE_ROOT}/{relpath}", raw, mode)
        write_zip_entry(zf, f"{ARCHIVE_ROOT}/MANIFEST.json", manifest_bytes, 0o644)
    tmp_zip.replace(OUT_ZIP)

    print(f"Built {OUT_ZIP} ({OUT_ZIP.stat().st_size} bytes, {len(staged) + 1} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
