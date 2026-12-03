#!/usr/bin/env python3
"""Shared I/O + logging helpers for every entrypoint."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    tmp.replace(p)          # atomic: a reader never sees a half-written record


def read_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return default


def stage_dir(src: str, dst_root: str, marker_glob: str = "*") -> str:
    """Copy a directory off the (slow) ossfs mount onto local disk.

    Every `open()` on ossfs is a network round trip, and transformers mmaps the
    safetensors repeatedly while loading. The model here is ~1 GB so the copy is
    seconds; the win comes from not paying per-stat latency for minutes.
    Re-uses an existing copy when the marker glob already matches.
    """
    src_p = Path(src)
    dst = Path(dst_root) / src_p.name
    if dst.exists() and any(dst.glob(marker_glob)):
        log(f"already staged: {dst}")
        return str(dst)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src_p.iterdir():
        target = dst / item.name
        if item.is_dir():
            if item.name in (".cache", ".git"):
                continue
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"staged {src} -> {dst} in {time.time() - t0:.0f}s")
    return str(dst)


def publish(src_dir: str, dst_dir: str) -> None:
    """Copy a locally-written artifact tree onto the OSS mount.

    Writing a checkpoint straight into ossfs does thousands of small writes;
    writing locally then copying sequentially is markedly faster and leaves a
    clean tree even if the pod is killed mid-copy.
    """
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)
    log(f"published {src} -> {dst} in {time.time() - t0:.0f}s")


def fail(status_path: str | Path, payload: dict, exc: BaseException) -> None:
    """Write the status record on the failure path, then exit non-zero.

    Without this an aggregator cannot tell "failed" from "never ran", and a
    missing experiment looks like a still-running one.
    """
    import traceback

    record = dict(payload)
    record.update({
        "status": "error",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback": traceback.format_exc()[-4000:],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    write_json(status_path, record)
    log(f"FAILED: {type(exc).__name__}: {exc}")
    traceback.print_exc()
    sys.exit(1)


def gpu_report() -> dict:
    """Hardware facts recorded into every result so a metric is reproducible."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False}
    cap = torch.cuda.get_device_capability(0)
    return {
        "cuda": True,
        "gpu": torch.cuda.get_device_name(0),
        "capability": cap[0] * 10 + cap[1],
        "bf16": bool(torch.cuda.is_bf16_supported()),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "total_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
    }


def require_cuda() -> dict:
    """Abort rather than silently produce a CPU-speed `auto` eval.

    lm-eval with batch_size=auto on CPU does not fail, it just takes hours; a
    missing GPU must be an error, because a GPU node is billing for this pod.
    """
    info = gpu_report()
    if not info.get("cuda"):
        raise RuntimeError("no CUDA device visible; refusing to run on CPU")
    log(f"device: {info['gpu']} sm{info['capability']} bf16={info['bf16']} "
        f"torch={info['torch']} cu={info['torch_cuda']}")
    return info


def env_defaults() -> None:
    """Offline-by-design: every dataset and weight comes from the OSS mounts."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # The lm-eval task datasets come from /bench_cache (read-only). Anything
    # this pipeline builds itself (the ultrachat parquet loader) needs a
    # writable cache, so the default points at /tmp and callers that want the
    # benchmark cache point HF_DATASETS_CACHE there explicitly.
    os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf/datasets")
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")