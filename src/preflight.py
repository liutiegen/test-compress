#!/usr/bin/env python3
"""Pre-flight probe: prove the mounts and the dependency stack before spending GPU time.

Two distinct things can be wrong and both are cheap to catch here:
  1. the OSS fuse mount is empty or read-only when it should be writable
  2. an import that the real pipeline needs is broken in the built image

Running this on the GPU node costs a few minutes; discovering either problem
after launching eight quantisation Jobs costs the whole matrix.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/src")

from common.config import (EXPERIMENTS, MOUNT_BENCH, MOUNT_INPUT,  # noqa: E402
                          MOUNT_OUTPUT, MODEL_PREFIX)
from common.io_utils import log, write_json


def main() -> int:
    checks = []

    def check(name: str, fn):
        try:
            detail = fn()
            checks.append({"check": name, "ok": True, "detail": detail})
            log(f"OK   {name}: {detail}")
        except Exception as exc:                        # noqa: BLE001
            checks.append({"check": name, "ok": False,
                           "error": f"{type(exc).__name__}: {exc}"})
            log(f"FAIL {name}: {type(exc).__name__}: {exc}")

    # --- mounts
    def model_visible():
        d = Path(MOUNT_INPUT) / MODEL_PREFIX
        st = list(d.glob("*.safetensors"))
        cfg = d / "config.json"
        if not st:
            raise RuntimeError(f"no safetensors in {d}")
        if not cfg.exists():
            raise RuntimeError(f"no config.json in {d}")
        return {"safetensors": [p.name for p in st],
                "total_mb": round(sum(p.stat().st_size for p in st) / 2**20, 1)}

    def dataset_visible():
        d = Path(MOUNT_INPUT) / "ultrachat_200k" / "data"
        files = sorted(d.glob("train_sft-*.parquet"))
        if not files:
            raise RuntimeError(f"no train_sft parquet in {d}")
        return {"shards": len(files),
                "total_mb": round(sum(f.stat().st_size for f in files) / 2**20, 1)}

    def bench_visible():
        d = Path(MOUNT_BENCH)
        dirs = [p.name for p in d.iterdir() if p.is_dir()]
        if not dirs:
            raise RuntimeError(f"dataset cache empty at {d}")
        return {"dataset_cache_dirs": dirs}

    def output_writable():
        p = Path(MOUNT_OUTPUT) / "_probe_write.txt"
        p.write_text("probe\n")
        back = p.read_text().strip()
        p.unlink()
        if back != "probe":
            raise RuntimeError("read-back mismatch")
        return "write+delete ok"

    # --- python stack
    def imports():
        import importlib
        want = ["torch", "transformers", "datasets", "peft", "trl",
                "llmcompressor", "compressed_tensors", "lm_eval", "vllm",
                "safetensors"]
        out = {}
        for m in want:
            importlib.import_module(m)
            out[m] = importlib.import_module(m).__version__ if hasattr(
                importlib.import_module(m), "__version__") else "ok"
        return out

    def gpu():
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device")
        cap = torch.cuda.get_device_capability(0)
        return {"name": torch.cuda.get_device_name(0),
                "capability": cap[0] * 10 + cap[1],
                "bf16": bool(torch.cuda.is_bf16_supported()),
                "mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}

    def quantiser_constructs():
        """Build every recipe the matrix needs without touching weights.

        A scheme name that the installed compressed-tensors rejects (e.g. W8A16
        not in PRESET_SCHEMES) fails here in seconds instead of 40 minutes into a
        pod that has to re-download nothing but still burns GPU time.
        """
        from quantize.quantize import build_recipe
        out = {}
        for mid, algo, scheme, targets in EXPERIMENTS:
            mods = build_recipe(algo, scheme, targets)
            out[mid] = [type(m).__name__ for m in mods]
        return out

    check("mount:model", model_visible)
    check("mount:dataset", dataset_visible)
    check("mount:bench_cache", bench_visible)
    check("mount:output_write", output_writable)
    check("python:imports", imports)
    check("gpu:available", gpu)
    check("quantise:recipes", quantiser_constructs)

    failed = [c for c in checks if not c["ok"]]
    out_path = Path(MOUNT_OUTPUT) / "probe" / "probe_result.json"
    write_json(out_path, {"ok": not failed, "checks": checks,
                          "image": os.environ.get("IMAGE_REF", "")})
    log("PROBE_RESULT:" + ("PASS" if not failed else "FAIL"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())