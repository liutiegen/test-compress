#!/usr/bin/env python3
"""Evaluate any checkpoint on the benchmark suite through one code path.

Baseline, every quantised variant and the fine-tuned model all run this file
with only MODEL_PATH/LABEL differing. That is the entire guarantee that a
delta between two rows of the final table is a property of the model and not
of two differently written harnesses.

Backend: lm-eval's vLLM backend. It matters here beyond speed -- vLLM is also
what serves the models in stage 1.3, so the number reported for a variant is
measured on the same engine that will deploy it. For a quantised checkpoint
the compressed-tensors path inside vLLM is exactly what is being validated.

Two additional eval modes this file supports because the deployment comparison
needs them:
  --engine vllm      load the checkpoint directly (used for stage 1.1 / 1.2)
  --engine hf        transformers backend, the fallback if vLLM cannot load a
                     checkpoint (also the honest way to find out that it cannot)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (EVAL_FEWSHOT, EVAL_LIMIT, EVAL_MAX_MODEL_LEN,  # noqa: E402
                           EVAL_PRIMARY_METRIC, EVAL_SEED, EVAL_TASKS, MODEL_DIR)
from common.io_utils import (env_defaults, fail, log, publish, require_cuda,  # noqa: E402
                            stage_dir, write_json)

LOCAL_MODEL = "/tmp/model"


def run_lm_eval(backend: str, model_path: str, out_dir: Path, tasks: list[str],
                limit, extra_env: dict, dtype: str = "auto") -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "vllm":
        model_args = (f"pretrained={model_path},dtype={dtype},"
                      f"gpu_memory_utilization=0.85,max_model_len={EVAL_MAX_MODEL_LEN},"
                      f"tensor_parallel_size=1,enforce_eager=True")
    else:
        model_args = (f"pretrained={model_path},dtype={dtype},"
                      f"device=cuda:0,parallelize=False")
    cmd = [sys.executable, "-m", "lm_eval",
           "--model", backend,
           "--model_args", model_args,
           "--tasks", ",".join(tasks),
           # per-task fewshot is applied below; lm-eval takes one value here, so
           # we run each task separately when the shots differ (see main)
           "--batch_size", "auto",
           "--output_path", str(out_dir),
           "--seed", EVAL_SEED,
           "--apply_chat_template"]
    if limit:
        cmd += ["--limit", str(limit)]
    env = {**os.environ, **extra_env}
    log(f"[{backend}] lm_eval {' '.join(cmd[3:])}")
    with open(out_dir / "lm_eval.stdout.log", "w") as fo, \
            open(out_dir / "lm_eval.stderr.log", "w") as fe:
        proc = subprocess.run(cmd, stdout=fo, stderr=fe, env=env, cwd="/workspace")
    return proc.returncode


def prepare_dataset_cache() -> str:
    """Copy the shared lm-eval dataset cache into a writable location.

    The benchmark mount is read-only by design (several pods read it
    concurrently; one corrupting it would poison every later run). `datasets`
    however insists on writing lock files into its cache directory, so the
    cache has to be copied. It is small, and doing it once per pod is cheaper
    than any attempt to make the shared mount writable.
    """
    import shutil

    src = Path("/bench_cache")
    dst = Path("/tmp/hf/ds_cache")
    marker = dst / ".copied"
    if not marker.exists():
        dst.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            for item in src.iterdir():
                if item.is_dir():
                    shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, dst / item.name)
        marker.write_text("ok")
        log(f"copied dataset cache {src} -> {dst}")
    return str(dst)


def find_result_file(out_dir: Path) -> Path | None:
    cands = sorted(out_dir.rglob("results_*.json"))
    return cands[-1] if cands else None


def extract_metrics(result_json: Path) -> dict:
    """Pull the primary metric for each task out of an lm-eval result file.

    lm-eval names metrics "<metric>,<filter>", e.g. "acc_norm,none". The filter
    suffix is part of the key, so a lookup by bare "acc_norm" silently misses.
    """
    data = json.loads(result_json.read_text())
    out = {}
    for task, payload in (data.get("results") or {}).items():
        metric_keys = [k for k in payload if "," in k and
                       not k.endswith("_stderr,none")]
        primary_key = EVAL_PRIMARY_METRIC if EVAL_PRIMARY_METRIC in payload else None
        if primary_key is None:
            # fall back to acc_norm > acc > f1 among what the task actually emitted
            for cand in ("acc_norm,none", "acc,none", "exact_match,strict-match",
                         "f1,none"):
                if cand in payload:
                    primary_key = cand
                    break
        out[task] = {
            "metrics": {k: payload[k] for k in metric_keys},
            "primary_metric": primary_key,
            "primary_value": payload.get(primary_key) if primary_key else None,
            "stderr": payload.get(primary_key.replace(",", "_stderr,")
                                  if primary_key else "", None),
        }
    return {"tasks": out,
            "num_samples": {k: (v or {}).get("effective")
                            for k, v in (data.get("n-samples") or {}).items()},
            "versions": data.get("versions") or {},
            "n_fewshot": data.get("n-shot") or {},
            "configs": data.get("configs") or {}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", MODEL_DIR))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/output/baseline"))
    ap.add_argument("--label", default=os.environ.get("LABEL", "baseline"))
    ap.add_argument("--engine", default=os.environ.get("ENGINE", "vllm"),
                    choices=["vllm", "hf", "auto"])
    ap.add_argument("--tasks", default=",".join(EVAL_TASKS))
    ap.add_argument("--limit", type=int,
                    default=int(os.environ.get("LIMIT") or 0) or EVAL_LIMIT)
    ap.add_argument("--max-model-len", type=int, default=EVAL_MAX_MODEL_LEN)
    ap.add_argument("--dtype", default=os.environ.get("EVAL_DTYPE", "auto"))
    ap.add_argument("--fewshot", type=int, default=os.environ.get("FEWSHOT"),
                    help="override every task's fewshot; default is per-task")
    args = ap.parse_args()

    env_defaults()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overview_path = out_dir / "eval_metrics.json"

    payload = {"label": args.label,
               "model_path": args.model_path,
               "status": "running",
               "engine": args.engine,
               "tasks_requested": tasks,
               "fewshot": ({t: args.fewshot for t in tasks} if args.fewshot is not None
                           else {t: EVAL_FEWSHOT.get(t, 0) for t in tasks}),
               "limit": args.limit,
               "max_model_len": args.max_model_len,
               "dtype": args.dtype,
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(overview_path, payload)

    try:
        gpu = require_cuda()
        payload["gpu"] = gpu

        model_path = args.model_path
        if model_path.startswith("/data"):
            model_path = stage_dir(model_path, LOCAL_MODEL, marker_glob="*.safetensors")
            payload["staged_model_path"] = model_path
            write_json(overview_path, payload)

        # Fail before a multi-minute load, not after.
        if not any(Path(model_path).glob("*.safetensors")) and \
                not any(Path(model_path).glob("*.bin")):
            raise RuntimeError(f"no weights under {model_path}")

        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(model_path)     # cheap sanity check
        cfg_text = (Path(model_path) / "config.json").read_text()
        payload["has_quantization_config"] = "quantization_config" in cfg_text

        # lm-eval's dataset cache must be writable: `datasets` creates a
        # FileLock *and* a builder cache entry next to the arrow files even when
        # it is only reading them, so a read-only mount fails with EROFS before
        # any inference happens. Copy the cache once per pod (it is ~10 MB) into
        # a writable emptyDir and point HF at that.
        cache_dir = prepare_dataset_cache()
        extra_env = {
            "HF_HOME": "/tmp/hf",
            "HF_DATASETS_CACHE": cache_dir,
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }

        engines = {"auto": ["vllm", "hf"]}.get(args.engine, [args.engine])
        results, used_engine, failures = {}, None, []
        for engine in engines:
            # one lm-eval call per task: fewshot differs per task, and lm-eval's
            # --num_fewshot is global.
            merged, ok = {}, True
            for task in tasks:
                tdir = out_dir / engine / task
                cmd = [sys.executable, "-m", "lm_eval",
                       "--model", engine, "--model_args",
                       (f"pretrained={model_path},dtype={args.dtype},"
                        f"gpu_memory_utilization=0.85,max_model_len={args.max_model_len},"
                        f"tensor_parallel_size=1,enforce_eager=True")
                       if engine == "vllm" else
                       (f"pretrained={model_path},dtype={args.dtype},"
                        f"device=cuda:0,parallelize=False"),
                       "--tasks", task,
                       "--num_fewshot", str(args.fewshot if args.fewshot is not None
                                            else EVAL_FEWSHOT.get(task, 0)),
                       "--batch_size", "auto",
                       "--output_path", str(tdir),
                       "--seed", EVAL_SEED,
                       "--apply_chat_template"]
                if args.limit:
                    cmd += ["--limit", str(args.limit)]
                tdir.mkdir(parents=True, exist_ok=True)
                log(f"[{engine}] {task}: {' '.join(cmd[3:])}")
                with open(tdir / "lm_eval.stdout.log", "w") as fo, \
                        open(tdir / "lm_eval.stderr.log", "w") as fe:
                    rc = subprocess.run(cmd, stdout=fo, stderr=fe,
                                        env={**os.environ, **extra_env},
                                        cwd="/workspace").returncode
                rf = find_result_file(tdir)
                if rc != 0 or rf is None:
                    ok = False
                    failures.append(f"{engine}/{task}: rc={rc} result={rf}")
                    break
                merged.update(extract_metrics(rf)["tasks"])
            if ok:
                results, used_engine = merged, engine
                break
            log(f"engine {engine} failed: {failures[-1]}")

        if used_engine is None:
            raise RuntimeError("every backend failed: " + "; ".join(failures))

        payload.update({"status": "ok", "backend": used_engine,
                        "results": results,
                        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        write_json(overview_path, payload)
        log(f"DONE {args.label} [{used_engine}]: " +
            ", ".join(f"{t}={v['primary_value']}" for t, v in results.items()))
        return 0

    except BaseException as exc:                        # noqa: BLE001
        fail(overview_path, payload, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())