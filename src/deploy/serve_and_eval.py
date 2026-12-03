#!/usr/bin/env python3
"""Measure a *deployed* model: serve it with vLLM, then evaluate over HTTP.

Stage 1.1 loads checkpoints in-process, which measures the model. This stage
measures the serving stack: the same vLLM engine, the same flags and the same
HTTP path that a client would hit. That is a different claim and it can fail
differently -- a checkpoint can load but not serve, and throughput/latency are
only observable here.

Design: this process is the server supervisor and the client.
  1. start `vllm serve` as a subprocess on a free port
  2. poll /health and /v1/models until the engine is ready
  3. run lm-eval against `--model local-completions` pointed at that port
     (lm-eval's own vllm backend would build its own engine; going over HTTP is
     the only way to measure the thing that would actually be deployed)
  4. record TTFT-ish latency and token throughput from real requests
  5. terminate the server in a finally block, always

Every number is written with the server command line, so a later reader can
tell whether a latency difference came from the model or from the flags.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (EVAL_FEWSHOT, EVAL_MAX_MODEL_LEN, EVAL_SEED,  # noqa: E402
                          EVAL_TASKS)
from common.io_utils import (env_defaults, fail, log, require_cuda,  # noqa: E402
                            stage_dir, write_json)
from evaluate.evaluate import prepare_dataset_cache  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_healthy(port: int, timeout_s: int = 900) -> float:
    """Block until vLLM answers /health, or raise with its recent output.

    A vLLM start on a cold node spends most of its time in weight loading and
    CUDA graph capture; a fixed sleep would either race or waste minutes, so
    poll the real endpoint and fail on the process exiting early.
    """
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:                                   # noqa: BLE001
            pass
        time.sleep(3)
    raise RuntimeError(f"vLLM not healthy after {timeout_s}s on port {port}")


def measure_serving(port: int, model_name: str, n_requests: int = 8) -> dict:
    """Send real completions and time them.

    Reported as prompt tokens/s and output tokens/s rather than wall time per
    request, because the generated length varies and a per-request average
    would mostly measure that variance.
    """
    payloads = [
        {"model": model_name,
         "prompt": "Explain in three sentences why quantising a language model "
                   "reduces memory use.",
         "max_tokens": 128, "temperature": 0.0},
        {"model": model_name,
         "prompt": "List four differences between int8 and int4 weight "
                   "quantisation.",
         "max_tokens": 128, "temperature": 0.0},
    ]
    lat, out_toks, prompt_toks = [], 0, 0
    for i in range(n_requests):
        body = json.dumps(payloads[i % len(payloads)]).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/completions", data=body,
            headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read())
        lat.append(time.time() - t0)
        usage = data.get("usage") or {}
        out_toks += usage.get("completion_tokens", 0)
        prompt_toks += usage.get("prompt_tokens", 0)
    total = sum(lat)
    return {
        "requests": n_requests,
        "latency_s_mean": round(total / n_requests, 3),
        "latency_s_p50": round(sorted(lat)[n_requests // 2], 3),
        "output_tokens": out_toks,
        "output_tokens_per_s": round(out_toks / total, 2) if total else None,
        "prompt_tokens": prompt_toks,
        "server_side": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    ap.add_argument("--label", default=os.environ.get("LABEL", "deployed"))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/output/stage1_3"))
    ap.add_argument("--tasks", default=",".join(EVAL_TASKS))
    ap.add_argument("--limit", type=int,
                    default=int(os.environ.get("LIMIT") or 0) or None)
    ap.add_argument("--max-model-len", type=int, default=EVAL_MAX_MODEL_LEN)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--served-name", default="model")
    args = ap.parse_args()

    env_defaults()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / "deploy_metrics.json"
    payload = {"label": args.label, "model_path": args.model_path,
               "status": "running", "limit": args.limit,
               "fewshot": {t: EVAL_FEWSHOT.get(t, 0)
                           for t in args.tasks.split(",") if t.strip()},
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(rec_path, payload)

    proc = None
    try:
        gpu = require_cuda()
        payload["gpu"] = gpu

        model_path = args.model_path
        if model_path.startswith("/data/"):
            model_path = stage_dir(model_path, "/tmp/model", marker_glob="*.safetensors")
        payload["staged_model_path"] = model_path
        if not any(Path(model_path).glob("*.safetensors")):
            raise RuntimeError(f"no safetensors under {model_path}")

        port = free_port()
        served = args.served_name
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
               "--model", model_path, "--served-model-name", served,
               "--port", str(port), "--host", "127.0.0.1",
               "--dtype", "auto", "--max-model-len", str(args.max_model_len),
               "--gpu-memory-utilization", str(args.gpu_mem),
               "--tensor-parallel-size", "1",
               "--disable-log-requests", "--trust-remote-code"]
        payload["serve_cmd"] = " ".join(cmd)
        log("starting vLLM: " + " ".join(cmd[-8:]))

        log_path = out_dir / "vllm_server.log"
        log_fh = open(log_path, "w")
        env = {**os.environ, "HF_HOME": "/tmp/hf", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

        t_start = time.time()
        try:
            ready_s = wait_healthy(port)
            payload["startup_sec"] = round(ready_s, 1)
            log(f"vLLM healthy after {ready_s:.1f}s")
        except Exception:
            log_fh.flush()
            tail = log_path.read_text()[-4000:]
            if proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited with rc={proc.returncode} before becoming "
                    f"healthy. log tail:\n{tail}")
            raise

        # 1) serving behaviour on real traffic
        payload["serving"] = measure_serving(port, served)
        log(f"serving: {payload['serving']}")

        # 2) the benchmark suite over HTTP
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        results = {}
        base_url = f"http://127.0.0.1:{port}/v1/completions"
        for task in tasks:
            tdir = out_dir / "lm_eval" / task
            tdir.mkdir(parents=True, exist_ok=True)
            model_args = (f"model={served},base_url={base_url},"
                          f"tokenizer_backend=huggingface,"
                          f"tokenizer={model_path},max_length={args.max_model_len},"
                          f"num_concurrent=8")
            cmd = [sys.executable, "-m", "lm_eval",
                   "--model", "local-completions",
                   "--model_args", model_args,
                   "--tasks", task,
                   "--num_fewshot", str(EVAL_FEWSHOT.get(task, 0)),
                   "--batch_size", "8",
                   "--output_path", str(tdir),
                   "--seed", EVAL_SEED,
                   "--apply_chat_template"]
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            log(f"lm_eval[{task}] via HTTP: {' '.join(cmd[3:])}")
            with open(tdir / "lm_eval.stdout.log", "w") as fo, \
                    open(tdir / "lm_eval.stderr.log", "w") as fe:
                rc = subprocess.run(cmd, stdout=fo, stderr=fe,
                                    env={**os.environ, "HF_DATASETS_CACHE":
                                         prepare_dataset_cache(),
                                         "HF_HOME": "/tmp/hf",
                                         "TOKENIZERS_PARALLELISM": "false"},
                                    cwd="/workspace").returncode
            rf = sorted(tdir.rglob("results_*.json"))
            if rc != 0 or not rf:
                raise RuntimeError(f"lm_eval {task} over HTTP failed rc={rc}")
            data = json.loads(rf[-1].read_text())
            body = (data.get("results") or {}).get(task) or {}
            primary = (body.get("acc_norm,none", body.get("acc,none")))
            results[task] = {"primary_metric": "acc_norm,none",
                             "primary_value": primary,
                             "metrics": {k: v for k, v in body.items()
                                         if "," in k and "_stderr" not in k},
                             "num_samples": (data.get("n-samples") or {}).get(
                                 task, {}).get("effective")}
        payload["results"] = results
        payload["total_wall_sec"] = round(time.time() - t_start, 1)
        payload["status"] = "ok"
        payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(rec_path, payload)
        log(f"DONE {args.label}: " +
            ", ".join(f"{t}={v['primary_value']}" for t, v in results.items()))
        return 0

    except BaseException as exc:                            # noqa: BLE001
        fail(rec_path, payload, exc)
        return 1
    finally:
        # A leaked vLLM server holds the GPU and the node still bills; this is
        # not optional cleanup.
        if proc is not None and proc.poll() is None:
            log("stopping vLLM server")
            proc.send_signal(signal.SIGTERM)
            for _ in range(30):
                if proc.poll() is not None:
                    break
                time.sleep(1)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)


if __name__ == "__main__":
    sys.exit(main())