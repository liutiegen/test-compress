#!/usr/bin/env python3
"""Single entrypoint: one image, several modes.

Every stage runs from this dispatcher so the k8s manifest only ever varies
`MODE` (and `MATRIX_ID` / `MODEL_PATH`). The alternative -- one image entrypoint
per stage -- is how the tag in a manifest drifts away from the tag that was
built.

  MODE=probe       import + GPU check, no work; runs on a cheap CPU node first
  MODE=quantize    stage 1.1: one matrix row      (needs MATRIX_ID)
  MODE=select      stage 1.1: pick the winner     (needs all variants done)
  MODE=finetune    stage 1.2: LoRA on the winner  (needs MATRIX_ID)
  MODE=deploy      stage 1.3: serve + measure     (needs MODEL_PATH, LABEL)
  MODE=compare     stage 1.3: summarise everything
  MODE=synth       generate the k8s manifests; no GPU needed
"""
from __future__ import annotations

import importlib
import json
import os
import runpy
import sys
from pathlib import Path

ROOT = Path("/workspace/src")
sys.path.insert(0, str(ROOT))

MODES = {
    "preflight": ("preflight.py", {}),
    "quantize": ("quantize/quantize.py", {}),
    "eval": ("evaluate/evaluate.py", {}),
    "select": ("evaluate/select_best.py", {}),
    "finetune": ("finetune/train_lora.py", {}),
    "diagnose": ("finetune/diagnose.py", {}),
    "deploy": ("deploy/serve_and_eval.py", {}),
    "compare": ("evaluate/compare.py", {}),
    "synth": ("k8s_gen.py", {}),
}


def probe() -> int:
    """Import exactly what the pipeline imports, inside the real image.

    `import lm_eval` succeeding while `from lm_eval.models.vllm_causallms import
    VLLM` raises is the exact gap this closes, and it must close on a CPU pod
    before a GPU node is scaled out and starts billing.
    """
    checks = [
        ("torch", None), ("transformers", "AutoTokenizer"),
        ("transformers", "AutoModelForCausalLM"),
        ("datasets", "load_dataset"), ("peft", "LoraConfig"),
        ("trl", "SFTTrainer"), ("trl", "SFTConfig"),
        ("llmcompressor", "oneshot"),
        ("llmcompressor.modifiers.quantization", "QuantizationModifier"),
        ("llmcompressor.modifiers.gptq", "GPTQModifier"),
        ("llmcompressor.modifiers.transform.awq", "AWQModifier"),
        ("llmcompressor.modifiers.transform.smoothquant", "SmoothQuantModifier"),
        ("compressed_tensors", None),
        ("lm_eval", None),
        ("lm_eval.models.vllm_causallms", "VLLM"),
        ("lm_eval.models.huggingface", "HFLM"),
        ("lm_eval.models.openai_completions", "LocalCompletionsAPI"),
        ("vllm", None), ("safetensors", None),
    ]
    failures = []
    for mod, attr in checks:
        try:
            m = importlib.import_module(mod)
            if attr:
                getattr(m, attr)
            print(f"OK   {mod}{'.' + attr if attr else ''}", flush=True)
        except Exception as exc:                        # noqa: BLE001
            failures.append(f"{mod}{'.' + attr if attr else ''}: "
                            f"{type(exc).__name__}: {exc}")
            print(f"FAIL {mod}{'.' + attr if attr else ''}: "
                  f"{type(exc).__name__}: {exc}", flush=True)

    # versions are part of the contract; a silent minor bump moves a metric
    from common.config import PINNED
    import importlib.metadata as md
    bad = []
    for pkg, prefix in PINNED.items():
        try:
            got = md.version(pkg)
        except md.PackageNotFoundError:
            bad.append(f"{pkg}: missing")
            continue
        print(f"VER  {pkg}=={got}", flush=True)
        if not got.startswith(prefix):
            bad.append(f"{pkg}: expected {prefix}.x got {got}")
    failures.extend(bad)

    try:
        from common.io_utils import gpu_report
        print("GPU  " + json.dumps(gpu_report()), flush=True)
    except Exception as exc:                            # noqa: BLE001
        failures.append(f"gpu report: {exc}")

    print("PROBE_RESULT:" + ("FAIL" if failures else "PASS"), flush=True)
    for f in failures:
        print("  - " + f, flush=True)
    return 1 if failures else 0


def main() -> int:
    mode = os.environ.get("MODE", "").strip()
    if mode == "probe":
        return probe()
    if not mode or mode not in MODES:
        print(f"usage: MODE=<{'|'.join(list(MODES) + ['probe'])}> "
              f"python3 entrypoint.py", file=sys.stderr)
        return 2
    script, env = MODES[mode]
    for k, v in env.items():
        os.environ.setdefault(k, v)
    target = ROOT / script
    if not target.exists():
        print(f"missing {target}", file=sys.stderr)
        return 2
    print(f"[entrypoint] MODE={mode} -> {script}", flush=True)
    sys.argv = [str(target)] + sys.argv[1:]
    runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())