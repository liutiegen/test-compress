#!/usr/bin/env python3
"""Quantise one (algorithm, scheme, targets) combination with llm-compressor.

One script drives the whole matrix. `--matrix-id` selects a row from
common.config.EXPERIMENTS, which is what makes the k8s side trivial: the same
image runs as N pods with MODE=quantize and a different MATRIX_ID.

The three axes the business case asks about, and how each is expressed here:

  algorithm  -> the modifier stack that runs before the quantiser
                smoothquant : SmoothQuantModifier(smoothing_strength) + RTN
                awq         : AWQModifier(duo_scaling=both) + RTN
                gptq        : GPTQModifier (hessian-based, 4-bit only)
                rtn         : no transform, plain round-to-nearest
  scheme     -> precision of weights and activations: W8A8 / W4A16 / W8A16
  targets    -> which modules get replaced. "Linear" is every linear layer;
                `re:.*mlp.*` is only the MLP block; `re:.*self_attn.*` only
                attention projections. lm_head is always ignored: quantising
                an lm_head that is tied to the embedding wrecks generation
                while saving nothing on this model (tie_word_embeddings=True).

Hardware note (A10, sm86): W4A16 and W8A8 both have kernels; bfloat16 works.
FP8 (needs sm89) is deliberately absent from the matrix.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (CALIB_COLUMN, CALIB_MAX_SEQ_LEN, CALIB_SAMPLES,  # noqa: E402
                           CALIB_SPLIT, DATASET_DIR, EXPERIMENTS, MODEL_DIR,
                           PINNED)
from common.io_utils import (env_defaults, fail, log, publish, require_cuda,  # noqa: E402
                             stage_dir, write_json)

LOCAL_MODEL = "/tmp/model"
LOCAL_OUT = "/tmp/quant_out"
# 4-bit GPTQ on this model needs the hessian per layer; one A10 is enough for a
# 0.5B model, but sequential onloading keeps peak memory well under 24 GB.
ONES_EARTH = dict(
    num_calibration_samples=CALIB_SAMPLES,
    max_seq_length=CALIB_MAX_SEQ_LEN,
)


def load_calibration_dataset(tokenizer):
    """ultrachat_200k from the OSS-mounted parquet files, chat-template rendered.

    Reading the local parquet rather than load_dataset("HuggingFaceH4/ultrachat_200k")
    is required: the pod has no egress and the dataset is already in /data.
    """
    # The parquet builder still creates a lock file in HF_DATASETS_CACHE even
    # though it reads local files, so that cache must be writable. /bench_cache
    # is mounted read-only (it holds the lm-eval dataset cache); /tmp/hf is a
    # writable emptyDir. env_defaults() sets this, but being explicit here keeps
    # the requirement local to the code that has it.
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"
    Path(os.environ["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset

    files = sorted(str(p) for p in Path(DATASET_DIR).glob("train_sft-*.parquet"))
    if not files:
        raise RuntimeError(f"no train_sft parquet under {DATASET_DIR}")
    log(f"calibration source: {len(files)} parquet shard(s)")

    ds = load_dataset("parquet", data_files=files, split="train")
    ds = ds.select(range(min(CALIB_SAMPLES * 2, len(ds))))
    ds = ds.shuffle(seed=42).select(range(min(CALIB_SAMPLES, len(ds))))

    def preprocess(example):
        msgs = example[CALIB_COLUMN]
        # UltraChat rows carry a tool-call assistant turn without content;
        # the chat template raises on a missing "content" key.
        msgs = [{k: (v if v is not None else "") for k, v in m.items()} for m in msgs]
        return {"text": tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False)}

    ds = ds.map(preprocess, remove_columns=ds.column_names)

    def tokenize(sample):
        return tokenizer(sample["text"], padding=False,
                         max_length=CALIB_MAX_SEQ_LEN, truncation=True,
                         add_special_tokens=False)

    ds = ds.map(tokenize, remove_columns=ds.column_names)
    log(f"calibration: {len(ds)} samples, max_len={CALIB_MAX_SEQ_LEN}")
    return ds


def build_recipe(algorithm: str, scheme: str, targets: str):
    """Translate (algorithm, scheme) into the modifier stack.

    Order matters: the transform (smoothing / scaling) must see float weights,
    so it is appended first, and the quantiser that freezes the weights last.
    """
    from llmcompressor.modifiers.quantization import QuantizationModifier

    ignore = ["lm_head"]
    modifiers = []

    if algorithm == "smoothquant":
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
        # 0.8 is the value the upstream W8A8 example uses; lower values leave
        # more difficulty in the weights, higher ones clip activation outliers.
        modifiers.append(SmoothQuantModifier(smoothing_strength=0.8))

    elif algorithm == "awq":
        from llmcompressor.modifiers.transform.awq import AWQModifier
        modifiers.append(AWQModifier(duo_scaling="both"))

    elif algorithm == "gptq":
        from llmcompressor.modifiers.gptq import GPTQModifier
        if not scheme.startswith("W4"):
            raise ValueError(
                f"gptq is restricted to 4-bit schemes in this matrix, got {scheme}. "
                "GPTQ's hessian path is only worth its cost where int4 error dominates."
            )
        modifiers.append(GPTQModifier(targets=targets, scheme=scheme, ignore=ignore))
        return modifiers          # GPTQ is itself the quantiser

    elif algorithm == "rtn":
        pass                      # plain QuantizationModifier below

    else:
        raise ValueError(f"unknown algorithm {algorithm!r}")

    # RTN / SmoothQuant / AWQ all terminate in the same static quantiser
    modifiers.append(QuantizationModifier(targets=targets, scheme=scheme, ignore=ignore))
    return modifiers


def verify_output(save_dir: Path) -> dict:
    """Prove the checkpoint really is quantised, not just a copied fp16 model.

    A silent no-op (wrong target regex, scheme name typo) still produces a
    loadable model and a plausible eval number; this is the check that catches it.
    """
    from safetensors import safe_open

    config = json.loads((save_dir / "config.json").read_text())
    qconf = config.get("quantization_config") or {}

    shards = sorted(save_dir.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"no safetensors written under {save_dir}")

    tensors, params, packed, scales = 0, 0, 0, 0
    with safe_open(str(shards[0]), framework="pt") as f:
        for key in f.keys():
            tensors += 1
            if key.endswith("weight_packed"):
                packed += 1
            elif key.endswith("weight_scale"):
                scales += 1
            elif key.endswith("weight"):
                params += 1
    total_bytes = sum(s.stat().st_size for s in shards)

    report = {
        "has_quantization_config": bool(qconf),
        "quant_method": qconf.get("quant_method"),
        "format": qconf.get("format"),
        "config_groups": list((qconf.get("config_groups") or {}).keys()),
        "tensors_first_shard": tensors,
        "packed_tensors": packed,
        "scale_tensors": scales,
        "dense_weight_tensors": params,
        "checkpoint_bytes": total_bytes,
        "shards": len(shards),
    }
    if not qconf:
        raise RuntimeError("checkpoint has no quantization_config: quantiser was a no-op")

    # For a pack-quantized int4 checkpoint, packed tensors are the proof.
    fmt = qconf.get("format")
    if fmt == "pack-quantized" and packed == 0:
        raise RuntimeError(f"format={fmt} but no weight_packed tensors: packing failed")
    if scales == 0:
        raise RuntimeError("no weight_scale tensors: quantisation did not apply")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix-id", default=os.environ.get("MATRIX_ID", ""))
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", ""))
    ap.add_argument("--calib-samples", type=int, default=CALIB_SAMPLES)
    ap.add_argument("--max-seq-len", type=int, default=CALIB_MAX_SEQ_LEN)
    args = ap.parse_args()

    env_defaults()
    row = next((r for r in EXPERIMENTS if r[0] == args.matrix_id), None)
    if row is None:
        print(f"unknown matrix id {args.matrix_id!r}; known: "
              f"{[r[0] for r in EXPERIMENTS]}", file=sys.stderr)
        return 2
    matrix_id, algorithm, scheme, targets = row

    out_dir = Path(args.out_dir or f"{os.environ.get('OUT_BASE', '/output/stage1_1')}/{matrix_id}")
    model_out = out_dir / "model"
    status_path = out_dir / "quant_metrics.json"
    payload = {"matrix_id": matrix_id,
               "variant": {"matrix_id": matrix_id, "algorithm": algorithm,
                           "scheme": scheme, "targets": [targets]},
               "status": "running",
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(status_path, payload)

    try:
        gpu = require_cuda()
        payload["gpu_capability"] = gpu.get("capability")
        payload["gpu"] = gpu.get("gpu")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        import llmcompressor
        from llmcompressor import oneshot
        log(f"llmcompressor {llmcompressor.__version__} "
            f"(expected {PINNED['llmcompressor']}.x)")
        if not llmcompressor.__version__.startswith(PINNED["llmcompressor"]):
            raise RuntimeError(f"llmcompressor {llmcompressor.__version__} != "
                               f"pinned {PINNED['llmcompressor']}")

        src = stage_dir(MODEL_DIR, LOCAL_MODEL, marker_glob="*.safetensors")
        tokenizer = AutoTokenizer.from_pretrained(src)
        log(f"loading {src} in bfloat16")
        model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16)
        model.eval()

        # Qwen2 stores 7 linears per decoder layer; print them once so the
        # target regexes in the matrix can be checked against reality.
        linears = sorted({n.split(".")[-1] for n, m in model.named_modules()
                          if m.__class__.__name__ == "Linear"})
        payload["linear_module_names"] = linears
        log(f"linear modules in model: {linears}")

        ds = load_calibration_dataset(tokenizer)
        recipe = build_recipe(algorithm, scheme, targets)
        payload["recipe"] = [type(m).__name__ for m in recipe]
        log(f"recipe: {[type(m).__name__ for m in recipe]}")

        t0 = time.time()
        oneshot(
            model=model,
            dataset=ds,
            recipe=recipe,
            num_calibration_samples=len(ds),
            max_seq_length=args.max_seq_len,
        )
        payload["quantize_sec"] = round(time.time() - t0, 1)
        log(f"quantisation finished in {payload['quantize_sec']}s")

        # Save locally, then copy: many small renames into ossfs are slow.
        local_save = Path(LOCAL_OUT) / matrix_id
        if local_save.exists():
            import shutil
            shutil.rmtree(local_save)
        model.save_pretrained(local_save, save_compressed=True, max_shard_size="4GB")
        tokenizer.save_pretrained(local_save)
        log(f"saved checkpoint to {local_save}")

        verify = verify_output(local_save)
        payload["verify"] = verify
        payload["compression_ratio"] = round(
            988_097_824 / max(verify["checkpoint_bytes"], 1), 3)
        log(f"verify: {json.dumps(verify)}")

        publish(str(local_save), str(model_out))
        payload["model_path"] = str(model_out)
        payload["status"] = "ok"
        payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(status_path, payload)
        log(f"DONE {matrix_id} -> {model_out}")
        return 0

    except BaseException as exc:                       # noqa: BLE001
        fail(status_path, payload, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())