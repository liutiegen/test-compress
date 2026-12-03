#!/usr/bin/env python3
"""Fine-tune the winning quantised checkpoint with LoRA (QAFT-style recovery).

The premise: PTQ at 4-bit costs some accuracy. Rather than re-quantise, train a
small set of low-rank adapters on top of the *quantised* weights. That is
quantisation-aware fine-tuning in the practical sense -- the frozen base is the
int4 weights, the adapter is the only thing updating, so the recovered accuracy
survives deployment because the deployed artifact is base+adapter.

Why this is not just `SFTTrainer(peft_config=...)`:

  * transformers' compressed-tensors path has an explicit `dequantize=True`
    switch for exactly this case ("what fine-tuning ... needs"). We use it: the
    int4 weights are unpacked to bf16 at load, then LoRA trains on top. Packing
    is lossless, so the dequantised weights are bit-identical to what the int4
    kernels compute with.
  * The adapters are merged back and the result is re-quantised with the same
    recipe that won stage 1.1. Merging into the dequantised base and
    re-quantising gives one packed artifact that vLLM serves with the same
    kernel as the stage-1.1 model, so the comparison stays apples-to-apples.
  * `--no-requantize` keeps the bf16 merged model instead, which is the
    control: it isolates "did LoRA help" from "did re-quantisation undo it".

Targets are q/k/v/o + gate/up/down, matching common.config.LORA_TARGETS, which
resolve against Qwen2's module names as verified in stage 1.1's
`linear_module_names` record.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (CALIB_MAX_SEQ_LEN, CALIB_SAMPLES, CALIB_SPLIT,  # noqa: E402
                          DATASET_DIR, EXPERIMENTS, LORA_ALPHA, LORA_DROPOUT,
                          LORA_R, LORA_TARGETS, PINNED, SFT_BATCH, SFT_EPOCHS,
                          SFT_GRAD_ACCUM, SFT_LR, SFT_MAX_GRAD_NORM,
                          SFT_MAX_SAMPLES, SFT_MAX_SEQ_LEN)
from common.io_utils import (env_defaults, fail, log, publish, require_cuda,  # noqa: E402
                            stage_dir, write_json)

LOCAL_OUT = "/tmp/sft_out"


def stage_dequantized(src: str) -> str:
    """Stage a packed checkpoint locally and turn on load-time dequantisation.

    Passing `dequantize=True` to `from_pretrained` does NOT work: the model's
    own `quantization_config` is merged in with priority and
    `CompressedTensorsConfig` declares no `get_loading_attributes`, so the flag
    is dropped with only a warning while the weights stay packed. Editing the
    staged config.json is the reliable route, and it keeps the intent visible in
    the artifact rather than buried in a kwarg.
    """
    dst = Path(stage_dir(src, "/tmp/quant_in", marker_glob="*.safetensors"))
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text())
    qc = cfg.get("quantization_config")
    if not qc:
        raise RuntimeError(f"{dst} has no quantization_config; nothing to dequantize")
    qc["dequantize"] = True
    qc["use_optimized_inference"] = False
    cfg_path.write_text(json.dumps(cfg, indent=2))
    log(f"staged {dst} with quantization_config.dequantize=true "
        f"(format={qc.get('format')})")
    return str(dst)


def load_sft_dataset(tokenizer, max_samples: int):
    """UltraChat SFT split from the OSS parquet, rendered with the chat template.

    `assistant_only_loss` in the trainer needs explicit role boundaries, which
    the rendered template provides; the plain "text" field would train on the
    user turns too and inflate the token accuracy without teaching anything.
    """
    # see quantize.py: the parquet builder needs a writable datasets cache
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"
    Path(os.environ["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset

    files = sorted(str(p) for p in Path(DATASET_DIR).glob("train_sft-*.parquet"))
    if not files:
        raise RuntimeError(f"no train_sft parquet under {DATASET_DIR}")
    ds = load_dataset("parquet", data_files=files, split="train")
    ds = ds.shuffle(seed=42).select(range(min(max_samples, len(ds))))

    def render(example):
        msgs = [{k: (v if v is not None else "") for k, v in m.items()}
                for m in example["messages"]]
        return {"text": tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False)}

    ds = ds.map(render, remove_columns=ds.column_names)
    log(f"SFT dataset: {len(ds)} rows")
    return ds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-model", default=os.environ.get("QUANT_MODEL", ""),
                    help="staged quantised checkpoint directory")
    ap.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/output/stage1_2"))
    ap.add_argument("--max-samples", type=int, default=SFT_MAX_SAMPLES)
    ap.add_argument("--epochs", type=float, default=SFT_EPOCHS)
    ap.add_argument("--lr", type=float, default=SFT_LR)
    ap.add_argument("--max-seq-len", type=int, default=SFT_MAX_SEQ_LEN)
    ap.add_argument("--no-requantize", action="store_true",
                    help="keep the bf16 merged model instead of re-quantising")
    ap.add_argument("--matrix-id", default=os.environ.get("MATRIX_ID", ""),
                    help="stage-1.1 winner; its recipe is reused when re-quantising")
    args = ap.parse_args()

    env_defaults()
    out_dir = Path(args.out_dir)
    status_path = out_dir / "finetune_metrics.json"
    payload = {"status": "running", "matrix_id": args.matrix_id,
               "quant_model": args.quant_model,
               "requantize": not args.no_requantize,
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(status_path, payload)

    try:
        gpu = require_cuda()
        payload["gpu"] = gpu

        import torch
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

        import trl
        if not trl.__version__.startswith(PINNED["trl"]):
            raise RuntimeError(f"trl {trl.__version__} != pinned {PINNED['trl']}")

        src = stage_dequantized(args.quant_model)
        tokenizer = AutoTokenizer.from_pretrained(src)

        log(f"loading dequantised checkpoint: {src}")
        model = AutoModelForCausalLM.from_pretrained(
            src, dtype=torch.bfloat16, device_map={"": 0})
        payload["params_dtype"] = str(next(model.parameters()).dtype)
        log(f"model dtype after load: {payload['params_dtype']}")

        ds = load_sft_dataset(tokenizer, args.max_samples)

        peft_config = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS,
        )
        # transformers 5.x removed `warmup_ratio` (only `warmup_steps` remains),
        # so the 3% warmup is converted to steps once the epoch length is known.
        steps_per_epoch = max(1, len(ds) // (SFT_BATCH * SFT_GRAD_ACCUM))
        total_steps = max(1, int(steps_per_epoch * args.epochs))
        warmup_steps = max(1, int(total_steps * 0.03))
        payload["total_steps"] = total_steps
        payload["warmup_steps"] = warmup_steps
        log(f"schedule: {len(ds)} rows -> {steps_per_epoch} steps/epoch, "
            f"{total_steps} total, {warmup_steps} warmup")

        sft_args = SFTConfig(
            output_dir=str(Path(LOCAL_OUT) / "trainer"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=SFT_BATCH,
            gradient_accumulation_steps=SFT_GRAD_ACCUM,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            max_grad_norm=SFT_MAX_GRAD_NORM,
            warmup_steps=warmup_steps,
            logging_steps=10,
            save_strategy="no",
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            max_length=args.max_seq_len,
            dataset_text_field="text",
            packing=False,
            report_to=[],
            seed=42,
            dataloader_num_workers=2,
        )
        trainer = SFTTrainer(
            model=model, args=sft_args, train_dataset=ds,
            processing_class=tokenizer, peft_config=peft_config,
        )
        t0 = time.time()
        result = trainer.train()
        payload["train_sec"] = round(time.time() - t0, 1)
        payload["train_loss"] = result.metrics.get("train_loss")
        payload["train_samples_per_sec"] = result.metrics.get("train_samples_per_second")
        payload["global_step"] = result.global_step
        log(f"trained {result.global_step} steps in {payload['train_sec']}s "
            f"loss={payload['train_loss']}")

        # merge adapters into the dequantised base -> a dense bf16 model
        merged = trainer.model.merge_and_unload()
        merged.eval()

        # llm-compressor's save wrapper re-reads `recipe.yaml` from
        # `model.name_or_path` and merges it into the one it writes. The source
        # checkpoint's recipe was dumped by PyYAML with `!!python/tuple` tags,
        # which llm-compressor's own loader cannot parse -- so save_pretrained
        # raised ValueError after 16 minutes of training had already succeeded.
        # Point name_or_path at a directory with no recipe instead of trying to
        # make that YAML round-trip.
        clean_dir = Path(LOCAL_OUT) / "no_recipe"
        clean_dir.mkdir(parents=True, exist_ok=True)
        merged.name_or_path = str(clean_dir)
        stale = clean_dir / "recipe.yaml"
        if stale.exists():
            stale.unlink()
        log(f"cleared inherited recipe path -> {clean_dir}")

        # The dequantised model still carries the source checkpoint's
        # quantization_config. Left in place it makes the saved bf16 file look
        # like a packed checkpoint, and the next load (or the re-quantise
        # `oneshot`) tries to run compressed kernels on dense weights.
        if getattr(merged.config, "quantization_config", None) is not None:
            log("dropping inherited quantization_config from the merged model")
            merged.config.quantization_config = None

        bf16_dir = Path(LOCAL_OUT) / "merged_bf16"
        if bf16_dir.exists():
            shutil.rmtree(bf16_dir)
        merged.save_pretrained(bf16_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(bf16_dir)
        log(f"saved merged bf16 model to {bf16_dir}")

        if args.no_requantize:
            publish(str(bf16_dir), str(out_dir / "model"))
            payload["model_path"] = str(out_dir / "model")
            payload["model_kind"] = "merged_bf16"
        else:
            # Re-quantise with the stage-1.1 winning recipe so the deployed
            # artifact uses the same inference kernel as the un-tuned model.
            row = next((r for r in EXPERIMENTS if r[0] == args.matrix_id), None)
            if row is None:
                raise RuntimeError(
                    f"--matrix-id {args.matrix_id!r} not in the matrix; cannot "
                    "re-quantise without the winning recipe")
            _, algorithm, scheme, targets = row
            from quantize.quantize import build_recipe, load_calibration_dataset, verify_output
            from llmcompressor import oneshot

            calib = load_calibration_dataset(tokenizer)
            recipe = build_recipe(algorithm, scheme, targets)
            payload["requantize_recipe"] = {"algorithm": algorithm, "scheme": scheme,
                                            "targets": targets,
                                            "modifiers": [type(m).__name__ for m in recipe]}
            t1 = time.time()
            oneshot(model=merged, dataset=calib, recipe=recipe,
                    num_calibration_samples=len(calib),
                    max_seq_length=CALIB_MAX_SEQ_LEN)
            payload["requantize_sec"] = round(time.time() - t1, 1)

            req_dir = Path(LOCAL_OUT) / "merged_requant"
            if req_dir.exists():
                shutil.rmtree(req_dir)
            merged.save_pretrained(req_dir, save_compressed=True, max_shard_size="4GB")
            tokenizer.save_pretrained(req_dir)
            payload["requant_verify"] = verify_output(req_dir)
            publish(str(req_dir), str(out_dir / "model"))
            payload["model_path"] = str(out_dir / "model")
            payload["model_kind"] = f"requantized_{scheme}"

        payload["status"] = "ok"
        payload["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(status_path, payload)
        log(f"DONE finetune -> {payload['model_path']} ({payload['model_kind']})")
        return 0

    except BaseException as exc:                        # noqa: BLE001
        fail(status_path, payload, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())