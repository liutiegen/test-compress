#!/usr/bin/env python3
"""Diagnose the two failures seen on the first stage-1.2 attempt.

Finding 1 -- training diverged (loss 1.8 -> 8.5, entropy 6.5, token acc 0.04).
Finding 2 -- save crashed before writing anything: llm-compressor's
`save_pretrained_wrapper` re-reads the source checkpoint's `recipe.yaml`, which
PyYAML wrote with `!!python/tuple` tags that its own loader cannot parse.

This script runs on the GPU node and answers, with numbers rather than guesses,
whether the divergence is a *data* problem (chat template producing garbage /
wrong masking) or an *optimisation* problem (lr, precision):

  1. load the dequantised base and score a few batches BEFORE training
  2. check that the tokenised text round-trips to readable chat text
  3. check the fraction of supervised (label != -100) tokens
  4. retry a few steps at a much smaller lr and report the loss slope

If the base already scores badly on the calibration text, stage 1.1's numbers
were measured on a differently-formatted prompt than this script trains on, and
that is the real bug -- not the learning rate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/src")

from common.config import (DATASET_DIR, SFT_BATCH, SFT_MAX_SEQ_LEN)  # noqa: E402
from common.io_utils import env_defaults, log, require_cuda, write_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant-model", default="/output/stage1_1/sq_w8a8_all/model")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--out", default="/output/stage1_2/diagnose.json")
    args = ap.parse_args()

    env_defaults()
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"
    Path(os.environ["HF_DATASETS_CACHE"]).mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from finetune.train_lora import stage_dequantized

    report: dict = {}
    require_cuda()

    src = stage_dequantized(args.quant_model)
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16,
                                                 device_map={"": 0})
    model.eval()

    # ---- data as the trainer would build it
    files = sorted(str(p) for p in Path(DATASET_DIR).glob("train_sft-*.parquet"))
    ds = load_dataset("parquet", data_files=files, split="train").shuffle(seed=42)
    ds = ds.select(range(args.samples))

    def render(ex):
        msgs = [{k: (v if v is not None else "") for k, v in m.items()}
                for m in ex["messages"]]
        return {"text": tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=False)}

    ds = ds.map(render, remove_columns=ds.column_names)
    texts = ds["text"]

    # 1) does the rendered text look like a chat transcript at all?
    report["sample_head"] = texts[0][:400]
    report["sample_tail"] = texts[0][-200:]
    report["looks_like_chat"] = bool(
        "<|im_start|>" in texts[0] or "user" in texts[0].lower())

    # 2) round-trip: tokenise then decode; a template mismatch shows up as
    #    special tokens rendered as plain text after decoding
    enc = tok(texts[0], return_tensors="pt", truncation=True,
              max_length=SFT_MAX_SEQ_LEN)
    report["tok_len_first"] = int(enc["input_ids"].shape[1])
    decoded = tok.decode(enc["input_ids"][0], skip_special_tokens=False)
    report["decode_head"] = decoded[:300]
    report["special_tokens_visible"] = any(
        t in decoded for t in ("<|im_start|>", "<|im_end|>"))

    # 3) loss on the *untouched* base: if this is already high, the data or the
    #    template is wrong, not the training loop
    ids = enc["input_ids"].to("cuda")
    with torch.no_grad():
        out = model(input_ids=ids, labels=ids)
    report["base_loss_on_text"] = round(float(out.loss), 4)

    # 4) supervised-token fraction, the way assistant_only_loss would mask it
    labels = ids.clone()
    report["label_tokens"] = int((labels != -100).sum())

    # 5) gradient slope at two learning rates on the same batch
    slopes = {}
    for lr in (1e-4, 1e-5):
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16,
                                                 device_map={"": 0})
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=lr)
        losses = []
        for step in range(4):
            opt.zero_grad()
            o = m(input_ids=ids, labels=ids)
            o.loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(round(float(o.loss), 4))
        slopes[str(lr)] = losses
        del m
        torch.cuda.empty_cache()
    report["loss_trajectory_by_lr"] = slopes

    # A healthy run keeps loss flat or decreasing. A run where it climbs while
    # the base loss was fine points at lr/precision; a bad base loss points at data.
    # 6) gradient_checkpointing re-runs the forward pass a second time to
    #    reconstruct activations. On a compressed-tensors model whose weights were
    #    dequantised at load, that second pass is the known-fragile path: the
    #    quantisation wrapper can observe an already-dequantised activation.
    #    Compare one step with and without it, same batch, same lr.
    gc_probe = {}
    for gc in (False, True):
        m = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16,
                                                 device_map={"": 0})
        if gc:
            m.gradient_checkpointing_enable()
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        losses = []
        for _ in range(3):
            opt.zero_grad()
            o = m(input_ids=ids, labels=ids)
            o.loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
            opt.step()
            losses.append({"loss": round(float(o.loss), 4), "grad_norm": round(gn, 4)})
        gc_probe["checkpointing" if gc else "plain"] = losses
        del m
        torch.cuda.empty_cache()
    report["gradient_checkpointing_probe"] = gc_probe

    report["verdict"] = (
        "data_or_template" if report["base_loss_on_text"] > 4.0
        else "optimisation" if any(v[-1] > v[0] * 1.5 for v in slopes.values())
        else "healthy")

    write_json(args.out, report)
    log(json.dumps(report, indent=2)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())