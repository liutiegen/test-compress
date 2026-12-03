#!/usr/bin/env python3
"""Single source of truth for the whole pipeline.

Everything that could drift between a Dockerfile, a k8s manifest and a python
entrypoint lives here exactly once: image tag, OSS layout, the experiment
matrix, and the eval calibre. `scripts/gen_manifests.py` renders every manifest
from this module, so an image tag cannot end up in two places.

Model: Qwen2.5-0.5B-Instruct (24 layers, hidden 896, tied embeddings).
Hardware: 1x NVIDIA A10 24G (gn7t / gn7i), compute capability 8.6 -> bf16 and
int4 W4A16 kernels are both available; FP8 (needs 8.9) and V100/T4 paths are not.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- project ids
PROJECT = "test-compress"
RESOURCE_GROUP_ID = "rg-aek7ahmbjzgwjsa"        # rg-task-02 (this task's group)

# ---------------------------------------------------------------- OSS layout
OSS_BUCKET = "test-llm-compressor"
OSS_REGION = "cn-shanghai"
OSS_ENDPOINT_INTERNAL = f"https://oss-{OSS_REGION}-internal.aliyuncs.com"
OSS_ENDPOINT_PUBLIC = f"https://oss-{OSS_REGION}.aliyuncs.com"

# in-cluster mount points (see scripts/gen_manifests.py)
MOUNT_INPUT = "/data"          # bucket root, read-only
MOUNT_OUTPUT = "/output"       # bucket /output, read-write
MOUNT_BENCH = "/bench_cache"   # bucket /benchmark_hf_cache/ds_cache, read-only

MODEL_PREFIX = "Qwen2.5-0.5B-Instruct"
MODEL_ID = f"oss://{OSS_BUCKET}/{MODEL_PREFIX}"
MODEL_DIR = f"{MOUNT_INPUT}/{MODEL_PREFIX}"
MODEL_NAME = "Qwen2.5-0.5B-Instruct"

DATASET_PREFIX = "ultrachat_200k"
DATASET_ID = "HuggingFaceH4/ultrachat_200k"
DATASET_DIR = f"{MOUNT_INPUT}/{DATASET_PREFIX}/data"
CALIB_SPLIT = "train_sft"
CALIB_COLUMN = "messages"      # chat-formatted; rendered through the chat template
CALIB_SAMPLES = 512
CALIB_MAX_SEQ_LEN = 2048

OUTPUT_PREFIX = "output"
STAGE1_DIR = "stage1_1"        # quantisation matrix
STAGE2_DIR = "stage1_2"        # fine-tune of the selected quantised model
STAGE3_DIR = "stage1_3"        # deployment + comparative measurement

# ---------------------------------------------------------------- evaluation
# Tasks are chosen because their datasets are already in the OSS dataset cache
# (Rowan/hellaswag, allenai/ai2_arc, allenai/winogrande). Adding mmlu or gsm8k
# would require a network fetch inside the pod, which the cluster does not allow.
EVAL_TASKS = ["arc_easy", "arc_challenge", "hellaswag", "winogrande"]
EVAL_FEWSHOT = {"arc_easy": 25, "arc_challenge": 25, "hellaswag": 10,
                "winogrande": 5}
EVAL_PRIMARY_METRIC = "acc_norm,none"
EVAL_LIMIT = None              # full splits: a 100-sample smoke run has +-5pp noise
EVAL_SEED = "1234"
EVAL_MAX_MODEL_LEN = 4096
# tolerated drop vs baseline, in percentage points, for a variant to "hold"
DEGRADATION_BUDGET_PP = 2.0

# ---------------------------------------------------------------- stage 1.2
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"]
SFT_MAX_SEQ_LEN = 1024
SFT_MAX_SAMPLES = 4000         # keeps one A10 under ~15 min of optimisation
SFT_EPOCHS = 1.0
# Measured, not guessed: on the dequantised int8 base at lr=1e-4 one batch moves
# loss 1.31 -> 0.85 in 3 steps with grad_norm ~5, and the full run diverged to
# loss 8.5 / entropy 6.5 within 0.2 epoch. The gradient_checkpointing probe gave
# bit-identical trajectories with and without it, so that was not the cause; the
# step size was. 2e-5 keeps the same direction at a fifth of the distance.
SFT_LR = 2e-5
SFT_BATCH = 2
SFT_GRAD_ACCUM = 8
# 0.3 was tried first and is wrong: the observed healthy norm is ~5, so clipping
# to 0.3 rescales every step by ~16x and destroys the update direction. Set the
# clip above the observed range and let lr control the step size.
SFT_MAX_GRAD_NORM = 5.0

# ---------------------------------------------------------------- image
ACR_REGISTRY = "test-acr-business-registry.cn-shanghai.cr.aliyuncs.com"
ACR_REGISTRY_VPC = "test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com"
ACR_INSTANCE_ID = "cri-49hkfmbw85y3jjt4"
ACR_NAMESPACE = "test-llm-compressor"
ACR_REPO = "repo-compress"          # repo-id crr-lc5u1po2756yhqko is named repo-compress, not test
ACR_REPO_ID = "crr-lc5u1po2756yhqko"             # prompt's stage2.acr.repo-id
BASE_IMAGE_TAG = "v0.34.0"                       # vLLM 0.34.0, torch 2.14, cu128
IMAGE_TAG = os.environ.get("TC_IMAGE_TAG", "compress-v1")
IMAGE = f"{ACR_REGISTRY}/{ACR_NAMESPACE}/{ACR_REPO}:{IMAGE_TAG}"
IMAGE_VPC = f"{ACR_REGISTRY_VPC}/{ACR_NAMESPACE}/{ACR_REPO}:{IMAGE_TAG}"

# dependency contract, asserted at build time
PINNED = {
    "torch": "2.14", "transformers": "5.21", "vllm": "0.34",
    "lm-eval": "0.4.13", "llmcompressor": "0.15", "compressed-tensors": "0.20.1",
    "trl": "1.19", "peft": "0.22", "accelerate": "1.16", "datasets": "5.2",
}

# ---------------------------------------------------------------- cluster
CLUSTER_NAME = "tt-compress-cluster"
CLUSTER_ID = os.environ.get("TC_CLUSTER_ID", "")
VPC_ID = "vpc-uf60rmh8tz5wdtl4kwrdx"
NODE_VSWITCH_ID = "vsw-uf6648fub17c4fmadnu4e"
POD_VSWITCH_ID = "vsw-uf62utcjhxylnzikkuiqc"
GPU_INSTANCE_TYPE = "ecs.gn7t-c16g1.4xlarge"     # 1x A10 24G, 16 vCPU, 60G
CPU_INSTANCE_TYPE = "ecs.u1-c1m2.xlarge"         # image-pull / download node
K8S_NAMESPACE = "tc"
GPU_NODE_TAINT = "nvidia.com/gpu"
GPU_COUNT = 4                                    # experiment pods run 4-wide

# ---------------------------------------------------------------- experiments
# The matrix the business case asks for: several algorithms x several schemes x
# several quantised positions. `targets` is what is handed to llm-compressor and
# resolves against Qwen2 decoder module names:
#   Linear          -> q,k,v,o,gate,up,down_proj (lm_head ignored everywhere)
#   re:.*mlp.*      -> gate_proj, up_proj, down_proj
#   re:.*self_attn  -> q_proj, k_proj, v_proj, o_proj
EXPERIMENTS = [
    # id                     algorithm      scheme      targets
    ("sq_w8a8_all",          "smoothquant", "W8A8",     "Linear"),
    ("sq_w8a8_mlp",          "smoothquant", "W8A8",     "re:.*mlp.*"),
    ("awq_w4a16_all",        "awq",         "W4A16",    "Linear"),
    ("awq_w4a16_mlp",        "awq",         "W4A16",    "re:.*mlp.*"),
    ("gptq_w4a16_all",       "gptq",        "W4A16",    "Linear"),
    ("gptq_w4a16_attn",      "gptq",        "W4A16",    "re:.*self_attn.*"),
    ("rtn_w4a16_all",        "rtn",         "W4A16",    "Linear"),
    ("rtn_w8a16_all",        "rtn",         "W8A16",    "Linear"),
]

EXPERIMENT_IDS = [e[0] for e in EXPERIMENTS]


def oss_uri(prefix: str = "") -> str:
    base = f"oss://{OSS_BUCKET}"
    return f"{base}/{prefix}".rstrip("/") if prefix else base


def output_dir(kind: str, experiment: str = "") -> str:
    """In-pod output path for a stage/experiment."""
    p = Path(MOUNT_OUTPUT) / kind
    return str(p / experiment) if experiment else str(p)