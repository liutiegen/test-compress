# One image, every stage of the pipeline.
#
# Base is the vLLM image already mirrored into this ACR instance by the artifact
# subscription rule. It carries torch 2.14.0 + CUDA 12.8 + vLLM 0.34.0 + a
# compressed-tensors build, which is exactly the stack that will serve the
# quantised checkpoints -- so the eval harness and the deployment share one
# runtime and a metric cannot differ because of two torch builds.
#
# FROM must use the -vpc registry host: the ACR build machine sits inside the
# ACR VPC and the public host fails there with "tls: bad certificate".
#
# Layer order is deliberate: torch-adjacent wheels first (the ~2 GB layer that
# changes rarely), then the HF libraries, then this repo's code (changes every
# commit). Putting the code last keeps ACR layer cache hits on rebuilds.
FROM test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/test:v0.34.0

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PATH=/usr/local/bin:$PATH

# The vLLM base ships `python3` only. Assert that rather than papering over it
# with a `python` shim: a later stage that assumes `python` should fail loudly.
RUN python3 -V && python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
 && python3 -c "import vllm; print('vllm', vllm.__version__)"

# 1) HF stack. transformers is pinned inside vLLM's window (>=5.16.1,<5.25) and
#    llm-compressor's window (<=5.21.0): 5.21.0 satisfies both. Installing it
#    explicitly stops pip from silently resolving to a version vLLM rejects.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "transformers==5.21.0" \
        "tokenizers==0.23.3" \
        "sentencepiece" \
        "protobuf" \
        "jinja2" \
        "ninja"

# 2) llm-compressor + its pinned compressed-tensors, then the training/QA stack.
#    llm-compressor 0.15.0 pins compressed-tensors==0.20.1 and torch<=2.14.1,
#    which the base already provides; auto-round is a hard dependency of 0.15.0.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "llmcompressor==0.15.0" \
        "compressed-tensors==0.20.1" \
        "auto-round==0.17.0" \
        "accelerate==1.16.0" \
        "datasets==5.2.0" \
        "peft==0.22.0" \
        "trl==1.19.0" \
        "lm-eval==0.4.13" \
        # lm-eval's API backends import these lazily; without them the
        # local-completions model raises ModuleNotFoundError only at run time
        "tenacity" \
        "requests" \
        "aiohttp" \
        "safetensors" \
        "hf_transfer"

# 3) Version assertion. These are part of the measurement contract: a silent
#    minor bump can move a benchmark number, and the whole point of the run is
#    that the numbers are comparable.
RUN python3 - <<'PY'
import importlib.metadata as m
want = {"torch": "2.14", "transformers": "5.21", "vllm": "0.34",
        "lm-eval": "0.4.13", "llmcompressor": "0.15",
        "compressed-tensors": "0.20.1", "trl": "1.19",
        "peft": "0.22", "accelerate": "1.16", "datasets": "5.2"}
bad = []
for pkg, prefix in want.items():
    try:
        got = m.version(pkg)
    except m.PackageNotFoundError:
        bad.append(f"{pkg}: missing")
        continue
    print(f"{pkg}=={got}")
    if not got.startswith(prefix):
        bad.append(f"{pkg}: expected {prefix}.x, got {got}")
if bad:
    raise SystemExit("dependency assertion failed: " + "; ".join(bad))
PY

# 4) Deep-import assertion. `import lm_eval` succeeding while the vLLM backend
#    class moved is the exact gap that otherwise surfaces only after a GPU node
#    is billing. This runs on the build machine, which has no GPU: nothing here
#    may touch CUDA at import time.
RUN python3 - <<'PY'
import importlib
checks = [("llmcompressor", "oneshot"),
          ("llmcompressor.modifiers.quantization", "QuantizationModifier"),
          ("llmcompressor.modifiers.gptq", "GPTQModifier"),
          ("llmcompressor.modifiers.transform.awq", "AWQModifier"),
          ("llmcompressor.modifiers.transform.smoothquant", "SmoothQuantModifier"),
          ("compressed_tensors", None),
          ("trl", "SFTTrainer"), ("trl", "SFTConfig"),
          ("peft", "LoraConfig"),
          ("lm_eval", None),
          ("lm_eval.models.vllm_causallms", "VLLM"),
          ("lm_eval.models.huggingface", "HFLM"),
          ("lm_eval.models.openai_completions", "LocalCompletionsAPI"),
          ("tenacity", None), ("aiohttp", None)]
for mod, attr in checks:
    m = importlib.import_module(mod)
    if attr:
        getattr(m, attr)
    print("import ok:", mod, attr or "")

# Importing a class does not run its __init__, and lm-eval's API backend checks
# for tenacity/aiohttp *inside* __init__. A build-time import alone would have
# passed while the cluster job failed, so the dependency check itself is run.
from importlib.util import find_spec
missing = [pkg for pkg in ("aiohttp", "tenacity", "requests")
           if find_spec(pkg) is None]
if missing:
    raise SystemExit("lm-eval api backend missing: " + ", ".join(missing))
print("lm-eval api deps present")
PY

COPY src/ /workspace/src/
WORKDIR /workspace

# Inter-module imports must resolve the way the entrypoint runs them. A missing
# package __init__.py makes `from evaluate.evaluate import ...` fail at runtime
# in the cluster, after a GPU node has started -- so assert every import here.
RUN cd /workspace/src && python3 - <<'PY'
import importlib, pathlib, sys
sys.path.insert(0, "/workspace/src")
mods = sorted(
    ".".join(p.relative_to("/workspace/src").with_suffix("").parts)
    for p in pathlib.Path("/workspace/src").rglob("*.py")
    if p.name != "entrypoint.py"
)
bad = []
for m in mods:
    try:
        importlib.import_module(m)
        print("import ok:", m)
    except ModuleNotFoundError as exc:
        # only a missing *sibling* module is a packaging bug; a missing
        # third-party dependency would have failed the earlier assertion
        if "No module named" in str(exc) and "workspace" not in str(exc):
            raise
        bad.append(f"{m}: {exc}")
if bad:
    raise SystemExit("module import failed: " + "; ".join(bad))
PY

# Mount points exist before the CSI driver mounts over them; a missing parent
# directory makes the OSS fuse mount fail with an unhelpful error.
RUN mkdir -p /data /output /bench_cache /tmp/hf /tmp/model /tmp/sft_out

ENTRYPOINT ["python3", "/workspace/src/entrypoint.py"]
CMD []