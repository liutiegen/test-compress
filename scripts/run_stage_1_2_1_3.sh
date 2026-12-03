#!/usr/bin/env bash
# Run stage 1.2 (LoRA on the winner) and stage 1.3 (serve + compare).
#
# The winner is read from best_scheme.json rather than hardcoded: stage 1.1's
# selection rule decides it, and a script that names a variant would silently
# disagree with the selection record the moment the numbers change.
set -uo pipefail

KUBECONFIG_PATH="${KUBECONFIG_PATH:?}"
BUCKET="${BUCKET:-oss://test-llm-compressor}"
K="--kubeconfig $KUBECONFIG_PATH"
NS=tc
DIR="${DIR:-/root/test_compress_project/src/k8s/gen}"

wait_job() {
  local name="$1" timeout_s="${2:-5400}" start now phase
  start=$(date +%s)
  while true; do
    phase=$(kubectl $K -n "$NS" get pod -l "job-name=$name" -o jsonpath='{.items[0].status.phase}' 2>/dev/null || true)
    case "$phase" in
      Succeeded) echo "  $name: Succeeded"; return 0 ;;
      Failed)    echo "  $name: FAILED"; return 1 ;;
    esac
    now=$(date +%s)
    (( now - start > timeout_s )) && { echo "  $name: TIMEOUT ($phase)"; return 2; }
    sleep 20
  done
}

echo "== resolve stage-1.1 winner"
ossutil cp "$BUCKET/output/stage1_1/best_scheme.json" /tmp/best.json -f >/dev/null 2>&1 || {
  echo "best_scheme.json missing: stage 1.1 did not produce a winner"; exit 1; }
WINNER=$(python3 -c "import json;print(json.load(open('/tmp/best.json'))['winner']['experiment'])")
echo "  winner: $WINNER"
python3 -c "
import json
d=json.load(open('/tmp/best.json'))
w=d['winner']
print('  worst_delta_pp', w['worst_delta_pp'], 'bytes', w['checkpoint_bytes'])
print('  holders', d['holders'])
"

echo "== stage 1.2: LoRA fine-tune of $WINNER"
kubectl $K apply -f "$DIR/pv_stage_1_2.yaml" || exit 1
# point the finetune job at the winner and its recipe
sed -e "s|QUANT_MODEL_PLACEHOLDER|/output/stage1_1/$WINNER/model|" \
    -e "s|MATRIX_ID_PLACEHOLDER|$WINNER|" \
    "$DIR/job_finetune.yaml" | kubectl $K apply -f - || exit 1
wait_job tc-finetune-v1 5400 || { echo "finetune failed"; exit 1; }

echo "== stage 1.3: deploy comparison"
kubectl $K apply -f "$DIR/pv_stage_1_3.yaml" || exit 1
sed -e "s|/output/stage1_1/WINNER/model|/output/stage1_1/$WINNER/model|" \
    "$DIR/deployment_stage_1_3.yaml" | kubectl $K apply -f - || exit 1

for label in baseline quantised finetuned; do
  wait_job "tc-measure-$label-v1" 7200 || echo "  measure $label failed (continuing)"
done
kubectl $K apply -f "$DIR/job_compare.yaml" 2>/dev/null || true
wait_job tc-compare-v1 600 || true

echo "== results"
ossutil cp "$BUCKET/output/stage1_3/comparison.json" /tmp/comparison.json -f >/dev/null 2>&1 && \
  python3 -c "
import json
d=json.load(open('/tmp/comparison.json'))
for r in d['rows']:
    print(r['label'], r['values'], r.get('worst_delta_pp'), r.get('holds'))
print('missing:', d.get('missing'))
"
echo done